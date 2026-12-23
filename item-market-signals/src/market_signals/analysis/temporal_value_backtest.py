"""Expanding-window evaluation of structural value models on dated snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from config.settings import SNAPSHOT_DIR
from market_signals.features.build_feature_matrix import build_feature_matrix_from_files
from market_signals.models.value_regression import (
    MIN_EVALUATION_SAMPLES,
    MIN_TRAINING_SAMPLES,
    RANDOM_STATE,
    InsufficientTrainingDataError,
    prepare_feature_frame,
    select_training_rows,
    train_value_regression,
)

MIN_SNAPSHOT_STATES = 3
MIN_BACKTEST_EVALUATION_ROWS = 2


@dataclass(frozen=True)
class TemporalValueBacktest:
    """Per-window results and provenance for an expanding-window evaluation."""

    windows: pd.DataFrame
    metadata: dict[str, object]


def run_temporal_value_backtest(
    snapshot_dir: Path = SNAPSHOT_DIR,
    *,
    min_training_samples: int = MIN_TRAINING_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> TemporalValueBacktest:
    """Rebuild as-of feature states and evaluate each month's first snapshot."""
    feature_history = load_dated_feature_states(snapshot_dir)
    return build_temporal_value_backtest(
        feature_history,
        min_training_samples=min_training_samples,
        random_state=random_state,
    )


def load_dated_feature_states(snapshot_dir: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    """Build one feature matrix per gpovalues date using only then-known tier data."""
    gpovalues_files = sorted(snapshot_dir.glob("gpovalues_*.csv"))
    if not gpovalues_files:
        raise FileNotFoundError(f"No gpovalues snapshots found in {snapshot_dir}.")
    tier_files = sorted(snapshot_dir.glob("tier_reference_*.csv"))
    if not tier_files:
        raise FileNotFoundError(f"No tier-reference snapshots found in {snapshot_dir}.")

    dated_tier_files = [
        (_snapshot_date(path, "tier_reference_"), path) for path in tier_files
    ]
    states: list[pd.DataFrame] = []
    for gpovalues_path in gpovalues_files:
        snapshot_date = _snapshot_date(gpovalues_path, "gpovalues_")
        available_tier_files = [
            (tier_date, path)
            for tier_date, path in dated_tier_files
            if tier_date <= snapshot_date
        ]
        if not available_tier_files:
            raise FileNotFoundError(
                f"No tier-reference snapshot is available on or before {snapshot_date}."
            )
        tier_path = max(available_tier_files, key=lambda dated_path: dated_path[0])[1]
        state = build_feature_matrix_from_files(
            gpovalues_path,
            tier_path,
            emit_unmatched_notice=False,
        )
        state["snapshot_date"] = snapshot_date
        state["tier_snapshot_date"] = _snapshot_date(tier_path, "tier_reference_")
        states.append(state)

    return pd.concat(states, ignore_index=True, sort=False)


def build_temporal_value_backtest(
    feature_history: pd.DataFrame,
    *,
    min_training_samples: int = MIN_TRAINING_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> TemporalValueBacktest:
    """Train on dates before each monthly test date and score only that date."""
    required_columns = {"snapshot_date", "confidence", "value"}
    missing_columns = sorted(required_columns.difference(feature_history.columns))
    if missing_columns:
        raise KeyError(f"Feature history is missing columns: {', '.join(missing_columns)}")
    if min_training_samples < 1:
        raise ValueError("min_training_samples must be at least 1.")

    history = feature_history.copy()
    history["snapshot_date"] = pd.to_datetime(
        history["snapshot_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    if history["snapshot_date"].isna().any():
        raise ValueError("Feature history contains invalid snapshot_date values.")
    identity_columns = [
        column for column in ("slug", "join_key", "name") if column in history.columns
    ]
    history = history.sort_values(
        ["snapshot_date", *identity_columns], kind="mergesort"
    ).reset_index(drop=True)

    dates = sorted(history["snapshot_date"].unique())
    if len(dates) < MIN_SNAPSHOT_STATES:
        raise InsufficientTemporalHistoryError(
            f"Need at least {MIN_SNAPSHOT_STATES} dated feature states; found {len(dates)}."
        )

    evaluation_dates = _monthly_evaluation_dates(dates)
    if not evaluation_dates:
        raise InsufficientTemporalHistoryError(
            "Dated feature states must span at least two calendar months."
        )
    windows = [
        _evaluate_window(
            history,
            evaluation_date,
            min_training_samples=min_training_samples,
            random_state=random_state,
        )
        for evaluation_date in evaluation_dates
    ]
    window_frame = pd.DataFrame(windows, columns=_window_columns())
    metadata = {
        "snapshot_state_count": len(dates),
        "first_snapshot_date": dates[0],
        "last_snapshot_date": dates[-1],
        "evaluation_cadence": "first available snapshot per month after the initial month",
        "window_count": len(window_frame),
        "evaluated_window_count": int((window_frame["status"] == "evaluated").sum()),
        "insufficient_training_window_count": int(
            (window_frame["status"] == "insufficient_training_history").sum()
        ),
        "insufficient_evaluation_window_count": int(
            (window_frame["status"] == "insufficient_evaluation_rows").sum()
        ),
    }
    return TemporalValueBacktest(windows=window_frame, metadata=metadata)


def render_temporal_value_backtest(result: TemporalValueBacktest) -> str:
    """Render labeled per-window temporal metrics as a portable Markdown report."""
    metadata = pd.DataFrame(
        [{"field": key, "value": value} for key, value in result.metadata.items()]
    )
    lines = [
        "# Structural Value Model Temporal Backtest",
        "",
        "Training features and targets use only snapshots dated before each evaluation date. "
        "Evaluation targets are observed gpovalues published estimates; predictions are "
        "model-derived values. This backtest does not measure completed trades or realized profit.",
        "",
        "## Backtest Provenance",
        "",
        _markdown_table(metadata),
        "",
        "## Expanding-Window Results",
        "",
        "Each window trains on every eligible historical item-date row strictly before the "
        "evaluation date. The test partition contains eligible rows from that date only. "
        "The first available snapshot in each calendar month is evaluated after the initial "
        "training month; model metrics do not use performance thresholds.",
        "",
        _markdown_table(result.windows),
        "",
        "Log metrics compare log-transformed published values with log-space model predictions. "
        "Value-unit metrics compare observed gpovalues published estimates with model-derived "
        "predictions. Insufficient-history windows are retained with an explicit status.",
        "",
    ]
    return "\n".join(lines)


class InsufficientTemporalHistoryError(ValueError):
    """Raised when history cannot form a temporal evaluation window."""


def _monthly_evaluation_dates(dates: list[str]) -> list[str]:
    first_month = dates[0][:7]
    first_date_by_month: dict[str, str] = {}
    for snapshot_date in dates:
        month = snapshot_date[:7]
        if month != first_month:
            first_date_by_month.setdefault(month, snapshot_date)
    return [first_date_by_month[month] for month in sorted(first_date_by_month)]


def _evaluate_window(
    history: pd.DataFrame,
    evaluation_date: str,
    *,
    min_training_samples: int,
    random_state: int,
) -> dict[str, object]:
    training_history = history[history["snapshot_date"] < evaluation_date].copy()
    evaluation_state = history[history["snapshot_date"] == evaluation_date].copy()
    training_rows = select_training_rows(training_history)
    evaluation_rows = select_training_rows(evaluation_state)
    training_dates = sorted(training_history["snapshot_date"].unique())
    record: dict[str, object] = {
        "training_start_date": training_dates[0] if training_dates else None,
        "training_through_date": training_dates[-1] if training_dates else None,
        "evaluation_date": evaluation_date,
        "training_snapshot_count": len(training_dates),
        "training_eligible_rows": len(training_rows),
        "evaluation_eligible_rows": len(evaluation_rows),
        "observed_target": "gpovalues published estimate",
        "prediction_source": "model-derived prediction",
        "status": "evaluated",
        "selected_model": None,
        "r2_log": None,
        "mae_log": None,
        "mae_value_units": None,
        "median_abs_error_value_units": None,
    }

    required_training_rows = max(min_training_samples, MIN_EVALUATION_SAMPLES)
    if len(training_rows) < required_training_rows:
        record["status"] = "insufficient_training_history"
        return record
    if len(evaluation_rows) < MIN_BACKTEST_EVALUATION_ROWS:
        record["status"] = "insufficient_evaluation_rows"
        return record

    try:
        model = train_value_regression(
            training_history,
            min_training_samples=min_training_samples,
            random_state=random_state,
        )
    except InsufficientTrainingDataError:
        record["status"] = "insufficient_training_history"
        return record

    actual_values = pd.to_numeric(evaluation_rows["value"], errors="coerce").to_numpy(
        dtype=float
    )
    actual_log_values = np.log(actual_values)
    predicted_log_values = model.pipeline.predict(prepare_feature_frame(evaluation_rows))
    predicted_values = np.exp(predicted_log_values)
    absolute_value_errors = np.abs(actual_values - predicted_values)

    record.update(
        {
            "status": "evaluated",
            "selected_model": model.model_type,
            "r2_log": float(r2_score(actual_log_values, predicted_log_values)),
            "mae_log": float(mean_absolute_error(actual_log_values, predicted_log_values)),
            "mae_value_units": float(mean_absolute_error(actual_values, predicted_values)),
            "median_abs_error_value_units": float(np.median(absolute_value_errors)),
        }
    )
    return record


def _snapshot_date(path: Path, prefix: str) -> str:
    date_text = path.stem.removeprefix(prefix)
    try:
        return pd.Timestamp(date_text).date().isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid snapshot date in filename: {path.name}") from exc


def _window_columns() -> list[str]:
    return [
        "training_start_date",
        "training_through_date",
        "evaluation_date",
        "training_snapshot_count",
        "training_eligible_rows",
        "evaluation_eligible_rows",
        "observed_target",
        "prediction_source",
        "status",
        "selected_model",
        "r2_log",
        "mae_log",
        "mae_value_units",
        "median_abs_error_value_units",
    ]


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No evaluation windows available._"
    headers = [str(column) for column in frame.columns]
    rows = [
        [_format_value(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _format_value(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")
