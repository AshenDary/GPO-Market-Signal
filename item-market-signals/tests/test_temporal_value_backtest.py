from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from market_signals.analysis.temporal_value_backtest import (
    InsufficientTemporalHistoryError,
    build_temporal_value_backtest,
    load_dated_feature_states,
    render_temporal_value_backtest,
)


ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "temporal_value_feature_states.csv"


def test_expanding_windows_train_only_on_earlier_dated_states() -> None:
    history = pd.read_csv(FIXTURE)

    result = build_temporal_value_backtest(history, min_training_samples=9)

    assert result.windows["evaluation_date"].tolist() == ["2026-02-01", "2026-03-01"]
    assert result.windows["training_through_date"].tolist() == [
        "2026-01-31",
        "2026-02-01",
    ]
    assert result.windows["training_eligible_rows"].tolist() == [9, 18]
    assert result.windows["evaluation_eligible_rows"].tolist() == [9, 9]
    assert (result.windows["training_through_date"] < result.windows["evaluation_date"]).all()
    assert result.windows["status"].tolist() == ["evaluated", "evaluated"]
    assert result.windows["observed_target"].eq("gpovalues published estimate").all()
    assert result.windows["prediction_source"].eq("model-derived prediction").all()
    assert result.windows["r2_log"].notna().all()
    assert result.windows["mae_value_units"].notna().all()


def test_expanding_windows_are_deterministic_and_chronologically_ordered() -> None:
    history = pd.read_csv(FIXTURE)

    first = build_temporal_value_backtest(history, min_training_samples=9)
    second = build_temporal_value_backtest(history.sample(frac=1, random_state=7), min_training_samples=9)

    pd.testing.assert_frame_equal(first.windows, second.windows)


def test_future_states_do_not_change_earlier_evaluation_windows() -> None:
    history = pd.read_csv(FIXTURE)
    baseline = build_temporal_value_backtest(history, min_training_samples=9)
    future_state = history[history["snapshot_date"] == "2026-03-01"].copy()
    future_state["snapshot_date"] = "2026-04-01"
    future_state["value"] *= 100
    extended = build_temporal_value_backtest(
        pd.concat([history, future_state], ignore_index=True),
        min_training_samples=9,
    )

    pd.testing.assert_frame_equal(
        baseline.windows,
        extended.windows.iloc[: len(baseline.windows)].reset_index(drop=True),
    )


def test_expanding_windows_report_insufficient_training_history() -> None:
    history = pd.read_csv(FIXTURE)
    first_date = history[history["snapshot_date"] == "2026-01-31"].head(5)
    later_dates = history[history["snapshot_date"] != "2026-01-31"]

    result = build_temporal_value_backtest(
        pd.concat([first_date, later_dates], ignore_index=True),
        min_training_samples=9,
    )

    assert result.windows.iloc[0]["status"] == "insufficient_training_history"
    assert result.windows.iloc[0]["training_eligible_rows"] == 5
    assert result.windows.iloc[1]["status"] == "evaluated"


def test_expanding_windows_report_insufficient_evaluation_rows() -> None:
    history = pd.read_csv(FIXTURE)
    second_date = history[history["snapshot_date"] == "2026-02-01"].head(1)
    other_dates = history[history["snapshot_date"] != "2026-02-01"]

    result = build_temporal_value_backtest(
        pd.concat([other_dates, second_date], ignore_index=True),
        min_training_samples=9,
    )

    assert result.windows.iloc[0]["status"] == "insufficient_evaluation_rows"
    assert result.windows.iloc[0]["evaluation_eligible_rows"] == 1
    assert result.windows.iloc[1]["status"] == "evaluated"


def test_expanding_windows_require_three_states_across_two_months() -> None:
    history = pd.read_csv(FIXTURE)

    with pytest.raises(InsufficientTemporalHistoryError, match="at least 3 dated feature states"):
        build_temporal_value_backtest(history[history["snapshot_date"] != "2026-03-01"])

    same_month = history.copy()
    same_month["snapshot_date"] = same_month["snapshot_date"].map(
        {"2026-01-31": "2026-01-10", "2026-02-01": "2026-01-20", "2026-03-01": "2026-01-30"}
    )
    with pytest.raises(InsufficientTemporalHistoryError, match="span at least two calendar months"):
        build_temporal_value_backtest(same_month)


def test_snapshot_history_uses_tier_data_available_on_or_before_each_date(
    tmp_path: Path,
) -> None:
    gpovalues_row = {
        "name": "Item A",
        "join_key": "item a",
        "value": 100,
        "confidence": "high",
        "shortcut": "",
    }
    tier_row = {
        "item_name": "Item A",
        "category": "weapon",
        "tier_ordinal": 1,
        "alias": "",
    }
    for snapshot_date in ("2026-01-31", "2026-02-01", "2026-03-01"):
        pd.DataFrame([gpovalues_row]).to_csv(
            tmp_path / f"gpovalues_{snapshot_date}.csv", index=False
        )
    for snapshot_date in ("2026-01-31", "2026-03-01"):
        pd.DataFrame([tier_row]).to_csv(
            tmp_path / f"tier_reference_{snapshot_date}.csv", index=False
        )

    history = load_dated_feature_states(tmp_path)

    assert history.groupby("snapshot_date")["tier_snapshot_date"].first().to_dict() == {
        "2026-01-31": "2026-01-31",
        "2026-02-01": "2026-01-31",
        "2026-03-01": "2026-03-01",
    }
    assert (history["tier_snapshot_date"] <= history["snapshot_date"]).all()


def test_snapshot_history_rejects_tier_data_from_only_future_dates(
    tmp_path: Path,
) -> None:
    pd.DataFrame(
        [{"name": "Item A", "join_key": "item a", "value": 100, "confidence": "high"}]
    ).to_csv(tmp_path / "gpovalues_2026-01-31.csv", index=False)
    pd.DataFrame([{"item_name": "Item A", "tier_ordinal": 1}]).to_csv(
        tmp_path / "tier_reference_2026-02-01.csv", index=False
    )

    with pytest.raises(FileNotFoundError, match="No tier-reference snapshot is available"):
        load_dated_feature_states(tmp_path)


def test_temporal_report_labels_observed_and_model_derived_values() -> None:
    result = build_temporal_value_backtest(pd.read_csv(FIXTURE), min_training_samples=9)

    report = render_temporal_value_backtest(result)

    assert "gpovalues published estimate" in report
    assert "model-derived prediction" in report
    assert "training_eligible_rows" in report
    assert "evaluation_eligible_rows" in report
    assert "mae_log" in report
    assert "mae_value_units" in report


def test_temporal_backtest_cli_reports_insufficient_history_without_network(
    tmp_path: Path,
) -> None:
    gpovalues_row = {
        "name": "Item A",
        "join_key": "item a",
        "value": 100,
        "confidence": "high",
        "shortcut": "",
    }
    tier_row = {
        "item_name": "Item A",
        "category": "weapon",
        "tier_ordinal": 1,
        "alias": "",
    }
    for snapshot_date in ("2026-01-31", "2026-02-01", "2026-03-01"):
        pd.DataFrame([gpovalues_row]).to_csv(
            tmp_path / f"gpovalues_{snapshot_date}.csv", index=False
        )
        pd.DataFrame([tier_row]).to_csv(
            tmp_path / f"tier_reference_{snapshot_date}.csv", index=False
        )
    original_files = set(tmp_path.iterdir())

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_temporal_value_backtest.py"),
            "--snapshot-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith("# Structural Value Model Temporal Backtest")
    assert "insufficient_training_history" in completed.stdout
    assert set(tmp_path.iterdir()) == original_files
