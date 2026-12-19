from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from dashboard.components import views


def test_trend_chart_uses_nested_axis_title_settings() -> None:
    row = pd.Series({"name": "Item A", "join_key": "item a"})
    history = pd.DataFrame(
        {
            "join_key": ["item a", "item a"],
            "snapshot_date": ["2026-08-25", "2026-08-26"],
            "value": [100, 120],
        }
    )
    trend = {
        "direction": "up",
        "pct_change": 20,
        "n_snapshots": 2,
        "first_date": "2026-08-25",
        "last_date": "2026-08-26",
        "low_date": "2026-08-25",
        "low_value": 100,
        "high_date": "2026-08-26",
        "high_value": 120,
    }

    with (
        patch.object(views, "compute_trend", return_value=trend),
        patch.object(views.st, "plotly_chart") as plotly_chart,
        patch.object(views.st, "markdown"),
    ):
        assert views._render_item_trend_chart(row, history)

    figure = plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "Snapshot date"
    assert figure.layout.xaxis.title.font.color == views.PALETTE["muted"]
    assert figure.layout.yaxis.title.text == "Solved value"
    assert figure.layout.yaxis.title.font.color == views.PALETTE["muted"]


def test_shap_chart_uses_nested_axis_title_settings() -> None:
    explanation = SimpleNamespace(
        predicted_value=100,
        prediction_log=4.605,
        base_value_log=4.0,
        contributions=pd.DataFrame({"feature": ["value"], "shap_value_log": [0.2]}),
    )
    row = pd.Series({"name": "Item A", "value": 100, "notable_structural_residual": False})

    with (
        patch.object(views, "explain_value_prediction", return_value=explanation),
        patch.object(views.st, "plotly_chart") as plotly_chart,
        patch.object(views.st, "markdown"),
    ):
        views._render_shap_breakdown(None, None, row)

    figure = plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "SHAP contribution to log(value)"
    assert figure.layout.xaxis.title.font.color == views.PALETTE["muted"]


def test_alert_history_chart_uses_nested_axis_title_settings() -> None:
    result = SimpleNamespace(
        item_history=pd.DataFrame(
            {
                "item_identity": ["item-a", "item-a"],
                "snapshot_date": ["2026-08-25", "2026-08-26"],
                "value": [100, 120],
                "demand_ratio": [1.0, 1.2],
                "trade_count": [10, 12],
            }
        )
    )

    with patch.object(views.st, "plotly_chart") as plotly_chart:
        views._render_alert_history_chart(result, "item-a", "Item A")

    figure = plotly_chart.call_args.args[0]
    assert figure.layout.xaxis.title.text == "Snapshot date"
    assert figure.layout.xaxis.title.font.color == views.PALETTE["muted"]
    assert figure.layout.yaxis.title.text == "Metric value"
    assert figure.layout.yaxis.title.font.color == views.PALETTE["muted"]


def test_dashboard_python_files_do_not_use_deprecated_titlefont() -> None:
    dashboard_dir = Path(__file__).parents[1] / "dashboard"
    source_files = dashboard_dir.rglob("*.py")

    deprecated_uses = [
        path for path in source_files
        if "titlefont" in path.read_text(encoding="utf-8").casefold()
    ]

    assert deprecated_uses == []
