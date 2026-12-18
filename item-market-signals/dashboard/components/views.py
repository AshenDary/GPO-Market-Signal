"""Streamlit view functions for the market dashboard.

The dashboard is intentionally thin: data joining, trend guards, item
resolution, and price verdicts stay in the existing package modules.
"""

from __future__ import annotations

from html import escape
from typing import Sequence
from uuid import uuid4

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.layout import render_metric_cards
from market_signals.analysis.historical_signal_lab import HistoricalSignalResult
from market_signals.analysis.market_change_alerts import MarketChangeAlertResult
from market_signals.analysis.snapshot_quality import QUALITY_CATEGORIES, SnapshotQualityResult
from market_signals.evaluator.evaluate import (
    find_item_matches,
    resolve_item,
    trade_range_verdict,
    verdict,
)
from market_signals.models.trend_model import MIN_SNAPSHOTS, compute_trend
from market_signals.models.value_regression import (
    ValueShapExplanation,
    ValueRegressionResult,
    build_model_estimates,
    estimate_item_by_name,
    explain_value_prediction,
    feature_importance,
    predict_value,
    score_actual_values,
)

LOW_CONFIDENCE_CAVEAT = "Low-confidence item: treat this value as directional, not exact."

PALETTE = {
    "bg": "#0A0A0A",
    "surface": "#161616",
    "border": "#2E2E2E",
    "ink": "#F2F2F0",
    "muted": "#8C8C8C",
}


def _format_value(value: float | int | None) -> str:
    if pd.isna(value):
        return "unknown"
    return f"{value:,.0f}"


def _as_float(value: float | int | None) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _section_title(label: str) -> None:
    st.markdown(f'<h2 class="section-title">{escape(label)}</h2>', unsafe_allow_html=True)


def _notice(message: str) -> None:
    st.markdown(f'<div class="notice">{escape(message)}</div>', unsafe_allow_html=True)


def _item_names(df: pd.DataFrame) -> list[str]:
    return sorted(str(name) for name in df["name"].dropna().unique())


def _item_picker_filter_key(key: str) -> str:
    return f"{key}_catalog_filter"


def _item_picker_applied_filter_key(key: str) -> str:
    return f"{key}_catalog_filter_applied"


def _item_picker_options(names: Sequence[str], starts_with: str) -> list[str]:
    """Keep a large catalog navigable without relying on browser-level menu state."""
    prefix = starts_with.strip().casefold()
    if not prefix:
        return list(names)
    return [name for name in names if name.casefold().startswith(prefix)]


def _item_picker_context_for(selected: object, names: Sequence[str]) -> str | None:
    """Return the smallest stable catalog context for an exact known selection."""
    if not isinstance(selected, str) or selected not in names or not selected:
        return None
    return selected[0]


def _remember_item_picker_context(names: Sequence[str], key: str, filter_key: str) -> None:
    context = _item_picker_context_for(st.session_state.get(key), names)
    if context is not None:
        st.session_state[filter_key] = context


def render_item_picker(
    df: pd.DataFrame,
    key: str,
    label: str = "Item",
    *,
    allow_new_options: bool = False,
    default_to_first: bool = True,
    placeholder: str = "Search or choose an item",
) -> str | None:
    """Render a picker that keeps its alphabetic catalog context after selection."""
    names = _item_names(df)
    filter_key = _item_picker_filter_key(key)
    applied_filter_key = _item_picker_applied_filter_key(key)
    starts_with = st.text_input(
        "Browse from",
        key=filter_key,
        placeholder="Optional starting letters, such as C",
    )
    visible_names = _item_picker_options(names, starts_with)
    previous_filter = st.session_state.get(applied_filter_key)
    selected = st.session_state.get(key)
    if previous_filter != starts_with and selected not in visible_names:
        st.session_state.pop(key, None)
    st.session_state[applied_filter_key] = starts_with

    if not visible_names:
        _notice("No catalog items begin with those letters. Clear Browse from to see the full catalog.")
        return None

    selected = st.session_state.get(key)
    index = visible_names.index(selected) if selected in visible_names else (
        0 if default_to_first else None
    )
    return st.selectbox(
        label,
        visible_names,
        index=index,
        key=key,
        placeholder=placeholder,
        accept_new_options=allow_new_options,
        on_change=_remember_item_picker_context,
        args=(names, key, filter_key),
    )


def _number_span(value: float | int | None) -> str:
    return f'<span class="num">{escape(_format_value(value))}</span>'


def _trend_notice(trend: dict, metric_label: str = "Trend") -> None:
    st.markdown(
        (
            f'<div class="notice">{escape(metric_label)}: '
            f'<strong>{escape(trend["direction"])}</strong> '
            f'<span class="num">{trend["pct_change"]:+.1f}%</span> over '
            f'<span class="num">{trend["n_snapshots"]}</span> snapshots '
            f'<span class="num">({escape(trend["first_date"])} -> {escape(trend["last_date"])})</span>.'
            f'<br>Snapshot range: low {escape(str(trend["low_date"]))} '
            f'({_number_span(trend["low_value"])}) to high '
            f'{escape(str(trend["high_date"]))} ({_number_span(trend["high_value"])}).</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_item_trend_chart(
    row: pd.Series,
    history: pd.DataFrame | None,
    value_column: str = "value",
    y_axis_title: str = "Solved value",
    metric_label: str = "Trend",
) -> bool:
    if history is None or history["snapshot_date"].nunique() < MIN_SNAPSHOTS:
        n_dates = 0 if history is None else history["snapshot_date"].nunique()
        _notice(
            f"Need {MIN_SNAPSHOTS}+ snapshot dates to compute a trend. "
            f"Current snapshot dates: {n_dates}."
        )
        return False

    trend = compute_trend(row["join_key"], value_column=value_column)
    item_history = (
        history[history["join_key"] == row["join_key"]]
        .sort_values("snapshot_date")[["snapshot_date", value_column]]
    )
    if trend is None or item_history["snapshot_date"].nunique() < MIN_SNAPSHOTS:
        _notice(f"Not enough snapshot history yet for {row['name']}.")
        return False

    item_history = item_history.assign(snapshot_date=pd.to_datetime(item_history["snapshot_date"]))
    fig = go.Figure(
        data=[
            go.Scatter(
                x=item_history["snapshot_date"],
                y=item_history[value_column],
                mode="lines+markers",
                line={"color": PALETTE["ink"], "width": 2},
                marker={
                    "symbol": "diamond",
                    "size": 9,
                    "color": PALETTE["surface"],
                    "line": {"color": PALETTE["ink"], "width": 1},
                },
                customdata=item_history["snapshot_date"].dt.strftime("%Y-%m-%d"),
                hovertemplate=f"Date: %{{customdata}}<br>{escape(y_axis_title)}: %{{y:,.0f}}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=str(row["name"]),
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font={"color": PALETTE["muted"], "family": "IBM Plex Sans"},
        hoverlabel={
            "bgcolor": PALETTE["surface"],
            "bordercolor": PALETTE["border"],
            "font_color": PALETTE["ink"],
        },
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        xaxis={
            "title": {"text": "Snapshot date", "font": {"color": PALETTE["muted"]}},
            "gridcolor": PALETTE["border"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
        },
        yaxis={
            "title": {"text": y_axis_title, "font": {"color": PALETTE["muted"]}},
            "gridcolor": PALETTE["border"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
            "tickformat": ",.0f",
        },
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    _trend_notice(trend, metric_label)
    return True


def _render_price_grid(row: pd.Series) -> None:
    cards = "".join(
        f'<div class="price-card"><div class="price-label">{escape(label)}</div>'
        f'<div class="price-value">{_number_span(value)}</div></div>'
        for label, value in [
            ("Solved value", row["value"]),
            ("Typical low", row["ci_low"]),
            ("Typical high", row["ci_high"]),
        ]
    )
    st.markdown(f'<div class="price-grid">{cards}</div>', unsafe_allow_html=True)


def _position(value: float, low: float, high: float) -> float:
    if high == low:
        return 50.0
    return max(0.0, min(100.0, ((value - low) / (high - low)) * 100))


def _verdict_marker(verdict_text: str) -> str:
    normalized = verdict_text.lower()
    if "good deal" in normalized:
        return "▲"
    if "overpriced" in normalized:
        return "▼"
    return "◆"


def _image_html(image_url: object) -> str:
    if isinstance(image_url, str) and image_url.startswith(("http://", "https://")):
        return f'<img src="{escape(image_url, quote=True)}" alt="">'
    return '<span class="item-image-placeholder">NO IMAGE</span>'


def _render_verdict_message(kicker: str, title: str, *, prominent: bool = False) -> None:
    panel_class = "verdict-panel verdict-panel--prominent" if prominent else "verdict-panel"
    st.markdown(
        (
            f'<div class="{panel_class}">'
            f'<div class="verdict-kicker">{escape(kicker)}</div>'
            f'<div class="verdict-title">{escape(title)}</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_verdict_panel(row: pd.Series, asking_price: float) -> None:
    low = _as_float(row["ci_low"])
    high = _as_float(row["ci_high"])
    value = _as_float(row["value"])

    if asking_price <= 0 or low is None or high is None or value is None:
        title = "Enter an asking price for a buy/fair/overpriced verdict"
        kicker = "Verdict"
    else:
        verdict_text = verdict(asking_price, value, low, high)
        title = verdict_text
        kicker = f"Asking {_format_value(asking_price)}"

    _render_verdict_message(kicker, title)


def _render_confidence_band(row: pd.Series, asking_price: float = 0.0) -> None:
    low = _as_float(row["ci_low"])
    high = _as_float(row["ci_high"])
    value = _as_float(row["value"])
    asking = _as_float(asking_price) if asking_price > 0 else None

    if low is None or high is None or value is None:
        _notice("Confidence range is unavailable for this item.")
        return

    domain_values = [low, high, value]
    if asking is not None:
        domain_values.append(asking)

    domain_low = min(domain_values)
    domain_high = max(domain_values)
    pad = max((domain_high - domain_low) * 0.08, 1.0)
    domain_low -= pad
    domain_high += pad

    low_pos = _position(low, domain_low, domain_high)
    high_pos = _position(high, domain_low, domain_high)
    value_pos = _position(value, domain_low, domain_high)
    band_left = min(low_pos, high_pos)
    band_width = abs(high_pos - low_pos)

    asking_marker = ""
    asking_label = ""
    verdict_line = ""
    if asking is not None:
        asking_pos = _position(asking, domain_low, domain_high)
        asking_marker = f'<div class="asking-marker" style="left: {asking_pos:.4f}%"></div>'
        asking_label = f"<span>Asking <strong>{escape(_format_value(asking))}</strong></span>"
        verdict_text = verdict(asking, value, low, high)
        verdict_line = (
            f'<p class="verdict-copy"><span class="verdict-mark">{_verdict_marker(verdict_text)}</span>'
            f'<strong>{escape(verdict_text)}</strong></p>'
        )

    st.markdown(
        (
            '<div class="range-panel"><div class="range-label">Confidence band</div>'
            '<div class="range-scale"><div class="range-line"></div>'
            f'<div class="range-band" style="left: {band_left:.4f}%; width: {band_width:.4f}%"></div>'
            f'<div class="range-tick" style="left: {low_pos:.4f}%"></div>'
            f'<div class="range-tick" style="left: {high_pos:.4f}%"></div>'
            f'<div class="range-marker" style="left: {value_pos:.4f}%"></div>{asking_marker}</div>'
            '<div class="range-legend">'
            f'<span>Low <strong>{escape(_format_value(low))}</strong></span>'
            f'<span>Solved <strong>{escape(_format_value(value))}</strong></span>'
            f'<span>High <strong>{escape(_format_value(high))}</strong></span>{asking_label}</div>'
            '<div class="range-caption">Filled diamond marks solved value; '
            'outlined square marks asking price when entered.</div>'
            f'{verdict_line}</div>'
        ),
        unsafe_allow_html=True,
    )


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.tick_params(colors=PALETTE["muted"])
    ax.xaxis.label.set_color(PALETTE["muted"])
    ax.yaxis.label.set_color(PALETTE["muted"])
    ax.title.set_color(PALETTE["ink"])
    for spine in ax.spines.values():
        spine.set_color(PALETTE["border"])
    ax.grid(True, axis="y", color=PALETTE["border"], linewidth=0.7)


def _render_confidence_bars(confidence_counts: pd.DataFrame) -> None:
    max_items = int(confidence_counts["items"].max())
    rows = []
    for record in confidence_counts.to_dict("records"):
        items = int(record["items"])
        width = (items / max_items) * 100 if max_items else 0
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{escape(str(record["confidence"]))}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width: {width:.4f}%"></div></div>'
            f'<div class="metric-value">{items:,}</div></div>'
        )
    st.markdown(
        f'<div class="chart-panel">{"".join(rows)}</div>',
        unsafe_allow_html=True,
    )


def render_overview(
    df: pd.DataFrame,
    history: pd.DataFrame | None = None,
    most_traded_df: pd.DataFrame | None = None,
) -> None:
    _section_title("Market Overview")

    confidence_counts = (
        df["confidence"].fillna("unknown").value_counts().rename_axis("confidence").reset_index(name="items")
    )
    _render_confidence_bars(confidence_counts)

    enriched = int(df["has_tier_enrichment"].fillna(False).sum())
    missing = int((~df["has_tier_enrichment"].fillna(False)).sum())
    render_metric_cards(
        [
            ("With tier enrichment", f"{enriched:,}"),
            ("Without tier enrichment", f"{missing:,}"),
        ]
    )

    tier_col = "tier_tier" if "tier_tier" in df.columns else "tier"
    chart_df = df.dropna(subset=[tier_col, "value"]).copy()
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=PALETTE["bg"])
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]
    for idx, (tier, group) in enumerate(chart_df.groupby(tier_col)):
        ax.scatter(
            group[tier_col],
            group["value"],
            color=PALETTE["ink"],
            edgecolors=PALETTE["border"],
            label=str(tier),
            marker=markers[idx % len(markers)],
            s=32,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Tier")
    ax.set_ylabel("Solved value, log scale")
    ax.set_title("Tier vs solved market value")
    _style_axis(ax)
    legend = ax.legend(
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["border"],
        labelcolor=PALETTE["muted"],
        fontsize=8,
    )
    for text in legend.get_texts():
        text.set_color(PALETTE["muted"])
    st.pyplot(fig, clear_figure=True)

    _section_title("Most Actively Traded")
    _notice(
        "trade_count reflects gpovalues' decayed activity signal: a 12-hour or "
        "30-day decayed trade count, whichever window currently fits the item "
        "better. Treat it as current activity level, not literal trades today."
    )

    if most_traded_df is None or most_traded_df.empty:
        _notice("No trade_count data is available in the latest gpovalues snapshot.")
        return

    table_df = most_traded_df.copy()
    table_df.insert(0, "rank", range(1, len(table_df) + 1))
    table_df["value"] = pd.to_numeric(table_df["value"], errors="coerce").round().astype("Int64")
    table_df["trade_count"] = pd.to_numeric(table_df["trade_count"], errors="coerce").astype("Int64")
    display_df = table_df[["rank", "name", "tier", "trade_count", "value"]].rename(
        columns={
            "rank": "Rank",
            "name": "Name",
            "tier": "Tier",
            "trade_count": "Trade count",
            "value": "Current value",
        }
    )
    styled_table = display_df.style.map(_badge_style, subset=["Tier"])
    selection = st.dataframe(
        styled_table,
        hide_index=True,
        use_container_width=True,
        height=600,
        selection_mode="single-row",
        on_select="rerun",
        key="most_traded_ranking",
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", width="small"),
            "Name": st.column_config.TextColumn("Name", width="large"),
            "Tier": st.column_config.TextColumn("Tier"),
            "Trade count": st.column_config.NumberColumn("Trade count", format="localized"),
            "Current value": st.column_config.NumberColumn("Current value", format="localized"),
        },
    )

    selected_rows = getattr(getattr(selection, "selection", None), "rows", [])
    if not selected_rows:
        _notice("Select an item in the ranking to inspect its accumulated snapshot trends.")
        return

    selected_rank = selected_rows[0]
    selected_item = table_df.iloc[selected_rank]
    _section_title(f"{selected_item['name']} Trend")
    _render_item_trend_chart(
        selected_item,
        history,
        value_column="value",
        y_axis_title="Solved value",
        metric_label="Value trend",
    )
    _render_item_trend_chart(
        selected_item,
        history,
        value_column="trade_count",
        y_axis_title="Trade count activity signal",
        metric_label="Trade count trend",
    )


def _render_model_estimate_panel(row: pd.Series, reason: str) -> None:
    name = row.get("name", "unknown item")
    estimate = row.get("predicted_value")
    actual = row.get("actual_value")
    _notice(
        "Model-derived estimate: treat this as directional, not an observed gpovalues value."
    )
    metrics = [
        ("Model-derived estimate", _format_value(estimate)),
        ("Estimate reason", reason),
    ]
    if _as_float(actual) is not None:
        metrics.append(("Observed gpovalues value", _format_value(actual)))
    render_metric_cards(metrics, class_name="metric-grid--three")
    st.markdown(
        (
            '<div class="item-panel">'
            f'<h3 class="item-title">{escape(str(name))}</h3>'
            '<p class="item-meta">Estimated from structural tier/category features learned from '
            'medium- and high-confidence gpovalues items.</p>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def render_lookup(
    df: pd.DataFrame,
    value_model: ValueRegressionResult | None = None,
    tier_reference: pd.DataFrame | None = None,
) -> None:
    _section_title("Item Lookup")

    quick_picks = (
        df.dropna(subset=["trade_count"])
        .sort_values("trade_count", ascending=False)
        .head(5)["name"]
        .tolist()
    )
    st.markdown('<div class="quick-picks">', unsafe_allow_html=True)
    quick_cols = st.columns(len(quick_picks)) if quick_picks else []
    for idx, item_name in enumerate(quick_picks):
        with quick_cols[idx]:
            if st.button(str(item_name), key=f"quick_pick_{idx}"):
                st.session_state["lookup_item"] = item_name
                st.session_state[_item_picker_filter_key("lookup_item")] = item_name[0]
    st.markdown("</div>", unsafe_allow_html=True)

    selected = render_item_picker(df, "lookup_item", allow_new_options=value_model is not None)
    asking_price = st.number_input("Asking price", min_value=0.0, step=1000.0, value=0.0)
    if selected is None:
        _notice("No items are available in the feature matrix yet.")
        return

    row = resolve_item(df, selected)
    if row is None:
        if value_model is not None:
            estimate, message = estimate_item_by_name(value_model, selected, df, tier_reference)
            if estimate is not None:
                _render_model_estimate_panel(estimate, "no gpovalues match")
                return
            _notice(message or f"No match found for '{selected}'.")
            return
        _notice(f"No match found for '{selected}'.")
        return

    shortcut = "" if pd.isna(row.get("shortcut", "")) else row.get("shortcut", "")
    trade_count = int(row["trade_count"]) if not pd.isna(row["trade_count"]) else 0
    st.markdown(
        (
            '<div class="lookup-hero">'
            f'<div class="item-image-frame">{_image_html(row.get("image_url"))}</div>'
            '<div>'
            f'<h3 class="item-title">{escape(str(row["name"]))}</h3>'
            f'<p class="item-meta">{escape(str(shortcut))}</p>'
            f'<p class="item-meta">Confidence <span class="num">{escape(str(row["confidence"]))}</span> / '
            f'trade_count activity <span class="num">{trade_count:,}</span></p>'
            f'<p class="item-meta">Demand: {escape(str(row.get("demand", "unknown")))}</p>'
            '</div></div>'
        ),
        unsafe_allow_html=True,
    )

    _render_verdict_panel(row, asking_price)
    render_metric_cards(
        [
            ("Solved value", _format_value(row["value"])),
            ("Typical low", _format_value(row["ci_low"])),
            ("Typical high", _format_value(row["ci_high"])),
            ("Confidence", str(row["confidence"])),
            ("Demand", str(row.get("demand", "unknown"))),
            ("Activity signal", f"trade_count={trade_count:,}"),
        ],
        class_name="metric-grid--three",
    )
    _render_confidence_band(row, asking_price)
    if row["confidence"] == "low":
        _notice(LOW_CONFIDENCE_CAVEAT)
        if value_model is not None:
            estimated_row = row.copy()
            estimated_row["predicted_value"] = predict_value(value_model, row)
            estimated_row["actual_value"] = row["value"]
            _render_model_estimate_panel(estimated_row, "thin gpovalues data")


def _badge_style(_: object) -> str:
    return (
        "background-color: #161616; "
        "border: 1px solid #8C8C8C; "
        "border-radius: 999px; "
        "color: #F2F2F0; "
        "font-weight: 600; "
        "text-align: center;"
    )


def _badge_html(label: object, modifier: str = "") -> str:
    classes = "pill-badge"
    if modifier:
        classes = f"{classes} pill-badge--{modifier}"
    return f'<span class="{classes}">{escape(str(label))}</span>'


def _trade_state_key(side_key: str) -> str:
    return f"trade_simulator_{side_key}_items"


TRADE_DIALOG_STATE_KEY = "trade_simulator_active_dialog"


def _make_priced_trade_item(row: pd.Series) -> dict[str, object]:
    return {
        "id": f"priced-{uuid4().hex}",
        "priced": True,
        "join_key": str(row["join_key"]),
        "name": str(row["name"]),
        "image_url": row.get("image_url"),
        "quantity": 1,
        "value": _as_float(row["value"]),
        "ci_low": _as_float(row["ci_low"]),
        "ci_high": _as_float(row["ci_high"]),
        "confidence": str(row["confidence"]),
    }


def _make_unpriced_trade_item(name: str) -> dict[str, object]:
    return {
        "id": f"unpriced-{uuid4().hex}",
        "priced": False,
        "name": name,
        "image_url": None,
        "quantity": 1,
        "value": None,
        "ci_low": None,
        "ci_high": None,
        "confidence": "no value data",
    }


def _resolve_trade_item(df: pd.DataFrame, item_name: str) -> tuple[dict[str, object] | None, str | None]:
    name = item_name.strip()
    if not name:
        return None, "Search for an item before adding it."

    row = resolve_item(df, name)
    if row is not None:
        return _make_priced_trade_item(row), None

    matches = find_item_matches(df, name)
    if len(matches) > 1:
        return None, f"Multiple matches found for '{name}'. Choose the exact item from the picker."

    return _make_unpriced_trade_item(name), None


def _sum_trade_items(items: list[dict[str, object]]) -> dict[str, float | int]:
    priced_items = [
        item
        for item in items
        if item.get("priced")
        and _as_float(item.get("value")) is not None
        and _as_float(item.get("ci_low")) is not None
        and _as_float(item.get("ci_high")) is not None
    ]
    return {
        "value": sum(_as_float(item.get("value")) or 0.0 for item in priced_items),
        "ci_low": sum(_as_float(item.get("ci_low")) or 0.0 for item in priced_items),
        "ci_high": sum(_as_float(item.get("ci_high")) or 0.0 for item in priced_items),
        "priced_count": len(priced_items),
        "unpriced_count": len(items) - len(priced_items),
    }


def _render_trade_card(side_key: str, item: dict[str, object]) -> None:
    card_class = "trade-card trade-card--unpriced" if not item.get("priced") else "trade-card"
    name = escape(str(item["name"]))
    confidence = str(item.get("confidence", "unknown"))
    quantity = int(item.get("quantity", 1))
    image = _image_html(item.get("image_url"))

    if item.get("priced"):
        value_text = _format_value(item.get("value"))
        value_badge = f'<span class="trade-card-value num">{escape(value_text)}</span>'
        detail = f'<div class="trade-card-meta">Qty {quantity} / {escape(confidence)} confidence</div>'
        if confidence == "low":
            detail += f'<div class="trade-card-caveat">{escape(LOW_CONFIDENCE_CAVEAT)}</div>'
    else:
        value_badge = _badge_html("NO VALUE DATA", "unpriced")
        detail = f'<div class="trade-card-meta">Qty {quantity} / excluded from subtotal</div>'

    st.markdown(
        (
            f'<div class="{card_class}">'
            f'<div class="trade-card-image">{image}</div>'
            f'{value_badge}'
            f'<div class="trade-card-name">{name}</div>'
            f'{detail}</div>'
        ),
        unsafe_allow_html=True,
    )
    if st.button(
        "Remove",
        key=f"remove_{side_key}_{item['id']}",
        icon=":material/delete:",
        width="stretch",
    ):
        state_key = _trade_state_key(side_key)
        st.session_state[state_key] = [
            saved_item
            for saved_item in st.session_state[state_key]
            if saved_item["id"] != item["id"]
        ]
        st.rerun()


def _close_trade_dialog() -> None:
    st.session_state.pop(TRADE_DIALOG_STATE_KEY, None)


@st.dialog("Add trade item", width="small", on_dismiss=_close_trade_dialog)
def _render_add_item_dialog(df: pd.DataFrame, title: str, side_key: str) -> None:
    """Add one item to a trade side, then rerun to close the dialog."""
    st.markdown(f"<p class='item-meta'>Add an item to {escape(title.lower())}.</p>", unsafe_allow_html=True)
    selected = render_item_picker(
        df,
        f"{side_key}_dialog_item_picker",
        label="Search items",
        allow_new_options=True,
        default_to_first=False,
    )
    if st.button("Add item", key=f"dialog_add_{side_key}", icon=":material/add:", width="stretch"):
        item, message = _resolve_trade_item(df, str(selected or ""))
        if message is not None:
            st.warning(message)
        elif item is not None:
            st.session_state[_trade_state_key(side_key)].append(item)
            st.session_state.pop(TRADE_DIALOG_STATE_KEY, None)
            st.rerun()


def _render_add_card(df: pd.DataFrame, title: str, side_key: str) -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="trade-add-card"><div class="trade-add-symbol">+</div>'
            '<div class="trade-card-name">Add item</div>'
            '<div class="trade-card-meta">Search the catalog</div></div>',
            unsafe_allow_html=True,
        )
        if st.button(
            "Add item",
            key=f"open_trade_dialog_{side_key}",
            icon=":material/add:",
            width="stretch",
        ):
            st.session_state[TRADE_DIALOG_STATE_KEY] = side_key
            st.rerun()


def _render_trade_panel(df: pd.DataFrame, title: str, side_key: str) -> dict[str, float | int]:
    state_key = _trade_state_key(side_key)
    st.session_state.setdefault(state_key, [])

    _section_title(title)
    items = st.session_state[state_key]
    subtotal = _sum_trade_items(items)
    render_metric_cards(
        [
            ("Approx value total", _format_value(subtotal["value"])),
            ("Approx low sum", _format_value(subtotal["ci_low"])),
            ("Approx high sum", _format_value(subtotal["ci_high"])),
        ],
        class_name="metric-grid--three trade-subtotal-grid",
    )
    _notice("Approximate range is a simple sum of each priced item's low/high bounds, not a combined confidence interval.")

    entries: list[tuple[str, dict[str, object] | None]] = [
        ("item", item) for item in items
    ] + [("add", None)]
    for row_start in range(0, len(entries), 4):
        row_entries = entries[row_start : row_start + 4]
        cards = st.columns(len(row_entries))
        for card, (entry_type, item) in zip(cards, row_entries):
            with card:
                if entry_type == "item" and item is not None:
                    _render_trade_card(side_key, item)
                else:
                    _render_add_card(df, title, side_key)

    if subtotal["unpriced_count"]:
        _notice(f"{subtotal['unpriced_count']} unpriced item(s) are shown but excluded from this side's subtotal.")
    return subtotal


def _render_trade_context(
    items_by_side: list[tuple[str, dict[str, object]]],
    df: pd.DataFrame,
    value_model: ValueRegressionResult | None,
) -> None:
    priced_items = [(side, item) for side, item in items_by_side if item.get("priced")]
    if not priced_items:
        return

    _section_title("Trade context")
    _notice("Historical market movement and structural model findings for items currently in this trade.")

    scored_by_key: dict[str, pd.Series] = {}
    if value_model is not None:
        scored = score_actual_values(value_model, df)
        scored_by_key = {
            str(row["join_key"]): row
            for _, row in scored.iterrows()
            if pd.notna(row.get("join_key"))
        }

    for side, item in priced_items:
        name = str(item["name"])
        side_label = "You give" if side == "give" else "You get"
        trend = compute_trend(str(item["join_key"]))
        if trend is None:
            trend_text = f"Historical trend: not enough snapshot history yet for {name}."
        else:
            trend_text = (
                f"Historical trend: {trend['direction']} {trend['pct_change']:+.1f}% over "
                f"{trend['n_snapshots']} snapshots ({trend['first_date']} to {trend['last_date']})."
            )

        model_row = scored_by_key.get(str(item["join_key"]))
        model_text = ""
        if model_row is not None and bool(model_row.get("notable_structural_residual", False)):
            model_text = f" Model context: {model_row['structural_note']}"

        st.markdown(
            (
                '<div class="trade-context-item">'
                f'<div class="trade-context-name">{escape(name)} <span class="trade-context-side">{escape(side_label)}</span></div>'
                f'<div class="trade-context-copy">{escape(trend_text)}{escape(model_text)}</div>'
                '</div>'
            ),
            unsafe_allow_html=True,
        )


def _pretty_feature_name(feature: str) -> str:
    labels = {
        "tier_ordinal": "Tier rank",
        "sub_tier_ordinal": "Sub-tier rank",
        "demand_ordinal": "Demand label",
        "demand_ratio": "Demand ratio",
        "is_unstable": "Unstable flag",
        "is_unobtainable": "Unobtainable flag",
    }
    if feature in labels:
        return labels[feature]
    if feature.startswith("category_"):
        return f"Category: {feature.removeprefix('category_')}"
    if feature.startswith("obtainability_"):
        return f"Obtainability: {feature.removeprefix('obtainability_')}"
    return feature.replace("_", " ").title()


def _shap_driver_sentence(explanation: ValueShapExplanation, limit: int = 3) -> str:
    drivers = explanation.contributions[explanation.contributions["abs_shap_value_log"] > 0].head(limit)
    if drivers.empty:
        return "No single structural feature strongly changed the model prediction for this item."

    parts = []
    for _, driver in drivers.iterrows():
        direction = "up" if float(driver["shap_value_log"]) > 0 else "down"
        parts.append(f"{_pretty_feature_name(str(driver['feature']))} ({direction})")
    return "Strongest structural drivers: " + ", ".join(parts) + "."


def _render_shap_breakdown(
    value_model: ValueRegressionResult,
    value_explainer: object,
    row: pd.Series,
) -> None:
    explanation = explain_value_prediction(value_model, row, value_explainer)
    actual_value = _as_float(row.get("actual_value", row.get("value")))
    residual = _as_float(row.get("log_residual"))
    residual_direction = "above" if residual is not None and residual > 0 else "below"

    _section_title(f"{row['name']} SHAP Breakdown")
    render_metric_cards(
        [
            ("Model predicted value", _format_value(explanation.predicted_value)),
            ("Actual gpovalues value", _format_value(actual_value)),
            ("Prediction, log scale", f"{explanation.prediction_log:.3f}"),
            ("Explainer base, log scale", f"{explanation.base_value_log:.3f}"),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "The model predicts log(value). The headline prediction is converted back to value units, "
        "but the SHAP bars are log-space relative contributions, not currency deltas."
    )
    if bool(row.get("notable_structural_residual", False)):
        _notice(
            f"Actual value is {residual_direction} the model's structural expectation. "
            f"{_shap_driver_sentence(explanation)} The remaining actual-vs-predicted gap is the residual."
        )

    plot_df = explanation.contributions.head(12).copy()
    plot_df["label"] = plot_df["feature"].map(_pretty_feature_name)
    plot_df = plot_df.sort_values("shap_value_log", ascending=True)
    colors = [
        "#F2F2F0" if value >= 0 else "#8C8C8C"
        for value in plot_df["shap_value_log"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["shap_value_log"],
                y=plot_df["label"],
                orientation="h",
                marker={"color": colors, "line": {"color": PALETTE["border"], "width": 1}},
                hovertemplate="Feature: %{y}<br>SHAP log contribution: %{x:.3f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0, line_width=1, line_color=PALETTE["muted"])
    fig.update_layout(
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font={"color": PALETTE["muted"], "family": "IBM Plex Sans"},
        hoverlabel={
            "bgcolor": PALETTE["surface"],
            "bordercolor": PALETTE["border"],
            "font_color": PALETTE["ink"],
        },
        margin={"l": 20, "r": 20, "t": 20, "b": 36},
        xaxis={
            "title": {"text": "SHAP contribution to log(value)", "font": {"color": PALETTE["muted"]}},
            "gridcolor": PALETTE["border"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
        },
        yaxis={
            "title": "",
            "gridcolor": PALETTE["bg"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
        },
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_trade_simulator(
    df: pd.DataFrame,
    value_model: ValueRegressionResult | None = None,
) -> None:
    _section_title("Trade Simulator")

    st.session_state.setdefault(_trade_state_key("give"), [])
    st.session_state.setdefault(_trade_state_key("get"), [])
    active_dialog_side = st.session_state.get(TRADE_DIALOG_STATE_KEY)
    if active_dialog_side in {"give", "get"}:
        dialog_title = "You Give" if active_dialog_side == "give" else "You Get"
        _render_add_item_dialog(df, dialog_title, active_dialog_side)

    verdict_slot = st.container()
    give_col, get_col = st.columns(2)
    with give_col:
        give_total = _render_trade_panel(df, "You Give", "give")
    with get_col:
        get_total = _render_trade_panel(df, "You Get", "get")

    give_items = st.session_state.get(_trade_state_key("give"), [])
    get_items = st.session_state.get(_trade_state_key("get"), [])
    verdict_title = "Add at least one item to both sides."
    if give_items and get_items:
        if give_total["priced_count"] == 0 or get_total["priced_count"] == 0:
            verdict_title = "Add at least one priced item to both sides for a value verdict."
        else:
            verdict_title = trade_range_verdict(
                float(give_total["ci_low"]),
                float(give_total["ci_high"]),
                float(get_total["ci_low"]),
                float(get_total["ci_high"]),
            )

    with verdict_slot:
        _render_verdict_message("Trade verdict", verdict_title, prominent=True)

    _render_trade_context(
        [("give", item) for item in give_items] + [("get", item) for item in get_items],
        df,
        value_model,
    )


def render_model_insights(
    df: pd.DataFrame,
    value_model: ValueRegressionResult,
    tier_reference: pd.DataFrame,
    value_explainer: object,
) -> None:
    _section_title("Model Insights")

    metrics = value_model.metrics
    render_metric_cards(
        [
            ("Model", value_model.model_type),
            ("Training rows", f"{value_model.training_sample_count:,}"),
            ("Final test R2, log scale", f"{metrics.r2_log:.3f}"),
            ("Final test MAE, log scale", f"{metrics.mae_log:.3f}"),
            ("Final test MAE, value", _format_value(metrics.mae_value)),
            ("Final test median abs error", _format_value(metrics.median_abs_error_value)),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "Model choice used a separate selection partition (not an unbiased holdout): "
        f"linear R2 {value_model.baseline_selection_metrics.r2_log:.3f}; "
        f"selected-model R2 {value_model.selection_metrics.r2_log:.3f}. "
        "The final test rows were excluded from the stability guard."
    )
    _notice(value_model.selection_note)

    _section_title("Feature Importance")
    importance_df = feature_importance(value_model).head(20)
    st.dataframe(
        importance_df,
        hide_index=True,
        width="stretch",
        column_config={
            "feature": st.column_config.TextColumn("Feature", width="large"),
            "log coefficient": st.column_config.NumberColumn("Log coefficient", format="%.3f"),
            "importance": st.column_config.NumberColumn("Importance", format="%.3f"),
            "absolute_effect": st.column_config.NumberColumn("Absolute effect", format="%.3f"),
        },
    )

    _section_title("Predicted vs Actual")
    scored = score_actual_values(value_model, df)
    query = st.text_input("Search anomalies by item name", key="model_insights_search")
    if query.strip():
        scored = scored[
            scored["name"].fillna("").astype(str).str.contains(query.strip(), case=False, regex=False)
        ]
    scored = scored.sort_values(
        ["notable_structural_residual", "abs_log_residual"],
        ascending=[False, False],
    )
    anomaly_table = scored[
        [
            "name",
            "confidence",
            "value",
            "predicted_value",
            "log_residual",
            "abs_log_residual",
            "notable_structural_residual",
            "structural_note",
        ]
    ].rename(
        columns={
            "name": "Name",
            "confidence": "Confidence",
            "value": "Actual gpovalues value",
            "predicted_value": "Model predicted value",
            "log_residual": "Log residual",
            "abs_log_residual": "Abs log residual",
            "notable_structural_residual": "Notable",
            "structural_note": "Note",
        }
    )
    selection = st.dataframe(
        anomaly_table,
        hide_index=True,
        width="stretch",
        height=520,
        selection_mode="single-row",
        on_select="rerun",
        key="model_insights_anomaly_table",
        column_config={
            "Name": st.column_config.TextColumn("Name", width="large"),
            "Confidence": st.column_config.TextColumn("Confidence"),
            "Actual gpovalues value": st.column_config.NumberColumn("Actual gpovalues value", format="localized"),
            "Model predicted value": st.column_config.NumberColumn("Model predicted value", format="localized"),
            "Log residual": st.column_config.NumberColumn("Log residual", format="%.3f"),
            "Abs log residual": st.column_config.NumberColumn("Abs log residual", format="%.3f"),
            "Notable": st.column_config.CheckboxColumn("Notable"),
            "Note": st.column_config.TextColumn("Note", width="large"),
        },
    )
    _notice(
        "Notable rows are priced differently than similar items by tier/category, or are not well-explained "
        "by structural features alone. This is a curiosity flag, not a correction to gpovalues."
    )
    selected_rows = getattr(getattr(selection, "selection", None), "rows", [])
    if selected_rows:
        _render_shap_breakdown(value_model, value_explainer, scored.iloc[selected_rows[0]])
    else:
        _notice("Select a row above to inspect its log-space SHAP breakdown.")

    _section_title("Model-Derived Estimates")
    estimates = build_model_estimates(value_model, df, tier_reference)
    if estimates.empty:
        _notice("No low-confidence or tier-only items are available for model-derived estimates.")
        return

    estimate_query = st.text_input("Search model estimates by item name", key="model_estimates_search")
    if estimate_query.strip():
        estimates = estimates[
            estimates["name"].fillna("").astype(str).str.contains(estimate_query.strip(), case=False, regex=False)
        ]
    estimates = estimates.sort_values(["estimate_reason", "predicted_value"], ascending=[True, False])
    estimate_table = estimates[
        [
            "name",
            "estimate_reason",
            "confidence",
            "actual_value",
            "predicted_value",
            "tier_tier",
            "category",
            "obtainability",
        ]
    ].rename(
        columns={
            "name": "Name",
            "estimate_reason": "Why estimated",
            "confidence": "gpovalues confidence",
            "actual_value": "Observed gpovalues value",
            "predicted_value": "Model-derived estimate",
            "tier_tier": "Tier",
            "category": "Category",
            "obtainability": "Obtainability",
        }
    )
    st.dataframe(
        estimate_table,
        hide_index=True,
        width="stretch",
        height=420,
        column_config={
            "Name": st.column_config.TextColumn("Name", width="large"),
            "Why estimated": st.column_config.TextColumn("Why estimated"),
            "gpovalues confidence": st.column_config.TextColumn("gpovalues confidence"),
            "Observed gpovalues value": st.column_config.NumberColumn("Observed gpovalues value", format="localized"),
            "Model-derived estimate": st.column_config.NumberColumn("Model-derived estimate", format="localized"),
            "Tier": st.column_config.TextColumn("Tier"),
            "Category": st.column_config.TextColumn("Category"),
            "Obtainability": st.column_config.TextColumn("Obtainability"),
        },
    )
    _notice(
        "These rows are model-derived estimates, not observed gpovalues values. Use them as directional context only."
    )


def render_value_list(df: pd.DataFrame) -> None:
    _section_title("Value List")

    tier_col = "tier_tier" if "tier_tier" in df.columns else "tier"
    table_cols = ["image_url", "name", tier_col, "value", "confidence", "demand", "trade_count"]
    table_df = df[table_cols].copy()
    table_df = table_df.rename(columns={tier_col: "tier"})
    table_df["value"] = pd.to_numeric(table_df["value"], errors="coerce").round().astype("Int64")
    table_df["trade_count"] = pd.to_numeric(table_df["trade_count"], errors="coerce").astype("Int64")

    query = st.text_input("Search by item name", key="value_list_search")
    if query.strip():
        table_df = table_df[
            table_df["name"].fillna("").str.contains(query.strip(), case=False, regex=False)
        ]

    table_df = table_df.sort_values("value", ascending=False, na_position="last")
    styled_table = table_df.style.map(_badge_style, subset=["tier", "confidence", "demand"])
    st.dataframe(
        styled_table,
        hide_index=True,
        use_container_width=True,
        height=620,
        row_height=72,
        column_order=["image_url", "name", "tier", "value", "confidence", "demand", "trade_count"],
        column_config={
            "image_url": st.column_config.ImageColumn("Item", width="medium"),
            "name": st.column_config.TextColumn("Name", width="large"),
            "tier": st.column_config.TextColumn("Tier"),
            "value": st.column_config.NumberColumn("Value", format="localized"),
            "confidence": st.column_config.TextColumn("Confidence"),
            "demand": st.column_config.TextColumn("Demand"),
            "trade_count": st.column_config.NumberColumn("Trade count", format="localized"),
        },
    )


def render_trend(df: pd.DataFrame, history: pd.DataFrame | None) -> None:
    _section_title("Trend")

    if history is None or history["snapshot_date"].nunique() < MIN_SNAPSHOTS:
        n_dates = 0 if history is None else history["snapshot_date"].nunique()
        _notice(
            f"Need {MIN_SNAPSHOTS}+ snapshot dates to compute a trend. "
            f"Current snapshot dates: {n_dates}."
        )
        return

    selected = render_item_picker(df, "trend_item")
    if selected is None:
        return
    row = resolve_item(df, selected)
    if row is None:
        _notice(f"No match found for '{selected}'.")
        return

    _render_item_trend_chart(row, history)


def _alert_type_label(alert_type: object) -> str:
    labels = {
        "value_movement": "Value movement",
        "demand_change": "Demand change",
        "activity_change": "Activity change",
    }
    return labels.get(str(alert_type), str(alert_type).replace("_", " ").title())


def _snapshot_metric_quality_text(row: pd.Series, metric: str) -> str:
    if row["read_error"]:
        return "unavailable"
    labels = {"non_numeric": "non-numeric"}
    counts = [
        f"{labels.get(category, category)} {int(row[f'{metric}_{category}_count'])}"
        for category in QUALITY_CATEGORIES
        if int(row[f"{metric}_{category}_count"]) > 0
    ]
    return ", ".join(counts) if counts else "clean"


def _snapshot_identity_quality_text(row: pd.Series) -> str:
    if row["read_error"]:
        return "unavailable"
    return (
        f"missing {int(row['missing_identity_count'])}, "
        f"duplicate identities {int(row['duplicate_identity_count'])}"
    )


def render_snapshot_quality_preflight(result: SnapshotQualityResult) -> None:
    """Render a compact, non-blocking quality summary for saved snapshots."""
    _section_title("Snapshot quality preflight")
    summary = result.summary
    rows = result.snapshots.copy()
    row_range = (
        f"{int(summary['minimum_row_count']):,} to {int(summary['maximum_row_count']):,}"
        if summary["minimum_row_count"] is not None
        else "n/a"
    )
    render_metric_cards(
        [
            ("Snapshot dates", f"{int(summary['snapshot_count']):,}"),
            (
                "Coverage window",
                f"{summary['first_snapshot_date']} to {summary['last_snapshot_date']}",
            ),
            ("Missing dates", f"{int(summary['missing_calendar_date_count']):,}"),
            ("Dates with concerns", f"{int(summary['quality_concern_snapshot_count']):,}"),
            ("Unreadable dates", f"{int(summary['unreadable_snapshot_count']):,}"),
            ("Coverage changes", f"{int(summary['coverage_change_snapshot_count']):,}"),
            ("Rows per readable snapshot", row_range),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "This read-only preflight describes saved input quality and coverage. It does not repair "
        "data, block the analysis below, or treat ordinary published-value movement as an error."
    )
    _notice(
        "Zero published value is a concern because downstream comparisons require a positive value. "
        "Zero demand ratio and zero trade_count are counted for visibility but remain valid nonnegative values."
    )

    missing_dates = tuple(summary.get("missing_calendar_dates", ()))
    if missing_dates:
        st.warning("Missing calendar dates: " + ", ".join(str(value) for value in missing_dates))

    review_rows = rows[rows["has_quality_concerns"] | rows["has_coverage_change"]].copy()
    if review_rows.empty:
        _notice("No snapshot date has a quality concern or a change in item coverage.")
        return

    review_rows["identity_quality"] = review_rows.apply(_snapshot_identity_quality_text, axis=1)
    for metric in ("value", "demand_ratio", "trade_count"):
        review_rows[f"{metric}_quality"] = review_rows.apply(
            lambda row, selected_metric=metric: _snapshot_metric_quality_text(row, selected_metric),
            axis=1,
        )

    display = review_rows[
        [
            "snapshot_date",
            "read_error",
            "row_count",
            "unique_identity_count",
            "added_identity_count",
            "removed_identity_count",
            "identity_quality",
            "value_quality",
            "demand_ratio_quality",
            "trade_count_quality",
        ]
    ].rename(
        columns={
            "snapshot_date": "Snapshot date",
            "read_error": "Read error",
            "row_count": "Rows",
            "unique_identity_count": "Unique identities",
            "added_identity_count": "Added",
            "removed_identity_count": "Removed",
            "identity_quality": "Identity quality",
            "value_quality": "Value quality",
            "demand_ratio_quality": "Demand-ratio quality",
            "trade_count_quality": "Activity quality",
        }
    )
    with st.expander("Review snapshot dates with concerns or coverage changes", expanded=False):
        st.dataframe(display, hide_index=True, width="stretch")
        _notice(
            "Added and removed counts compare each date with the preceding available snapshot. "
            "They describe source coverage changes and are not automatically data errors."
        )


def _render_alert_rules(result: MarketChangeAlertResult) -> None:
    rules = result.rules
    render_metric_cards(
        [
            ("Minimum item history", f"{rules.minimum_item_snapshot_dates} snapshot dates"),
            ("Stale snapshot guard", f">{rules.stale_snapshot_days} days old"),
            ("Published value rule", f"{rules.value_change_pct_threshold:.0f}% and {rules.value_change_min_abs:,.0f}+ units"),
            ("Demand-ratio rule", f"{rules.demand_ratio_abs_change_threshold:.2f}+ point change"),
            ("Activity rule", f"{rules.activity_change_pct_threshold:.0f}% and {rules.activity_change_min_abs:,.0f}+ count change"),
            ("Extreme guards", f"value>{rules.max_reasonable_value:,.0f}, demand>{rules.max_reasonable_demand_ratio:g}, activity>{rules.max_reasonable_trade_count:,.0f}"),
        ],
        class_name="metric-grid--three",
    )


def _format_signed_percent(value: object) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value):+,.2f}%"


def _render_market_value_context(metadata: dict[str, object]) -> None:
    context = metadata.get("market_value_context", {})
    if not isinstance(context, dict):
        return

    _section_title("Market-wide value context")
    current_date = context.get("current_date") or metadata.get("latest_snapshot_date")
    comparison_date = context.get("comparison_date") or metadata.get("comparison_snapshot_date")
    render_metric_cards(
        [
            ("Comparison window", f"{comparison_date or 'n/a'} to {current_date or 'n/a'}"),
            ("Compared items", f"{int(context.get('compared_items') or 0):,}"),
            ("Median value change", _format_signed_percent(context.get("median_percent_change"))),
            ("Rose", f"{int(context.get('rose_count') or 0):,}"),
            ("Fell", f"{int(context.get('fell_count') or 0):,}"),
            ("Flat", f"{int(context.get('flat_count') or 0):,}"),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "This context compares gpovalues published values for items with one unambiguous row "
        "in both snapshots and valid positive values. It helps interpret item alerts against "
        "wider latest-vs-previous movement; it does not explain why values moved."
    )
    if context.get("status") != "ready" and context.get("reason"):
        _notice(str(context["reason"]))


def _render_alert_history_chart(result: MarketChangeAlertResult, identity: str, name: str) -> None:
    history = result.item_history
    item_history = history[history["item_identity"] == identity].copy()
    if item_history.empty:
        _notice("No underlying history is available for the selected item identity.")
        return

    item_history["snapshot_date"] = pd.to_datetime(item_history["snapshot_date"])
    metric_specs = [
        ("value", "Published value"),
        ("demand_ratio", "Demand ratio"),
        ("trade_count", "trade_count activity signal"),
    ]
    fig = go.Figure()
    for metric, label in metric_specs:
        if metric not in item_history.columns:
            continue
        metric_rows = item_history.dropna(subset=[metric]).sort_values("snapshot_date")
        if metric_rows.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=metric_rows["snapshot_date"],
                y=metric_rows[metric],
                mode="lines+markers",
                name=label,
                customdata=metric_rows["snapshot_date"].dt.strftime("%Y-%m-%d"),
                hovertemplate=f"Date: %{{customdata}}<br>{escape(label)}: %{{y:,.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"{name} underlying snapshot history",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        font={"color": PALETTE["muted"], "family": "IBM Plex Sans"},
        hoverlabel={
            "bgcolor": PALETTE["surface"],
            "bordercolor": PALETTE["border"],
            "font_color": PALETTE["ink"],
        },
        legend={"font": {"color": PALETTE["muted"]}},
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        xaxis={
            "title": {"text": "Snapshot date", "font": {"color": PALETTE["muted"]}},
            "gridcolor": PALETTE["border"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
        },
        yaxis={
            "title": {"text": "Metric value", "font": {"color": PALETTE["muted"]}},
            "gridcolor": PALETTE["border"],
            "linecolor": PALETTE["border"],
            "tickfont": {"color": PALETTE["muted"]},
        },
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_market_change_alerts(result: MarketChangeAlertResult) -> None:
    """Render current snapshot alert candidates and guard statuses."""
    _section_title("Market Change Alerts")
    metadata = result.metadata
    evaluations = result.evaluations.copy()
    alerts = result.alerts.copy()

    render_metric_cards(
        [
            ("Latest snapshot", str(metadata["latest_snapshot_date"])),
            ("Comparison snapshot", str(metadata["comparison_snapshot_date"])),
            ("Latest item rows", f"{int(metadata['latest_item_rows']):,}"),
            ("Alerts", f"{int(metadata['alert_count']):,}"),
            ("Value alerts", f"{int(metadata['value_alert_count']):,}"),
            ("Demand alerts", f"{int(metadata['demand_alert_count']):,}"),
            ("Activity alerts", f"{int(metadata['activity_alert_count']):,}"),
            ("Snapshot age", f"{int(metadata['days_since_latest_snapshot'])} day(s)"),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "Alerts are leads for review, not buy or sell recommendations. They compare the latest "
        "gpovalues snapshot with the immediately previous available snapshot and keep guard rows "
        "visible when an item cannot be evaluated."
    )
    _notice(
        "trade_count is shown as gpovalues' activity indicator. It can decrease, so changes here "
        "are not daily trade volume and not a count of new trades."
    )
    if bool(metadata["is_stale"]):
        st.warning(
            "Latest gpovalues snapshot is older than the configured stale guard. "
            "Refresh snapshots before relying on daily checks."
        )

    _render_market_value_context(metadata)

    _section_title("Rule settings")
    _render_alert_rules(result)

    if evaluations.empty:
        _notice("No latest snapshot rows are available for alert evaluation.")
        return

    _section_title("Alerts by type")
    grouped = (
        evaluations.groupby("alert_type", as_index=False)
        .agg(
            latest_items=("item_identity", "nunique"),
            alerts=("fired", "sum"),
            guarded_or_non_alert_rows=("status", "size"),
        )
    )
    grouped["alert_type"] = grouped["alert_type"].map(_alert_type_label)
    st.dataframe(
        grouped.rename(
            columns={
                "alert_type": "Alert type",
                "latest_items": "Latest items",
                "alerts": "Alerts fired",
                "guarded_or_non_alert_rows": "Evaluated rows",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        selected_type = st.selectbox(
            "Alert type",
            ["All", *[_alert_type_label(kind) for kind in sorted(evaluations["alert_type"].unique())]],
            key="market_change_alert_type",
        )
    with col_b:
        fired_only = st.toggle("Fired alerts only", value=True, key="market_change_fired_only")
    with col_c:
        selected_status = st.selectbox(
            "Status",
            ["All", *sorted(evaluations["status"].dropna().unique())],
            key="market_change_status",
        )

    table = alerts if fired_only else evaluations
    if selected_type != "All":
        inverse_labels = {_alert_type_label(kind): kind for kind in evaluations["alert_type"].unique()}
        table = table[table["alert_type"] == inverse_labels[selected_type]]
    if selected_status != "All":
        table = table[table["status"] == selected_status]

    item_filter = st.text_input("Filter item name", key="market_change_item_filter")
    if item_filter.strip():
        table = table[table["item_name"].str.contains(item_filter.strip(), case=False, na=False, regex=False)]

    table = table.sort_values(["alert_type", "fired", "item_name"], ascending=[True, False, True])
    display = table[
        [
            "alert_type",
            "status",
            "item_name",
            "current_date",
            "comparison_date",
            "current_value",
            "comparison_value",
            "absolute_change",
            "percent_change",
            "direction",
            "item_snapshot_dates",
            "reason",
        ]
    ].rename(
        columns={
            "alert_type": "Alert type",
            "status": "Status",
            "item_name": "Item",
            "current_date": "Current date",
            "comparison_date": "Comparison date",
            "current_value": "Current",
            "comparison_value": "Comparison",
            "absolute_change": "Change",
            "percent_change": "Change %",
            "direction": "Direction",
            "item_snapshot_dates": "History dates",
            "reason": "Exact reason",
        }
    )
    if not display.empty:
        display["Alert type"] = display["Alert type"].map(_alert_type_label)
    selection = st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        height=520,
        selection_mode="single-row",
        on_select="rerun",
        key="market_change_alert_table",
        column_config={
            "Current": st.column_config.NumberColumn("Current", format="%.2f"),
            "Comparison": st.column_config.NumberColumn("Comparison", format="%.2f"),
            "Change": st.column_config.NumberColumn("Change", format="%.2f"),
            "Change %": st.column_config.NumberColumn("Change %", format="%.2f"),
            "History dates": st.column_config.NumberColumn("History dates", format="localized"),
            "Exact reason": st.column_config.TextColumn("Exact reason", width="large"),
        },
    )

    selected_rows = getattr(getattr(selection, "selection", None), "rows", [])
    if selected_rows and not table.empty:
        selected = table.iloc[selected_rows[0]]
        _section_title("Underlying item history")
        _render_alert_history_chart(result, str(selected["item_identity"]), str(selected["item_name"]))
    else:
        _notice("Select a row to inspect the underlying snapshot history for that item.")

    _section_title("Guard status counts")
    guard_counts = evaluations["status"].value_counts().rename_axis("status").reset_index(name="rows")
    st.dataframe(
        guard_counts,
        hide_index=True,
        use_container_width=True,
        column_config={"rows": st.column_config.NumberColumn("Rows", format="localized")},
    )


def render_historical_signal_lab(result: HistoricalSignalResult) -> None:
    """Render exploratory signal cohorts built only from historical snapshots."""
    _section_title("Historical Signal Lab")
    metadata = result.metadata
    observations = result.observations.copy()
    summary = result.summary.copy()
    cohort_checks = result.cohort_checks.copy()

    render_metric_cards(
        [
            ("Snapshots", f"{int(metadata['snapshot_count']):,}"),
            ("Item-date observations", f"{int(metadata['observation_count']):,}"),
            ("Ready outcomes", f"{int(metadata['ready_outcome_count']):,}"),
            ("Pending targets", f"{int(metadata['pending_outcome_count']):,}"),
            ("Awaiting window", f"{int(metadata['awaiting_window_count']):,}"),
            ("Confirmed missing", f"{int(metadata['confirmed_missing_outcome_count']):,}"),
        ],
        class_name="metric-grid--three",
    )
    _notice(
        "Exploratory only: outcomes are changes in gpovalues' published estimates, "
        "not realized returns, profit, or completed trades."
    )
    _notice(
        "Signals use raw gpovalues snapshots only. The 14-day outcome accepts the first "
        f"unambiguous same-item snapshot within {metadata['max_outcome_delay_days']} day(s) "
        "after the target date."
    )
    _notice(
        "Repeated daily rows for the same item are correlated item-date observations, "
        "not independent trades."
    )

    if observations.empty:
        _notice("No historical snapshot observations are available.")
        return

    _section_title("Item-date signal summaries")
    signal_options = ["All", *sorted(summary["signal"].dropna().unique())] if not summary.empty else ["All"]
    selected_signal = st.selectbox("Signal", signal_options, key="historical_signal_summary_signal")
    filtered_summary = summary
    if selected_signal != "All":
        filtered_summary = filtered_summary[filtered_summary["signal"] == selected_signal]
    st.dataframe(
        filtered_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            "observations": st.column_config.NumberColumn("Rows", format="localized"),
            "unique_items": st.column_config.NumberColumn("Unique items", format="localized"),
            "outcome_observations": st.column_config.NumberColumn("Ready outcomes", format="localized"),
            "pending_outcome_count": st.column_config.NumberColumn("Pending", format="localized"),
            "awaiting_window_count": st.column_config.NumberColumn("Awaiting window", format="localized"),
            "confirmed_missing_outcome_count": st.column_config.NumberColumn("Confirmed missing", format="localized"),
            "mean_later_published_value_change_pct": st.column_config.NumberColumn("Mean change %", format="%.2f"),
            "median_later_published_value_change_pct": st.column_config.NumberColumn("Median change %", format="%.2f"),
            "positive_change_pct": st.column_config.NumberColumn("Positive %", format="%.2f"),
        },
    )

    _section_title("Cohort stability checks")
    _notice(
        "These exploratory checks reduce two concentration risks: date-level results compare each "
        "signal group with its same-date baseline, while item-balanced results give each item one "
        "median ready outcome. They are not forecasts or independent trade results."
    )
    filtered_checks = cohort_checks
    if selected_signal != "All" and not cohort_checks.empty:
        filtered_checks = cohort_checks[cohort_checks["signal"] == selected_signal]

    coverage_tab, date_tab, item_tab = st.tabs(
        ["Coverage", "Date-level comparison", "Item-balanced outcomes"]
    )
    with coverage_tab:
        coverage = filtered_checks[
            [
                "signal",
                "group",
                "observations",
                "unique_evaluation_dates",
                "unique_items",
                "ready_outcome_count",
                "ready_outcome_coverage_pct",
                "pending_outcome_count",
                "awaiting_window_count",
                "confirmed_missing_outcome_count",
            ]
        ].rename(
            columns={
                "signal": "Signal",
                "group": "Group",
                "observations": "Item-date rows",
                "unique_evaluation_dates": "Evaluation dates",
                "unique_items": "Unique items",
                "ready_outcome_count": "Ready outcomes",
                "ready_outcome_coverage_pct": "Ready coverage %",
                "pending_outcome_count": "Pending",
                "awaiting_window_count": "Awaiting window",
                "confirmed_missing_outcome_count": "Confirmed missing",
            }
        )
        st.dataframe(coverage, use_container_width=True, hide_index=True)
    with date_tab:
        date_checks = filtered_checks[
            [
                "signal",
                "group",
                "date_check_status",
                "date_check_reason",
                "date_comparison_count",
                "date_positive_difference_count",
                "date_negative_difference_count",
                "date_flat_difference_count",
                "date_median_difference_pct",
            ]
        ].rename(
            columns={
                "signal": "Signal",
                "group": "Group",
                "date_check_status": "Status",
                "date_check_reason": "Insufficient-data reason",
                "date_comparison_count": "Shared ready dates",
                "date_positive_difference_count": "Positive differences",
                "date_negative_difference_count": "Negative differences",
                "date_flat_difference_count": "Flat differences",
                "date_median_difference_pct": "Median difference (points)",
            }
        )
        st.dataframe(date_checks, use_container_width=True, hide_index=True)
    with item_tab:
        item_checks = filtered_checks[
            [
                "signal",
                "group",
                "item_check_status",
                "item_check_reason",
                "item_balanced_ready_items",
                "item_balanced_mean_change_pct",
                "item_balanced_median_change_pct",
                "item_balanced_positive_change_pct",
            ]
        ].rename(
            columns={
                "signal": "Signal",
                "group": "Group",
                "item_check_status": "Status",
                "item_check_reason": "Insufficient-data reason",
                "item_balanced_ready_items": "Items with ready outcomes",
                "item_balanced_mean_change_pct": "Mean item median change %",
                "item_balanced_median_change_pct": "Median item median change %",
                "item_balanced_positive_change_pct": "Positive items %",
            }
        )
        st.dataframe(item_checks, use_container_width=True, hide_index=True)

    _section_title("Item-date observations")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        signal_group = st.selectbox(
            "Value signal group",
            ["All", *sorted(observations["prior_7d_value_change_group"].dropna().unique())],
            key="historical_signal_value_group",
        )
    with col_b:
        outcome_status = st.selectbox(
            "Outcome status",
            ["All", *sorted(observations["outcome_status"].dropna().unique())],
            key="historical_signal_outcome_status",
        )
    with col_c:
        outcome_direction = st.selectbox(
            "Outcome direction",
            ["All", *sorted(observations["outcome_direction"].dropna().unique())],
            key="historical_signal_outcome_direction",
        )

    table = observations
    if signal_group != "All":
        table = table[table["prior_7d_value_change_group"] == signal_group]
    if outcome_status != "All":
        table = table[table["outcome_status"] == outcome_status]
    if outcome_direction != "All":
        table = table[table["outcome_direction"] == outcome_direction]

    item_filter = st.text_input("Filter item name", key="historical_signal_item_filter")
    if item_filter.strip():
        table = table[table["item_name"].str.contains(item_filter.strip(), case=False, na=False, regex=False)]

    display_columns = [
        "evaluation_date",
        "item_name",
        "item_identity",
        "evaluation_value",
        "prior_value",
        "prior_7d_value_change_pct",
        "evaluation_demand_ratio",
        "prior_demand_ratio",
        "prior_7d_demand_ratio_change",
        "confidence_category",
        "target_date",
        "actual_outcome_date",
        "elapsed_days",
        "later_published_value",
        "outcome_change_pct",
        "outcome_status",
        "outcome_direction",
        "signal_note",
        "outcome_note",
    ]
    st.dataframe(
        table[display_columns].sort_values(["evaluation_date", "item_name"]),
        use_container_width=True,
        hide_index=True,
        column_config={
            "evaluation_value": st.column_config.NumberColumn("Evaluation value", format="%.0f"),
            "prior_value": st.column_config.NumberColumn("Prior value", format="%.0f"),
            "prior_7d_value_change_pct": st.column_config.NumberColumn("Prior value change %", format="%.2f"),
            "evaluation_demand_ratio": st.column_config.NumberColumn("Eval demand ratio", format="%.3f"),
            "prior_demand_ratio": st.column_config.NumberColumn("Prior demand ratio", format="%.3f"),
            "prior_7d_demand_ratio_change": st.column_config.NumberColumn("Demand-ratio change", format="%.3f"),
            "later_published_value": st.column_config.NumberColumn("Later value", format="%.0f"),
            "outcome_change_pct": st.column_config.NumberColumn("Outcome change %", format="%.2f"),
        },
    )
