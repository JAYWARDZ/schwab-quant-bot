"""Pure chart, table, and checklist viewmodels for the local explainer dashboard."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from schwab_bot.adapters.paper_adapter import GraduationReport
from schwab_bot.adapters.schwab_adapter import SchwabTokenStatus
from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.data.watchlist import ScannerCandidate, WatchlistEntry
from schwab_bot.explainability.models import (
    DecisionEventType,
    TradeExplanation,
    format_plain_english_narrative,
)
from schwab_bot.lab.sweeper import SweepCandidate
from schwab_bot.lab.weekly_metrics import WeeklyScorecard

_MARKER_SPECS: dict[DecisionEventType, tuple[str, str, str, int]] = {
    DecisionEventType.ENTRY_FILLED: ("Buy", "#16a34a", "triangle-up", 12),
    DecisionEventType.EXIT_PROFIT: ("Sell (Profit)", "#2563eb", "triangle-down", 12),
    DecisionEventType.EXIT_STOP: ("Stop / EOD", "#dc2626", "x", 11),
    DecisionEventType.EXIT_EOD: ("Stop / EOD", "#dc2626", "x", 11),
    DecisionEventType.SKIPPED_COST_GATE: ("Skipped", "#f59e0b", "diamond", 10),
    DecisionEventType.SKIPPED_T1_CASH: ("Skipped", "#f59e0b", "diamond", 10),
    DecisionEventType.SKIPPED_RISK_LIMIT: ("Skipped", "#f59e0b", "diamond", 10),
    DecisionEventType.SKIPPED_SYMBOL_LOCK: ("Skipped", "#f59e0b", "diamond", 10),
}

_TRACE_GROUP_ORDER = ("Buy", "Sell (Profit)", "Stop / EOD", "Skipped")


def _to_utc_iso(ts: datetime | pd.Timestamp) -> str:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(timezone.utc)
    else:
        parsed = parsed.tz_convert(timezone.utc)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_strategy_chart_figure(
    bars_df: pd.DataFrame,
    explanations: list[TradeExplanation],
) -> go.Figure:
    """Build a Plotly candlestick chart with hoverable Buy/Sell/Stop/Skip narrative markers."""
    fig = go.Figure()

    if bars_df.empty:
        fig.add_trace(
            go.Candlestick(
                x=[],
                open=[],
                high=[],
                low=[],
                close=[],
                name="Price",
            )
        )
    else:
        ts_series = pd.to_datetime(bars_df["ts_utc"], utc=True)
        x_vals = ts_series.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
        fig.add_trace(
            go.Candlestick(
                x=x_vals,
                open=bars_df["open"].astype(float).tolist(),
                high=bars_df["high"].astype(float).tolist(),
                low=bars_df["low"].astype(float).tolist(),
                close=bars_df["close"].astype(float).tolist(),
                name="Price",
            )
        )

    grouped: dict[str, dict[str, Any]] = {}
    for ev in explanations:
        group_name, color, symbol_shape, size = _MARKER_SPECS[ev.event_type]
        bucket = grouped.setdefault(
            group_name,
            {
                "x": [],
                "y": [],
                "hovertext": [],
                "color": color,
                "symbol": symbol_shape,
                "size": size,
            },
        )
        narrative = ev.narrative or format_plain_english_narrative(ev)
        bucket["x"].append(_to_utc_iso(ev.ts_utc))
        bucket["y"].append(float(ev.limit_price))
        bucket["hovertext"].append(narrative)

    for group_name in _TRACE_GROUP_ORDER:
        bucket = grouped.get(group_name)
        if not bucket:
            continue
        fig.add_trace(
            go.Scatter(
                x=bucket["x"],
                y=bucket["y"],
                mode="markers",
                name=group_name,
                hovertext=bucket["hovertext"],
                customdata=bucket["hovertext"],
                hovertemplate="%{hovertext}<extra></extra>",
                marker={
                    "color": bucket["color"],
                    "symbol": bucket["symbol"],
                    "size": bucket["size"],
                    "line": {"width": 1, "color": "#111827"},
                },
            )
        )

    fig.update_layout(
        title="Strategy Decision Explorer (Hover or Click Any Marker for Rationale)",
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Price ($)",
        xaxis_rangeslider_visible=False,
        hovermode="closest",
        height=480,
        margin={"l": 40, "r": 20, "t": 48, "b": 40},
    )
    return fig


def build_weekly_return_figure(scorecard: WeeklyScorecard) -> go.Figure:
    """Build green/red weekly net return bars paired with a gross-to-net cost waterfall."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Weekly Net Return (%)", "Gross-to-Net Waterfall ($)"),
        horizontal_spacing=0.12,
    )

    week_labels = [
        f"{w.week_start.isoformat()}..{w.week_end.isoformat()}"
        for w in scorecard.weeks
    ]
    week_returns = [float(w.net_return_pct) for w in scorecard.weeks]
    week_colors = ["#16a34a" if w.net_positive else "#dc2626" for w in scorecard.weeks]
    week_hover = [
        (
            f"Week {w.week_start.isoformat()} to {w.week_end.isoformat()} | "
            f"Trades: {w.trades} | Gross: ${w.gross_pnl:+.2f} | "
            f"Spread: -${w.spread_cost:.2f} | Commission: -${w.commission_cost:.2f} | "
            f"Net: ${w.net_pnl:+.2f} ({w.net_return_pct:+.2f}%) | "
            f"Max DD: {w.max_intraday_drawdown_pct:.2f}%"
        )
        for w in scorecard.weeks
    ]

    fig.add_trace(
        go.Bar(
            x=week_labels,
            y=week_returns,
            name="Weekly Net Return %",
            marker={"color": week_colors},
            hovertext=week_hover,
            hovertemplate="%{hovertext}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Waterfall(
            name="Gross-to-Net ($)",
            orientation="v",
            measure=["absolute", "relative", "relative", "total"],
            x=["Gross P&L", "Spread Cost", "Commission", "Net P&L"],
            y=[
                float(scorecard.gross_pnl),
                -float(scorecard.total_spread_cost),
                -float(scorecard.total_commission_cost),
                float(scorecard.total_net_pnl),
            ],
            text=[
                f"${scorecard.gross_pnl:+.2f}",
                f"-${scorecard.total_spread_cost:.2f}",
                f"-${scorecard.total_commission_cost:.2f}",
                f"${scorecard.total_net_pnl:+.2f}",
            ],
            textposition="outside",
            increasing={"marker": {"color": "#16a34a"}},
            decreasing={"marker": {"color": "#dc2626"}},
            totals={"marker": {"color": "#2563eb"}},
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title="Rolling 1-Week Net Return & Cost Waterfall",
        showlegend=False,
        height=420,
        margin={"l": 40, "r": 20, "t": 56, "b": 40},
    )
    fig.update_yaxes(title_text="Net Return (%)", row=1, col=1)
    fig.update_yaxes(title_text="USD ($)", row=1, col=2)
    return fig


def build_graduation_checklist(
    stage1_ok: bool,
    paper_report: GraduationReport,
    schwab_token: SchwabTokenStatus | None,
) -> list[dict[str, Any]]:
    """Build Stage 1 -> Stage 2 -> Stage 3 readiness checklist items."""
    has_violation = any("violation" in msg.lower() for msg in paper_report.violations)
    days_ok = paper_report.trading_days_completed >= 5
    net_pos_ok = paper_report.weekly_net_pnl > 0.0

    if schwab_token is None:
        token_ok = False
        token_detail = "Schwab OAuth token not connected (required before Stage 3 live)."
    elif schwab_token.refresh_warning or schwab_token.refresh_expires_in_hours <= 0.0:
        token_ok = False
        token_detail = (
            f"Refresh token expires in {schwab_token.refresh_expires_in_hours:.1f}h "
            "(< 24h warning threshold)."
        )
    else:
        token_ok = True
        token_detail = (
            f"Access expires in {schwab_token.access_expires_in_sec:.0f}s; "
            f"refresh expires in {schwab_token.refresh_expires_in_hours:.1f}h."
        )

    return [
        {
            "stage": "Stage 1",
            "item": "NautilusTrader event-driven parity & positive net backtest",
            "passed": bool(stage1_ok),
            "detail": (
                "Stage 1 verification passed."
                if stage1_ok
                else "Run NautilusTrader verification in the Tuner Lab first."
            ),
        },
        {
            "stage": "Stage 2",
            "item": "Minimum 5 trading days completed on live L1 Bid/Ask paper feed",
            "passed": days_ok,
            "detail": f"{paper_report.trading_days_completed}/5 trading days completed.",
        },
        {
            "stage": "Stage 2",
            "item": "Rolling 1-week paper trading net P&L positive after fees & spreads",
            "passed": net_pos_ok,
            "detail": f"Paper weekly net P&L: ${paper_report.weekly_net_pnl:+.2f}.",
        },
        {
            "stage": "Stage 2",
            "item": "Zero T+1 settled-cash or operational violations",
            "passed": not has_violation,
            "detail": (
                "0 settlement/risk violations detected."
                if not has_violation
                else "; ".join(v for v in paper_report.violations if "violation" in v.lower())
            ),
        },
        {
            "stage": "Stage 3",
            "item": "Schwab OAuth2 token healthy (>= 24h refresh lifetime)",
            "passed": token_ok,
            "detail": token_detail,
        },
    ]


def build_scanner_rows(candidates: list[ScannerCandidate]) -> list[dict[str, Any]]:
    """Format scanner candidates with OTC fee badge for dashboard table display."""
    return [
        {
            "Symbol": c.symbol,
            "Venue": c.venue,
            "Tier": c.tier,
            "Price ($)": round(c.price, 4),
            "Volume": c.volume,
            "RVOL": round(c.rvol, 2),
            "Spread (%)": round(c.spread_pct * 100.0, 2),
            "Schwab Fee": f"${c.commission:.2f} OTC" if c.commission > 0.0 else "$0.00",
        }
        for c in candidates
    ]


def build_watchlist_rows(entries: list[WatchlistEntry]) -> list[dict[str, Any]]:
    """Format persisted watchlist entries for dashboard table display."""
    return [
        {
            "Symbol": e.symbol,
            "Venue": e.venue,
            "Source": e.source,
            "Pinned": e.pinned,
            "Last Price ($)": round(e.last_price, 4),
        }
        for e in entries
    ]


def build_sweep_comparison_rows(candidates: list[SweepCandidate]) -> list[dict[str, Any]]:
    """Format ranked VectorBT sweep candidates with in-sample and OOS weekly metrics."""
    rows: list[dict[str, Any]] = []
    for rank, cand in enumerate(candidates, start=1):
        oos = cand.out_of_sample_scorecard
        rows.append(
            {
                "Rank": rank,
                "Strategy": cand.strategy,
                "Spread Mult": cand.spread_multiplier,
                "IS Win Rate": round(cand.scorecard.weekly_win_rate * 100.0, 1),
                "IS Net P&L ($)": round(cand.scorecard.total_net_pnl, 2),
                "OOS Win Rate": round(oos.weekly_win_rate * 100.0, 1) if oos is not None else None,
                "OOS Net P&L ($)": round(oos.total_net_pnl, 2) if oos is not None else None,
                "Worst Week (%)": round(
                    (oos.worst_week_return_pct if oos is not None else cand.scorecard.worst_week_return_pct),
                    2,
                ),
                "Params": cand.params,
            }
        )
    return rows


def build_paper_ops_snapshot(
    equity: float,
    settled_cash: float,
    unsettled_cash: float,
    open_long_mv: float,
    mode: AccountMode,
    config: BotConfig,
    weekly_net_pnl: float,
) -> dict[str, Any]:
    """Compute Option A daily T+1 slot gauge or Option B 1.0x cash utilization metrics."""
    active_slots = (
        max(1, min(config.target_slots, int(settled_cash // config.min_slot_notional)))
        if settled_cash >= config.min_slot_notional
        else 0
    )
    utilization_pct = (open_long_mv / equity * 100.0) if equity > 0.0 else 0.0
    return {
        "mode": mode.value,
        "equity": float(equity),
        "settled_cash": float(settled_cash),
        "unsettled_cash": float(unsettled_cash),
        "open_long_market_value": float(open_long_mv),
        "active_slots": active_slots,
        "target_slots": config.target_slots,
        "utilization_pct": round(utilization_pct, 2),
        "weekly_net_pnl": float(weekly_net_pnl),
    }
