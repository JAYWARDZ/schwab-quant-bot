"""Rolling 1-week net-return scorecard and chronological walk-forward splitters."""

from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel

_ET_TZ = ZoneInfo("America/New_York")


class WeeklyWindowResult(BaseModel):
    """Gross-to-net performance waterfall and drawdown for a single trading week."""

    week_start: date
    week_end: date
    trades: int
    gross_pnl: float
    spread_cost: float
    commission_cost: float
    net_pnl: float
    net_return_pct: float
    max_intraday_drawdown_pct: float
    net_positive: bool


class WeeklyScorecard(BaseModel):
    """Multi-week rolling 1-week consistency scorecard."""

    weeks: list[WeeklyWindowResult]
    total_net_pnl: float
    weekly_win_rate: float
    worst_week_return_pct: float
    gross_pnl: float
    total_spread_cost: float
    total_commission_cost: float


def _week_mondays(ts_utc: pd.Series) -> list[date]:
    et_dates = ts_utc.dt.tz_convert(_ET_TZ).dt.date
    return [d - timedelta(days=d.weekday()) for d in et_dates]


def compute_weekly_scorecard(
    trades_df: pd.DataFrame,
    starting_equity: float,
) -> WeeklyScorecard:
    """Group closed trades into ISO trading weeks and compute gross-to-net weekly metrics."""
    if starting_equity <= 0.0:
        raise ValueError("starting_equity must be positive")

    if trades_df.empty:
        return WeeklyScorecard(
            weeks=[],
            total_net_pnl=0.0,
            weekly_win_rate=0.0,
            worst_week_return_pct=0.0,
            gross_pnl=0.0,
            total_spread_cost=0.0,
            total_commission_cost=0.0,
        )

    ts_col = "exit_ts" if "exit_ts" in trades_df.columns else "ts_utc"
    if ts_col not in trades_df.columns:
        raise ValueError("trades_df must contain an 'exit_ts' or 'ts_utc' column")
    if "gross_pnl" not in trades_df.columns:
        raise ValueError("trades_df must contain a 'gross_pnl' column")

    work = trades_df.copy()
    work["_ts_utc"] = pd.to_datetime(work[ts_col], utc=True)
    work = work.sort_values("_ts_utc", kind="mergesort").reset_index(drop=True)
    work["_et_date"] = work["_ts_utc"].dt.tz_convert(_ET_TZ).dt.date
    work["_week_monday"] = _week_mondays(work["_ts_utc"])
    work["_gross_pnl"] = work["gross_pnl"].astype("float64")
    work["_spread_cost"] = (
        work["spread_cost"].astype("float64") if "spread_cost" in work.columns else 0.0
    )
    work["_commission_cost"] = (
        work["commission_cost"].astype("float64")
        if "commission_cost" in work.columns
        else 0.0
    )
    work["_net_pnl"] = work["_gross_pnl"] - work["_spread_cost"] - work["_commission_cost"]

    weeks: list[WeeklyWindowResult] = []
    running_equity = float(starting_equity)

    for week_monday, grp in work.groupby("_week_monday", sort=True):
        week_start: date = week_monday
        max_trade_date: date = grp["_et_date"].max()
        week_end = max(week_start + timedelta(days=4), max_trade_date)

        gross_val = float(grp["_gross_pnl"].sum())
        spread_val = float(grp["_spread_cost"].sum())
        comm_val = float(grp["_commission_cost"].sum())
        net_val = gross_val - spread_val - comm_val

        equity_base = max(1e-9, running_equity)
        net_return_pct = (net_val / equity_base) * 100.0

        day_equity = equity_base
        max_dd_pct = 0.0
        for _, day_grp in grp.groupby("_et_date", sort=True):
            day_peak = day_equity
            for trade_net in day_grp["_net_pnl"]:
                day_equity += float(trade_net)
                if day_equity > day_peak:
                    day_peak = day_equity
                if day_peak > 0.0:
                    dd_pct = ((day_peak - day_equity) / day_peak) * 100.0
                    if dd_pct > max_dd_pct:
                        max_dd_pct = dd_pct
        if "intraday_drawdown_pct" in grp.columns:
            max_dd_pct = max(max_dd_pct, float(grp["intraday_drawdown_pct"].max()))

        weeks.append(
            WeeklyWindowResult(
                week_start=week_start,
                week_end=week_end,
                trades=len(grp),
                gross_pnl=gross_val,
                spread_cost=spread_val,
                commission_cost=comm_val,
                net_pnl=net_val,
                net_return_pct=net_return_pct,
                max_intraday_drawdown_pct=max_dd_pct,
                net_positive=net_val > 0.0,
            )
        )
        running_equity = max(1e-9, running_equity + net_val)

    total_gross = sum(w.gross_pnl for w in weeks)
    total_spread = sum(w.spread_cost for w in weeks)
    total_comm = sum(w.commission_cost for w in weeks)
    total_net = sum(w.net_pnl for w in weeks)
    win_rate = sum(1 for w in weeks if w.net_positive) / len(weeks)
    worst_week_ret = min(w.net_return_pct for w in weeks)

    return WeeklyScorecard(
        weeks=weeks,
        total_net_pnl=total_net,
        weekly_win_rate=win_rate,
        worst_week_return_pct=worst_week_ret,
        gross_pnl=total_gross,
        total_spread_cost=total_spread,
        total_commission_cost=total_comm,
    )


def build_walk_forward_splits(
    df: pd.DataFrame,
    train_weeks: int = 3,
    test_weeks: int = 1,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Split bar history into chronological non-overlapping (train, test) week windows."""
    if train_weeks < 1 or test_weeks < 1:
        raise ValueError("train_weeks and test_weeks must be >= 1")
    if df.empty:
        return []
    if "ts_utc" not in df.columns:
        raise ValueError("df must contain a 'ts_utc' column")

    ordered = df.copy()
    ts_utc = pd.to_datetime(ordered["ts_utc"], utc=True)
    ordered = ordered.assign(_ts_sort=ts_utc).sort_values("_ts_sort", kind="mergesort")
    week_mondays = _week_mondays(ordered["_ts_sort"])
    ordered = ordered.drop(columns=["_ts_sort"])

    week_buckets: list[pd.DataFrame] = []
    for _, grp in ordered.groupby(week_mondays, sort=True):
        week_buckets.append(grp.reset_index(drop=True))

    window = train_weeks + test_weeks
    if len(week_buckets) < window:
        return []

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for start_idx in range(0, len(week_buckets) - window + 1, test_weeks):
        train_df = pd.concat(
            week_buckets[start_idx : start_idx + train_weeks],
            ignore_index=True,
        )
        test_df = pd.concat(
            week_buckets[start_idx + train_weeks : start_idx + window],
            ignore_index=True,
        )
        splits.append((train_df, test_df))
    return splits
