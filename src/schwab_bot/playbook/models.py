"""Shared contracts & local Parquet data loaders for the 10-Strategy Playbook & Concurrent Arena.

Strictly Stage 1 backtest / Stage 2 research only — zero broker or HTTP execution imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from schwab_bot.engine.etf_swing import DailyBar

TaxRegime = Literal["LTCG_15", "SEC1256_60_40", "STCG_32"]
MissionVerdict = Literal["DEPLOY_NOW", "PAPER_LAB", "POST_DMA_HOLD", "KILL"]


@dataclass(frozen=True)
class StrategyCurveResult:
    """Standardized curve output shared across all 10 Playbook strategies & benchmarks."""

    strategy_id: str
    name: str
    category: Literal["benchmark", "options", "quant", "predma", "concurrent_portfolio"]
    asset_class: str  # "ETF" | "EQUITY" | "XSP_OPTIONS" | "OPTIONS" | "FUTURES" | "MULTI"
    capital_tier: str  # "$2k" | "$15k" | "$25k" | "$110k"
    min_equity_usd: float
    requires_margin: bool
    tax_regime: TaxRegime
    dates: list[str]  # ascending ISO YYYY-MM-DD
    equities: list[float]  # len == len(dates), finite
    daily_returns: list[float]  # len == len(dates), [0] == 0.0
    trades: int
    wins: int  # 0 <= wins <= trades
    total_costs_usd: float  # >= 0.0 (commissions + slippage + borrow)
    annual_turnover_x: float = 0.0
    avg_holding_days: float = 0.0
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "name": self.name,
            "category": self.category,
            "asset_class": self.asset_class,
            "capital_tier": self.capital_tier,
            "min_equity_usd": self.min_equity_usd,
            "requires_margin": self.requires_margin,
            "tax_regime": self.tax_regime,
            "days": len(self.dates),
            "trades": self.trades,
            "wins": self.wins,
            "total_costs_usd": round(self.total_costs_usd, 2),
            "annual_turnover_x": round(self.annual_turnover_x, 2),
            "avg_holding_days": round(self.avg_holding_days, 2),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PlaybookStrategyMetrics:
    """Mission Gate standardized evaluation metrics (post 200-day warmup, real ^IRX basis)."""

    strategy_id: str
    name: str
    category: str
    asset_class: str
    start_date: str
    end_date: str
    trading_days: int
    starting_equity_usd: float
    ending_equity_usd: float
    cagr_pct: float
    rf_cagr_pct: float
    excess_cagr_pct: float
    excess_sharpe: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown_pct: float
    trades: int
    annual_turnover_x: float
    win_rate_pct: float
    total_costs_usd: float
    tax_regime: str
    after_tax_cagr_pct: float
    ret_2008_gfc_pct: float | None
    ret_2020_covid_pct: float | None
    ret_2022_bear_pct: float | None
    ret_2023_2026_cagr_pct: float | None
    corr_spy: float
    corr_core_blend: float
    min_capital_tier_usd: int
    requires_margin: bool
    grade: str
    mission_verdict: str
    delta_cagr_vs_spy_pct: float = 0.0
    delta_sharpe_vs_spy: float = 0.0
    delta_cagr_vs_core_pct: float = 0.0
    delta_sharpe_vs_core: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_cached_daily_bars(cache_dir: Path, symbol: str) -> list[DailyBar]:
    """Load locally cached daily OHLCV bars for `symbol` from `data/cache/etf_daily/`."""
    sym = symbol.strip().upper().lstrip("^")
    cdir = Path(cache_dir)
    candidates = [
        cdir / f"{sym}_2007_2026.parquet",
        cdir / f"{sym}_daily.parquet",
    ]
    matches = [p for p in candidates if p.exists()]
    if not matches:
        matches = sorted(cdir.glob(f"{sym}_*.parquet"))
    if not matches:
        return []
    df = pd.read_parquet(matches[0])
    if df.empty:
        return []

    date_col = "trade_date" if "trade_date" in df.columns else ("date" if "date" in df.columns else df.columns[0])
    bars: list[DailyBar] = []
    for row in df.itertuples(index=False):
        raw_d = getattr(row, date_col)
        if isinstance(raw_d, date):
            td = raw_d.date() if hasattr(raw_d, "hour") else raw_d
        else:
            td = date.fromisoformat(str(raw_d)[:10])
        c = float(getattr(row, "close", 0.0) or 0.0)
        if c <= 0.0:
            continue
        o = float(getattr(row, "open", c) or c)
        h = float(getattr(row, "high", max(o, c)) or max(o, c))
        l = float(getattr(row, "low", min(o, c)) or min(o, c))
        v = float(getattr(row, "volume", 0.0) or 0.0)
        bars.append(DailyBar(trade_date=td, open=o, high=h, low=l, close=c, volume=v))
    bars.sort(key=lambda b: b.trade_date)
    return bars


def load_cached_scalar_series(cache_dir: Path, symbol: str) -> dict[date, float]:
    """Load cached daily scalar series (`VIX`, `VIX3M`, `IRX`) as `{date: float}`."""
    sym = symbol.strip().upper().lstrip("^")
    cdir = Path(cache_dir)
    candidates = [
        cdir / f"{sym}_daily.parquet",
        cdir / f"{sym}_2007_2026.parquet",
    ]
    matches = [p for p in candidates if p.exists()]
    if not matches:
        matches = sorted(cdir.glob(f"{sym}_*.parquet"))
    if not matches:
        return {}
    df = pd.read_parquet(matches[0])
    if df.empty:
        return {}
    date_col = "trade_date" if "trade_date" in df.columns else ("date" if "date" in df.columns else df.columns[0])
    val_col = "close" if "close" in df.columns else ("value" if "value" in df.columns else df.columns[-1])
    out: dict[date, float] = {}
    for row in df.itertuples(index=False):
        raw_d = getattr(row, date_col)
        if isinstance(raw_d, date):
            td = raw_d.date() if hasattr(raw_d, "hour") else raw_d
        else:
            td = date.fromisoformat(str(raw_d)[:10])
        val = getattr(row, val_col)
        if val is not None and pd.notna(val):
            out[td] = float(val)
    return dict(sorted(out.items()))
