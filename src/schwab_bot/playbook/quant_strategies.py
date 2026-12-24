"""Quant Alpha Playbook Strategy Engines (5 institutional-style strategies).

Strictly Stage 1 backtest / Stage 2 research only:
- Zero broker, HTTP, or live execution imports.
- Strictly deterministic and strictly zero-lookahead: signals & target weights
  decided at Close[t] (using only data <= t) ALWAYS earn Close[t] -> Close[t+1]
  returns (never day t).
- Real historical ^IRX 13-week T-bill yields for idle cash carry (0% short-proceeds
  rebate), realistic round-trip slippage, and annualized short borrow drag.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.playbook.models import (
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)

TRADING_DAYS_PER_YEAR = 252.0

PAIRS_STATARB_PAIRS: tuple[tuple[str, str], ...] = (
    ("GLD", "SLV"),
    ("XLF", "IWM"),
    ("QQQ", "XLK"),
    ("SPY", "IWM"),
)

CTA_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "XLK",
    "XLF",
    "XLE",
    "SMH",
    "TLT",
    "GLD",
    "SLV",
    "DBC",
    "UUP",
)

DISPERSION_BASKET: tuple[str, ...] = (
    "XLK",
    "XLF",
    "XLE",
    "IWM",
    "TLT",
)

PEAD_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "XLK",
    "XLF",
    "XLE",
    "SMH",
)

ALL_QUANT_SYMBOLS: tuple[str, ...] = CTA_UNIVERSE


@dataclass(frozen=True)
class QuantPlaybookConfig:
    """Shared execution-friction and starting-capital parameters for quant playbooks."""

    starting_equity_usd: float = 25000.0
    slippage_bps_rt: float = 10.0
    short_borrow_annual: float = 0.015


@dataclass(frozen=True)
class DailyFrictionCarry:
    """Decomposed daily portfolio slippage, short borrow drag, and idle T-bill carry."""

    slippage_drag: float
    short_borrow_drag: float
    idle_cash_carry: float
    turnover: float
    total_cost_drag: float
    net_carry_minus_cost: float


def _normalize_irx_annual(raw_val: float) -> float:
    """Normalize an ^IRX observation to decimal annualized yield in [0.0, 0.25].

    Cached `IRX_daily.parquet` stores decimal yields (e.g., 0.049 = 4.9%).
    If a caller supplies percentage points (e.g., 4.9), convert to decimal.
    """
    if not math.isfinite(raw_val) or raw_val <= 0.0:
        return 0.0
    val = raw_val / 100.0 if raw_val > 0.5 else raw_val
    return float(min(max(val, 0.0), 0.25))


def compute_daily_friction_and_carry(
    prev_weights: np.ndarray | Sequence[float] | Mapping[str, float],
    curr_weights: np.ndarray | Sequence[float] | Mapping[str, float],
    rf_annual: float,
    config: QuantPlaybookConfig,
) -> DailyFrictionCarry:
    """Compute daily slippage, short borrow drag, and idle cash carry.

    - slippage = (slippage_bps_rt / 20000.0) * sum(|w_t - w_{t-1}|)
    - short_borrow = (short_borrow_annual / 252.0) * sum(max(-w_{t-1}, 0))
    - idle_cash = max(0.0, 1.0 - sum(|w_{t-1}|)) * rf_daily  (0% short-proceeds rebate)
    """
    if isinstance(prev_weights, Mapping) and isinstance(curr_weights, Mapping):
        keys = set(prev_weights.keys()) | set(curr_weights.keys())
        w_prev = np.array([float(prev_weights.get(k, 0.0)) for k in keys], dtype=np.float64)
        w_curr = np.array([float(curr_weights.get(k, 0.0)) for k in keys], dtype=np.float64)
    else:
        w_prev = np.asarray(prev_weights, dtype=np.float64)
        w_curr = np.asarray(curr_weights, dtype=np.float64)

    turnover = float(np.sum(np.abs(w_curr - w_prev)))
    gross_prev = float(np.sum(np.abs(w_prev)))
    short_gross_prev = float(np.sum(np.maximum(-w_prev, 0.0)))

    slippage_drag = (config.slippage_bps_rt / 20000.0) * turnover
    short_borrow_drag = (config.short_borrow_annual / TRADING_DAYS_PER_YEAR) * short_gross_prev
    rf_daily = _normalize_irx_annual(rf_annual) / TRADING_DAYS_PER_YEAR
    idle_cash_carry = max(0.0, 1.0 - gross_prev) * rf_daily

    total_cost_drag = slippage_drag + short_borrow_drag
    net_carry_minus_cost = idle_cash_carry - total_cost_drag
    return DailyFrictionCarry(
        slippage_drag=slippage_drag,
        short_borrow_drag=short_borrow_drag,
        idle_cash_carry=idle_cash_carry,
        turnover=turnover,
        total_cost_drag=total_cost_drag,
        net_carry_minus_cost=net_carry_minus_cost,
    )


def _coerce_date(val: Any) -> date:
    if isinstance(val, date):
        return val.date() if hasattr(val, "hour") else val
    return date.fromisoformat(str(val)[:10])


def _normalize_bars(bars_or_df: Sequence[DailyBar] | pd.DataFrame) -> list[DailyBar]:
    """Accept either `Sequence[DailyBar]` or an OHLCV `pd.DataFrame`."""
    if isinstance(bars_or_df, pd.DataFrame):
        if bars_or_df.empty:
            return []
        df = bars_or_df
        date_col = (
            "trade_date"
            if "trade_date" in df.columns
            else ("date" if "date" in df.columns else None)
        )
        out: list[DailyBar] = []
        if date_col is not None:
            for row in df.itertuples(index=False):
                td = _coerce_date(getattr(row, date_col))
                c = float(getattr(row, "close", 0.0) or 0.0)
                if c <= 0.0 or not math.isfinite(c):
                    continue
                o = float(getattr(row, "open", c) or c)
                h = float(getattr(row, "high", max(o, c)) or max(o, c))
                l = float(getattr(row, "low", min(o, c)) or min(o, c))
                v = float(getattr(row, "volume", 0.0) or 0.0)
                out.append(DailyBar(trade_date=td, open=o, high=h, low=l, close=c, volume=v))
        else:
            for idx, row in df.iterrows():
                td = _coerce_date(idx)
                c = float(row.get("close", 0.0) or 0.0)
                if c <= 0.0 or not math.isfinite(c):
                    continue
                o = float(row.get("open", c) or c)
                h = float(row.get("high", max(o, c)) or max(o, c))
                l = float(row.get("low", min(o, c)) or min(o, c))
                v = float(row.get("volume", 0.0) or 0.0)
                out.append(DailyBar(trade_date=td, open=o, high=h, low=l, close=c, volume=v))
        out.sort(key=lambda b: b.trade_date)
        return out

    bars = [b for b in bars_or_df if b.close > 0.0 and math.isfinite(b.close)]
    bars.sort(key=lambda b: b.trade_date)
    return bars


def _normalize_scalar_map(
    series_or_map: Mapping[date | str, float] | pd.Series | None,
) -> dict[date, float]:
    """Normalize a scalar time series (`IRX`, `VIX`, `VIX3M`) to sorted `{date: float}`."""
    if series_or_map is None:
        return {}
    out: dict[date, float] = {}
    items = series_or_map.items() if isinstance(series_or_map, (Mapping, pd.Series)) else []
    for k, v in items:
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        out[_coerce_date(k)] = fv
    return dict(sorted(out.items()))


def _align_scalar_causal(
    dates: list[date],
    scalar_map: dict[date, float],
    default: float = 0.0,
) -> np.ndarray:
    """Align a scalar series to `dates` using strictly causal forward-fill (last known <= t)."""
    arr = np.full(len(dates), default, dtype=np.float64)
    if not scalar_map or not dates:
        return arr
    src_dates = list(scalar_map.keys())
    src_vals = [scalar_map[d] for d in src_dates]
    j = 0
    n_src = len(src_dates)
    last_val = default
    for i, d in enumerate(dates):
        while j < n_src and src_dates[j] <= d:
            last_val = src_vals[j]
            j += 1
        arr[i] = last_val
    return arr


def _normalize_frames_dict(
    frames: Mapping[str, Sequence[DailyBar] | pd.DataFrame],
) -> dict[str, dict[date, DailyBar]]:
    """Convert `{symbol: bars}` into `{UPPER_SYM: {date: DailyBar}}`."""
    out: dict[str, dict[date, DailyBar]] = {}
    for sym, raw in frames.items():
        bars = _normalize_bars(raw)
        if bars:
            out[sym.strip().upper()] = {b.trade_date: b for b in bars}
    return out


def _empty_curve_result(
    *,
    strategy_id: str,
    name: str,
    asset_class: str,
    capital_tier: str,
    min_equity_usd: float,
    requires_margin: bool,
    tax_regime: Any,
    config: QuantPlaybookConfig,
    notes: str,
    metadata: dict[str, Any] | None = None,
) -> StrategyCurveResult:
    return StrategyCurveResult(
        strategy_id=strategy_id,
        name=name,
        category="quant",
        asset_class=asset_class,
        capital_tier=capital_tier,
        min_equity_usd=min_equity_usd,
        requires_margin=requires_margin,
        tax_regime=tax_regime,
        dates=[],
        equities=[],
        daily_returns=[],
        trades=0,
        wins=0,
        total_costs_usd=0.0,
        annual_turnover_x=0.0,
        avg_holding_days=0.0,
        notes=notes,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Strategy 1: Pairs Statistical Arbitrage
# ---------------------------------------------------------------------------


def _compute_pair_signals(
    close_a: np.ndarray,
    close_b: np.ndarray,
    ols_window: int = 60,
    z_window: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized strictly-causal rolling OLS beta, return correlation, and spread z-score."""
    n = len(close_a)
    beta_arr = np.full(n, np.nan, dtype=np.float64)
    corr_arr = np.full(n, np.nan, dtype=np.float64)
    z_arr = np.full(n, np.nan, dtype=np.float64)

    if n <= ols_window:
        return beta_arr, corr_arr, z_arr

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = np.zeros(n, dtype=np.float64)
    ret_b = np.zeros(n, dtype=np.float64)
    ret_a[1:] = close_a[1:] / close_a[:-1] - 1.0
    ret_b[1:] = close_b[1:] / close_b[:-1] - 1.0

    # Cumulative sums for O(N) rolling 60d OLS and 60d return correlation
    def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(x, out=cs[1:])
        out = np.full(n, np.nan, dtype=np.float64)
        out[w - 1 :] = cs[w:] - cs[:-w]
        return out

    w = ols_window
    sx = _roll_sum(log_b, w)
    sy = _roll_sum(log_a, w)
    sxx = _roll_sum(log_b * log_b, w)
    sxy = _roll_sum(log_b * log_a, w)

    mx = sx / w
    my = sy / w
    var_x = sxx / w - mx * mx
    cov_xy = sxy / w - mx * my

    valid_var = np.isfinite(var_x) & (var_x > 1e-12)
    beta_arr[valid_var] = cov_xy[valid_var] / var_x[valid_var]
    alpha_arr = np.full(n, np.nan, dtype=np.float64)
    alpha_arr[valid_var] = my[valid_var] - beta_arr[valid_var] * mx[valid_var]

    # Rolling 60d return correlation (uses returns [t-59..t], valid from t >= 60)
    ra_s = _roll_sum(ret_a, w)
    rb_s = _roll_sum(ret_b, w)
    raa_s = _roll_sum(ret_a * ret_a, w)
    rbb_s = _roll_sum(ret_b * ret_b, w)
    rab_s = _roll_sum(ret_a * ret_b, w)

    mra = ra_s / w
    mrb = rb_s / w
    va = np.maximum(raa_s / w - mra * mra, 0.0)
    vb = np.maximum(rbb_s / w - mrb * mrb, 0.0)
    denom = np.sqrt(va * vb)
    valid_c = np.isfinite(denom) & (denom > 1e-12)
    corr_arr[valid_c] = np.clip((rab_s[valid_c] / w - mra[valid_c] * mrb[valid_c]) / denom[valid_c], -1.0, 1.0)
    # Invalidate t < w so ret[0]=0 never contaminates the 60d return window
    corr_arr[:w] = np.nan
    beta_arr[:w] = np.nan

    # 20-day spread z-score using current (alpha_t, beta_t) evaluated over [t-19..t]
    for t in range(w, n):
        b = beta_arr[t]
        a = alpha_arr[t]
        if not (math.isfinite(b) and math.isfinite(a)):
            continue
        sp = log_a[t - z_window + 1 : t + 1] - (a + b * log_b[t - z_window + 1 : t + 1])
        sd = float(np.std(sp, ddof=1))
        if sd > 1e-12:
            z_arr[t] = (sp[-1] - float(np.mean(sp))) / sd
        else:
            z_arr[t] = 0.0

    return beta_arr, corr_arr, z_arr


def run_pairs_statarb_backtest(
    frames: Mapping[str, Sequence[DailyBar] | pd.DataFrame],
    irx: Mapping[date | str, float] | pd.Series | None,
    *,
    config: QuantPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Strategy 1: 4-pair ETF Statistical Arbitrage with rolling 60d log-OLS & 20d z-score."""
    cfg = config or QuantPlaybookConfig()
    norm_frames = _normalize_frames_dict(frames)
    active_pairs = [
        (a, b) for a, b in PAIRS_STATARB_PAIRS if a in norm_frames and b in norm_frames
    ]
    if not active_pairs:
        return _empty_curve_result(
            strategy_id="QUANT_PAIRS_STATARB",
            name="Pairs Statistical Arbitrage (4 ETF Pairs)",
            asset_class="ETF",
            capital_tier="$25k",
            min_equity_usd=25000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            config=cfg,
            notes="Insufficient pair data.",
        )

    symbols = sorted({sym for pair in active_pairs for sym in pair})
    common_dates = sorted(set.intersection(*(set(norm_frames[s].keys()) for s in symbols)))
    n = len(common_dates)
    if n < 2:
        return _empty_curve_result(
            strategy_id="QUANT_PAIRS_STATARB",
            name="Pairs Statistical Arbitrage (4 ETF Pairs)",
            asset_class="ETF",
            capital_tier="$25k",
            min_equity_usd=25000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            config=cfg,
            notes="Insufficient overlapping dates.",
        )

    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    m = len(symbols)
    closes = np.empty((n, m), dtype=np.float64)
    for j, s in enumerate(symbols):
        smap = norm_frames[s]
        closes[:, j] = [smap[d].close for d in common_dates]

    rets = np.zeros((n, m), dtype=np.float64)
    rets[1:, :] = closes[1:, :] / closes[:-1, :] - 1.0

    irx_aligned = _align_scalar_causal(common_dates, _normalize_scalar_map(irx), default=0.0)

    # Precompute strictly causal pair signals
    pair_signals: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for a, b in active_pairs:
        ia, ib = sym_to_idx[a], sym_to_idx[b]
        beta_arr, corr_arr, z_arr = _compute_pair_signals(closes[:, ia], closes[:, ib])
        pair_signals.append((ia, ib, beta_arr, corr_arr, z_arr))

    # Per-pair state
    n_pairs = len(pair_signals)
    pair_side = [0] * n_pairs  # +1 long spread (long A / short B), -1 short spread
    pair_wa = [0.0] * n_pairs
    pair_wb = [0.0] * n_pairs
    pair_hold = [0] * n_pairs
    pair_cum_pnl = [0.0] * n_pairs

    gross_per_pair = 0.50
    max_gross = 2.0

    equities = np.empty(n, dtype=np.float64)
    daily_returns = np.zeros(n, dtype=np.float64)
    equities[0] = cfg.starting_equity_usd

    w_prev = np.zeros(m, dtype=np.float64)
    total_costs_usd = 0.0
    total_turnover = 0.0
    trades = 0
    wins = 0
    hold_days_list: list[int] = []

    for t in range(1, n):
        # 1. Realize Close[t-1] -> Close[t] return from w_prev
        gross_ret = float(np.dot(w_prev, rets[t]))

        # Update open pair trade mark-to-market tracking
        for p_idx, (ia, ib, _, _, _) in enumerate(pair_signals):
            if pair_side[p_idx] != 0:
                pair_hold[p_idx] += 1
                p_ret = pair_wa[p_idx] * rets[t, ia] + pair_wb[p_idx] * rets[t, ib]
                p_short = max(-pair_wa[p_idx], 0.0) + max(-pair_wb[p_idx], 0.0)
                p_borrow = (cfg.short_borrow_annual / TRADING_DAYS_PER_YEAR) * p_short
                pair_cum_pnl[p_idx] += p_ret - p_borrow

        # 2. Evaluate signals at Close[t] -> determine target weights w_curr
        for p_idx, (ia, ib, beta_arr, corr_arr, z_arr) in enumerate(pair_signals):
            z_t = z_arr[t]
            b_t = beta_arr[t]
            c_t = corr_arr[t]

            if pair_side[p_idx] != 0:
                should_exit = False
                if not math.isfinite(z_t):
                    should_exit = True
                elif pair_hold[p_idx] >= 20:
                    should_exit = True
                elif pair_side[p_idx] == -1 and (z_t <= 0.5 or z_t >= 3.5):
                    should_exit = True
                elif pair_side[p_idx] == +1 and (z_t >= -0.5 or z_t <= -3.5):
                    should_exit = True

                if should_exit:
                    rt_slip = (cfg.slippage_bps_rt / 10000.0) * gross_per_pair
                    trades += 1
                    if (pair_cum_pnl[p_idx] - rt_slip) > 0.0:
                        wins += 1
                    hold_days_list.append(pair_hold[p_idx])
                    pair_side[p_idx] = 0
                    pair_wa[p_idx] = 0.0
                    pair_wb[p_idx] = 0.0
                    pair_hold[p_idx] = 0
                    pair_cum_pnl[p_idx] = 0.0
            else:
                if (
                    math.isfinite(z_t)
                    and math.isfinite(b_t)
                    and math.isfinite(c_t)
                    and (0.3 <= b_t <= 3.0)
                    and (c_t > 0.60)
                    and (2.0 <= abs(z_t) < 3.5)
                ):
                    side = -1 if z_t >= 2.0 else +1
                    wa = side * gross_per_pair / (1.0 + b_t)
                    wb = -side * gross_per_pair * b_t / (1.0 + b_t)
                    pair_side[p_idx] = side
                    pair_wa[p_idx] = wa
                    pair_wb[p_idx] = wb
                    pair_hold[p_idx] = 0
                    pair_cum_pnl[p_idx] = 0.0

        # Aggregate portfolio weights across pairs, enforcing max 2.0x gross
        w_curr = np.zeros(m, dtype=np.float64)
        for p_idx, (ia, ib, _, _, _) in enumerate(pair_signals):
            if pair_side[p_idx] != 0:
                w_curr[ia] += pair_wa[p_idx]
                w_curr[ib] += pair_wb[p_idx]
        gross_curr = float(np.sum(np.abs(w_curr)))
        if gross_curr > max_gross:
            w_curr *= max_gross / gross_curr

        # 3. Friction & idle cash carry (strictly causal IRX[t-1])
        fc = compute_daily_friction_and_carry(w_prev, w_curr, irx_aligned[t - 1], cfg)
        net_ret = max(-0.9999, gross_ret + fc.net_carry_minus_cost)
        daily_returns[t] = net_ret
        equities[t] = max(1e-6, equities[t - 1] * (1.0 + net_ret))
        total_costs_usd += equities[t - 1] * fc.total_cost_drag
        total_turnover += fc.turnover
        w_prev = w_curr

    # Count any still-open pair positions at backtest end
    for p_idx in range(n_pairs):
        if pair_side[p_idx] != 0 and pair_hold[p_idx] > 0:
            rt_slip = (cfg.slippage_bps_rt / 10000.0) * gross_per_pair
            trades += 1
            if (pair_cum_pnl[p_idx] - rt_slip) > 0.0:
                wins += 1
            hold_days_list.append(pair_hold[p_idx])

    annual_turnover_x = (0.5 * total_turnover) * (TRADING_DAYS_PER_YEAR / max(1, n - 1))
    avg_holding_days = float(np.mean(hold_days_list)) if hold_days_list else 0.0

    return StrategyCurveResult(
        strategy_id="QUANT_PAIRS_STATARB",
        name="Pairs Statistical Arbitrage (4 ETF Pairs)",
        category="quant",
        asset_class="ETF",
        capital_tier="$25k",
        min_equity_usd=25000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in common_dates],
        equities=[float(x) for x in equities],
        daily_returns=[float(x) for x in daily_returns],
        trades=trades,
        wins=wins,
        total_costs_usd=float(total_costs_usd),
        annual_turnover_x=float(annual_turnover_x),
        avg_holding_days=avg_holding_days,
        notes=(
            "4 liquid ETF pairs (GLD/SLV, XLF/IWM, QQQ/XLK, SPY/IWM); 60d log-OLS "
            "(beta in [0.3,3.0]), 60d return corr > 0.60 gate, 20d z-score entry |z|>=2.0, "
            "exit |z|<=0.5 / SL |z|>=3.5 / 20d time stop; 0.50x gross/pair (2.0x cap), "
            "zero-lookahead Close[t]->Close[t+1]."
        ),
        metadata={
            "pairs": [f"{a}/{b}" for a, b in active_pairs],
            "ols_window": 60,
            "z_window": 20,
            "max_gross": max_gross,
        },
    )


# ---------------------------------------------------------------------------
# Strategy 2: Multi-Asset Long/Short CTA Trend
# ---------------------------------------------------------------------------


def run_long_short_cta_backtest(
    frames: Mapping[str, Sequence[DailyBar] | pd.DataFrame],
    irx: Mapping[date | str, float] | pd.Series | None,
    *,
    config: QuantPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Strategy 2: 13-ETF Multi-Asset Long/Short CTA Trend with 12% target vol & weekly rebalance."""
    cfg = config or QuantPlaybookConfig()
    norm_frames = _normalize_frames_dict(frames)
    symbols = [s for s in CTA_UNIVERSE if s in norm_frames]
    if not symbols:
        return _empty_curve_result(
            strategy_id="QUANT_LS_CTA_TREND",
            name="Multi-Asset Long/Short CTA Trend (13 ETFs)",
            asset_class="MULTI",
            capital_tier="$25k",
            min_equity_usd=25000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            config=cfg,
            notes="No CTA universe symbols found.",
        )

    # Anchor trading calendar on SPY if available, clipped to last common date so no stale tail
    anchor_sym = "SPY" if "SPY" in norm_frames else symbols[0]
    end_date = min(max(norm_frames[s].keys()) for s in symbols)
    calendar = sorted(d for d in norm_frames[anchor_sym].keys() if d <= end_date)
    n = len(calendar)
    if n < 2:
        return _empty_curve_result(
            strategy_id="QUANT_LS_CTA_TREND",
            name="Multi-Asset Long/Short CTA Trend (13 ETFs)",
            asset_class="MULTI",
            capital_tier="$25k",
            min_equity_usd=25000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            config=cfg,
            notes="Insufficient trading dates.",
        )

    m = len(symbols)
    closes = np.full((n, m), np.nan, dtype=np.float64)
    for j, s in enumerate(symbols):
        smap = norm_frames[s]
        for i, d in enumerate(calendar):
            bar = smap.get(d)
            if bar is not None:
                closes[i, j] = bar.close

    rets = np.full((n, m), np.nan, dtype=np.float64)
    valid_pair = np.isfinite(closes[1:, :]) & np.isfinite(closes[:-1, :]) & (closes[:-1, :] > 0.0)
    rets[1:, :] = np.where(valid_pair, closes[1:, :] / closes[:-1, :] - 1.0, np.nan)

    # Track consecutive valid bar count per symbol so late-starting ETFs (e.g. UUP) join cleanly
    valid_count = np.zeros((n, m), dtype=np.int32)
    for j in range(m):
        cnt = 0
        for i in range(n):
            if math.isfinite(closes[i, j]):
                cnt += 1
            else:
                cnt = 0
            valid_count[i, j] = cnt

    irx_aligned = _align_scalar_causal(calendar, _normalize_scalar_map(irx), default=0.0)

    lookbacks = (21, 63, 126, 200)
    vol_window = 20
    cov_window = 60
    vol_floor = 0.05
    target_port_vol = 0.12
    max_abs_weight = 0.25
    max_gross = 2.0

    equities = np.empty(n, dtype=np.float64)
    daily_returns = np.zeros(n, dtype=np.float64)
    equities[0] = cfg.starting_equity_usd

    w_prev = np.zeros(m, dtype=np.float64)
    last_rebal_idx: int | None = None
    total_costs_usd = 0.0
    total_turnover = 0.0

    # Per-asset trade episode tracking (sign flip or flat->active->flat)
    ep_sign = [0] * m
    ep_hold = [0] * m
    ep_pnl = [0.0] * m
    trades = 0
    wins = 0
    hold_days_list: list[int] = []

    sqrt_252 = math.sqrt(TRADING_DAYS_PER_YEAR)

    for t in range(1, n):
        # 1. Realize Close[t-1] -> Close[t] return using w_prev
        r_t = np.where(np.isfinite(rets[t]), rets[t], 0.0)
        gross_ret = float(np.dot(w_prev, r_t))

        for j in range(m):
            if ep_sign[j] != 0:
                ep_hold[j] += 1
                borrow_j = (cfg.short_borrow_annual / TRADING_DAYS_PER_YEAR) * max(-w_prev[j], 0.0)
                ep_pnl[j] += w_prev[j] * r_t[j] - borrow_j

        # 2. Weekly rebalance decision at Close[t] (every Friday or >= 5 trading days)
        w_curr = w_prev.copy()
        should_rebal = (t >= 200) and (
            last_rebal_idx is None
            or calendar[t].weekday() == 4
            or (t - last_rebal_idx) >= 5
        )
        if should_rebal:
            last_rebal_idx = t
            raw = np.zeros(m, dtype=np.float64)
            vols = np.full(m, vol_floor, dtype=np.float64)
            active_mask = np.zeros(m, dtype=bool)

            for j in range(m):
                if valid_count[t, j] <= 200:
                    continue
                c_now = closes[t, j]
                sign_sum = 0.0
                ok = True
                for lb in lookbacks:
                    c_past = closes[t - lb, j]
                    if not (math.isfinite(c_past) and c_past > 0.0):
                        ok = False
                        break
                    r_lb = c_now / c_past - 1.0
                    if r_lb > 0.0:
                        sign_sum += 1.0
                    elif r_lb < 0.0:
                        sign_sum -= 1.0
                if not ok:
                    continue
                sig = sign_sum / float(len(lookbacks))

                r_win = rets[t - vol_window + 1 : t + 1, j]
                if not np.all(np.isfinite(r_win)):
                    continue
                v20 = max(float(np.std(r_win, ddof=1)) * sqrt_252, vol_floor)
                vols[j] = v20
                if sig != 0.0:
                    raw[j] = sig / v20
                    active_mask[j] = True

            w_new = np.zeros(m, dtype=np.float64)
            if np.any(active_mask):
                idx_act = np.where(active_mask)[0]
                raw_act = raw[idx_act]
                # Estimate trailing 60d portfolio volatility using active assets' return covariance
                r_cov = rets[t - cov_window + 1 : t + 1, :][:, idx_act]
                if r_cov.shape[0] >= 20 and np.all(np.isfinite(r_cov)):
                    cov_mat = np.cov(r_cov, rowvar=False, ddof=1)
                    if cov_mat.ndim == 0:
                        port_var_daily = float(cov_mat) * float(raw_act[0] ** 2)
                    else:
                        port_var_daily = float(raw_act @ cov_mat @ raw_act)
                else:
                    # Fallback to diagonal vol estimate if an asset has <60d returns
                    port_var_daily = float(np.sum((raw_act * vols[idx_act]) ** 2)) / TRADING_DAYS_PER_YEAR

                port_vol_ann = math.sqrt(max(port_var_daily, 1e-12) * TRADING_DAYS_PER_YEAR)
                scale = target_port_vol / max(port_vol_ann, 1e-6)
                w_act = np.clip(raw_act * scale, -max_abs_weight, max_abs_weight)
                gross_act = float(np.sum(np.abs(w_act)))
                if gross_act > max_gross:
                    w_act *= max_gross / gross_act
                w_new[idx_act] = w_act

            w_curr = w_new

            # Update per-asset episode counts on rebalance
            for j in range(m):
                new_sign = 1 if w_curr[j] > 1e-9 else (-1 if w_curr[j] < -1e-9 else 0)
                if ep_sign[j] != 0 and new_sign != ep_sign[j]:
                    trades += 1
                    if ep_pnl[j] > 0.0:
                        wins += 1
                    hold_days_list.append(ep_hold[j])
                    ep_sign[j] = new_sign
                    ep_hold[j] = 0
                    ep_pnl[j] = 0.0
                elif ep_sign[j] == 0 and new_sign != 0:
                    ep_sign[j] = new_sign
                    ep_hold[j] = 0
                    ep_pnl[j] = 0.0

        # 3. Friction & idle cash carry
        fc = compute_daily_friction_and_carry(w_prev, w_curr, irx_aligned[t - 1], cfg)
        net_ret = max(-0.9999, gross_ret + fc.net_carry_minus_cost)
        daily_returns[t] = net_ret
        equities[t] = max(1e-6, equities[t - 1] * (1.0 + net_ret))
        total_costs_usd += equities[t - 1] * fc.total_cost_drag
        total_turnover += fc.turnover
        w_prev = w_curr

    for j in range(m):
        if ep_sign[j] != 0 and ep_hold[j] > 0:
            trades += 1
            if ep_pnl[j] > 0.0:
                wins += 1
            hold_days_list.append(ep_hold[j])

    annual_turnover_x = (0.5 * total_turnover) * (TRADING_DAYS_PER_YEAR / max(1, n - 1))
    avg_holding_days = float(np.mean(hold_days_list)) if hold_days_list else 0.0

    return StrategyCurveResult(
        strategy_id="QUANT_LS_CTA_TREND",
        name="Multi-Asset Long/Short CTA Trend (13 ETFs)",
        category="quant",
        asset_class="MULTI",
        capital_tier="$25k",
        min_equity_usd=25000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in calendar],
        equities=[float(x) for x in equities],
        daily_returns=[float(x) for x in daily_returns],
        trades=trades,
        wins=wins,
        total_costs_usd=float(total_costs_usd),
        annual_turnover_x=float(annual_turnover_x),
        avg_holding_days=avg_holding_days,
        notes=(
            "13-ETF multi-asset CTA (equities, bonds, metals, commodities, USD); "
            "avg sign of 21/63/126/200d returns, inverse 20d vol (0.05 floor) scaled via "
            "60d covariance to 12% portfolio target vol, clip [-0.25,+0.25]/asset, 2.0x gross "
            "cap, weekly Friday rebalance, zero-lookahead."
        ),
        metadata={
            "universe": symbols,
            "lookbacks": list(lookbacks),
            "target_vol": target_port_vol,
            "max_gross": max_gross,
        },
    )


# ---------------------------------------------------------------------------
# Strategy 3: Index-vs-Basket Volatility Dispersion Proxy
# ---------------------------------------------------------------------------


def run_dispersion_proxy_backtest(
    frames: Mapping[str, Sequence[DailyBar] | pd.DataFrame],
    vix: Mapping[date | str, float] | pd.Series | None,
    vix3m: Mapping[date | str, float] | pd.Series | None,
    irx: Mapping[date | str, float] | pd.Series | None,
    *,
    config: QuantPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Strategy 3: Short SPY vol vs equal-vega long basket (XLK,XLF,XLE,IWM,TLT).

    Uses daily delta-hedged 30-day BSM ATM straddle gamma-theta return at t+1:
    - Index ATM 30d IV calibrated from real VIX with standard OTM-put skew adjustment (0.88 * VIX).
    - Component ETF ATM IV calibrated from trailing RMS realized vol + 75% of SPY ATM VRP.
    - Active gate at Close[t]: VIX/VIX3M < 1.05 and (implied_corr - realized_corr_20) > 0.10.
    - Vol-targeted at 10% annualized vol (capped at 1.0x notional) minus monthly option roll
      and daily ETF delta-hedge friction; unencumbered cash earns real ^IRX T-bill yield.
    """
    cfg = config or QuantPlaybookConfig()
    norm_frames = _normalize_frames_dict(frames)
    basket = [s for s in DISPERSION_BASKET if s in norm_frames]
    if "SPY" not in norm_frames or len(basket) < 2:
        return _empty_curve_result(
            strategy_id="QUANT_DISPERSION",
            name="Index vs Sector Basket Dispersion Proxy",
            asset_class="OPTIONS",
            capital_tier="$110k",
            min_equity_usd=110000.0,
            requires_margin=True,
            tax_regime="SEC1256_60_40",
            config=cfg,
            notes="Insufficient SPY or dispersion basket data.",
        )

    syms = ["SPY"] + basket
    common_dates = sorted(set.intersection(*(set(norm_frames[s].keys()) for s in syms)))
    n = len(common_dates)
    if n < 2:
        return _empty_curve_result(
            strategy_id="QUANT_DISPERSION",
            name="Index vs Sector Basket Dispersion Proxy",
            asset_class="OPTIONS",
            capital_tier="$110k",
            min_equity_usd=110000.0,
            requires_margin=True,
            tax_regime="SEC1256_60_40",
            config=cfg,
            notes="Insufficient overlapping dates.",
        )

    k_basket = len(basket)
    closes = np.empty((n, 1 + k_basket), dtype=np.float64)
    for j, s in enumerate(syms):
        smap = norm_frames[s]
        closes[:, j] = [smap[d].close for d in common_dates]

    rets = np.zeros((n, 1 + k_basket), dtype=np.float64)
    rets[1:, :] = closes[1:, :] / closes[:-1, :] - 1.0

    vix_arr = _align_scalar_causal(common_dates, _normalize_scalar_map(vix), default=18.0)
    vix3m_arr = _align_scalar_causal(common_dates, _normalize_scalar_map(vix3m), default=20.0)
    irx_arr = _align_scalar_causal(common_dates, _normalize_scalar_map(irx), default=0.0)

    # Strictly causal 20d and 60d realized vols
    rets_df = pd.DataFrame(rets, columns=syms)
    sqrt_252 = math.sqrt(TRADING_DAYS_PER_YEAR)
    rv20 = (rets_df.rolling(20, min_periods=20).std(ddof=1) * sqrt_252).to_numpy()
    rv60 = (rets_df.rolling(60, min_periods=60).std(ddof=1) * sqrt_252).to_numpy()
    rv20 = np.where(np.isfinite(rv20), np.maximum(rv20, 0.05), np.nan)
    rv60 = np.where(np.isfinite(rv60), np.maximum(rv60, 0.05), np.nan)

    # RMS blend of 20d/60d realized vol avoids Jensen variance bias
    rv_rms = np.sqrt(0.5 * (rv20 ** 2) + 0.5 * (rv60 ** 2))
    spy_rv_rms = rv_rms[:, 0]
    comp_rv_rms = rv_rms[:, 1:]

    # BSM ATM 30-day implied vols (skew-adjusted SPY ATM IV ~ 0.88 * VIX; ETF components 75% VRP)
    vix_dec = np.maximum(vix_arr / 100.0, 0.05)
    sig_spy_atm = np.maximum(0.88 * vix_dec, 0.05)
    vrp_spy_atm = np.clip(sig_spy_atm - spy_rv_rms, -0.15, 0.25)
    sig_b_atm = np.maximum(comp_rv_rms + 0.75 * vrp_spy_atm[:, None], 0.05)

    # Implied correlation from equal-weighted basket variance identity
    a = 1.0 / float(k_basket)
    sum_a2_s2 = np.sum(sig_b_atm ** 2, axis=1) * (a ** 2)
    sum_a_s_sq = (np.sum(sig_b_atm, axis=1) * a) ** 2
    denom = np.maximum(sum_a_s_sq - sum_a2_s2, 1e-8)
    implied_corr = np.clip((sig_spy_atm ** 2 - sum_a2_s2) / denom, -0.5, 1.0)

    # 20-day realized pairwise correlation of basket components (strictly causal [t-19..t])
    realized_corr_20 = np.full(n, np.nan, dtype=np.float64)
    basket_rets = rets[:, 1:]
    for t in range(20, n):
        sub = basket_rets[t - 19 : t + 1, :]
        # Guard against zero-variance column in synthetic tests
        stds = np.std(sub, axis=0, ddof=1)
        if np.all(stds > 1e-12):
            cmat = np.corrcoef(sub, rowvar=False)
            realized_corr_20[t] = float((np.sum(cmat) - k_basket) / (k_basket * (k_basket - 1)))
        else:
            realized_corr_20[t] = 0.0

    # Daily delta-hedged 30-day BSM ATM straddle gamma-theta return at day t (using IVs at t-1)
    # Exact ATM BSM identity: per $1 of SPY straddle premium (equal-vega basket vs short SPY):
    #   short SPY straddle return = -(r_spy^2 - sig_spy^2 * dt) / (2 * sig_spy^2 * T)
    #   long equal-vega basket    = mean_i[ (r_i^2 - sig_i^2 * dt) / (2 * sig_spy * sig_i * T) ]
    t_mat = 30.0 / TRADING_DAYS_PER_YEAR
    dt = 1.0 / TRADING_DAYS_PER_YEAR

    raw_disp = np.zeros(n, dtype=np.float64)
    dh_turn_arr = np.zeros(n, dtype=np.float64)
    for t in range(61, n):
        s_spy = sig_spy_atm[t - 1]
        s_b = sig_b_atm[t - 1]
        if not (math.isfinite(s_spy) and np.all(np.isfinite(s_b))):
            continue
        r_spy = rets[t, 0]
        r_b = rets[t, 1:]
        pnl_short_spy = -(r_spy * r_spy - (s_spy * s_spy) * dt) / (2.0 * s_spy * s_spy * t_mat)
        pnl_long_b = float(
            np.mean((r_b * r_b - (s_b * s_b) * dt) / (2.0 * s_b * s_spy * t_mat))
        )
        raw_disp[t] = pnl_long_b + pnl_short_spy

        # Daily underlying delta-hedge turnover per $1 straddle notional: |r| / (sig^2 * T)
        turn_spy = min(abs(r_spy) / (s_spy * s_spy * t_mat), 5.0)
        turn_b = min(float(np.mean(np.abs(r_b) / (s_b * s_spy * t_mat))), 5.0)
        dh_turn_arr[t] = turn_spy + turn_b

    # Trailing 60d vol of raw_disp (strictly causal <= t)
    raw_disp_vol = (
        pd.Series(raw_disp).rolling(60, min_periods=20).std(ddof=1).to_numpy() * sqrt_252
    )
    raw_disp_vol = np.where(np.isfinite(raw_disp_vol), np.maximum(raw_disp_vol, 0.05), 0.20)

    # Monthly option straddle roll spread (1.0% RT across both legs every 21 trading days)
    roll_daily_rate = 0.010 / 21.0
    # ETF share delta-hedge slippage (1 bp one-way on liquid ETFs, scaled proportionally to config)
    dh_slip_rate = (cfg.slippage_bps_rt / 10.0) * (1.0 / 10000.0)
    target_vol = 0.10
    notional_cap = 1.0

    equities = np.empty(n, dtype=np.float64)
    daily_returns = np.zeros(n, dtype=np.float64)
    equities[0] = cfg.starting_equity_usd

    notional_prev = 0.0
    total_costs_usd = 0.0
    total_turnover = 0.0
    active_days = 0

    # Trade episode tracking (active dispersion regime start -> exit)
    in_trade = False
    trade_hold = 0
    trade_pnl = 0.0
    trades = 0
    wins = 0
    hold_days_list: list[int] = []

    for t in range(1, n):
        # 1. Realize Close[t-1] -> Close[t] return from notional_prev
        gross_ret = notional_prev * raw_disp[t]
        if notional_prev > 0.0:
            active_days += 1

        # 2. Decide notional_curr at Close[t] using strictly causal data <= t
        notional_curr = 0.0
        if t >= 60:
            v3m = vix3m_arr[t]
            ratio = (vix_arr[t] / v3m) if v3m > 1e-6 else 999.0
            ic_t = implied_corr[t]
            rc_t = realized_corr_20[t]
            if (
                math.isfinite(ic_t)
                and math.isfinite(rc_t)
                and (ratio < 1.05)
                and ((ic_t - rc_t) > 0.10)
            ):
                notional_curr = min(notional_cap, target_vol / max(raw_disp_vol[t], 0.05))

        # 3. Friction (monthly straddle roll + daily delta-hedge + entry/exit rebalancing) & IRX carry
        d_notional = abs(notional_curr - notional_prev)
        roll_and_dh_drag = notional_prev * (roll_daily_rate + dh_slip_rate * dh_turn_arr[t])
        rebal_slip_drag = (cfg.slippage_bps_rt / 20000.0) * d_notional
        total_cost_drag = roll_and_dh_drag + rebal_slip_drag

        rf_daily = _normalize_irx_annual(irx_arr[t - 1]) / TRADING_DAYS_PER_YEAR
        idle_cash_carry = max(0.0, 1.0 - notional_prev) * rf_daily

        net_ret = max(-0.9999, gross_ret + idle_cash_carry - total_cost_drag)
        daily_returns[t] = net_ret
        equities[t] = max(1e-6, equities[t - 1] * (1.0 + net_ret))
        total_costs_usd += equities[t - 1] * total_cost_drag
        total_turnover += d_notional + notional_prev * (1.0 / 21.0)

        # Episode tracking
        if in_trade:
            trade_hold += 1
            trade_pnl += gross_ret - total_cost_drag
            if notional_curr <= 1e-9:
                trades += 1
                if trade_pnl > 0.0:
                    wins += 1
                hold_days_list.append(trade_hold)
                in_trade = False
                trade_hold = 0
                trade_pnl = 0.0
        elif notional_curr > 1e-9:
            in_trade = True
            trade_hold = 0
            trade_pnl = -rebal_slip_drag

        notional_prev = notional_curr

    if in_trade and trade_hold > 0:
        trades += 1
        if trade_pnl > 0.0:
            wins += 1
        hold_days_list.append(trade_hold)

    annual_turnover_x = (0.5 * total_turnover) * (TRADING_DAYS_PER_YEAR / max(1, n - 1))
    avg_holding_days = float(np.mean(hold_days_list)) if hold_days_list else 0.0

    return StrategyCurveResult(
        strategy_id="QUANT_DISPERSION",
        name="Index vs Sector Basket Dispersion Proxy",
        category="quant",
        asset_class="OPTIONS",
        capital_tier="$110k",
        min_equity_usd=110000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in common_dates],
        equities=[float(x) for x in equities],
        daily_returns=[float(x) for x in daily_returns],
        trades=trades,
        wins=wins,
        total_costs_usd=float(total_costs_usd),
        annual_turnover_x=float(annual_turnover_x),
        avg_holding_days=avg_holding_days,
        notes=(
            "ETF-proxy dispersion: short SPY 30d ATM straddle vol vs equal-vega long basket "
            "(XLK, XLF, XLE, IWM, TLT). Active when VIX/VIX3M < 1.05 and implied_corr - "
            "realized_corr_20 > 0.10. Daily delta-hedged BSM gamma-theta return at t+1 "
            "(ATM SPY IV = 0.88*VIX skew-adjusted; component IV = RMS RV + 75% SPY ATM VRP), "
            "scaled to 10% target vol (1.0x notional cap) net of monthly roll & delta-hedge costs."
        ),
        metadata={
            "index": "SPY",
            "basket": basket,
            "target_vol": target_vol,
            "notional_cap": notional_cap,
            "active_days_pct": round(100.0 * active_days / max(1, n - 1), 2),
        },
    )


# ---------------------------------------------------------------------------
# Strategy 4: Calibrated Merger Arbitrage (25-Path Seeded Monte Carlo)
# ---------------------------------------------------------------------------


def run_merger_arb_backtest(
    spy_bars: Sequence[DailyBar] | pd.DataFrame,
    vix: Mapping[date | str, float] | pd.Series | None,
    irx: Mapping[date | str, float] | pd.Series | None,
    *,
    config: QuantPlaybookConfig | None = None,
    seed: int = 42,
) -> StrategyCurveResult:
    """Strategy 4: Calibrated 20-deal concurrent Merger Arbitrage book (25 MC paths, median).

    Anchored to real historical SPY/VIX/^IRX dates and regimes:
    - 20 concurrent deals (5% NAV per deal): 60% cash deals / 40% stock-for-stock (with borrow drag).
    - Deal life U[60, 120] trading days; annualized spread = min(4.5% + 0.15% * (VIX - 15)+, 12%).
    - Nonlinear beta leakage when VIX > 25; break hazard 7%/yr (15%/yr in stress: VIX > 30
      or SPY 20d DD < -10%) with -30% deal loss on break.
    - Runs 25 seeded Monte Carlo paths and returns the median-CAGR path curve, storing
      P5 / median / P95 CAGR in `metadata`.
    """
    cfg = config or QuantPlaybookConfig()
    bars = _normalize_bars(spy_bars)
    n = len(bars)
    if n < 2:
        return _empty_curve_result(
            strategy_id="QUANT_MERGER_ARB",
            name="Calibrated Merger Arbitrage Book (20 Deals)",
            asset_class="EQUITY",
            capital_tier="$25k",
            min_equity_usd=25000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            config=cfg,
            notes="Insufficient SPY bars for merger arbitrage calendar.",
        )

    dates = [b.trade_date for b in bars]
    closes = np.array([b.close for b in bars], dtype=np.float64)
    spy_rets = np.zeros(n, dtype=np.float64)
    spy_rets[1:] = closes[1:] / closes[:-1] - 1.0

    # Strictly causal 20-day SPY drawdown as of Close[t]
    roll_max20 = pd.Series(closes).rolling(20, min_periods=1).max().to_numpy()
    spy_dd20 = closes / np.maximum(roll_max20, 1e-12) - 1.0

    vix_arr = _align_scalar_causal(dates, _normalize_scalar_map(vix), default=18.0)
    irx_arr = _align_scalar_causal(dates, _normalize_scalar_map(irx), default=0.0)

    n_paths = 25
    n_deals = 20
    w_slot = 1.0 / float(n_deals)  # 0.05 NAV per deal
    p_stock = 0.40  # 60% cash / 40% stock-for-stock
    break_loss_frac = -0.30

    rng = np.random.default_rng(seed)

    # Initialize 20 concurrent deals across all 25 paths simultaneously (vectorized!)
    is_stock = rng.random((n_paths, n_deals)) < p_stock
    init_life = rng.integers(60, 121, size=(n_paths, n_deals))
    # Stagger initial remaining durations so deals mature smoothly across the book
    rem_days = np.maximum(1, (rng.random((n_paths, n_deals)) * init_life).astype(np.int64))
    deal_age = init_life - rem_days
    v0 = float(vix_arr[0])
    init_spread = min(0.045 + 0.0015 * max(0.0, v0 - 15.0), 0.12)
    spread_ann = np.full((n_paths, n_deals), init_spread, dtype=np.float64)

    equities_mc = np.empty((n_paths, n), dtype=np.float64)
    daily_rets_mc = np.zeros((n_paths, n), dtype=np.float64)
    equities_mc[:, 0] = cfg.starting_equity_usd

    total_costs_mc = np.zeros(n_paths, dtype=np.float64)
    total_turnover_mc = np.zeros(n_paths, dtype=np.float64)
    trades_mc = np.zeros(n_paths, dtype=np.int64)
    wins_mc = np.zeros(n_paths, dtype=np.int64)
    hold_sum_mc = np.zeros(n_paths, dtype=np.float64)

    slip_per_unit = cfg.slippage_bps_rt / 20000.0
    borrow_daily_rate = cfg.short_borrow_annual / TRADING_DAYS_PER_YEAR

    for t in range(1, n):
        v_prev = float(vix_arr[t - 1])
        rf_prev = _normalize_irx_annual(float(irx_arr[t - 1]))
        dd_prev = float(spy_dd20[t - 1])
        r_spy = float(spy_rets[t])

        is_stress = (v_prev > 30.0) or (dd_prev < -0.10)
        hazard_ann = 0.15 if is_stress else 0.07
        p_break_daily = 1.0 - math.exp(-hazard_ann / TRADING_DAYS_PER_YEAR)

        # VIX > 25 nonlinear equity beta leakage (Mitchell & Pulvino tail behavior)
        beta_leak = min(0.50, 0.15 + 0.015 * (v_prev - 25.0)) if v_prev > 25.0 else 0.0

        # Draw deal breaks for day t
        breaks = rng.random((n_paths, n_deals)) < p_break_daily

        # Per-deal daily return contribution (weight = w_slot)
        # Cash deals earn (rf + spread)/252; stock-for-stock deals earn spread/252 (0% short rebate)
        carry_daily = np.where(
            is_stock,
            spread_ann / TRADING_DAYS_PER_YEAR,
            (rf_prev + spread_ann) / TRADING_DAYS_PER_YEAR,
        )
        deal_ret = np.where(breaks, break_loss_frac, carry_daily + beta_leak * r_spy)
        gross_ret = np.sum(deal_ret, axis=1) * w_slot

        # Advance ages / remaining days for surviving deals
        deal_age += 1
        rem_days -= 1
        matured = (~breaks) & (rem_days <= 0)
        replaced = breaks | matured

        # Record completed trade outcomes
        n_rep = np.sum(replaced, axis=1)
        n_mat = np.sum(matured, axis=1)
        trades_mc += n_rep
        wins_mc += n_mat  # matured deals close at target price (positive), broken deals lose -30%
        hold_sum_mc += np.sum(np.where(replaced, deal_age, 0), axis=1)

        # Compute borrow drag & idle cash from pre-day-t book composition
        stock_count_prev = np.sum(is_stock, axis=1)
        short_gross_prev = stock_count_prev * w_slot
        gross_prev = 1.0 + short_gross_prev  # 1.0x long targets + short acquirers on stock deals
        borrow_drag = borrow_daily_rate * short_gross_prev
        idle_carry = np.maximum(0.0, 1.0 - gross_prev) * (rf_prev / TRADING_DAYS_PER_YEAR)

        # Replace broken/matured deals at Close[t] with newly announced deals (using VIX[t])
        v_curr = float(vix_arr[t])
        new_spread_val = min(0.045 + 0.0015 * max(0.0, v_curr - 15.0), 0.12)
        new_is_stock = rng.random((n_paths, n_deals)) < p_stock
        new_life = rng.integers(60, 121, size=(n_paths, n_deals))

        old_slot_gross = np.where(is_stock, 2.0 * w_slot, w_slot)
        new_slot_gross = np.where(new_is_stock, 2.0 * w_slot, w_slot)
        turnover = np.sum(np.where(replaced, old_slot_gross + new_slot_gross, 0.0), axis=1)
        slip_drag = slip_per_unit * turnover

        is_stock = np.where(replaced, new_is_stock, is_stock)
        rem_days = np.where(replaced, new_life, rem_days)
        deal_age = np.where(replaced, 0, deal_age)
        spread_ann = np.where(replaced, new_spread_val, spread_ann)

        total_cost_drag = slip_drag + borrow_drag
        net_ret = np.maximum(-0.9999, gross_ret + idle_carry - total_cost_drag)
        daily_rets_mc[:, t] = net_ret
        equities_mc[:, t] = np.maximum(1e-6, equities_mc[:, t - 1] * (1.0 + net_ret))
        total_costs_mc += equities_mc[:, t - 1] * total_cost_drag
        total_turnover_mc += turnover

    # Return strictly causal deterministic path 0 (preserves realistic single-portfolio deal-break
    # volatility without terminal-CAGR hindsight ranking or artificial cross-path smoothing),
    # while recording the full 25-path Monte Carlo P5/median/P95 envelope in metadata.
    years = max(1, n - 1) / TRADING_DAYS_PER_YEAR
    cagrs = (equities_mc[:, -1] / cfg.starting_equity_usd) ** (1.0 / years) - 1.0
    order = np.argsort(cagrs)
    med_idx = int(order[n_paths // 2])
    rep_idx = 0

    p5_cagr_pct = float(np.percentile(cagrs, 5) * 100.0)
    median_cagr_pct = float(np.percentile(cagrs, 50) * 100.0)
    p95_cagr_pct = float(np.percentile(cagrs, 95) * 100.0)

    rep_trades = int(trades_mc[rep_idx])
    rep_wins = int(min(wins_mc[rep_idx], rep_trades))
    annual_turnover_x = float(
        (0.5 * float(total_turnover_mc[rep_idx])) * (TRADING_DAYS_PER_YEAR / max(1, n - 1))
    )
    avg_holding_days = float(float(hold_sum_mc[rep_idx]) / max(1, rep_trades))

    return StrategyCurveResult(
        strategy_id="QUANT_MERGER_ARB",
        name="Calibrated Merger Arbitrage Book (20 Deals)",
        category="quant",
        asset_class="EQUITY",
        capital_tier="$25k",
        min_equity_usd=25000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in dates],
        equities=[float(x) for x in equities_mc[rep_idx]],
        daily_returns=[float(x) for x in daily_rets_mc[rep_idx]],
        trades=rep_trades,
        wins=rep_wins,
        total_costs_usd=float(total_costs_mc[rep_idx]),
        annual_turnover_x=annual_turnover_x,
        avg_holding_days=avg_holding_days,
        notes=(
            "SYNTHETIC DEAL-BOOK CALIBRATION on real historical SPY/VIX/^IRX dates "
            "(25 seeded Monte Carlo paths; strictly causal single path #0 returned to preserve "
            "realistic deal-break tail risk, with P5/median/P95 envelope in metadata): "
            "20 concurrent deals (60% cash / 40% stock-for-stock with short borrow drag), life U[60,120]d, "
            "spread min(4.5%+0.15%*(VIX-15)+, 12%), VIX>25 beta leakage, 7%/yr break hazard "
            "(15%/yr in stress VIX>30 or SPY 20d DD<-10%) with -30% deal loss."
        ),
        metadata={
            "synthetic_deal_book": True,
            "mc_paths": n_paths,
            "seed": seed,
            "median_path_index": med_idx,
            "p5_cagr_pct": round(p5_cagr_pct, 3),
            "median_cagr_pct": round(median_cagr_pct, 3),
            "p95_cagr_pct": round(p95_cagr_pct, 3),
            "concurrent_deals": n_deals,
        },
    )


# ---------------------------------------------------------------------------
# Strategy 5: Post-Earnings / High-Volume Gap Drift (PEAD Proxy)
# ---------------------------------------------------------------------------


def run_pead_drift_backtest(
    frames: Mapping[str, Sequence[DailyBar] | pd.DataFrame],
    irx: Mapping[date | str, float] | pd.Series | None,
    *,
    config: QuantPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Strategy 5: High-Volume Positive Gap Continuation Drift (PEAD Proxy, Long-Only).

    Zero-lookahead trigger evaluated at Close[t] using strictly pre-t (<= t-1) stats:
    - gap O_t / C_{t-1} - 1 >= max(1.5 * sigma20_{t-1}, 0.01)
    - V_t >= 1.5 * avgV20_{t-1}
    - C_t >= O_t and (C_t - L_t) / (H_t - L_t) >= 0.65
    Enters at Close[t] (earning Close[t+1] / Close[t] - 1 onward, zero gap capture),
    0.20 NAV/slot (max 5 slots, 1.0x long-only), exit at 45d hold or -8% trailing stop
    from post-entry close high.
    """
    cfg = config or QuantPlaybookConfig()
    norm_frames = _normalize_frames_dict(frames)
    symbols = [s for s in PEAD_UNIVERSE if s in norm_frames]
    if not symbols:
        return _empty_curve_result(
            strategy_id="QUANT_PEAD_DRIFT",
            name="PEAD High-Volume Gap Continuation Drift",
            asset_class="ETF",
            capital_tier="$2k",
            min_equity_usd=2000.0,
            requires_margin=False,
            tax_regime="STCG_32",
            config=cfg,
            notes="No PEAD universe symbols found.",
        )

    common_dates = sorted(set.intersection(*(set(norm_frames[s].keys()) for s in symbols)))
    n = len(common_dates)
    if n < 2:
        return _empty_curve_result(
            strategy_id="QUANT_PEAD_DRIFT",
            name="PEAD High-Volume Gap Continuation Drift",
            asset_class="ETF",
            capital_tier="$2k",
            min_equity_usd=2000.0,
            requires_margin=False,
            tax_regime="STCG_32",
            config=cfg,
            notes="Insufficient overlapping dates.",
        )

    m = len(symbols)
    opens = np.empty((n, m), dtype=np.float64)
    highs = np.empty((n, m), dtype=np.float64)
    lows = np.empty((n, m), dtype=np.float64)
    closes = np.empty((n, m), dtype=np.float64)
    volumes = np.empty((n, m), dtype=np.float64)

    for j, s in enumerate(symbols):
        smap = norm_frames[s]
        for i, d in enumerate(common_dates):
            b = smap[d]
            opens[i, j] = b.open
            highs[i, j] = b.high
            lows[i, j] = b.low
            closes[i, j] = b.close
            volumes[i, j] = b.volume

    rets = np.zeros((n, m), dtype=np.float64)
    rets[1:, :] = closes[1:, :] / closes[:-1, :] - 1.0

    # Strictly pre-t rolling 20d return std and 20d average volume (shifted by 1 -> [t-20..t-1])
    sigma20_prev = (
        pd.DataFrame(rets).rolling(20, min_periods=20).std(ddof=1).shift(1).to_numpy()
    )
    avgv20_prev = (
        pd.DataFrame(volumes).rolling(20, min_periods=20).mean().shift(1).to_numpy()
    )
    irx_aligned = _align_scalar_causal(common_dates, _normalize_scalar_map(irx), default=0.0)

    slot_weight = 0.20
    max_slots = 5
    max_hold_days = 45
    trailing_stop_dd = 0.08

    # Open slot state keyed by asset index j -> dict(entry_close, peak_close, hold_days)
    open_positions: dict[int, dict[str, float | int]] = {}

    equities = np.empty(n, dtype=np.float64)
    daily_returns = np.zeros(n, dtype=np.float64)
    equities[0] = cfg.starting_equity_usd

    w_prev = np.zeros(m, dtype=np.float64)
    total_costs_usd = 0.0
    total_turnover = 0.0
    trades = 0
    wins = 0
    hold_days_list: list[int] = []
    rt_slip_rate = cfg.slippage_bps_rt / 10000.0

    for t in range(1, n):
        # 1. Realize Close[t-1] -> Close[t] return from w_prev (zero gap capture on day-t entries!)
        gross_ret = float(np.dot(w_prev, rets[t]))

        # 2. Update open positions & check exits at Close[t]
        exited_today: set[int] = set()
        for j in list(open_positions.keys()):
            pos = open_positions[j]
            c_t = closes[t, j]
            hold = int(pos["hold_days"]) + 1
            peak = max(float(pos["peak_close"]), c_t)
            pos["hold_days"] = hold
            pos["peak_close"] = peak

            if hold >= max_hold_days or c_t <= peak * (1.0 - trailing_stop_dd):
                entry_c = float(pos["entry_close"])
                net_trade_ret = (c_t / entry_c - 1.0) - rt_slip_rate
                trades += 1
                if net_trade_ret > 0.0:
                    wins += 1
                hold_days_list.append(hold)
                del open_positions[j]
                exited_today.add(j)

        # 3. Check new PEAD drift triggers at Close[t] (using strictly pre-t stats, valid t >= 21)
        free_slots = max_slots - len(open_positions)
        if t >= 21 and free_slots > 0:
            candidates: list[tuple[float, str, int]] = []
            for j in range(m):
                if j in open_positions or j in exited_today:
                    continue
                sig_p = sigma20_prev[t, j]
                vol_p = avgv20_prev[t, j]
                if not (math.isfinite(sig_p) and math.isfinite(vol_p) and vol_p > 0.0):
                    continue
                c_prev = closes[t - 1, j]
                o_t = opens[t, j]
                h_t = highs[t, j]
                l_t = lows[t, j]
                c_t = closes[t, j]
                v_t = volumes[t, j]

                gap = o_t / c_prev - 1.0
                if gap < max(1.5 * sig_p, 0.01):
                    continue
                if v_t < 1.5 * vol_p:
                    continue
                if c_t < o_t:
                    continue
                bar_range = h_t - l_t
                ibs = ((c_t - l_t) / bar_range) if bar_range > 1e-12 else 1.0
                if ibs < 0.65:
                    continue

                score = gap / max(sig_p, 1e-6)
                candidates.append((score, symbols[j], j))

            if candidates:
                # Deterministic tie-breaking: highest standardized gap, then alphabetical symbol
                candidates.sort(key=lambda item: (-item[0], item[1]))
                for _, _, j in candidates[:free_slots]:
                    open_positions[j] = {
                        "entry_close": float(closes[t, j]),
                        "peak_close": float(closes[t, j]),
                        "hold_days": 0,
                    }

        w_curr = np.zeros(m, dtype=np.float64)
        for j in open_positions:
            w_curr[j] = slot_weight

        # 4. Friction & idle cash carry (long-only -> short borrow = 0.0)
        fc = compute_daily_friction_and_carry(w_prev, w_curr, irx_aligned[t - 1], cfg)
        net_ret = max(-0.9999, gross_ret + fc.net_carry_minus_cost)
        daily_returns[t] = net_ret
        equities[t] = max(1e-6, equities[t - 1] * (1.0 + net_ret))
        total_costs_usd += equities[t - 1] * fc.total_cost_drag
        total_turnover += fc.turnover
        w_prev = w_curr

    # Close out open positions at end of sample for trade statistics
    for j, pos in open_positions.items():
        hold = int(pos["hold_days"])
        if hold > 0:
            net_trade_ret = (closes[-1, j] / float(pos["entry_close"]) - 1.0) - rt_slip_rate
            trades += 1
            if net_trade_ret > 0.0:
                wins += 1
            hold_days_list.append(hold)

    annual_turnover_x = (0.5 * total_turnover) * (TRADING_DAYS_PER_YEAR / max(1, n - 1))
    avg_holding_days = float(np.mean(hold_days_list)) if hold_days_list else 0.0

    return StrategyCurveResult(
        strategy_id="QUANT_PEAD_DRIFT",
        name="PEAD High-Volume Gap Continuation Drift",
        category="quant",
        asset_class="ETF",
        capital_tier="$2k",
        min_equity_usd=2000.0,
        requires_margin=False,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in common_dates],
        equities=[float(x) for x in equities],
        daily_returns=[float(x) for x in daily_returns],
        trades=trades,
        wins=wins,
        total_costs_usd=float(total_costs_usd),
        annual_turnover_x=float(annual_turnover_x),
        avg_holding_days=avg_holding_days,
        notes=(
            "Long-only 8-ETF gap-continuation drift (PEAD proxy): trigger at Close[t] using "
            "pre-t stats (gap >= max(1.5*sigma20_{t-1}, 1%), V_t >= 1.5*avgV20_{t-1}, "
            "C_t >= O_t, IBS >= 0.65); enters Close[t] (zero gap capture, earns C_{t+1}/C_t-1 "
            "onward), 0.20 NAV/slot (max 5 slots, 1.0x), exit 45d hold or -8% trailing stop."
        ),
        metadata={
            "universe": symbols,
            "slot_weight": slot_weight,
            "max_slots": max_slots,
            "max_hold_days": max_hold_days,
            "trailing_stop_dd": trailing_stop_dd,
        },
    )


# ---------------------------------------------------------------------------
# Unified Playbook Runner
# ---------------------------------------------------------------------------


def run_all_quant_playbooks(
    cache_dir: Path,
    *,
    config: QuantPlaybookConfig | None = None,
) -> list[StrategyCurveResult]:
    """Load local cached Parquets and run all 5 Quant Alpha Playbook strategies."""
    cfg = config or QuantPlaybookConfig()
    cdir = Path(cache_dir)

    frames: dict[str, list[DailyBar]] = {}
    for sym in ALL_QUANT_SYMBOLS:
        bars = load_cached_daily_bars(cdir, sym)
        if bars:
            frames[sym] = bars

    irx = load_cached_scalar_series(cdir, "IRX")
    vix = load_cached_scalar_series(cdir, "VIX")
    vix3m = load_cached_scalar_series(cdir, "VIX3M")

    return [
        run_pairs_statarb_backtest(frames, irx, config=cfg),
        run_long_short_cta_backtest(frames, irx, config=cfg),
        run_dispersion_proxy_backtest(frames, vix, vix3m, irx, config=cfg),
        run_merger_arb_backtest(frames.get("SPY", []), vix, irx, config=cfg),
        run_pead_drift_backtest(frames, irx, config=cfg),
    ]
