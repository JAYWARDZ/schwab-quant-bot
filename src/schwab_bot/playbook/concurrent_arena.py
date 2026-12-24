"""Concurrent Multi-Strategy Arena & Mission Gate Benchmark Evaluator.

Evaluates all 10 Playbook strategies (5 Options + 5 Quant) against standardized
Mission Gate benchmarks (`SPY_BH` and `CORE_BLEND` using real historical `^IRX`
T-bill yields on idle cash — never constant 4.5%), applies strict post-200-day
warmup alignment, tax-regime modeling with loss carryforward, Risk Actuary
grading (`A`–`F`), and concurrent capital-tier portfolio simulations across:
  1. `TIER_2K_STARTER` ($2,000 Cash T+1)
  2. `TIER_25K_MARGIN_IBKR` ($25,000 Reg-T Margin / IBKR)
  3. `TIER_110K_DMA_PM` ($110,000 Portfolio Margin / DMA)

Strictly Stage 1 backtest / Stage 2 research only — zero broker or HTTP execution imports.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import tempfile
from bisect import bisect_right
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from schwab_bot.engine.etf_swing import (
    DEFAULT_ETF_UNIVERSE,
    DailyBar,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
)
from schwab_bot.options.macro_wheel import (
    DEFAULT_MACRO_TREND_UNIVERSE,
    DailyMacroTrendConfig,
    compute_macro_trend_weights,
)
from schwab_bot.playbook.models import (
    PlaybookStrategyMetrics,
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)

_GRADE_ORDER: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4}
_TAX_RATES_ANNUAL: dict[str, float] = {
    "SEC1256_60_40": 0.252,
    "STCG_32": 0.32,
}


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else float(default)


def _r(val: float, ndigits: int = 2) -> float:
    out = round(_safe_float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _normalize_irx_map(irx_map: dict[date, float]) -> tuple[list[date], list[float]]:
    """Normalize `^IRX` yields to sorted `(dates, annual_decimal_rates)`.

    Handles both cached decimal yields (e.g. `0.0425` from `IRX_daily.parquet`)
    and percentage-point quotes (e.g. `4.25` from raw Yahoo `^IRX`).
    """
    cleaned: list[tuple[date, float]] = []
    for k, v in irx_map.items():
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        d = k if isinstance(k, date) else date.fromisoformat(str(k)[:10])
        cleaned.append((d, max(0.0, fv)))
    if not cleaned:
        return [], []
    cleaned.sort(key=lambda pair: pair[0])
    max_val = max(v for _, v in cleaned)
    scale = 0.01 if max_val > 0.25 else 1.0
    dates = [d for d, _ in cleaned]
    rates = [max(0.0, v * scale) for _, v in cleaned]
    return dates, rates


def _rf_daily_for_date(d: date, irx_dates: list[date], irx_rates: list[float]) -> float:
    """Lookup daily risk-free return `max(0, annual_rate) / 252` via backward fill."""
    if not irx_dates:
        return 0.0
    idx = bisect_right(irx_dates, d) - 1
    if idx < 0:
        idx = 0
    return max(0.0, irx_rates[idx]) / 252.0


def _splice_commodity_history(
    pdbc_bars: list[DailyBar],
    dbc_bars: list[DailyBar],
) -> list[DailyBar]:
    """Ratio-splice pre-2014 `DBC` history onto `PDBC` so 2007–2026 covers 2008 GFC seamlessly."""
    if not pdbc_bars:
        return list(dbc_bars)
    if not dbc_bars:
        return list(pdbc_bars)
    first_pdbc = pdbc_bars[0]
    dbc_by_date = {b.trade_date: b for b in dbc_bars}
    anchor_dbc = dbc_by_date.get(first_pdbc.trade_date)
    if anchor_dbc is None:
        earlier = [b for b in dbc_bars if b.trade_date <= first_pdbc.trade_date]
        if not earlier:
            return list(pdbc_bars)
        anchor_dbc = earlier[-1]
    if anchor_dbc.close <= 0.0 or first_pdbc.close <= 0.0:
        return list(pdbc_bars)

    ratio = first_pdbc.close / anchor_dbc.close
    prefix = [
        DailyBar(
            trade_date=b.trade_date,
            open=b.open * ratio,
            high=b.high * ratio,
            low=b.low * ratio,
            close=b.close * ratio,
            volume=b.volume,
        )
        for b in dbc_bars
        if b.trade_date < first_pdbc.trade_date
    ]
    return prefix + list(pdbc_bars)


def _run_track_a_vix_irx(
    daily_frames: dict[str, list[DailyBar]],
    *,
    vix_by_date: dict[date, float],
    vix3m_by_date: dict[date, float],
    irx_dates: list[date],
    irx_rates: list[float],
    starting_equity_usd: float,
    round_trip_cost_bps: float = 10.0,
) -> tuple[list[date], list[float], int, int, float, float]:
    """Run Track A VIX-filtered ETF Swing with real `^IRX` T-bill yield on SGOV cash."""
    cfg = EtfSwingConfig()
    engine = EtfSwingPortfolioEngine(cfg)
    active_syms = [s for s in cfg.universe if s in daily_frames and daily_frames[s]]
    if not active_syms:
        raise ValueError("Missing cached ETF bars for Track A universe")
    by_sym_date = {s: {b.trade_date: b for b in daily_frames[s]} for s in active_syms}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))
    if len(common_dates) < 205:
        raise ValueError(f"Track A requires >= 205 aligned trading days; got {len(common_dates)}")

    half_cost = (round_trip_cost_bps / 10_000.0) * 0.5
    eq = float(starting_equity_usd)
    prev_weights: dict[str, float] = {}
    equities: list[float] = []
    rebalances = 0
    rebalance_wins = 0
    last_rebal_eq = eq
    total_costs_usd = 0.0
    total_turnover = 0.0

    for idx, d in enumerate(common_dates):
        bars_today = {s: by_sym_date[s][d] for s in active_syms}
        rf_daily = _rf_daily_for_date(d, irx_dates, irx_rates)
        r_day = 0.0
        if idx > 0 and prev_weights:
            prev_d = common_dates[idx - 1]
            for sym, w in prev_weights.items():
                if sym == cfg.cash_park_symbol:
                    r_day += w * rf_daily
                elif sym in bars_today:
                    prev_c = by_sym_date[sym][prev_d].close
                    if prev_c > 0.0:
                        r_day += w * ((bars_today[sym].close / prev_c) - 1.0)
        elif idx > 0:
            r_day = rf_daily

        snap = engine.step(d, bars_today, equity=eq)
        weights = dict(snap.target_weights)

        if vix_by_date and vix3m_by_date:
            v = vix_by_date.get(d)
            v3 = vix3m_by_date.get(d)
            if v is not None and v3 is not None and v > v3:
                new_w: dict[str, float] = {}
                eq_w = 0.0
                for s, w in weights.items():
                    if s != cfg.cash_park_symbol:
                        new_w[s] = w * 0.5
                        eq_w += w * 0.5
                new_w[cfg.cash_park_symbol] = max(0.0, 1.0 - eq_w)
                weights = new_w

        if idx >= cfg.sma_days:
            etf_turnover = sum(
                abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0))
                for s in (set(weights) | set(prev_weights))
                if s != cfg.cash_park_symbol
            )
            if etf_turnover > 1e-6:
                cost_frac = etf_turnover * half_cost
                r_day -= cost_frac
                total_costs_usd += eq * cost_frac
                total_turnover += etf_turnover
                if rebalances > 0 and eq * (1.0 + r_day) > last_rebal_eq:
                    rebalance_wins += 1
                last_rebal_eq = eq * (1.0 + r_day)
                rebalances += 1

        eq = max(1.0, eq * (1.0 + r_day))
        equities.append(eq)
        prev_weights = weights

    return common_dates, equities, rebalances, rebalance_wins, total_costs_usd, total_turnover


def _run_macro_trend_irx(
    daily_frames: dict[str, list[DailyBar]],
    *,
    irx_dates: list[date],
    irx_rates: list[float],
    starting_equity_usd: float,
    round_trip_cost_bps: float = 10.0,
) -> tuple[list[date], list[float], int, int, float, float]:
    """Run Method #3a Macro Trend with real `^IRX` T-bill yield on idle cash."""
    cfg = DailyMacroTrendConfig(round_trip_cost_bps=round_trip_cost_bps)
    active = [s for s in cfg.universe if s in daily_frames and len(daily_frames[s]) >= 205]
    if not active:
        raise ValueError("Missing cached ETF bars for Method #3a Macro Trend universe")
    by_sym = {s: {b.trade_date: b.close for b in daily_frames[s]} for s in active}

    # Align to SPY calendar (or union of core symbols with full history) so late-inception
    # sleeves like UUP join dynamically once they have >= 201 daily bars.
    anchor_sym = "SPY" if "SPY" in by_sym else active[0]
    calendar_dates = sorted(by_sym[anchor_sym].keys())
    half_cost = (cfg.round_trip_cost_bps / 10_000.0) * 0.5

    eq = float(starting_equity_usd)
    equities: list[float] = []
    prev_w: dict[str, float] = {}
    hist: dict[str, list[float]] = {s: [] for s in active}
    prev_close: dict[str, float] = {}
    rebal_trades = 0
    rebal_wins = 0
    last_rebal_eq = eq
    total_costs_usd = 0.0
    total_turnover = 0.0

    for idx, d in enumerate(calendar_dates):
        rf_daily = _rf_daily_for_date(d, irx_dates, irx_rates)
        r_day = 0.0
        if idx > 0 and prev_w:
            used = 0.0
            for s, w in prev_w.items():
                cur_px = by_sym[s].get(d)
                prv_px = prev_close.get(s)
                if cur_px is not None and prv_px is not None and prv_px > 0.0:
                    r_day += w * ((cur_px / prv_px) - 1.0)
                    used += w
            r_day += max(0.0, 1.0 - used) * rf_daily
        elif idx > 0:
            r_day = rf_daily

        for s in active:
            px = by_sym[s].get(d)
            if px is not None and px > 0.0:
                hist[s].append(px)
                prev_close[s] = px

        new_w = dict(prev_w)
        if idx >= 200 and idx % max(1, cfg.rebalance_every_days) == 0:
            new_w = compute_macro_trend_weights(hist, cfg)
            turnover = sum(abs(new_w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in active)
            if turnover > 0.02:
                fee_frac = turnover * half_cost
                r_day -= fee_frac
                total_costs_usd += eq * fee_frac
                total_turnover += turnover
                n_changed = sum(1 for s in active if abs(new_w.get(s, 0.0) - prev_w.get(s, 0.0)) > 0.03)
                if n_changed > 0:
                    if rebal_trades > 0 and eq * (1.0 + r_day) > last_rebal_eq:
                        rebal_wins += min(n_changed, max(1, n_changed))
                    last_rebal_eq = eq * (1.0 + r_day)
                    rebal_trades += n_changed

        eq = max(1.0, eq * (1.0 + r_day))
        equities.append(eq)
        prev_w = new_w

    rebal_wins = min(rebal_wins, rebal_trades)
    return calendar_dates, equities, rebal_trades, rebal_wins, total_costs_usd, total_turnover


def build_standard_benchmarks(
    cache_dir: Path,
    *,
    starting_equity_usd: float = 25_000.0,
) -> tuple[StrategyCurveResult, StrategyCurveResult]:
    """Build standardized Mission Gate benchmarks: `SPY_BH` and `CORE_BLEND` (real `^IRX`)."""
    cdir = Path(cache_dir)
    spy_bars = load_cached_daily_bars(cdir, "SPY")
    if len(spy_bars) < 205:
        raise ValueError(f"Expected >= 205 cached SPY daily bars in {cdir}; got {len(spy_bars)}")

    irx_raw = load_cached_scalar_series(cdir, "IRX")
    irx_dates, irx_rates = _normalize_irx_map(irx_raw)
    vix_map = load_cached_scalar_series(cdir, "VIX")
    vix3m_map = load_cached_scalar_series(cdir, "VIX3M")

    # 1. SPY Buy-and-Hold
    spy_dates = [b.trade_date.isoformat() for b in spy_bars]
    spy_closes = [b.close for b in spy_bars]
    spy_rets = [0.0]
    spy_eqs = [float(starting_equity_usd)]
    for i in range(1, len(spy_closes)):
        r = (spy_closes[i] / spy_closes[i - 1]) - 1.0 if spy_closes[i - 1] > 0.0 else 0.0
        spy_rets.append(r)
        spy_eqs.append(max(1.0, spy_eqs[-1] * (1.0 + r)))

    spy_curve = StrategyCurveResult(
        strategy_id="SPY_BH",
        name="SPY Buy-and-Hold (Benchmark)",
        category="benchmark",
        asset_class="ETF",
        capital_tier="$2k",
        min_equity_usd=2000.0,
        requires_margin=False,
        tax_regime="LTCG_15",
        dates=spy_dates,
        equities=spy_eqs,
        daily_returns=spy_rets,
        trades=1,
        wins=1 if spy_eqs[-1] > spy_eqs[0] else 0,
        total_costs_usd=0.0,
        annual_turnover_x=0.0,
        avg_holding_days=float(len(spy_bars)),
        notes="100% SPY Buy-and-Hold ($0 Schwab commission, 15% LTCG on exit)",
    )

    # 2. Core Blend: 50% Track A (VIX/VIX3M filtered) + 50% Method #3a Macro Trend (Real ^IRX)
    needed_syms = sorted(set(DEFAULT_ETF_UNIVERSE) | set(DEFAULT_MACRO_TREND_UNIVERSE) | {"DBC"})
    frames: dict[str, list[DailyBar]] = {}
    for sym in needed_syms:
        bars = load_cached_daily_bars(cdir, sym)
        if bars:
            frames[sym] = bars

    if "PDBC" in frames or "DBC" in frames:
        frames["PDBC"] = _splice_commodity_history(frames.get("PDBC", []), frames.get("DBC", []))

    d_a, eq_a, tr_a, win_a, cost_a, turn_a = _run_track_a_vix_irx(
        frames,
        vix_by_date=vix_map,
        vix3m_by_date=vix3m_map,
        irx_dates=irx_dates,
        irx_rates=irx_rates,
        starting_equity_usd=starting_equity_usd,
    )
    d_3a, eq_3a, tr_3a, win_3a, cost_3a, turn_3a = _run_macro_trend_irx(
        frames,
        irx_dates=irx_dates,
        irx_rates=irx_rates,
        starting_equity_usd=starting_equity_usd,
    )

    map_a = dict(zip(d_a, eq_a))
    map_3a = dict(zip(d_3a, eq_3a))
    common_d = sorted(set(map_a) & set(map_3a))
    if len(common_d) < 205:
        raise ValueError(f"CORE_BLEND aligned dates < 205: {len(common_d)}")

    eq_b = float(starting_equity_usd)
    core_eqs = [eq_b]
    core_rets = [0.0]
    for i in range(1, len(common_d)):
        dp, dc = common_d[i - 1], common_d[i]
        ra = (map_a[dc] / map_a[dp]) - 1.0 if map_a[dp] > 0.0 else 0.0
        r3 = (map_3a[dc] / map_3a[dp]) - 1.0 if map_3a[dp] > 0.0 else 0.0
        r_b = 0.5 * ra + 0.5 * r3
        eq_b = max(1.0, eq_b * (1.0 + r_b))
        core_rets.append(r_b)
        core_eqs.append(eq_b)

    years = max(1.0 / 252.0, (len(common_d) - 1) / 252.0)
    total_trades = tr_a + tr_3a
    total_wins = min(total_trades, win_a + win_3a)
    blended_costs = 0.5 * cost_a + 0.5 * cost_3a
    blended_turn_annual = (0.5 * turn_a + 0.5 * turn_3a) / years

    core_curve = StrategyCurveResult(
        strategy_id="CORE_BLEND",
        name="Core Blend: 50% Track A(VIX) + 50% Method #3a Macro (Real ^IRX)",
        category="benchmark",
        asset_class="ETF",
        capital_tier="$2k",
        min_equity_usd=2000.0,
        requires_margin=False,
        tax_regime="STCG_32",
        dates=[d.isoformat() for d in common_d],
        equities=core_eqs,
        daily_returns=core_rets,
        trades=total_trades,
        wins=total_wins,
        total_costs_usd=blended_costs,
        annual_turnover_x=blended_turn_annual,
        avg_holding_days=10.0,
        notes="Zero-leverage 50/50 Track A(VIX) + Method #3a Macro Trend with real ^IRX T-bill cash yield (10 bps RT slippage)",
    )

    return spy_curve, core_curve


def _pearson_corr(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 10:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    cov = 0.0
    vx = 0.0
    vy = 0.0
    for i in range(n):
        dx = xs[i] - mx
        dy = ys[i] - my
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    denom = math.sqrt(vx * vy)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def _compute_after_tax_cagr_pct(
    dates: list[date],
    rets: list[float],
    *,
    start_eq: float,
    end_eq: float,
    years: float,
    tax_regime: str,
) -> float:
    """Compute after-tax CAGR with year-end realized tax and loss carryforward."""
    if start_eq <= 0.0 or end_eq <= 0.0 or years <= 0.0:
        return -100.0

    if tax_regime == "LTCG_15":
        gain = end_eq - start_eq
        at_end = start_eq + gain * (1.0 - 0.15) if gain > 0.0 else end_eq
        if at_end <= 0.0:
            return -100.0
        return (((at_end / start_eq) ** (1.0 / years)) - 1.0) * 100.0

    tax_rate = _TAX_RATES_ANNUAL.get(tax_regime, 0.32)
    by_year: dict[int, float] = {}
    # `rets` aligns with `dates[1:]`
    for d, r in zip(dates[1:], rets):
        by_year[d.year] = by_year.get(d.year, 1.0) * (1.0 + r)

    eq_at = float(start_eq)
    loss_cf = 0.0
    for yr in sorted(by_year):
        pre_tax_end = eq_at * by_year[yr]
        yr_gain = pre_tax_end - eq_at
        if yr_gain > 0.0:
            offset = min(yr_gain, loss_cf)
            loss_cf -= offset
            taxable = yr_gain - offset
            eq_at = pre_tax_end - taxable * tax_rate
        else:
            loss_cf += -yr_gain
            eq_at = pre_tax_end
        if eq_at <= 0.0:
            return -100.0

    return (((eq_at / start_eq) ** (1.0 / years)) - 1.0) * 100.0


def _aligned_benchmark_stats(
    curve_dates: list[str],
    bench_returns: dict[str, float],
    irx_dates: list[date],
    irx_rates: list[float],
) -> tuple[float | None, float | None]:
    """Compute `(cagr_pct, excess_sharpe)` of `bench_returns` on overlapping dates."""
    if not bench_returns:
        return None, None
    ov_dates = [d for d in curve_dates if d in bench_returns]
    if len(ov_dates) < 10:
        return None, None
    growth = 1.0
    ex_rets: list[float] = []
    for ds in ov_dates:
        r = _safe_float(bench_returns[ds])
        growth *= max(1e-9, 1.0 + r)
        rf = _rf_daily_for_date(date.fromisoformat(ds), irx_dates, irx_rates)
        ex_rets.append(r - rf)
    yrs = max(1.0 / 252.0, len(ov_dates) / 252.0)
    cagr_pct = ((growth ** (1.0 / yrs)) - 1.0) * 100.0 if growth > 0.0 else -100.0
    mean_ex = sum(ex_rets) / len(ex_rets)
    var_ex = sum((x - mean_ex) ** 2 for x in ex_rets) / max(1, len(ex_rets) - 1)
    sharpe = (mean_ex / math.sqrt(var_ex)) * math.sqrt(252.0) if var_ex > 1e-12 else 0.0
    return cagr_pct, sharpe


def evaluate_strategy_curve(
    curve: StrategyCurveResult,
    *,
    irx_map: dict[date, float],
    spy_returns: dict[str, float],
    core_returns: dict[str, float],
    core_excess_sharpe: float,
    warmup_days: int = 200,
) -> PlaybookStrategyMetrics:
    """Evaluate a `StrategyCurveResult` under the strict Mission Gate & Risk Actuary rubric."""
    if len(curve.dates) < 2 or len(curve.equities) != len(curve.dates):
        raise ValueError(f"Invalid curve for {curve.strategy_id}: need >= 2 aligned dates/equities")

    trim = warmup_days if (warmup_days > 0 and len(curve.dates) > warmup_days + 2) else 0
    str_dates = curve.dates[trim:]
    equities = [max(1e-6, _safe_float(e, 1.0)) for e in curve.equities[trim:]]
    parsed_dates = [date.fromisoformat(s[:10]) for s in str_dates]
    irx_dates, irx_rates = _normalize_irx_map(irx_map)

    n = len(equities)
    start_eq = equities[0]
    end_eq = equities[-1]
    years = max(1.0 / 252.0, (n - 1) / 252.0)

    rets: list[float] = []
    rf_series: list[float] = []
    ex_rets: list[float] = []
    ret_map: dict[str, float] = {}
    peak = start_eq
    max_dd = 0.0
    rf_growth = 1.0

    for i in range(n):
        eq = equities[i]
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak if peak > 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd
        if i > 0:
            r = (eq / equities[i - 1]) - 1.0 if equities[i - 1] > 0.0 else 0.0
            rf_t = _rf_daily_for_date(parsed_dates[i], irx_dates, irx_rates)
            rets.append(r)
            rf_series.append(rf_t)
            ex_rets.append(r - rf_t)
            ret_map[str_dates[i]] = r
            rf_growth *= 1.0 + rf_t

    cagr_pct = (((end_eq / start_eq) ** (1.0 / years)) - 1.0) * 100.0 if (start_eq > 0 and end_eq > 0) else -100.0
    rf_cagr_pct = ((rf_growth ** (1.0 / years)) - 1.0) * 100.0
    excess_cagr_pct = cagr_pct - rf_cagr_pct
    max_dd_pct = max_dd * 100.0

    mean_ex = sum(ex_rets) / len(ex_rets) if ex_rets else 0.0
    var_ex = (
        sum((x - mean_ex) ** 2 for x in ex_rets) / max(1, len(ex_rets) - 1)
        if len(ex_rets) > 1
        else 0.0
    )
    excess_sharpe = (mean_ex / math.sqrt(var_ex)) * math.sqrt(252.0) if var_ex > 1e-12 else 0.0

    downside_var = sum(min(0.0, x) ** 2 for x in ex_rets) / max(1, len(ex_rets)) if ex_rets else 0.0
    if downside_var > 1e-12:
        sortino_ratio = (mean_ex / math.sqrt(downside_var)) * math.sqrt(252.0)
    else:
        sortino_ratio = 10.0 if mean_ex > 0.0 else 0.0

    calmar_ratio = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else 0.0

    after_tax_cagr_pct = _compute_after_tax_cagr_pct(
        parsed_dates,
        rets,
        start_eq=start_eq,
        end_eq=end_eq,
        years=years,
        tax_regime=curve.tax_regime,
    )

    def _window_ret(y0: int, m0: int, d0: int, y1: int, m1: int, d1: int) -> float | None:
        lo, hi = date(y0, m0, d0), date(y1, m1, d1)
        sub = [eq for dt, eq in zip(parsed_dates, equities) if lo <= dt <= hi]
        if len(sub) < 5 or sub[0] <= 0.0:
            return None
        return round(((sub[-1] / sub[0]) - 1.0) * 100.0, 2)

    def _window_cagr(y0: int, m0: int, d0: int) -> float | None:
        lo = date(y0, m0, d0)
        sub = [eq for dt, eq in zip(parsed_dates, equities) if dt >= lo]
        if len(sub) < 60 or sub[0] <= 0.0 or sub[-1] <= 0.0:
            return None
        yrs = (len(sub) - 1) / 252.0
        return round((((sub[-1] / sub[0]) ** (1.0 / yrs)) - 1.0) * 100.0, 2)

    # Correlations vs SPY_BH and CORE_BLEND on post-warmup overlapping dates
    spy_ov = [d for d in str_dates[1:] if d in spy_returns]
    corr_spy = _pearson_corr([ret_map[d] for d in spy_ov], [spy_returns[d] for d in spy_ov])
    core_ov = [d for d in str_dates[1:] if d in core_returns]
    corr_core = _pearson_corr([ret_map[d] for d in core_ov], [core_returns[d] for d in core_ov])

    spy_cagr, spy_sharpe = _aligned_benchmark_stats(str_dates[1:], spy_returns, irx_dates, irx_rates)
    core_cagr, core_sharpe_calc = _aligned_benchmark_stats(str_dates[1:], core_returns, irx_dates, irx_rates)
    ref_core_sharpe = (
        float(core_excess_sharpe)
        if math.isfinite(core_excess_sharpe) and (core_excess_sharpe != 0.0 or core_sharpe_calc is None)
        else (core_sharpe_calc if core_sharpe_calc is not None else 0.0)
    )

    delta_cagr_spy = (cagr_pct - spy_cagr) if spy_cagr is not None else 0.0
    delta_sharpe_spy = (excess_sharpe - spy_sharpe) if spy_sharpe is not None else 0.0
    delta_cagr_core = (cagr_pct - core_cagr) if core_cagr is not None else 0.0
    delta_sharpe_core = excess_sharpe - ref_core_sharpe

    # Deterministic Risk Actuary Mission Gate Grade (A-F)
    hard_kill = (
        excess_cagr_pct <= 0.0
        or excess_sharpe < 0.25
        or max_dd_pct > 40.0
        or after_tax_cagr_pct <= (rf_cagr_pct * 0.68)
    )
    if hard_kill:
        grade = "F"
    elif (
        (excess_sharpe >= 0.85 and calmar_ratio >= 0.70 and max_dd_pct <= 20.0)
        or (corr_core <= 0.40 and excess_sharpe >= 0.70)
    ):
        grade = "A"
    elif excess_sharpe >= 0.60 and calmar_ratio >= 0.45 and max_dd_pct <= 28.0:
        grade = "B"
    elif excess_sharpe >= 0.40 and calmar_ratio >= 0.30 and max_dd_pct <= 35.0:
        grade = "C"
    else:
        grade = "D"

    # Deterministic Mission Gate Verdict
    notes_parts = [curve.notes] if curve.notes else []
    if curve.category == "benchmark":
        verdict = "BENCHMARK"
    elif (
        curve.category in {"options", "quant"}
        and corr_core > 0.85
        and excess_sharpe <= ref_core_sharpe
    ):
        verdict = "KILL"
        notes_parts.append(
            f"Redundant vs CORE_BLEND (corr={corr_core:.2f} > 0.85, ex_sharpe={excess_sharpe:.2f} <= {ref_core_sharpe:.2f})"
        )
    elif grade in {"A", "B"} and curve.min_equity_usd <= 25_000.0:
        verdict = "DEPLOY_NOW"
    elif grade in {"A", "B"} and curve.min_equity_usd > 25_000.0:
        verdict = "POST_DMA_HOLD"
    elif grade == "C" and (corr_core < 0.55 or curve.category == "concurrent_portfolio"):
        verdict = "PAPER_LAB"
    else:
        verdict = "KILL"

    win_rate_pct = (curve.wins / curve.trades * 100.0) if curve.trades > 0 else 0.0

    return PlaybookStrategyMetrics(
        strategy_id=curve.strategy_id,
        name=curve.name,
        category=curve.category,
        asset_class=curve.asset_class,
        start_date=str_dates[0],
        end_date=str_dates[-1],
        trading_days=n,
        starting_equity_usd=_r(start_eq, 2),
        ending_equity_usd=_r(end_eq, 2),
        cagr_pct=_r(cagr_pct, 2),
        rf_cagr_pct=_r(rf_cagr_pct, 2),
        excess_cagr_pct=_r(excess_cagr_pct, 2),
        excess_sharpe=_r(excess_sharpe, 2),
        sortino_ratio=_r(sortino_ratio, 2),
        calmar_ratio=_r(calmar_ratio, 2),
        max_drawdown_pct=_r(max_dd_pct, 2),
        trades=int(curve.trades),
        annual_turnover_x=_r(curve.annual_turnover_x, 2),
        win_rate_pct=_r(win_rate_pct, 2),
        total_costs_usd=_r(curve.total_costs_usd, 2),
        tax_regime=curve.tax_regime,
        after_tax_cagr_pct=_r(after_tax_cagr_pct, 2),
        ret_2008_gfc_pct=_window_ret(2008, 1, 1, 2008, 12, 31),
        ret_2020_covid_pct=_window_ret(2020, 2, 1, 2020, 4, 30),
        ret_2022_bear_pct=_window_ret(2022, 1, 1, 2022, 12, 31),
        ret_2023_2026_cagr_pct=_window_cagr(2023, 1, 1),
        corr_spy=_r(corr_spy, 3),
        corr_core_blend=_r(corr_core, 3),
        min_capital_tier_usd=int(round(curve.min_equity_usd)),
        requires_margin=bool(curve.requires_margin),
        grade=grade,
        mission_verdict=verdict,
        delta_cagr_vs_spy_pct=_r(delta_cagr_spy, 2),
        delta_sharpe_vs_spy=_r(delta_sharpe_spy, 2),
        delta_cagr_vs_core_pct=_r(delta_cagr_core, 2),
        delta_sharpe_vs_core=_r(delta_sharpe_core, 2),
        notes=" | ".join(notes_parts),
    )


def _project_capped_weights(
    raw_weights: dict[str, float],
    *,
    min_w: float = 0.10,
    max_w: float = 0.40,
) -> dict[str, float]:
    """Project positive weights onto the simplex with box constraints `[min_w, max_w]`."""
    keys = list(raw_weights.keys())
    k = len(keys)
    if k == 0:
        return {}
    if k == 1:
        return {keys[0]: 1.0}
    if k == 2:
        return {keys[0]: 0.5, keys[1]: 0.5}

    eff_min = min(min_w, 1.0 / k)
    eff_max = max(max_w, 1.0 / k)

    pos = {s: max(1e-9, float(raw_weights[s])) for s in keys}
    min_raw = min(pos.values())
    lo = 0.0
    hi = eff_max / min_raw

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        s_val = sum(min(eff_max, max(eff_min, pos[s] * mid)) for s in keys)
        if s_val < 1.0:
            lo = mid
        else:
            hi = mid

    c_star = 0.5 * (lo + hi)
    w = {s: min(eff_max, max(eff_min, pos[s] * c_star)) for s in keys}
    tot = sum(w.values())
    return {s: w[s] / tot for s in keys}


def _compute_inv_vol_weights(
    sleeve_ids: list[str],
    ret_history: dict[str, list[float]],
    lookback: int = 63,
) -> dict[str, float]:
    """Compute trailing realized inverse-volatility weights capped at `[10%, 40%]`."""
    if len(sleeve_ids) <= 2:
        eq_w = 1.0 / max(1, len(sleeve_ids))
        return {s: eq_w for s in sleeve_ids}

    inv_vols: dict[str, float] = {}
    for sid in sleeve_ids:
        hist = ret_history.get(sid, [])[-lookback:]
        if len(hist) < 15:
            inv_vols[sid] = 1.0
            continue
        mean_r = sum(hist) / len(hist)
        var_r = sum((r - mean_r) ** 2 for r in hist) / max(1, len(hist) - 1)
        ann_vol = max(0.03, math.sqrt(var_r) * math.sqrt(252.0))
        inv_vols[sid] = 1.0 / ann_vol
    return _project_capped_weights(inv_vols, min_w=0.10, max_w=0.40)


def _extract_post_warmup_returns(curve: StrategyCurveResult, warmup_days: int = 200) -> dict[str, float]:
    trim = warmup_days if (warmup_days > 0 and len(curve.dates) > warmup_days + 2) else 0
    ds = curve.dates[trim:]
    eqs = curve.equities[trim:]
    out: dict[str, float] = {}
    for i in range(1, len(ds)):
        prev_e = float(eqs[i - 1])
        cur_e = float(eqs[i])
        out[ds[i]] = ((cur_e / prev_e) - 1.0) if prev_e > 0.0 else 0.0
    return out


def simulate_concurrent_tier_portfolios(
    curves: list[StrategyCurveResult],
    metrics_by_id: dict[str, PlaybookStrategyMetrics],
    *,
    irx_map: dict[date, float],
    spy_returns: dict[str, float],
    core_returns: dict[str, float],
    core_excess_sharpe: float,
    warmup_days: int = 200,
    rebalance_cost_bps: float = 10.0,
) -> list[dict[str, Any]]:
    """Simulate 3 concurrent multi-strategy capital-tier portfolios (monthly rebalanced)."""
    by_id = {c.strategy_id: c for c in curves}
    core_curve = by_id.get("CORE_BLEND")
    if core_curve is None:
        raise ValueError("simulate_concurrent_tier_portfolios requires CORE_BLEND in `curves`")

    spy_metrics = metrics_by_id.get("SPY_BH")
    core_metrics = metrics_by_id.get("CORE_BLEND")

    tier_specs = [
        {
            "tier_id": "TIER_2K_STARTER",
            "name": "Tier 1: $2k Starter (Cash T+1)",
            "capital_tier": "$2k",
            "starting_equity_usd": 2_000.0,
            "account_type": "Cash T+1 (Schwab)",
            "requires_margin": False,
            "max_min_equity": 2_000.0,
            "allow_margin_sleeves": False,
        },
        {
            "tier_id": "TIER_25K_MARGIN_IBKR",
            "name": "Tier 2: $25k Reg-T Margin / IBKR",
            "capital_tier": "$25k",
            "starting_equity_usd": 25_000.0,
            "account_type": "Reg-T Margin / IBKR",
            "requires_margin": True,
            "max_min_equity": 25_000.0,
            "allow_margin_sleeves": True,
        },
        {
            "tier_id": "TIER_110K_DMA_PM",
            "name": "Tier 3: $110k Portfolio Margin / DMA",
            "capital_tier": "$110k",
            "starting_equity_usd": 110_000.0,
            "account_type": "Portfolio Margin / DMA",
            "requires_margin": True,
            "max_min_equity": float("inf"),
            "allow_margin_sleeves": True,
        },
    ]

    half_cost = (rebalance_cost_bps / 10_000.0) * 0.5
    results: list[dict[str, Any]] = []

    for spec in tier_specs:
        eligible: list[StrategyCurveResult] = []
        for c in curves:
            if c.category not in {"options", "quant", "predma"}:
                continue
            if c.strategy_id not in metrics_by_id:
                continue
            if not spec["allow_margin_sleeves"] and c.requires_margin:
                continue
            if c.min_equity_usd > spec["max_min_equity"]:
                continue
            eligible.append(c)

        passing = [
            c
            for c in eligible
            if metrics_by_id[c.strategy_id].grade in {"A", "B"}
            and metrics_by_id[c.strategy_id].mission_verdict != "KILL"
        ]
        # Sort deterministically by grade then descending excess Sharpe
        passing.sort(
            key=lambda c: (
                _GRADE_ORDER.get(metrics_by_id[c.strategy_id].grade, 9),
                -metrics_by_id[c.strategy_id].excess_sharpe,
                c.strategy_id,
            )
        )

        fallback_used = False
        if not passing:
            grade_c = [
                c
                for c in eligible
                if metrics_by_id[c.strategy_id].grade == "C"
                and metrics_by_id[c.strategy_id].mission_verdict != "KILL"
            ]
            if not grade_c:
                grade_c = [c for c in eligible if metrics_by_id[c.strategy_id].grade == "C"]
            if grade_c:
                # Best diversifier: lowest correlation to CORE_BLEND, tie-break highest excess Sharpe
                grade_c.sort(
                    key=lambda c: (
                        metrics_by_id[c.strategy_id].corr_core_blend,
                        -metrics_by_id[c.strategy_id].excess_sharpe,
                        c.strategy_id,
                    )
                )
                passing = [grade_c[0]]
                fallback_used = True

        selected_curves = [core_curve, *passing]
        selected_ids = [c.strategy_id for c in selected_curves]

        # Build daily return maps on full date intersection across selected sleeves
        eq_maps = {
            c.strategy_id: dict(zip(c.dates, c.equities))
            for c in selected_curves
        }
        common_dates = sorted(set.intersection(*(set(m.keys()) for m in eq_maps.values())))
        if len(common_dates) < 2:
            common_dates = list(core_curve.dates)
            selected_curves = [core_curve]
            selected_ids = [core_curve.strategy_id]
            eq_maps = {core_curve.strategy_id: dict(zip(core_curve.dates, core_curve.equities))}

        # Initialize equal weights until trailing volatility history builds
        init_w = {sid: 1.0 / len(selected_ids) for sid in selected_ids}
        cur_w = dict(init_w)
        latest_target_w = dict(init_w)
        weight_samples: list[dict[str, float]] = [dict(init_w)]
        ret_hist: dict[str, list[float]] = {sid: [] for sid in selected_ids}

        eq = float(spec["starting_equity_usd"])
        port_eqs = [eq]
        port_rets = [0.0]
        rebal_trades = 0
        rebal_wins = 0
        last_rebal_eq = eq
        total_costs_usd = 0.0
        total_turnover = 0.0

        prev_ym = common_dates[0][:7]
        for i in range(1, len(common_dates)):
            dp, dc = common_dates[i - 1], common_dates[i]
            day_sleeve_rets: dict[str, float] = {}
            r_port = 0.0
            for sid in selected_ids:
                ep = float(eq_maps[sid][dp])
                ec = float(eq_maps[sid][dc])
                rs = ((ec / ep) - 1.0) if ep > 0.0 else 0.0
                day_sleeve_rets[sid] = rs
                ret_hist[sid].append(rs)
                r_port += cur_w[sid] * rs

            # Drift weights after today's returns
            drifted: dict[str, float] = {}
            tot_drifted = 0.0
            for sid in selected_ids:
                val = max(0.0, cur_w[sid] * (1.0 + day_sleeve_rets[sid]))
                drifted[sid] = val
                tot_drifted += val
            if tot_drifted > 1e-12:
                cur_w = {sid: drifted[sid] / tot_drifted for sid in selected_ids}

            # Monthly rebalance on first trading day of each new calendar month
            cur_ym = dc[:7]
            if cur_ym != prev_ym and len(selected_ids) > 1:
                tgt_w = _compute_inv_vol_weights(selected_ids, ret_hist, lookback=63)
                turnover = sum(abs(tgt_w[sid] - cur_w[sid]) for sid in selected_ids)
                if turnover > 1e-6:
                    slip = turnover * half_cost
                    r_port -= slip
                    total_costs_usd += eq * slip
                    total_turnover += turnover
                    if rebal_trades > 0 and eq * (1.0 + r_port) > last_rebal_eq:
                        rebal_wins += 1
                    last_rebal_eq = eq * (1.0 + r_port)
                    rebal_trades += 1
                cur_w = dict(tgt_w)
                latest_target_w = dict(tgt_w)
                weight_samples.append(dict(tgt_w))
            prev_ym = cur_ym

            eq = max(1.0, eq * (1.0 + r_port))
            port_rets.append(r_port)
            port_eqs.append(eq)

        years = max(1.0 / 252.0, (len(common_dates) - 1) / 252.0)
        avg_weights = {
            sid: round(sum(sample[sid] for sample in weight_samples) / len(weight_samples), 4)
            for sid in selected_ids
        }
        latest_weights = {sid: round(latest_target_w[sid], 4) for sid in selected_ids}

        tier_curve = StrategyCurveResult(
            strategy_id=spec["tier_id"],
            name=spec["name"],
            category="concurrent_portfolio",
            asset_class="MULTI",
            capital_tier=spec["capital_tier"],
            min_equity_usd=float(spec["starting_equity_usd"]),
            requires_margin=bool(spec["requires_margin"]),
            tax_regime="STCG_32",
            dates=common_dates,
            equities=port_eqs,
            daily_returns=port_rets,
            trades=rebal_trades,
            wins=min(rebal_wins, rebal_trades),
            total_costs_usd=total_costs_usd,
            annual_turnover_x=total_turnover / years,
            avg_holding_days=21.0,
            notes=(
                f"Monthly inverse-vol concurrent blend ({len(selected_ids)} sleeves; "
                f"{'C-grade diversifier fallback' if fallback_used else 'A/B passing sleeves'}; "
                f"{rebalance_cost_bps:.0f} bps RT rebalance slippage)"
            ),
        )

        tier_metrics = evaluate_strategy_curve(
            tier_curve,
            irx_map=irx_map,
            spy_returns=spy_returns,
            core_returns=core_returns,
            core_excess_sharpe=core_excess_sharpe,
            warmup_days=warmup_days,
        )

        vs_spy_dd = (
            round(tier_metrics.max_drawdown_pct - spy_metrics.max_drawdown_pct, 2)
            if spy_metrics is not None
            else 0.0
        )
        vs_core_dd = (
            round(tier_metrics.max_drawdown_pct - core_metrics.max_drawdown_pct, 2)
            if core_metrics is not None
            else 0.0
        )

        results.append(
            {
                "tier_id": spec["tier_id"],
                "name": spec["name"],
                "starting_equity_usd": float(spec["starting_equity_usd"]),
                "account_type": spec["account_type"],
                "requires_margin": bool(spec["requires_margin"]),
                "selected_sleeves": selected_ids,
                "fallback_diversifier_used": fallback_used,
                "target_weights": avg_weights,
                "latest_weights": latest_weights,
                "metrics": tier_metrics.to_dict(),
                "vs_spy": {
                    "delta_cagr_pct": tier_metrics.delta_cagr_vs_spy_pct,
                    "delta_sharpe": tier_metrics.delta_sharpe_vs_spy,
                    "delta_max_dd_pct": vs_spy_dd,
                },
                "vs_core_blend": {
                    "delta_cagr_pct": tier_metrics.delta_cagr_vs_core_pct,
                    "delta_sharpe": tier_metrics.delta_sharpe_vs_core,
                    "delta_max_dd_pct": vs_core_dd,
                },
                "beats_spy_sharpe": tier_metrics.delta_sharpe_vs_spy > 0.0,
                "beats_core_sharpe": tier_metrics.delta_sharpe_vs_core > 0.0,
            }
        )

    return results


def _invoke_playbook_runner(
    runner_fn: Any,
    config_cls: Any,
    *,
    cache_dir: Path,
    starting_equity_usd: float,
    commission_per_leg_usd: float,
) -> list[StrategyCurveResult]:
    """Invoke a peer playbook runner cleanly regardless of minor config/kwarg signature nuances."""
    cfg_kwargs: dict[str, Any] = {}
    if config_cls is not None:
        cfg_params = inspect.signature(config_cls).parameters
        if "starting_equity_usd" in cfg_params:
            cfg_kwargs["starting_equity_usd"] = float(starting_equity_usd)
        if "commission_per_leg_usd" in cfg_params:
            cfg_kwargs["commission_per_leg_usd"] = float(commission_per_leg_usd)
        cfg_obj = config_cls(**cfg_kwargs)
    else:
        cfg_obj = None

    fn_sig = inspect.signature(runner_fn)
    fn_params = fn_sig.parameters
    call_kwargs: dict[str, Any] = {}
    positional_done = False

    first_param = next(iter(fn_params.values()), None)
    if first_param is not None and first_param.name in {"cache_dir", "etf_dir", "data_dir"}:
        call_kwargs[first_param.name] = Path(cache_dir)
        positional_done = True

    if cfg_obj is not None:
        for cname in ("config", "cfg"):
            if cname in fn_params:
                call_kwargs[cname] = cfg_obj
                break

    if "starting_equity_usd" in fn_params and "config" not in call_kwargs and "cfg" not in call_kwargs:
        call_kwargs["starting_equity_usd"] = float(starting_equity_usd)
    if "commission_per_leg_usd" in fn_params and "config" not in call_kwargs and "cfg" not in call_kwargs:
        call_kwargs["commission_per_leg_usd"] = float(commission_per_leg_usd)

    if positional_done:
        res = runner_fn(**call_kwargs)
    else:
        res = runner_fn(Path(cache_dir), **call_kwargs)
    return list(res)


def _build_correlation_matrix(
    curves: list[StrategyCurveResult],
    *,
    warmup_days: int = 200,
) -> dict[str, dict[str, float]]:
    """Compute full pairwise Pearson correlation matrix on post-warmup daily returns."""
    ret_maps = {c.strategy_id: _extract_post_warmup_returns(c, warmup_days=warmup_days) for c in curves}
    ids = [c.strategy_id for c in curves]
    matrix: dict[str, dict[str, float]] = {}
    for a in ids:
        row: dict[str, float] = {}
        ma = ret_maps[a]
        for b in ids:
            if a == b:
                row[b] = 1.0
                continue
            mb = ret_maps[b]
            ov = sorted(set(ma) & set(mb))
            corr = _pearson_corr([ma[d] for d in ov], [mb[d] for d in ov])
            row[b] = round(_safe_float(corr), 3)
        matrix[a] = row
    return matrix


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, default=str)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_playbook_arena(
    data_dir: Path,
    *,
    starting_equity_usd: float = 25_000.0,
    commission_per_leg_usd: float = 0.65,
    warmup_days: int = 200,
) -> dict[str, Any]:
    """Run full 10-Strategy Playbook + Benchmarks + 3 Concurrent Tier Portfolios & persist JSON."""
    from schwab_bot.playbook.options_strategies import (
        OptionsPlaybookConfig,
        run_all_options_playbooks,
    )
    from schwab_bot.playbook.predma_strategies import (
        PreDmaPlaybookConfig,
        run_all_predma_playbooks,
    )
    from schwab_bot.playbook.quant_strategies import (
        QuantPlaybookConfig,
        run_all_quant_playbooks,
    )

    base_dir = Path(data_dir)
    cache_dir = base_dir / "cache" / "etf_daily"
    irx_map = load_cached_scalar_series(cache_dir, "IRX")

    spy_curve, core_curve = build_standard_benchmarks(
        cache_dir,
        starting_equity_usd=starting_equity_usd,
    )
    spy_returns = _extract_post_warmup_returns(spy_curve, warmup_days=warmup_days)
    core_returns = _extract_post_warmup_returns(core_curve, warmup_days=warmup_days)

    # First evaluate CORE_BLEND so its exact real-^IRX excess Sharpe anchors all deltas & redundancy gates
    core_metrics_init = evaluate_strategy_curve(
        core_curve,
        irx_map=irx_map,
        spy_returns=spy_returns,
        core_returns=core_returns,
        core_excess_sharpe=0.0,
        warmup_days=warmup_days,
    )
    core_excess_sharpe = core_metrics_init.excess_sharpe

    spy_metrics = evaluate_strategy_curve(
        spy_curve,
        irx_map=irx_map,
        spy_returns=spy_returns,
        core_returns=core_returns,
        core_excess_sharpe=core_excess_sharpe,
        warmup_days=warmup_days,
    )
    core_metrics = evaluate_strategy_curve(
        core_curve,
        irx_map=irx_map,
        spy_returns=spy_returns,
        core_returns=core_returns,
        core_excess_sharpe=core_excess_sharpe,
        warmup_days=warmup_days,
    )

    options_curves = _invoke_playbook_runner(
        run_all_options_playbooks,
        OptionsPlaybookConfig,
        cache_dir=cache_dir,
        starting_equity_usd=starting_equity_usd,
        commission_per_leg_usd=commission_per_leg_usd,
    )
    quant_curves = _invoke_playbook_runner(
        run_all_quant_playbooks,
        QuantPlaybookConfig,
        cache_dir=cache_dir,
        starting_equity_usd=starting_equity_usd,
        commission_per_leg_usd=commission_per_leg_usd,
    )
    predma_curves = _invoke_playbook_runner(
        run_all_predma_playbooks,
        PreDmaPlaybookConfig,
        cache_dir=cache_dir,
        starting_equity_usd=starting_equity_usd,
        commission_per_leg_usd=commission_per_leg_usd,
    )

    all_curves = [spy_curve, core_curve, *options_curves, *quant_curves, *predma_curves]
    metrics_by_id: dict[str, PlaybookStrategyMetrics] = {
        "SPY_BH": spy_metrics,
        "CORE_BLEND": core_metrics,
    }
    strategy_metrics: list[PlaybookStrategyMetrics] = []
    for c in [*options_curves, *quant_curves, *predma_curves]:
        m = evaluate_strategy_curve(
            c,
            irx_map=irx_map,
            spy_returns=spy_returns,
            core_returns=core_returns,
            core_excess_sharpe=core_excess_sharpe,
            warmup_days=warmup_days,
        )
        metrics_by_id[c.strategy_id] = m
        strategy_metrics.append(m)

    strategy_metrics.sort(
        key=lambda m: (_GRADE_ORDER.get(m.grade, 9), -m.excess_sharpe, -m.cagr_pct, m.strategy_id)
    )

    concurrent_tiers = simulate_concurrent_tier_portfolios(
        all_curves,
        metrics_by_id,
        irx_map=irx_map,
        spy_returns=spy_returns,
        core_returns=core_returns,
        core_excess_sharpe=core_excess_sharpe,
        warmup_days=warmup_days,
    )

    corr_matrix = _build_correlation_matrix(all_curves, warmup_days=warmup_days)

    best_tier = max(
        concurrent_tiers,
        key=lambda t: float((t.get("metrics") or {}).get("excess_sharpe", -999.0)),
    ) if concurrent_tiers else None

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of": spy_metrics.end_date,
        "starting_equity_usd": float(starting_equity_usd),
        "commission_per_leg_usd": float(commission_per_leg_usd),
        "warmup_days": int(warmup_days),
        "benchmarks": [spy_metrics.to_dict(), core_metrics.to_dict()],
        "strategies": [m.to_dict() for m in strategy_metrics],
        "concurrent_tiers": concurrent_tiers,
        "correlation_matrix": corr_matrix,
        "summary": {
            "total_strategies": len(strategy_metrics),
            "deploy_now_ids": [m.strategy_id for m in strategy_metrics if m.mission_verdict == "DEPLOY_NOW"],
            "post_dma_hold_ids": [m.strategy_id for m in strategy_metrics if m.mission_verdict == "POST_DMA_HOLD"],
            "paper_lab_ids": [m.strategy_id for m in strategy_metrics if m.mission_verdict == "PAPER_LAB"],
            "kill_ids": [m.strategy_id for m in strategy_metrics if m.mission_verdict == "KILL"],
            "best_tier_id": best_tier["tier_id"] if best_tier else None,
            "best_tier_excess_sharpe": (
                best_tier["metrics"]["excess_sharpe"] if best_tier else None
            ),
            "spy_bh": {
                "cagr_pct": spy_metrics.cagr_pct,
                "excess_sharpe": spy_metrics.excess_sharpe,
                "max_drawdown_pct": spy_metrics.max_drawdown_pct,
                "after_tax_cagr_pct": spy_metrics.after_tax_cagr_pct,
            },
            "core_blend": {
                "cagr_pct": core_metrics.cagr_pct,
                "excess_sharpe": core_metrics.excess_sharpe,
                "max_drawdown_pct": core_metrics.max_drawdown_pct,
                "after_tax_cagr_pct": core_metrics.after_tax_cagr_pct,
            },
        },
    }

    out_path = base_dir / "playbook_arena_latest.json"
    _atomic_write_json(out_path, payload)
    return payload
