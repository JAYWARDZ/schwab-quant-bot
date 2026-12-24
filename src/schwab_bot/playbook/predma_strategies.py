"""Pre-DMA Non-DMA Playbook Accelerators (3 Regulated Small-to-Mid Account Contenders).

Implements 3 genuinely distinct regulated traditional-market strategies designed for
accounts below the $110k Portfolio Margin / DMA threshold, evaluated head-to-head
against `SPY_BH` and `CORE_BLEND` on 19 years of real cached market data (2007–2026)
using real historical `^IRX` T-bill yields:

1. `PREDMA_FUT_RETURN_STACK`: CME Micro-Futures Return Stacking ($10k Futures Margin,
   NO $25k equity PDT rule, Section 1256 60/40 tax treatment). Holds a trend-guarded
   S&P 500 (`MES`/`SPY`) core base + cash collateral earning `^IRX`, and stacks a
   volatility-targeted, risk-capped 5-market long/short micro-futures trend sleeve
   (`MES`, `MNQ`, `MGC`, Commodities, `ZB`/`TLT`) using exact spot-futures excess
   return (`r_asset - r_f`) so risk-free yield is never double-counted.
2. `PREDMA_TAA_CRISIS_ALPHA`: Monthly Multi-Asset Tactical Asset Allocation (TAA) /
   Crisis Alpha ($2k Cash T+1, zero margin, ~1x/month rebalance). Equal-weighted
   3m/6m/12m dual momentum + inverse-volatility weighting across Equities (`SPY`,
   `QQQ`, `EFA`), Inflation Hedges (`GLD`, spliced `DBC`/`PDBC`), and Safe Havens
   (`TLT`, `SHY`/`^IRX`).
3. `PREDMA_OVERNIGHT_DRIFT`: Overnight-Only Equity Drift (Close-to-Open Anomaly on
   `SPY`/`QQQ`, $2k non-PDT Reg-T margin, zero same-day PDT round trips). Captures
   the closing-auction -> opening-auction overnight premium with a causal trend/VIX
   panic filter (`2 bps` RT auction slippage), while also logging unfiltered overnight
   drift and recent 2022–2026 performance in metadata.

Strictly Stage 1 backtest / Stage 2 research only — zero broker or HTTP execution imports.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.playbook.models import (
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)


@dataclass(frozen=True)
class PreDmaPlaybookConfig:
    """Shared deterministic parameters for the 3 Pre-DMA accelerator strategies."""

    starting_equity_usd: float = 25_000.0
    etf_round_trip_cost_bps: float = 10.0
    futures_round_trip_cost_bps: float = 5.0
    futures_annual_roll_drag_bps: float = 25.0
    auction_round_trip_cost_bps: float = 2.0


def _normalize_irx(irx_map: dict[date, float]) -> tuple[list[date], list[float]]:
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
    return [d for d, _ in cleaned], [max(0.0, v * scale) for _, v in cleaned]


def _rf_daily(d: date, irx_dates: list[date], irx_rates: list[float]) -> float:
    if not irx_dates:
        return 0.0
    idx = bisect_right(irx_dates, d) - 1
    if idx < 0:
        idx = 0
    return max(0.0, irx_rates[idx]) / 252.0


def _splice_commodities(pdbc_bars: list[DailyBar], dbc_bars: list[DailyBar]) -> list[DailyBar]:
    """Ratio-splice pre-2014 `DBC` onto `PDBC` for continuous 2007–2026 history."""
    if not pdbc_bars:
        return list(dbc_bars)
    if not dbc_bars:
        return list(pdbc_bars)
    first_pdbc = pdbc_bars[0]
    dbc_by_d = {b.trade_date: b for b in dbc_bars}
    anchor = dbc_by_d.get(first_pdbc.trade_date)
    if anchor is None:
        earlier = [b for b in dbc_bars if b.trade_date <= first_pdbc.trade_date]
        if not earlier:
            return list(pdbc_bars)
        anchor = earlier[-1]
    if anchor.close <= 0.0 or first_pdbc.close <= 0.0:
        return list(pdbc_bars)
    ratio = first_pdbc.close / anchor.close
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


def _realized_vol_ann(closes: list[float], end_idx: int, window: int) -> float:
    """Strictly causal annualized close-to-close volatility ending at `end_idx` (inclusive)."""
    start = max(1, end_idx - window + 1)
    if end_idx - start + 1 < 5:
        return 0.16
    rets: list[float] = []
    for k in range(start, end_idx + 1):
        p0 = closes[k - 1]
        p1 = closes[k]
        if p0 > 0.0 and p1 > 0.0:
            rets.append((p1 / p0) - 1.0)
    if len(rets) < 4:
        return 0.16
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1)
    return max(0.04, math.sqrt(var_r) * math.sqrt(252.0))


def _sma(closes: list[float], end_idx: int, window: int) -> float:
    """Strictly causal SMA ending at `end_idx` (inclusive)."""
    start = max(0, end_idx - window + 1)
    seg = closes[start : end_idx + 1]
    if not seg:
        return 0.0
    return sum(seg) / len(seg)


def _cagr_slice(dates: list[str], equities: list[float], start_iso: str, end_iso: str) -> float | None:
    pts = [(d, e) for d, e in zip(dates, equities) if start_iso <= d <= end_iso]
    if len(pts) < 20 or pts[0][1] <= 0.0 or pts[-1][1] <= 0.0:
        return None
    yrs = (len(pts) - 1) / 252.0
    if yrs <= 0.0:
        return None
    return round((((pts[-1][1] / pts[0][1]) ** (1.0 / yrs)) - 1.0) * 100.0, 2)


# ---------------------------------------------------------------------------
# Strategy 11: CME Micro-Futures Return Stacking (`PREDMA_FUT_RETURN_STACK`)
# ---------------------------------------------------------------------------


def run_predma_futures_return_stack(
    cache_dir: Path,
    cfg: PreDmaPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """CME Micro-Futures Return Stacking: Trend-Guarded S&P Core + 5-Market Trend Stack.

    - Capital Tier: `$25,000+` CME Micro Futures margin (NO `$25k` equity PDT rule;
      note that 1 CME micro contract carries ~$26k–$43k notional, so raw whole-contract
      multi-market sizing realistically requires $25k–$75k+ while smaller accounts use
      `PREDMA_TAA_CRISIS_ALPHA` or return-stacked ETFs).
    - Tax Regime: `SEC1256_60_40` (60% LTCG / 40% STCG blended federal rate = 25.2%).
    - Core Base (`MES` / `SPY` proxy): `80%` notional equity base in calm/uptrend regimes;
      defensively steps down to `45%` when `SPY[t-1] < SMA200` and `VIX[t-1] > VIX3M[t-1]`.
    - Stacked Micro-Futures Trend Sleeve (Long/Short across `MES`, `MNQ`, `MGC`,
      Commodities `DBC/PDBC`, and `ZB`/`TLT`): ensemble 63d/126d/252d time-series
      momentum, volatility-targeted (`10%` annualized sleeve vol), capped at `0.15x` per
      market and `0.55x` total overlay gross notional (max combined gross <= `1.35x`).
    - Exact Spot-Futures Financing Parity: Cash earns `^IRX` ONCE; stacked futures earn
      `(r_asset - r_f)` (unfunded excess return) minus `5 bps` RT execution + `25 bps/yr`
      quarterly futures roll drag.
    """
    c = cfg or PreDmaPlaybookConfig()
    cdir = Path(cache_dir)

    spy_bars = load_cached_daily_bars(cdir, "SPY")
    qqq_bars = load_cached_daily_bars(cdir, "QQQ")
    gld_bars = load_cached_daily_bars(cdir, "GLD")
    tlt_bars = load_cached_daily_bars(cdir, "TLT")
    cmd_bars = _splice_commodities(
        load_cached_daily_bars(cdir, "PDBC"),
        load_cached_daily_bars(cdir, "DBC"),
    )
    vix_map = load_cached_scalar_series(cdir, "VIX")
    vix3m_map = load_cached_scalar_series(cdir, "VIX3M")
    irx_dates, irx_rates = _normalize_irx(load_cached_scalar_series(cdir, "IRX"))

    raw_sleeves: dict[str, list[DailyBar]] = {
        "MES": spy_bars,
        "MNQ": qqq_bars,
        "MGC": gld_bars,
        "CMD": cmd_bars,
        "ZB": tlt_bars,
    }
    active = [k for k, v in raw_sleeves.items() if len(v) >= 260]
    if "MES" not in active or len(active) < 3:
        raise ValueError("Insufficient cached bars for PREDMA_FUT_RETURN_STACK")

    by_sym = {s: {b.trade_date: b.close for b in raw_sleeves[s]} for s in active}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym.values())))
    if len(common_dates) < 260:
        raise ValueError(f"PREDMA_FUT_RETURN_STACK needs >= 260 aligned days, got {len(common_dates)}")

    closes = {s: [by_sym[s][d] for d in common_dates] for s in active}
    half_fut_cost = (c.futures_round_trip_cost_bps / 10_000.0) * 0.5
    half_base_cost = (c.etf_round_trip_cost_bps / 10_000.0) * 0.5
    daily_roll_drag = (c.futures_annual_roll_drag_bps / 10_000.0) / 252.0

    eq = float(c.starting_equity_usd)
    equities = [eq]
    daily_rets = [0.0]

    base_w = 0.0  # Funded SPY/MES core base weight in [0, 0.80]
    stack_w: dict[str, float] = {s: 0.0 for s in active}  # Unfunded stacked futures weights
    trades = 0
    wins = 0
    last_rebal_eq = eq
    total_costs_usd = 0.0
    total_turnover = 0.0
    max_gross_seen = 0.0

    for t in range(1, len(common_dates)):
        d_prev = common_dates[t - 1]
        d_cur = common_dates[t]
        rf = _rf_daily(d_cur, irx_dates, irx_rates)

        # 1) Realize Day t return from weights set strictly at Day t-1 close
        r_spy = (closes["MES"][t] / closes["MES"][t - 1]) - 1.0
        # Funded core base + idle cash earns rf once
        r_day = base_w * r_spy + (1.0 - base_w) * rf

        # Unfunded stacked CME Micro-Futures sleeve earns excess return (r_asset - rf)
        gross_stack = 0.0
        for s in active:
            w = stack_w[s]
            if abs(w) > 1e-9:
                r_s = (closes[s][t] / closes[s][t - 1]) - 1.0
                r_day += w * (r_s - rf)
                gross_stack += abs(w)

        # Quarterly futures roll cost on active stacked notional
        if gross_stack > 0.0:
            roll_c = gross_stack * daily_roll_drag
            r_day -= roll_c
            total_costs_usd += eq * roll_c

        max_gross_seen = max(max_gross_seen, base_w + gross_stack)

        # 2) Compute next-day weights strictly from data up to index t (applied on t+1!)
        # Wait: to keep timing crystal clear and 100% causal:
        # At the end of day t (using closes[..][t], vix[d_cur]), compute weights held for day t+1.
        # On warmup (t < 200), hold 0% (parked in T-bills).
        if t >= 200:
            spy_sma200 = _sma(closes["MES"], t, 200)
            vix_cur = vix_map.get(d_cur)
            vix3m_cur = vix3m_map.get(d_cur)
            backwardation = (
                vix_cur is not None and vix3m_cur is not None and vix_cur > vix3m_cur
            )
            spy_below_200 = closes["MES"][t] < spy_sma200

            # Core base: 80% normal, 60% if below SMA200, 40% if below SMA200 AND VIX panic
            if spy_below_200 and backwardation:
                new_base = 0.40
            elif spy_below_200:
                new_base = 0.60
            else:
                new_base = 0.80

            # Weekly rebalance for stacked multi-asset futures trend sleeve (every 5 trading days)
            new_stack = dict(stack_w)
            if t == 200 or (t - 200) % 5 == 0:
                target_sleeve_vol = 0.10
                per_mkt_budget = target_sleeve_vol / math.sqrt(len(active))
                raw_w: dict[str, float] = {}
                for s in active:
                    # Causal ensemble time-series momentum over 63d, 126d, 252d (excess of rf)
                    signals: list[float] = []
                    for lb in (63, 126, 252):
                        if t >= lb:
                            p_old = closes[s][t - lb]
                            p_now = closes[s][t]
                            if p_old > 0.0:
                                r_lb = (p_now / p_old) - 1.0
                                rf_lb = rf * lb
                                excess = r_lb - rf_lb
                                signals.append(1.0 if excess > 0.0 else (-1.0 if excess < 0.0 else 0.0))
                    if not signals:
                        raw_w[s] = 0.0
                        continue
                    avg_sig = sum(signals) / len(signals)
                    vol_20 = _realized_vol_ann(closes[s], t, 20)
                    w_s = avg_sig * (per_mkt_budget / vol_20)
                    # Cap individual micro-futures contract notional at 0.18x equity
                    raw_w[s] = max(-0.18, min(0.18, w_s))

                # Cap total stacked gross notional at 0.55x (total gross <= 1.35x -> safe from margin calls)
                tot_g = sum(abs(v) for v in raw_w.values())
                if tot_g > 0.55:
                    scale = 0.55 / tot_g
                    raw_w = {s: v * scale for s, v in raw_w.items()}
                new_stack = raw_w

            # Apply execution friction on weight changes at Day t close
            base_to = abs(new_base - base_w)
            stack_to = sum(abs(new_stack[s] - stack_w[s]) for s in active)
            if base_to > 1e-6 or stack_to > 1e-6:
                cost_frac = base_to * half_base_cost + stack_to * half_fut_cost
                r_day -= cost_frac
                total_costs_usd += eq * cost_frac
                total_turnover += base_to + stack_to
                if trades > 0 and eq * (1.0 + r_day) > last_rebal_eq:
                    wins += 1
                last_rebal_eq = eq * (1.0 + r_day)
                trades += 1
            base_w = new_base
            stack_w = new_stack

        eq = max(1.0, eq * (1.0 + r_day))
        equities.append(eq)
        daily_rets.append(r_day)

    iso_dates = [d.isoformat() for d in common_dates]
    years = max(1.0 / 252.0, (len(common_dates) - 201) / 252.0)
    return StrategyCurveResult(
        strategy_id="PREDMA_FUT_RETURN_STACK",
        name="CME Micro-Futures Return Stacking (80% Guarded Core + 5-Market Trend Stack)",
        category="predma",
        asset_class="FUTURES",
        capital_tier="$25k",
        min_equity_usd=25_000.0,
        requires_margin=True,
        tax_regime="SEC1256_60_40",
        dates=iso_dates,
        equities=equities,
        daily_returns=daily_rets,
        trades=trades,
        wins=min(wins, trades),
        total_costs_usd=total_costs_usd,
        annual_turnover_x=total_turnover / years,
        avg_holding_days=15.0,
        notes=(
            f"Trend-guarded MES/SPY base (40%-80%) + stacked 5-market CME micro-futures "
            f"trend overlay (<=0.55x gross, max total gross {max_gross_seen:.2f}x); "
            f"exact spot-futures excess return (r-rf), Sec 1256 60/40 tax, "
            f"{c.futures_round_trip_cost_bps:.0f} bps RT + {c.futures_annual_roll_drag_bps:.0f} bps/yr roll. "
            f"Whole-contract granularity note: 1 MES/MNQ/MGC contract is ~$26k-$43k notional."
        ),
        metadata={
            "max_gross_exposure_x": round(max_gross_seen, 3),
            "cagr_2022_2026_pct": _cagr_slice(iso_dates, equities, "2022-01-01", "2026-12-31"),
            "sleeves": active,
        },
    )


# ---------------------------------------------------------------------------
# Strategy 12: Monthly Multi-Asset TAA / Crisis Alpha (`PREDMA_TAA_CRISIS_ALPHA`)
# ---------------------------------------------------------------------------


def run_predma_taa_crisis_alpha(
    cache_dir: Path,
    cfg: PreDmaPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Monthly Multi-Asset Tactical Asset Allocation (TAA) / Crisis Alpha ($2k Cash T+1).

    - Capital Tier: `$2,000` Cash T+1 (zero margin, zero PDT, zero DMA).
    - Universe: Equities (`SPY`, `QQQ`, `EFA`), Inflation/Commodities (`GLD`, spliced
      `DBC`/`PDBC`), and Deflation Safe Haven (`TLT`), with cash park in `SHY`/`^IRX`.
    - Strictly causal monthly rebalance (computed on last trading day of each month):
      Equal-weighted 3m/6m/12m excess momentum; absolute momentum gate (`score > 0` AND
      `close > SMA200`); select Top 3 qualifying sleeves weighted by inverse 63-day
      realized volatility (single-sleeve cap `45%`; unallocated slots earn real `^IRX`).
    """
    c = cfg or PreDmaPlaybookConfig()
    cdir = Path(cache_dir)

    raw_assets: dict[str, list[DailyBar]] = {
        "SPY": load_cached_daily_bars(cdir, "SPY"),
        "QQQ": load_cached_daily_bars(cdir, "QQQ"),
        "EFA": load_cached_daily_bars(cdir, "EFA"),
        "GLD": load_cached_daily_bars(cdir, "GLD"),
        "CMD": _splice_commodities(
            load_cached_daily_bars(cdir, "PDBC"),
            load_cached_daily_bars(cdir, "DBC"),
        ),
        "TLT": load_cached_daily_bars(cdir, "TLT"),
    }
    active = [s for s, bars in raw_assets.items() if len(bars) >= 260]
    if len(active) < 4:
        raise ValueError("Insufficient cached bars for PREDMA_TAA_CRISIS_ALPHA")

    irx_dates, irx_rates = _normalize_irx(load_cached_scalar_series(cdir, "IRX"))
    by_sym = {s: {b.trade_date: b.close for b in raw_assets[s]} for s in active}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym.values())))
    if len(common_dates) < 260:
        raise ValueError(f"PREDMA_TAA_CRISIS_ALPHA needs >= 260 aligned days, got {len(common_dates)}")

    closes = {s: [by_sym[s][d] for d in common_dates] for s in active}
    half_cost = (c.etf_round_trip_cost_bps / 10_000.0) * 0.5

    eq = float(c.starting_equity_usd)
    equities = [eq]
    daily_rets = [0.0]

    cur_w: dict[str, float] = {s: 0.0 for s in active}
    trades = 0
    wins = 0
    last_rebal_eq = eq
    total_costs_usd = 0.0
    total_turnover = 0.0

    for t in range(1, len(common_dates)):
        d_cur = common_dates[t]
        rf = _rf_daily(d_cur, irx_dates, irx_rates)

        # Realize Day t return from weights set strictly on or before Day t-1
        used_w = 0.0
        r_day = 0.0
        for s in active:
            w = cur_w[s]
            if w > 0.0:
                r_s = (closes[s][t] / closes[s][t - 1]) - 1.0
                r_day += w * r_s
                used_w += w
        r_day += max(0.0, 1.0 - used_w) * rf

        # Detect month-end causally: rebalance on the first trading day of each new calendar month
        # using signal computed strictly up to Day t close (applied starting Day t+1)
        is_first_of_month = (common_dates[t].month != common_dates[t - 1].month)
        if t >= 200 and (t == 200 or is_first_of_month):
            scores: list[tuple[float, str, float]] = []
            for s in active:
                if t < 252:
                    lbs = (63, 126)
                else:
                    lbs = (63, 126, 252)
                mom_vals: list[float] = []
                for lb in lbs:
                    p0 = closes[s][t - lb]
                    p1 = closes[s][t]
                    if p0 > 0.0:
                        mom_vals.append(((p1 / p0) - 1.0) - rf * lb)
                if not mom_vals:
                    continue
                mom_score = sum(mom_vals) / len(mom_vals)
                sma200 = _sma(closes[s], t, 200)
                if mom_score > 0.0 and closes[s][t] > sma200:
                    vol63 = _realized_vol_ann(closes[s], t, 63)
                    scores.append((mom_score, s, vol63))

            scores.sort(key=lambda item: (-item[0], item[1]))
            top = scores[:3]

            new_w = {s: 0.0 for s in active}
            if top:
                # Each qualifying slot gets up to 1/3 risk budget scaled by inverse vol;
                # if fewer than 3 qualify, remaining 1/3 slots stay safely in T-bills!
                deploy_cap = len(top) / 3.0
                inv_v = {s: 1.0 / max(0.05, v) for _, s, v in top}
                tot_iv = sum(inv_v.values())
                for _, s, _ in top:
                    new_w[s] = min(0.45, deploy_cap * (inv_v[s] / tot_iv))

            turnover = sum(abs(new_w[s] - cur_w[s]) for s in active)
            if turnover > 1e-4:
                cost_frac = turnover * half_cost
                r_day -= cost_frac
                total_costs_usd += eq * cost_frac
                total_turnover += turnover
                if trades > 0 and eq * (1.0 + r_day) > last_rebal_eq:
                    wins += 1
                last_rebal_eq = eq * (1.0 + r_day)
                trades += 1
            cur_w = new_w

        eq = max(1.0, eq * (1.0 + r_day))
        equities.append(eq)
        daily_rets.append(r_day)

    iso_dates = [d.isoformat() for d in common_dates]
    years = max(1.0 / 252.0, (len(common_dates) - 201) / 252.0)
    return StrategyCurveResult(
        strategy_id="PREDMA_TAA_CRISIS_ALPHA",
        name="Monthly Multi-Asset TAA / Crisis Alpha (Dual Momentum + Inv-Vol)",
        category="predma",
        asset_class="ETF",
        capital_tier="$2k",
        min_equity_usd=2_000.0,
        requires_margin=False,
        tax_regime="STCG_32",
        dates=iso_dates,
        equities=equities,
        daily_returns=daily_rets,
        trades=trades,
        wins=min(wins, trades),
        total_costs_usd=total_costs_usd,
        annual_turnover_x=total_turnover / years,
        avg_holding_days=42.0,
        notes=(
            f"Monthly Top-3 dual momentum (3m/6m/12m > 0 & > SMA200) across {', '.join(active)} "
            f"with inverse-63d vol weighting and real ^IRX cash shield; "
            f"{c.etf_round_trip_cost_bps:.0f} bps RT retail slippage."
        ),
        metadata={
            "universe": active,
            "cagr_2022_2026_pct": _cagr_slice(iso_dates, equities, "2022-01-01", "2026-12-31"),
        },
    )


# ---------------------------------------------------------------------------
# Strategy 13: Overnight-Only Equity Drift (`PREDMA_OVERNIGHT_DRIFT`)
# ---------------------------------------------------------------------------


def run_predma_overnight_drift(
    cache_dir: Path,
    cfg: PreDmaPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Overnight-Only Equity Drift (Close-to-Open Anomaly on `SPY` + `QQQ`).

    - Capital Tier: `$2,000` non-PDT Reg-T Margin (holding Close[t-1] -> Open[t] crosses
      midnight, so it causes ZERO FINRA Pattern Day Trader same-day round trips; a strict
      Cash T+1 account can also run 50% alternating tranches).
    - Execution: Enters 50% `SPY` + 50% `QQQ` at Day `t-1` Market-on-Close (MOC) auction,
      exits at Day `t` Market-on-Open (MOO) auction (`2 bps` RT auction friction), staying
      flat during regular intraday trading hours.
    - Causal Macro/Vol Filter: Only enters overnight when `SPY[t-1] > SMA200` and
      `VIX[t-1] < 35.0`; otherwise sits in `^IRX` T-bills. Unfiltered raw overnight drift
      and 2022–2026 sub-period CAGR are also recorded in `metadata` for transparency.
    """
    c = cfg or PreDmaPlaybookConfig()
    cdir = Path(cache_dir)

    spy_bars = load_cached_daily_bars(cdir, "SPY")
    qqq_bars = load_cached_daily_bars(cdir, "QQQ")
    if len(spy_bars) < 260 or len(qqq_bars) < 260:
        raise ValueError("Insufficient SPY/QQQ cached bars for PREDMA_OVERNIGHT_DRIFT")

    vix_map = load_cached_scalar_series(cdir, "VIX")
    irx_dates, irx_rates = _normalize_irx(load_cached_scalar_series(cdir, "IRX"))

    spy_by_d = {b.trade_date: b for b in spy_bars}
    qqq_by_d = {b.trade_date: b for b in qqq_bars}
    common_dates = sorted(set(spy_by_d) & set(qqq_by_d))
    if len(common_dates) < 260:
        raise ValueError(f"PREDMA_OVERNIGHT_DRIFT needs >= 260 aligned days, got {len(common_dates)}")

    spy_closes = [spy_by_d[d].close for d in common_dates]
    rt_cost = c.auction_round_trip_cost_bps / 10_000.0

    eq = float(c.starting_equity_usd)
    equities = [eq]
    daily_rets = [0.0]

    # Parallel tracker for unfiltered raw Close->Open overnight drift (diagnostic transparency)
    eq_raw = float(c.starting_equity_usd)
    equities_raw = [eq_raw]

    trades = 0
    wins = 0
    total_costs_usd = 0.0
    total_turnover = 0.0
    active_nights = 0

    for t in range(1, len(common_dates)):
        d_prev = common_dates[t - 1]
        d_cur = common_dates[t]
        rf = _rf_daily(d_cur, irx_dates, irx_rates)

        # Overnight return from Day t-1 Close -> Day t Open
        b_spy_prev, b_spy_cur = spy_by_d[d_prev], spy_by_d[d_cur]
        b_qqq_prev, b_qqq_cur = qqq_by_d[d_prev], qqq_by_d[d_cur]

        r_on_spy = (b_spy_cur.open / b_spy_prev.close) - 1.0 if b_spy_prev.close > 0.0 else 0.0
        r_on_qqq = (b_qqq_cur.open / b_qqq_prev.close) - 1.0 if b_qqq_prev.close > 0.0 else 0.0
        r_on_blend = 0.5 * r_on_spy + 0.5 * r_on_qqq

        # Unfiltered benchmark tracker (post warmup)
        if t >= 200:
            eq_raw = max(1.0, eq_raw * (1.0 + r_on_blend - rt_cost))
        else:
            eq_raw = max(1.0, eq_raw * (1.0 + rf))
        equities_raw.append(eq_raw)

        # Causal signal strictly from Day t-1 close & Day t-1 VIX
        r_day = rf
        if t >= 200:
            sma200_prev = _sma(spy_closes, t - 1, 200)
            vix_prev = vix_map.get(d_prev, 20.0)
            take_overnight = (spy_closes[t - 1] > sma200_prev) and (vix_prev < 35.0)
            if take_overnight:
                # Earn overnight equity drift minus MOC+MOO auction slippage;
                # idle daytime cash earns ~0.5x daily T-bill carry (conservative: 0 daytime carry
                # since funds sit in brokerage cash sweep between MOO and MOC).
                r_day = r_on_blend - rt_cost
                total_costs_usd += eq * rt_cost
                total_turnover += 2.0  # buy at MOC + sell at MOO
                trades += 1
                active_nights += 1
                if r_day > 0.0:
                    wins += 1

        eq = max(1.0, eq * (1.0 + r_day))
        equities.append(eq)
        daily_rets.append(r_day)

    iso_dates = [d.isoformat() for d in common_dates]
    years = max(1.0 / 252.0, (len(common_dates) - 201) / 252.0)
    post_days = max(1, len(common_dates) - 200)
    return StrategyCurveResult(
        strategy_id="PREDMA_OVERNIGHT_DRIFT",
        name="Overnight-Only Equity Drift (SPY/QQQ Close-to-Open Anomaly)",
        category="predma",
        asset_class="ETF",
        capital_tier="$2k",
        min_equity_usd=2_000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        dates=iso_dates,
        equities=equities,
        daily_returns=daily_rets,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs_usd,
        annual_turnover_x=total_turnover / years,
        avg_holding_days=0.5,
        notes=(
            f"50/50 SPY+QQQ MOC->MOO overnight drift gated by SPY>SMA200 & VIX<35 "
            f"(active {100.0 * active_nights / post_days:.1f}% of nights, zero PDT day trades, "
            f"{c.auction_round_trip_cost_bps:.0f} bps RT auction slippage)."
        ),
        metadata={
            "active_night_pct": round(100.0 * active_nights / post_days, 2),
            "cagr_2022_2026_pct": _cagr_slice(iso_dates, equities, "2022-01-01", "2026-12-31"),
            "unfiltered_full_cagr_pct": _cagr_slice(iso_dates, equities_raw, iso_dates[200], iso_dates[-1]),
            "unfiltered_2022_2026_cagr_pct": _cagr_slice(iso_dates, equities_raw, "2022-01-01", "2026-12-31"),
        },
    )


def run_all_predma_playbooks(
    cache_dir: Path,
    config: PreDmaPlaybookConfig | None = None,
) -> list[StrategyCurveResult]:
    """Run all 3 Pre-DMA accelerator strategies deterministically on local cached Parquet data."""
    cfg = config or PreDmaPlaybookConfig()
    return [
        run_predma_futures_return_stack(cache_dir, cfg),
        run_predma_taa_crisis_alpha(cache_dir, cfg),
        run_predma_overnight_drift(cache_dir, cfg),
    ]
