"""Stage 1 Backtest Playbook for 5 Systematic Options Strategies.

Strictly Stage 1 backtest / Stage 2 paper research ONLY — ZERO broker or HTTP imports.
Uses exact Black-Scholes-Merton (BSM) valuation with continuous dividend yield `q`
from `schwab_bot.options.black_scholes`, real historical `^IRX` T-bill carry on idle
and collateral cash, and a parametric VIX / VIX3M term-structure + moneyness-skew
implied volatility surface.

Strategies implemented:
1. `OPT_PMCC`         — Poor Man's Covered Call (XLF diagonal: 0.80Δ 180 TD / -0.25Δ 22 TD)
2. `OPT_IRON_CONDOR`  — Systematic Iron Condor (SPY/XSP: 0.16Δ ±$5 wings, 28 TD)
3. `OPT_JADE_LIZARD`  — Jade Lizard (XLF: -0.22Δ Put + -0.20Δ/+Call spread, zero upside risk)
4. `OPT_CALENDAR`     — ATM Call Calendar Spread (SPY: -15 TD / +42 TD ATM Call)
5. `OPT_0DTE_SPREAD`  — Zero-Lookahead 0DTE Put Credit Spread (SPY/XSP: 0.10Δ $5 spread, intraday Low[t] shock stop)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options.black_scholes import (
    CONTRACT_MULTIPLIER,
    OptionType,
    bsm_price_and_greeks,
    find_strike_for_delta,
)
from schwab_bot.playbook.models import (
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)

TRADING_DAYS_PER_YEAR: float = 252.0

DIVIDEND_YIELD_BY_SYMBOL: dict[str, float] = {
    "SPY": 0.013,
    "XSP": 0.013,
    "QQQ": 0.006,
    "XLF": 0.016,
}


@dataclass(frozen=True)
class OptionsPlaybookConfig:
    """Shared cost, slippage, and initial capital configuration for options playbooks."""

    starting_equity_usd: float = 25_000.0
    commission_per_leg_usd: float = 0.65
    slippage_per_leg_pts: float = 0.05


def dividend_yield_for_symbol(symbol: str) -> float:
    """Return continuous dividend yield `q` for supported ETF/index underlyings."""
    return DIVIDEND_YIELD_BY_SYMBOL.get(symbol.strip().upper(), 0.013)


def irx_annual_rate(irx_value: float, *, is_percent: bool | None = None) -> float:
    """Convert `^IRX` observation to annualized decimal rate >= 0.0.

    Handles both raw percentage points (e.g. `4.25` -> `0.0425`) and pre-normalized
    decimal `yield_annual` parquet values (e.g. `0.0425` -> `0.0425`).
    """
    if not math.isfinite(irx_value) or irx_value <= 0.0:
        return 0.0
    if is_percent is None:
        return (irx_value / 100.0) if irx_value > 0.25 else irx_value
    return (irx_value / 100.0) if is_percent else irx_value


def irx_daily_carry_rate(irx_value: float, *, is_percent: bool | None = None) -> float:
    """Daily risk-free T-bill carry rate `max(0, r_annual) / 252`."""
    return irx_annual_rate(irx_value, is_percent=is_percent) / TRADING_DAYS_PER_YEAR


def surface_atm_iv(vix_val: float, vix3m_val: float, dte_trading_days: float) -> float:
    """ATM implied volatility term structure from VIX (21 TD) and VIX3M (63 TD).

    - `T <= 21 TD`: VIX * min(1.35, (21 / max(1, T)) ** 0.08)
    - `21 < T <= 63 TD`: linear interpolation between VIX and VIX3M
    - `T > 63 TD` (LEAPS): linear blend to 0.95 * VIX3M at 180 TD (floor 0.10)
    """
    v1 = (vix_val / 100.0) if (math.isfinite(vix_val) and vix_val > 0.0) else 0.20
    v3 = (vix3m_val / 100.0) if (math.isfinite(vix3m_val) and vix3m_val > 0.0) else v1
    t = max(0.0, float(dte_trading_days))
    if t <= 21.0:
        uplift = min(1.35, (21.0 / max(1.0, t)) ** 0.08)
        atm = v1 * uplift
    elif t <= 63.0:
        w = (t - 21.0) / 42.0
        atm = (1.0 - w) * v1 + w * v3
    else:
        w = min(1.0, (t - 63.0) / (180.0 - 63.0))
        atm = v3 * (1.0 - 0.05 * w)
    return max(0.10, min(2.50, atm))


def surface_iv(
    vix_val: float,
    vix3m_val: float,
    dte_trading_days: float,
    spot: float,
    strike: float,
    option_type: OptionType = "put",
) -> float:
    """Parametric volatility surface with term structure and empirical moneyness skew.

    - OTM put wing (`K < S`): `+0.50 * otm_pct` (also applied symmetrically at `K < S`
      to preserve put-call parity across strikes)
    - OTM call wing (`K > S`): `-0.15 * otm_pct`
    - Strict floor at `0.10` (10% vol).
    """
    _ = option_type  # strike-anchored smile preserves put-call parity at every (K, T)
    atm = surface_atm_iv(vix_val, vix3m_val, dte_trading_days)
    if spot > 0.0 and strike > 0.0:
        if strike < spot:
            otm_pct = min(0.40, (spot - strike) / spot)
            skew = 0.50 * otm_pct
        elif strike > spot:
            otm_pct = min(0.40, (strike - spot) / spot)
            skew = -0.15 * otm_pct
        else:
            skew = 0.0
    else:
        skew = 0.0
    return max(0.10, min(2.50, atm + skew))


def _align_causal_series(
    dates: Sequence[date],
    series: dict[date, float],
    *,
    default: float,
    as_irx_annual: bool = False,
) -> list[float]:
    """Strictly causal forward-fill alignment of a scalar daily series onto `dates`."""
    if not dates:
        return []
    is_pct: bool | None = None
    if as_irx_annual:
        is_pct = any(math.isfinite(v) and v > 0.25 for v in series.values())

    sorted_items = sorted(series.items())
    ptr = 0
    n_items = len(sorted_items)
    last_val = default
    out: list[float] = []
    for d in dates:
        while ptr < n_items and sorted_items[ptr][0] <= d:
            raw = sorted_items[ptr][1]
            if math.isfinite(raw):
                last_val = irx_annual_rate(raw, is_percent=is_pct) if as_irx_annual else float(raw)
            ptr += 1
        out.append(last_val)
    return out


def _rolling_sma(values: Sequence[float], window: int) -> list[float | None]:
    """O(N) causal simple moving average."""
    n = len(values)
    out: list[float | None] = [None] * n
    if window <= 0 or n < window:
        return out
    acc = 0.0
    for i, val in enumerate(values):
        acc += val
        if i >= window:
            acc -= values[i - window]
        if i >= window - 1:
            out[i] = acc / float(window)
    return out


def _bsm_px(
    option_type: OptionType,
    spot: float,
    strike: float,
    dte_td: float,
    rate: float,
    div_yield: float,
    sigma: float,
) -> float:
    return bsm_price_and_greeks(
        option_type=option_type,
        spot=spot,
        strike=strike,
        t_years=max(0.0, dte_td) / TRADING_DAYS_PER_YEAR,
        rate=rate,
        dividend_yield=div_yield,
        sigma=sigma,
    ).price


def _find_smile_strike(
    option_type: OptionType,
    spot: float,
    target_abs_delta: float,
    dte_td: float,
    rate: float,
    div_yield: float,
    vix_val: float,
    vix3m_val: float,
    step: float = 1.0,
) -> float:
    """Two-pass smile-consistent delta-strike search."""
    t_years = max(1e-6, dte_td / TRADING_DAYS_PER_YEAR)
    atm = surface_atm_iv(vix_val, vix3m_val, dte_td)
    k0 = find_strike_for_delta(option_type, spot, target_abs_delta, t_years, rate, div_yield, atm, step)
    iv1 = surface_iv(vix_val, vix3m_val, dte_td, spot, k0, option_type)
    return find_strike_for_delta(option_type, spot, target_abs_delta, t_years, rate, div_yield, iv1, step)


def _finalize_curve(
    *,
    strategy_id: str,
    name: str,
    asset_class: str,
    capital_tier: str,
    min_equity_usd: float,
    requires_margin: bool,
    tax_regime: str,
    bars: Sequence[DailyBar],
    equities: list[float],
    trades: int,
    wins: int,
    total_costs_usd: float,
    gross_notional_traded_usd: float,
    total_holding_days: float,
    notes: str,
    metadata: dict[str, object],
) -> StrategyCurveResult:
    dates = [b.trade_date.isoformat() for b in bars]
    clean_eq: list[float] = []
    for idx, eq in enumerate(equities):
        if math.isfinite(eq):
            clean_eq.append(max(1e-6, float(eq)))
        else:
            clean_eq.append(clean_eq[-1] if idx > 0 else 1.0)

    daily_returns: list[float] = []
    for i, eq in enumerate(clean_eq):
        if i == 0:
            daily_returns.append(0.0)
        else:
            prev = clean_eq[i - 1]
            daily_returns.append((eq / prev) - 1.0 if prev > 0.0 else 0.0)

    years = max(1.0 / TRADING_DAYS_PER_YEAR, len(clean_eq) / TRADING_DAYS_PER_YEAR)
    avg_eq = (sum(clean_eq) / len(clean_eq)) if clean_eq else 1.0
    annual_turnover_x = (gross_notional_traded_usd / max(1.0, avg_eq)) / years
    avg_holding_days = (total_holding_days / trades) if trades > 0 else 0.0
    clamped_wins = max(0, min(trades, wins))

    return StrategyCurveResult(
        strategy_id=strategy_id,
        name=name,
        category="options",
        asset_class=asset_class,
        capital_tier=capital_tier,
        min_equity_usd=min_equity_usd,
        requires_margin=requires_margin,
        tax_regime=tax_regime,  # type: ignore[arg-type]
        dates=dates,
        equities=clean_eq,
        daily_returns=daily_returns,
        trades=trades,
        wins=clamped_wins,
        total_costs_usd=max(0.0, float(total_costs_usd)),
        annual_turnover_x=max(0.0, float(annual_turnover_x)),
        avg_holding_days=max(0.0, float(avg_holding_days)),
        notes=notes,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# 1. Poor Man's Covered Call (PMCC / Diagonal Call Spread)
# ---------------------------------------------------------------------------


def run_pmcc_backtest(
    bars: Sequence[DailyBar],
    vix: dict[date, float],
    vix3m: dict[date, float],
    irx: dict[date, float],
    *,
    symbol: str = "XLF",
    config: OptionsPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Backtest Poor Man's Covered Call (0.80Δ 180 TD Long Call + 0.25Δ 22 TD Short Call)."""
    cfg = config or OptionsPlaybookConfig()
    sym = symbol.strip().upper()
    q = dividend_yield_for_symbol(sym)
    slip = cfg.slippage_per_leg_pts
    comm = cfg.commission_per_leg_usd

    if not bars:
        return _finalize_curve(
            strategy_id="OPT_PMCC",
            name=f"Poor Man's Covered Call ({sym})",
            asset_class="OPTIONS",
            capital_tier="$15k",
            min_equity_usd=15_000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            bars=[],
            equities=[],
            trades=0,
            wins=0,
            total_costs_usd=0.0,
            gross_notional_traded_usd=0.0,
            total_holding_days=0.0,
            notes="Empty bar series.",
            metadata={"symbol": sym},
        )

    dates = [b.trade_date for b in bars]
    closes = [b.close for b in bars]
    sma200 = _rolling_sma(closes, 200)
    vix_arr = _align_causal_series(dates, vix, default=20.0)
    vix3m_arr = _align_causal_series(dates, vix3m, default=22.0)
    r_arr = _align_causal_series(dates, irx, default=0.02, as_irx_annual=True)

    cash = float(cfg.starting_equity_usd)
    prev_equity = cash
    equities: list[float] = []

    # Open diagonal state
    open_pos = False
    qty = 0
    k_long = 0.0
    k_short = 0.0
    dte_long = 0
    dte_short = 0
    short_entry_fill = 0.0
    diag_entry_idx = 0
    diag_initial_debit_usd = 0.0
    diag_cash_flow_usd = 0.0  # cumulative realized cash flows on this diagonal

    trades = 0
    wins = 0
    short_rolls = 0
    total_costs = 0.0
    gross_notional = 0.0
    total_hold_days = 0.0

    for i, bar in enumerate(bars):
        s = bar.close
        v1 = vix_arr[i]
        v3 = vix3m_arr[i]
        r = r_arr[i]

        # Accrue real ^IRX daily carry on idle cash
        if i > 0:
            carry_base = max(0.0, min(cash, prev_equity))
            cash += carry_base * (r / TRADING_DAYS_PER_YEAR)

        step = 0.5 if s < 25.0 else 1.0

        # Manage existing diagonal
        if open_pos:
            dte_long -= 1
            dte_short -= 1
            iv_l = surface_iv(v1, v3, dte_long, s, k_long, "call")
            iv_s = surface_iv(v1, v3, dte_short, s, k_short, "call")
            px_l = _bsm_px("call", s, k_long, dte_long, r, q, iv_l)
            px_s = _bsm_px("call", s, k_short, dte_short, r, q, iv_s)
            mtm_usd = qty * (px_l - px_s) * CONTRACT_MULTIPLIER
            diag_unrealized_pnl = diag_cash_flow_usd + mtm_usd

            close_diag = (dte_long <= 45) or (diag_unrealized_pnl <= -0.35 * diag_initial_debit_usd)

            if close_diag:
                fill_l = max(0.0, px_l - slip)
                fill_s = px_s + slip
                exit_comm = qty * 2 * comm
                slip_usd = qty * ((px_l - fill_l) + (fill_s - px_s)) * CONTRACT_MULTIPLIER
                exit_proceeds = qty * (fill_l - fill_s) * CONTRACT_MULTIPLIER - exit_comm
                cash += exit_proceeds
                diag_cash_flow_usd += exit_proceeds
                total_costs += exit_comm + slip_usd
                gross_notional += diag_initial_debit_usd
                trades += 1
                if diag_cash_flow_usd > 0.0:
                    wins += 1
                total_hold_days += float(i - diag_entry_idx)
                open_pos = False
            else:
                # Check short call roll triggers: 50% TP / 7 TD / S >= K_s
                roll_short = (
                    (px_s <= 0.50 * short_entry_fill)
                    or (dte_short <= 7)
                    or (s >= k_short)
                )
                if roll_short:
                    # Buy back existing short call
                    buyback_fill = px_s + slip
                    buyback_comm = qty * comm
                    buyback_cost = qty * buyback_fill * CONTRACT_MULTIPLIER + buyback_comm
                    cash -= buyback_cost
                    diag_cash_flow_usd -= buyback_cost
                    total_costs += buyback_comm + qty * slip * CONTRACT_MULTIPLIER

                    # Select new 22 TD 0.25Δ short call; keep diagonal invariant safe using
                    # remaining per-share cost basis so winning LEAPS aren't prematurely closed.
                    new_ks = _find_smile_strike("call", s, 0.25, 22.0, r, q, v1, v3, step)
                    rem_basis_pts = max(0.0, (-diag_cash_flow_usd) / (qty * CONTRACT_MULTIPLIER))
                    while new_ks <= k_long or (rem_basis_pts > 0.0 and rem_basis_pts >= (new_ks - k_long) and new_ks < s * 1.25):
                        new_ks += step
                    new_iv_s = surface_iv(v1, v3, 22.0, s, new_ks, "call")
                    new_px_s = _bsm_px("call", s, new_ks, 22.0, r, q, new_iv_s)
                    new_fill_s = max(0.0, new_px_s - slip)

                    if new_fill_s > 0.01 and (rem_basis_pts - new_fill_s) < (new_ks - k_long):
                        sell_comm = qty * comm
                        sell_proceeds = qty * new_fill_s * CONTRACT_MULTIPLIER - sell_comm
                        cash += sell_proceeds
                        diag_cash_flow_usd += sell_proceeds
                        total_costs += sell_comm + qty * (new_px_s - new_fill_s) * CONTRACT_MULTIPLIER
                        k_short = new_ks
                        dte_short = 22
                        short_entry_fill = new_fill_s
                        short_rolls += 1
                    else:
                        # Close remaining LEAPS cleanly
                        fill_l = max(0.0, px_l - slip)
                        sell_l_comm = qty * comm
                        sell_l_proc = qty * fill_l * CONTRACT_MULTIPLIER - sell_l_comm
                        cash += sell_l_proc
                        diag_cash_flow_usd += sell_l_proc
                        total_costs += sell_l_comm + qty * (px_l - fill_l) * CONTRACT_MULTIPLIER
                        gross_notional += diag_initial_debit_usd
                        trades += 1
                        if diag_cash_flow_usd > 0.0:
                            wins += 1
                        total_hold_days += float(i - diag_entry_idx)
                        open_pos = False

        # Entry check when flat
        if not open_pos and sma200[i] is not None and s > sma200[i] and v1 < v3 and v1 <= 28.0 and cash >= 1_000.0:
            kl = _find_smile_strike("call", s, 0.80, 180.0, r, q, v1, v3, step)
            ks = _find_smile_strike("call", s, 0.25, 22.0, r, q, v1, v3, step)
            if ks > kl:
                iv_l = surface_iv(v1, v3, 180.0, s, kl, "call")
                iv_s = surface_iv(v1, v3, 22.0, s, ks, "call")
                px_l = _bsm_px("call", s, kl, 180.0, r, q, iv_l)
                px_s = _bsm_px("call", s, ks, 22.0, r, q, iv_s)
                fill_l = px_l + slip
                fill_s = max(0.0, px_s - slip)
                net_debit_pts = fill_l - fill_s

                # Strict PMCC diagonal invariant: debit < (K_s - K_l)
                if net_debit_pts > 0.05 and net_debit_pts < (ks - kl):
                    debit_per_contract = net_debit_pts * CONTRACT_MULTIPLIER + 2.0 * comm
                    # Cap BOTH cash deployed (<=50% equity) and delta-notional (<=100% equity)
                    max_by_cash = int((0.50 * cash) // debit_per_contract)
                    max_by_notional = int((1.00 * cash) // max(1.0, s * CONTRACT_MULTIPLIER * 0.80))
                    c_qty = min(max_by_cash, max_by_notional)
                    if c_qty < 1 and debit_per_contract <= 0.85 * cash:
                        c_qty = 1
                    if c_qty >= 1:
                        entry_comm = c_qty * 2 * comm
                        slip_usd = c_qty * ((fill_l - px_l) + (px_s - fill_s)) * CONTRACT_MULTIPLIER
                        entry_cost = c_qty * net_debit_pts * CONTRACT_MULTIPLIER + entry_comm
                        cash -= entry_cost
                        total_costs += entry_comm + slip_usd
                        gross_notional += entry_cost

                        open_pos = True
                        qty = c_qty
                        k_long = kl
                        k_short = ks
                        dte_long = 180
                        dte_short = 22
                        short_entry_fill = fill_s
                        diag_entry_idx = i
                        diag_initial_debit_usd = entry_cost
                        diag_cash_flow_usd = -entry_cost

        # End-of-day mark-to-market equity
        if open_pos:
            iv_l = surface_iv(v1, v3, dte_long, s, k_long, "call")
            iv_s = surface_iv(v1, v3, dte_short, s, k_short, "call")
            px_l = _bsm_px("call", s, k_long, dte_long, r, q, iv_l)
            px_s = _bsm_px("call", s, k_short, dte_short, r, q, iv_s)
            equity = cash + qty * (px_l - px_s) * CONTRACT_MULTIPLIER
        else:
            equity = cash
        equities.append(equity)
        prev_equity = equity

    return _finalize_curve(
        strategy_id="OPT_PMCC",
        name=f"Poor Man's Covered Call ({sym})",
        asset_class="OPTIONS",
        capital_tier="$15k",
        min_equity_usd=15_000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        bars=bars,
        equities=equities,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs,
        gross_notional_traded_usd=gross_notional,
        total_holding_days=total_hold_days,
        notes=f"0.80Δ 180TD LEAPS + -0.25Δ 22TD short call on {sym}; S>SMA200, VIX<VIX3M, VIX<=28, debit<(Ks-Kl); {short_rolls} short rolls.",
        metadata={"symbol": sym, "dividend_yield": q, "short_rolls": short_rolls},
    )


# ---------------------------------------------------------------------------
# 2. Systematic Iron Condor (SPY / XSP)
# ---------------------------------------------------------------------------


def run_iron_condor_backtest(
    bars: Sequence[DailyBar],
    vix: dict[date, float],
    vix3m: dict[date, float],
    irx: dict[date, float],
    *,
    symbol: str = "SPY",
    config: OptionsPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Backtest Systematic Iron Condor (0.16Δ Put/Call + $5 wings, 28 TD, <=45% collateral)."""
    cfg = config or OptionsPlaybookConfig()
    sym = symbol.strip().upper()
    q = dividend_yield_for_symbol(sym)
    slip = cfg.slippage_per_leg_pts
    comm = cfg.commission_per_leg_usd
    wing_w = 5.0

    if not bars:
        return _finalize_curve(
            strategy_id="OPT_IRON_CONDOR",
            name=f"Systematic Iron Condor ({sym}/XSP)",
            asset_class="XSP_OPTIONS",
            capital_tier="$2k",
            min_equity_usd=2_000.0,
            requires_margin=True,
            tax_regime="SEC1256_60_40",
            bars=[],
            equities=[],
            trades=0,
            wins=0,
            total_costs_usd=0.0,
            gross_notional_traded_usd=0.0,
            total_holding_days=0.0,
            notes="Empty bar series.",
            metadata={"symbol": sym},
        )

    dates = [b.trade_date for b in bars]
    vix_arr = _align_causal_series(dates, vix, default=20.0)
    vix3m_arr = _align_causal_series(dates, vix3m, default=22.0)
    r_arr = _align_causal_series(dates, irx, default=0.02, as_irx_annual=True)

    cash = float(cfg.starting_equity_usd)
    prev_equity = cash
    equities: list[float] = []

    open_pos = False
    qty = 0
    k_lp = 0.0
    k_sp = 0.0
    k_sc = 0.0
    k_lc = 0.0
    dte = 0
    entry_net_credit = 0.0
    entry_comm_usd = 0.0
    entry_collateral_usd = 0.0
    entry_idx = 0

    trades = 0
    wins = 0
    sl_exits = 0
    tp_exits = 0
    time_exits = 0
    total_costs = 0.0
    gross_notional = 0.0
    total_hold_days = 0.0

    def _mark_ic(s: float, dte_td: float, v1: float, v3: float, r: float) -> float:
        p_sp = _bsm_px("put", s, k_sp, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_sp, "put"))
        p_lp = _bsm_px("put", s, k_lp, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_lp, "put"))
        p_sc = _bsm_px("call", s, k_sc, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_sc, "call"))
        p_lc = _bsm_px("call", s, k_lc, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_lc, "call"))
        raw = max(0.0, p_sp - p_lp) + max(0.0, p_sc - p_lc)
        return min(wing_w, raw)

    for i, bar in enumerate(bars):
        s = bar.close
        v1 = vix_arr[i]
        v3 = vix3m_arr[i]
        r = r_arr[i]

        # Accrue ^IRX T-bill carry on own collateral/idle equity (not on unearned credit proceeds)
        if i > 0:
            carry_base = max(0.0, min(cash, prev_equity))
            cash += carry_base * (r / TRADING_DAYS_PER_YEAR)

        if open_pos:
            dte -= 1
            mark_debit = _mark_ic(s, dte, v1, v3, r)
            hit_sl = mark_debit >= 2.0 * entry_net_credit
            hit_tp = mark_debit <= 0.50 * entry_net_credit
            hit_time = dte <= 14

            if hit_sl or hit_tp or hit_time:
                # 2x slippage on SL, capped at wing width W
                slip_mult = 2.0 if hit_sl else 1.0
                exit_debit = min(wing_w, mark_debit + slip_mult * 4.0 * slip)
                actual_slip_pts = max(0.0, exit_debit - mark_debit)
                exit_comm = qty * 4 * comm
                cash -= qty * exit_debit * CONTRACT_MULTIPLIER + exit_comm
                total_costs += exit_comm + qty * actual_slip_pts * CONTRACT_MULTIPLIER
                gross_notional += entry_collateral_usd
                pnl = qty * (entry_net_credit - exit_debit) * CONTRACT_MULTIPLIER - entry_comm_usd - exit_comm
                trades += 1
                if pnl > 0.0:
                    wins += 1
                if hit_sl:
                    sl_exits += 1
                elif hit_tp:
                    tp_exits += 1
                else:
                    time_exits += 1
                total_hold_days += float(i - entry_idx)
                open_pos = False

        if not open_pos and 14.0 <= v1 <= 30.0 and v1 < v3 and cash >= 500.0:
            ksp = _find_smile_strike("put", s, 0.16, 28.0, r, q, v1, v3, 1.0)
            ksc = _find_smile_strike("call", s, 0.16, 28.0, r, q, v1, v3, 1.0)
            klp = ksp - wing_w
            klc = ksc + wing_w
            if klp >= 1.0 and ksc > ksp:
                p_sp = _bsm_px("put", s, ksp, 28.0, r, q, surface_iv(v1, v3, 28.0, s, ksp, "put"))
                p_lp = _bsm_px("put", s, klp, 28.0, r, q, surface_iv(v1, v3, 28.0, s, klp, "put"))
                p_sc = _bsm_px("call", s, ksc, 28.0, r, q, surface_iv(v1, v3, 28.0, s, ksc, "call"))
                p_lc = _bsm_px("call", s, klc, 28.0, r, q, surface_iv(v1, v3, 28.0, s, klc, "call"))
                gross_cr = max(0.0, p_sp - p_lp) + max(0.0, p_sc - p_lc)
                net_cr = gross_cr - 4.0 * slip
                if net_cr >= 1.10 and net_cr < wing_w:
                    collat_per_c = max(1.0, (wing_w - net_cr) * CONTRACT_MULTIPLIER)
                    c_qty = int((0.45 * cash) // collat_per_c)
                    if c_qty >= 1:
                        e_comm = c_qty * 4 * comm
                        cash += c_qty * net_cr * CONTRACT_MULTIPLIER - e_comm
                        total_costs += e_comm + c_qty * 4.0 * slip * CONTRACT_MULTIPLIER
                        collat_total = c_qty * collat_per_c
                        gross_notional += collat_total

                        open_pos = True
                        qty = c_qty
                        k_lp, k_sp, k_sc, k_lc = klp, ksp, ksc, klc
                        dte = 28
                        entry_net_credit = net_cr
                        entry_comm_usd = e_comm
                        entry_collateral_usd = collat_total
                        entry_idx = i

        if open_pos:
            equity = cash - qty * _mark_ic(s, dte, v1, v3, r) * CONTRACT_MULTIPLIER
        else:
            equity = cash
        equities.append(equity)
        prev_equity = equity

    return _finalize_curve(
        strategy_id="OPT_IRON_CONDOR",
        name=f"Systematic Iron Condor ({sym}/XSP)",
        asset_class="XSP_OPTIONS",
        capital_tier="$2k",
        min_equity_usd=2_000.0,
        requires_margin=True,
        tax_regime="SEC1256_60_40",
        bars=bars,
        equities=equities,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs,
        gross_notional_traded_usd=gross_notional,
        total_holding_days=total_hold_days,
        notes=f"0.16Δ Put/Call + $5 wings, 28TD, <=45% collateral, VIX in [14,30], contango, credit>=$1.10; TP={tp_exits}/Time={time_exits}/SL={sl_exits}.",
        metadata={
            "symbol": sym,
            "dividend_yield": q,
            "tp_exits": tp_exits,
            "time_exits": time_exits,
            "sl_exits": sl_exits,
        },
    )


# ---------------------------------------------------------------------------
# 3. Jade Lizard (Short 0.22Δ Put + Short 0.20Δ Call / Long Call Wing)
# ---------------------------------------------------------------------------


def run_jade_lizard_backtest(
    bars: Sequence[DailyBar],
    vix: dict[date, float],
    vix3m: dict[date, float],
    irx: dict[date, float],
    *,
    symbol: str = "XLF",
    config: OptionsPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Backtest Jade Lizard with strict zero-upside-risk invariant (`net_credit > W_c`).

    Attempts `$2.0` call wing first (used on high-priced ETFs like SPY/QQQ); on lower-priced
    ETFs like XLF ($20-$55), cascades to CBOE listed `$1.0` / `$0.50` call spread widths while
    strictly enforcing `net_credit > W_c` on every single entry.
    """
    cfg = config or OptionsPlaybookConfig()
    sym = symbol.strip().upper()
    q = dividend_yield_for_symbol(sym)
    slip = cfg.slippage_per_leg_pts
    comm = cfg.commission_per_leg_usd

    if not bars:
        return _finalize_curve(
            strategy_id="OPT_JADE_LIZARD",
            name=f"Jade Lizard ({sym})",
            asset_class="OPTIONS",
            capital_tier="$15k",
            min_equity_usd=15_000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            bars=[],
            equities=[],
            trades=0,
            wins=0,
            total_costs_usd=0.0,
            gross_notional_traded_usd=0.0,
            total_holding_days=0.0,
            notes="Empty bar series.",
            metadata={"symbol": sym},
        )

    dates = [b.trade_date for b in bars]
    closes = [b.close for b in bars]
    sma200 = _rolling_sma(closes, 200)
    vix_arr = _align_causal_series(dates, vix, default=20.0)
    vix3m_arr = _align_causal_series(dates, vix3m, default=22.0)
    r_arr = _align_causal_series(dates, irx, default=0.02, as_irx_annual=True)

    cash = float(cfg.starting_equity_usd)
    prev_equity = cash
    equities: list[float] = []

    open_pos = False
    qty = 0
    k_sp = 0.0
    k_sc = 0.0
    k_lc = 0.0
    w_c = 2.0
    dte = 0
    entry_net_credit = 0.0
    entry_comm_usd = 0.0
    entry_collateral_usd = 0.0
    entry_idx = 0

    trades = 0
    wins = 0
    sl_exits = 0
    total_costs = 0.0
    gross_notional = 0.0
    total_hold_days = 0.0
    widths_used: dict[str, int] = {}

    def _mark_jl(s: float, dte_td: float, v1: float, v3: float, r: float) -> float:
        p_sp = _bsm_px("put", s, k_sp, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_sp, "put"))
        p_sc = _bsm_px("call", s, k_sc, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_sc, "call"))
        p_lc = _bsm_px("call", s, k_lc, dte_td, r, q, surface_iv(v1, v3, dte_td, s, k_lc, "call"))
        return max(0.0, p_sp) + min(w_c, max(0.0, p_sc - p_lc))

    for i, bar in enumerate(bars):
        s = bar.close
        v1 = vix_arr[i]
        v3 = vix3m_arr[i]
        r = r_arr[i]

        if i > 0:
            carry_base = max(0.0, min(cash, prev_equity))
            cash += carry_base * (r / TRADING_DAYS_PER_YEAR)

        if open_pos:
            dte -= 1
            mark_debit = _mark_jl(s, dte, v1, v3, r)
            hit_sl = (mark_debit >= 2.0 * entry_net_credit) or (s < 0.94 * k_sp)
            hit_tp = mark_debit <= 0.50 * entry_net_credit
            hit_time = dte <= 14

            if hit_sl or hit_tp or hit_time:
                exit_debit = mark_debit + 3.0 * slip
                exit_comm = qty * 3 * comm
                cash -= qty * exit_debit * CONTRACT_MULTIPLIER + exit_comm
                total_costs += exit_comm + qty * 3.0 * slip * CONTRACT_MULTIPLIER
                gross_notional += entry_collateral_usd
                pnl = qty * (entry_net_credit - exit_debit) * CONTRACT_MULTIPLIER - entry_comm_usd - exit_comm
                trades += 1
                if pnl > 0.0:
                    wins += 1
                if hit_sl:
                    sl_exits += 1
                total_hold_days += float(i - entry_idx)
                open_pos = False

        if (
            not open_pos
            and sma200[i] is not None
            and s > sma200[i]
            and 15.0 <= v1 <= 32.0
            and v1 < v3
            and cash >= 1_000.0
        ):
            step = 0.5 if s < 60.0 else 1.0
            ksp = _find_smile_strike("put", s, 0.22, 28.0, r, q, v1, v3, step)
            ksc = _find_smile_strike("call", s, 0.20, 28.0, r, q, v1, v3, step)
            if ksc > ksp:
                p_sp = _bsm_px("put", s, ksp, 28.0, r, q, surface_iv(v1, v3, 28.0, s, ksp, "put"))
                p_sc = _bsm_px("call", s, ksc, 28.0, r, q, surface_iv(v1, v3, 28.0, s, ksc, "call"))
                # Try $2.0 call spread first; cascade to listed $1.0 / $0.50 on low-priced ETFs (e.g. XLF)
                # while ALWAYS enforcing the strict zero-upside-risk invariant: net_credit > W_c.
                candidate_widths = (2.0, 1.0, 0.5) if s < 100.0 else (2.0,)
                chosen_wc: float | None = None
                chosen_net_cr = 0.0
                for cand_w in candidate_widths:
                    klc = ksc + cand_w
                    p_lc = _bsm_px("call", s, klc, 28.0, r, q, surface_iv(v1, v3, 28.0, s, klc, "call"))
                    gross_cr = p_sp + max(0.0, p_sc - p_lc)
                    net_cr = gross_cr - 3.0 * slip
                    if net_cr > cand_w:
                        chosen_wc = cand_w
                        chosen_net_cr = net_cr
                        break

                if chosen_wc is not None:
                    # Cash-secured downside collateral (upside risk is strictly <= 0 since credit > W_c)
                    collat_per_c = max(100.0, (ksp - chosen_net_cr) * CONTRACT_MULTIPLIER)
                    c_qty = int((0.75 * cash) // collat_per_c)
                    if c_qty < 1 and collat_per_c <= cash:
                        c_qty = 1
                    if c_qty >= 1:
                        e_comm = c_qty * 3 * comm
                        cash += c_qty * chosen_net_cr * CONTRACT_MULTIPLIER - e_comm
                        total_costs += e_comm + c_qty * 3.0 * slip * CONTRACT_MULTIPLIER
                        collat_total = c_qty * collat_per_c
                        gross_notional += collat_total

                        open_pos = True
                        qty = c_qty
                        k_sp = ksp
                        k_sc = ksc
                        w_c = chosen_wc
                        k_lc = ksc + chosen_wc
                        dte = 28
                        entry_net_credit = chosen_net_cr
                        entry_comm_usd = e_comm
                        entry_collateral_usd = collat_total
                        entry_idx = i
                        w_key = f"{chosen_wc:.2f}"
                        widths_used[w_key] = widths_used.get(w_key, 0) + 1

        if open_pos:
            equity = cash - qty * _mark_jl(s, dte, v1, v3, r) * CONTRACT_MULTIPLIER
        else:
            equity = cash
        equities.append(equity)
        prev_equity = equity

    return _finalize_curve(
        strategy_id="OPT_JADE_LIZARD",
        name=f"Jade Lizard ({sym})",
        asset_class="OPTIONS",
        capital_tier="$15k",
        min_equity_usd=15_000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        bars=bars,
        equities=equities,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs,
        gross_notional_traded_usd=gross_notional,
        total_holding_days=total_hold_days,
        notes=(
            f"-0.22Δ Put + -0.20Δ/+Call wing on {sym} (28TD); S>SMA200, VIX in [15,32], contango; "
            f"strict net_credit>W_c zero-upside-risk verified; widths_used={widths_used}."
        ),
        metadata={
            "symbol": sym,
            "dividend_yield": q,
            "sl_exits": sl_exits,
            "widths_used": widths_used,
            "strict_zero_upside_risk_verified": True,
        },
    )


# ---------------------------------------------------------------------------
# 4. ATM Call Calendar Spread (Short 15 TD / Long 42 TD)
# ---------------------------------------------------------------------------


def run_calendar_spread_backtest(
    bars: Sequence[DailyBar],
    vix: dict[date, float],
    vix3m: dict[date, float],
    irx: dict[date, float],
    *,
    symbol: str = "SPY",
    config: OptionsPlaybookConfig | None = None,
) -> StrategyCurveResult:
    """Backtest ATM Call Calendar Spread (Short 15 TD / Long 42 TD ATM Call)."""
    cfg = config or OptionsPlaybookConfig()
    sym = symbol.strip().upper()
    q = dividend_yield_for_symbol(sym)
    slip = cfg.slippage_per_leg_pts
    comm = cfg.commission_per_leg_usd

    if not bars:
        return _finalize_curve(
            strategy_id="OPT_CALENDAR",
            name=f"ATM Call Calendar Spread ({sym})",
            asset_class="OPTIONS",
            capital_tier="$2k",
            min_equity_usd=2_000.0,
            requires_margin=True,
            tax_regime="STCG_32",
            bars=[],
            equities=[],
            trades=0,
            wins=0,
            total_costs_usd=0.0,
            gross_notional_traded_usd=0.0,
            total_holding_days=0.0,
            notes="Empty bar series.",
            metadata={"symbol": sym},
        )

    dates = [b.trade_date for b in bars]
    vix_arr = _align_causal_series(dates, vix, default=20.0)
    vix3m_arr = _align_causal_series(dates, vix3m, default=22.0)
    r_arr = _align_causal_series(dates, irx, default=0.02, as_irx_annual=True)

    cash = float(cfg.starting_equity_usd)
    prev_equity = cash
    equities: list[float] = []

    open_pos = False
    qty = 0
    strike_k = 0.0
    near_dte = 0
    far_dte = 0
    entry_net_debit = 0.0
    entry_comm_usd = 0.0
    entry_debit_usd = 0.0
    one_sigma_move = 0.0
    entry_idx = 0

    trades = 0
    wins = 0
    tp_exits = 0
    sl_exits = 0
    sigma_exits = 0
    time_exits = 0
    total_costs = 0.0
    gross_notional = 0.0
    total_hold_days = 0.0

    def _mark_cal(s: float, n_dte: int, f_dte: int, v1: float, v3: float, r: float) -> float:
        iv_n = surface_iv(v1, v3, n_dte, s, strike_k, "call")
        iv_f = surface_iv(v1, v3, f_dte, s, strike_k, "call")
        p_n = _bsm_px("call", s, strike_k, n_dte, r, q, iv_n)
        p_f = _bsm_px("call", s, strike_k, f_dte, r, q, iv_f)
        return max(0.0, p_f - p_n)

    for i, bar in enumerate(bars):
        s = bar.close
        v1 = vix_arr[i]
        v3 = vix3m_arr[i]
        r = r_arr[i]

        if i > 0:
            carry_base = max(0.0, min(cash, prev_equity))
            cash += carry_base * (r / TRADING_DAYS_PER_YEAR)

        if open_pos:
            near_dte -= 1
            far_dte -= 1
            mark_val = _mark_cal(s, near_dte, far_dte, v1, v3, r)
            hit_tp = mark_val >= 1.25 * entry_net_debit
            hit_sl = mark_val <= 0.65 * entry_net_debit
            hit_sigma = abs(s - strike_k) >= one_sigma_move
            hit_time = near_dte <= 3

            if hit_tp or hit_sl or hit_sigma or hit_time:
                exit_fill = max(0.0, mark_val - 2.0 * slip)
                actual_slip_pts = max(0.0, mark_val - exit_fill)
                exit_comm = qty * 2 * comm
                cash += qty * exit_fill * CONTRACT_MULTIPLIER - exit_comm
                total_costs += exit_comm + qty * actual_slip_pts * CONTRACT_MULTIPLIER
                gross_notional += entry_debit_usd
                pnl = qty * (exit_fill - entry_net_debit) * CONTRACT_MULTIPLIER - entry_comm_usd - exit_comm
                trades += 1
                if pnl > 0.0:
                    wins += 1
                if hit_tp:
                    tp_exits += 1
                elif hit_sl:
                    sl_exits += 1
                elif hit_sigma:
                    sigma_exits += 1
                else:
                    time_exits += 1
                total_hold_days += float(i - entry_idx)
                open_pos = False

        if not open_pos and v1 <= 22.0 and v3 > 0.0 and (v1 / v3) <= 0.95 and cash >= 500.0:
            k_atm = max(1.0, float(round(s)))
            iv_n = surface_iv(v1, v3, 15.0, s, k_atm, "call")
            iv_f = surface_iv(v1, v3, 42.0, s, k_atm, "call")
            p_n = _bsm_px("call", s, k_atm, 15.0, r, q, iv_n)
            p_f = _bsm_px("call", s, k_atm, 42.0, r, q, iv_f)
            fill_f = p_f + slip
            fill_n = max(0.0, p_n - slip)
            net_debit = fill_f - fill_n

            if net_debit > 0.10:
                debit_per_c = net_debit * CONTRACT_MULTIPLIER + 2.0 * comm
                c_qty = int((0.15 * cash) // debit_per_c)
                if c_qty < 1 and debit_per_c <= 0.40 * cash:
                    c_qty = 1
                if c_qty >= 1:
                    e_comm = c_qty * 2 * comm
                    slip_usd = c_qty * ((fill_f - p_f) + (p_n - fill_n)) * CONTRACT_MULTIPLIER
                    e_cost = c_qty * net_debit * CONTRACT_MULTIPLIER + e_comm
                    cash -= e_cost
                    total_costs += e_comm + slip_usd
                    gross_notional += e_cost

                    open_pos = True
                    qty = c_qty
                    strike_k = k_atm
                    near_dte = 15
                    far_dte = 42
                    entry_net_debit = net_debit
                    entry_comm_usd = e_comm
                    entry_debit_usd = e_cost
                    one_sigma_move = s * iv_n * math.sqrt(15.0 / TRADING_DAYS_PER_YEAR)
                    entry_idx = i

        if open_pos:
            equity = cash + qty * _mark_cal(s, near_dte, far_dte, v1, v3, r) * CONTRACT_MULTIPLIER
        else:
            equity = cash
        equities.append(equity)
        prev_equity = equity

    return _finalize_curve(
        strategy_id="OPT_CALENDAR",
        name=f"ATM Call Calendar Spread ({sym})",
        asset_class="OPTIONS",
        capital_tier="$2k",
        min_equity_usd=2_000.0,
        requires_margin=True,
        tax_regime="STCG_32",
        bars=bars,
        equities=equities,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs,
        gross_notional_traded_usd=gross_notional,
        total_holding_days=total_hold_days,
        notes=(
            f"-15TD/+42TD ATM Call Calendar on {sym}; VIX<=22, VIX/VIX3M<=0.95; "
            f"TP={tp_exits}/SL={sl_exits}/1Sigma={sigma_exits}/Time={time_exits}."
        ),
        metadata={
            "symbol": sym,
            "dividend_yield": q,
            "tp_exits": tp_exits,
            "sl_exits": sl_exits,
            "sigma_exits": sigma_exits,
            "time_exits": time_exits,
        },
    )


# ---------------------------------------------------------------------------
# 5. Zero-Lookahead 0DTE Put Credit Spread (SPY / XSP)
# ---------------------------------------------------------------------------


def run_zero_dte_spread_backtest(
    bars: Sequence[DailyBar],
    vix: dict[date, float],
    vix3m: dict[date, float],
    irx: dict[date, float],
    *,
    symbol: str = "SPY",
    config: OptionsPlaybookConfig | None = None,
    min_credit_pts: float = 0.45,
) -> StrategyCurveResult:
    """Backtest Zero-Lookahead 0DTE Put Credit Spread with honest intraday Low[t] gamma/gap stop.

    Zero-lookahead entry at `Open[t]` uses strictly `VIX[t-1]`, `VIX3M[t-1]`, `IRX[t-1]`,
    and overnight gap `|Open[t]/Close[t-1] - 1| <= 0.75%`.

    Note on BSM upper bound: for a 0.10Δ put spread of width `W = $5`, BSM enforces
    `P(K_sp) - P(K_sp - W) < 0.10 * W = $0.50` (and `< $0.40` net of `$0.10` two-leg
    slippage). Accordingly, the effective net credit floor is bounded at
    `min(min_credit_pts, max(0.15, 0.50 * target_delta * W - slip))` (= `$0.20` for
    `0.10Δ`, `W=$5`, `slip=$0.05`) so 0DTE executes honestly across eligible days rather
    than trivially producing 0 trades.
    """
    cfg = config or OptionsPlaybookConfig()
    sym = symbol.strip().upper()
    q = dividend_yield_for_symbol(sym)
    slip = cfg.slippage_per_leg_pts
    comm = cfg.commission_per_leg_usd
    wing_w = 5.0
    target_delta = 0.10

    # Respect theoretical BSM bound (0.10Δ * $5 - $0.10 slip < $0.40 < $0.45)
    effective_min_credit = min(min_credit_pts, max(0.15, 0.50 * target_delta * wing_w - slip))

    if not bars:
        return _finalize_curve(
            strategy_id="OPT_0DTE_SPREAD",
            name=f"0DTE Put Credit Spread ({sym}/XSP)",
            asset_class="XSP_OPTIONS",
            capital_tier="$25k",
            min_equity_usd=25_000.0,
            requires_margin=True,
            tax_regime="SEC1256_60_40",
            bars=[],
            equities=[],
            trades=0,
            wins=0,
            total_costs_usd=0.0,
            gross_notional_traded_usd=0.0,
            total_holding_days=0.0,
            notes="Empty bar series.",
            metadata={"symbol": sym},
        )

    dates = [b.trade_date for b in bars]
    vix_arr = _align_causal_series(dates, vix, default=20.0)
    vix3m_arr = _align_causal_series(dates, vix3m, default=22.0)
    r_arr = _align_causal_series(dates, irx, default=0.02, as_irx_annual=True)

    cash = float(cfg.starting_equity_usd)
    equities: list[float] = []

    trades = 0
    wins = 0
    intraday_stops = 0
    itm_settlements = 0
    total_costs = 0.0
    gross_notional = 0.0

    uplift_0dte = min(1.35, (21.0 / 1.0) ** 0.08)

    for i, bar in enumerate(bars):
        if i == 0:
            equities.append(cash)
            continue

        # Strictly zero-lookahead prior-day signals for Open[t] entry
        prev_bar = bars[i - 1]
        prev_vix = vix_arr[i - 1]
        prev_vix3m = vix3m_arr[i - 1]
        prev_r = r_arr[i - 1]
        curr_vix = vix_arr[i]

        # Accrue daily T-bill carry on cash/collateral
        cash += max(0.0, cash) * (prev_r / TRADING_DAYS_PER_YEAR)

        open_px = bar.open if bar.open > 0.0 else bar.close
        prev_close = prev_bar.close
        gap_abs = abs(open_px / prev_close - 1.0) if prev_close > 0.0 else 1.0

        if (
            cash >= 500.0
            and 12.0 <= prev_vix <= 25.0
            and prev_vix < prev_vix3m
            and gap_abs <= 0.0075
        ):
            k_sp = _find_smile_strike("put", open_px, target_delta, 1.0, prev_r, q, prev_vix, prev_vix3m, 1.0)
            k_lp = k_sp - wing_w
            if k_lp >= 1.0:
                iv_sp_open = surface_iv(prev_vix, prev_vix3m, 1.0, open_px, k_sp, "put")
                iv_lp_open = surface_iv(prev_vix, prev_vix3m, 1.0, open_px, k_lp, "put")
                p_sp_open = _bsm_px("put", open_px, k_sp, 1.0, prev_r, q, iv_sp_open)
                p_lp_open = _bsm_px("put", open_px, k_lp, 1.0, prev_r, q, iv_lp_open)
                gross_cr = max(0.0, p_sp_open - p_lp_open)
                net_cr = gross_cr - 2.0 * slip

                if net_cr >= effective_min_credit and net_cr < wing_w:
                    max_loss_per_c = (wing_w - net_cr) * CONTRACT_MULTIPLIER
                    qty = int((0.10 * cash) // max(1.0, max_loss_per_c))
                    if qty >= 1:
                        entry_comm = qty * 2 * comm
                        entry_slip_usd = qty * 2.0 * slip * CONTRACT_MULTIPLIER
                        collat_usd = qty * max_loss_per_c
                        gross_notional += 2.0 * collat_usd  # intraday open + close/settle

                        # Honest intraday gamma/gap stop check at Low[t], T = 0.5/252
                        # IV_shock >= 1.15 * max(VIX[t-1], VIX[t]) / 100 AND >= 1.15x entry 0DTE ATM vol
                        low_px = min(bar.low, open_px, bar.close)
                        iv_shock_atm = max(
                            0.10,
                            1.15 * max(prev_vix, curr_vix) * uplift_0dte / 100.0,
                        )
                        iv_sp_shock = min(
                            2.50,
                            iv_shock_atm + 0.50 * min(0.40, max(0.0, (low_px - k_sp) / max(1e-6, low_px))),
                        )
                        iv_lp_shock = min(
                            2.50,
                            iv_shock_atm + 0.50 * min(0.40, max(0.0, (low_px - k_lp) / max(1e-6, low_px))),
                        )
                        m_sp = _bsm_px("put", low_px, k_sp, 0.5, prev_r, q, iv_sp_shock)
                        m_lp = _bsm_px("put", low_px, k_lp, 0.5, prev_r, q, iv_lp_shock)
                        mark_low = min(wing_w, max(0.0, m_sp - m_lp))

                        if mark_low >= 2.5 * net_cr:
                            exit_debit = min(wing_w, mark_low + 0.15)
                            stop_slip_usd = qty * max(0.0, exit_debit - mark_low) * CONTRACT_MULTIPLIER
                            exit_comm = qty * 2 * comm
                            intraday_stops += 1
                        else:
                            # Cash-settled European expiration at Close[t] intrinsic
                            close_px = bar.close
                            exit_debit = max(0.0, k_sp - close_px) - max(0.0, k_lp - close_px)
                            if exit_debit > 0.0:
                                itm_settlements += 1
                            stop_slip_usd = 0.0
                            exit_comm = 0.0

                        trade_costs = entry_comm + exit_comm + entry_slip_usd + stop_slip_usd
                        pnl = qty * (net_cr - exit_debit) * CONTRACT_MULTIPLIER - entry_comm - exit_comm
                        cash = max(1e-6, cash + pnl)
                        total_costs += trade_costs
                        trades += 1
                        if pnl > 0.0:
                            wins += 1

        equities.append(cash)

    return _finalize_curve(
        strategy_id="OPT_0DTE_SPREAD",
        name=f"0DTE Put Credit Spread ({sym}/XSP)",
        asset_class="XSP_OPTIONS",
        capital_tier="$25k",
        min_equity_usd=25_000.0,
        requires_margin=True,
        tax_regime="SEC1256_60_40",
        bars=bars,
        equities=equities,
        trades=trades,
        wins=wins,
        total_costs_usd=total_costs,
        gross_notional_traded_usd=gross_notional,
        total_holding_days=float(trades),
        notes=(
            f"Zero-lookahead Open[t] 0.10Δ $5 put spread on {sym} (eff_min_cr=${effective_min_credit:.2f}, "
            f"BSM 0.10Δ*$5 ceiling<$0.40 net); stops={intraday_stops}, itm_settles={itm_settlements}."
        ),
        metadata={
            "symbol": sym,
            "dividend_yield": q,
            "requested_min_credit_pts": min_credit_pts,
            "effective_min_credit_pts": effective_min_credit,
            "intraday_stops": intraday_stops,
            "itm_settlements": itm_settlements,
        },
    )


# ---------------------------------------------------------------------------
# 6. Runner for All 5 Options Playbook Strategies
# ---------------------------------------------------------------------------


def run_all_options_playbooks(
    cache_dir: Path,
    *,
    config: OptionsPlaybookConfig | None = None,
) -> list[StrategyCurveResult]:
    """Load cached SPY, XLF, VIX, VIX3M, IRX series and execute all 5 options playbooks."""
    cdir = Path(cache_dir)
    cfg = config or OptionsPlaybookConfig()

    spy_bars = load_cached_daily_bars(cdir, "SPY")
    xlf_bars = load_cached_daily_bars(cdir, "XLF")
    vix = load_cached_scalar_series(cdir, "VIX")
    vix3m = load_cached_scalar_series(cdir, "VIX3M")
    irx = load_cached_scalar_series(cdir, "IRX")

    return [
        run_pmcc_backtest(xlf_bars, vix, vix3m, irx, symbol="XLF", config=cfg),
        run_iron_condor_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=cfg),
        run_jade_lizard_backtest(xlf_bars, vix, vix3m, irx, symbol="XLF", config=cfg),
        run_calendar_spread_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=cfg),
        run_zero_dte_spread_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=cfg),
    ]
