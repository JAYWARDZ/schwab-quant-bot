"""1:1 Python Black-Scholes-Merton (BSM) vanilla options engine matching `rust/schwab_core/src/options.rs`.

Provides exact European Call/Put pricing with continuous dividend yield `q`, all 5 Greeks
(`delta`, `gamma`, `theta_per_day`, `vega_per_1pct`, `rho_per_1pct`), hybrid Newton-Raphson +
bisection Implied Volatility (`IV`) inversion, strike-by-delta search, and a strictly passive,
zero-leverage cash-secured option quote gate (research / paper validation only — zero execution).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

CONTRACT_MULTIPLIER: float = 100.0
SCHWAB_OPTION_COMMISSION_USD: float = 0.65

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class OptionValuation:
    """1:1 Python twin of Rust `OptionValuation`."""

    option_type: OptionType
    price: float
    delta: float
    gamma: float
    theta_per_day: float
    vega_per_1pct: float
    rho_per_1pct: float
    intrinsic: float
    extrinsic: float
    vanna: float = 0.0
    charm_per_day: float = 0.0
    vomma: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OptionQuoteGateConfig:
    """1:1 Python twin of Rust `OptionQuoteGateConfig`."""

    min_net_edge_usd_per_share: float = 0.05
    max_spread_pct: float = 0.12
    min_dte_days: float = 7.0
    max_dte_days: float = 60.0
    min_abs_delta: float = 0.15
    max_abs_delta: float = 0.40
    commission_per_contract_usd: float = SCHWAB_OPTION_COMMISSION_USD
    cash_collateral_budget_usd: float = 5_500.0
    contracts: int = 1
    owned_underlying_shares: int = 0
    max_abs_vanna: float = 0.0
    upcoming_dividend_usd: float = 0.0
    days_to_ex_div: float = 0.0


@dataclass(frozen=True)
class OptionDecision:
    """1:1 Python twin of Rust `OptionDecision` (zero execution, strictly passive LIMIT)."""

    action: Literal["PASSIVE_BUY_LIMIT", "PASSIVE_SELL_LIMIT", "NO_TRADE"]
    limit_price: float | None
    contracts: int
    net_edge_usd_total: float
    collateral_required_usd: float
    position_delta_shares: float
    position_theta_usd_day: float
    position_vega_usd_1pct: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_option_type(option_type: str) -> OptionType:
    norm = str(option_type).strip().lower()
    if norm == "call":
        return "call"
    if norm == "put":
        return "put"
    raise ValueError(f"Invalid option_type {option_type!r}: expected 'call' or 'put'")


def _all_finite(*vals: float) -> bool:
    return all(math.isfinite(v) for v in vals)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_price_and_greeks(
    option_type: OptionType,
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    dividend_yield: float,
    sigma: float,
) -> OptionValuation:
    """Full Black-Scholes-Merton European valuation + 5 Greeks (1:1 with Rust)."""
    ot = _normalize_option_type(option_type)
    if not _all_finite(spot, strike, t_years, rate, dividend_yield, sigma) or spot <= 0.0 or strike <= 0.0:
        return OptionValuation(ot, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    intrinsic = max(0.0, spot - strike) if ot == "call" else max(0.0, strike - spot)

    if t_years <= 0.0 or sigma <= 0.0:
        df_q = math.exp(-dividend_yield * max(0.0, t_years))
        df_r = math.exp(-rate * max(0.0, t_years))
        if ot == "call":
            price = max(0.0, spot * df_q - strike * df_r)
            delta = df_q if spot > strike else 0.0
        else:
            price = max(0.0, strike * df_r - spot * df_q)
            delta = -df_q if spot < strike else 0.0
        return OptionValuation(ot, price, delta, 0.0, 0.0, 0.0, 0.0, intrinsic, max(0.0, price - intrinsic))

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (rate - dividend_yield + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    df_q = math.exp(-dividend_yield * t_years)
    df_r = math.exp(-rate * t_years)
    pdf_d1 = norm_pdf(d1)
    cdf_d1 = norm_cdf(d1)
    cdf_d2 = norm_cdf(d2)
    d1_dt = (2.0 * (rate - dividend_yield) * t_years - d2 * vol_sqrt_t) / (2.0 * t_years * vol_sqrt_t)

    if ot == "call":
        price = max(0.0, spot * df_q * cdf_d1 - strike * df_r * cdf_d2)
        delta = df_q * cdf_d1
        theta_annual = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - rate * strike * df_r * cdf_d2
            + dividend_yield * spot * df_q * cdf_d1
        )
        rho_annual = strike * t_years * df_r * cdf_d2
        charm_annual = dividend_yield * df_q * cdf_d1 - df_q * pdf_d1 * d1_dt
    else:
        cdf_neg_d1 = norm_cdf(-d1)
        cdf_neg_d2 = norm_cdf(-d2)
        price = max(0.0, strike * df_r * cdf_neg_d2 - spot * df_q * cdf_neg_d1)
        # Symmetric tail-safe put delta (avoids cancellation in cdf_d1 - 1.0)
        delta = -df_q * cdf_neg_d1
        theta_annual = (
            -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
            + rate * strike * df_r * cdf_neg_d2
            - dividend_yield * spot * df_q * cdf_neg_d1
        )
        rho_annual = -strike * t_years * df_r * cdf_neg_d2
        charm_annual = -dividend_yield * df_q * cdf_neg_d1 - df_q * pdf_d1 * d1_dt

    gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t)
    vega_annual = spot * df_q * pdf_d1 * sqrt_t
    vanna = -df_q * pdf_d1 * d2 / sigma
    vomma = vega_annual * d1 * d2 / sigma

    return OptionValuation(
        option_type=ot,
        price=price,
        delta=delta,
        gamma=gamma,
        theta_per_day=theta_annual / 365.0,
        vega_per_1pct=vega_annual / 100.0,
        rho_per_1pct=rho_annual / 100.0,
        intrinsic=intrinsic,
        extrinsic=max(0.0, price - intrinsic),
        vanna=vanna,
        charm_per_day=charm_annual / 365.0,
        vomma=vomma,
    )


def _bsm_price_vega_vomma(
    ot: OptionType,
    spot: float,
    strike: float,
    t_years: float,
    sqrt_t: float,
    rate: float,
    dividend_yield: float,
    df_q: float,
    df_r: float,
    sigma: float,
) -> tuple[float, float, float]:
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (rate - dividend_yield + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    if ot == "call":
        price = max(0.0, spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2))
    else:
        price = max(0.0, strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1))
    vega = spot * df_q * norm_pdf(d1) * sqrt_t
    vomma = vega * d1 * d2 / sigma
    return price, vega, vomma


def _corrado_miller_seed(
    ot: OptionType,
    market_price: float,
    spot: float,
    strike: float,
    sqrt_t: float,
    df_q: float,
    df_r: float,
) -> float:
    f_disc = spot * df_q
    k_disc = strike * df_r
    call_eq = market_price if ot == "call" else market_price + f_disc - k_disc
    diff = f_disc - k_disc
    term1 = call_eq - 0.5 * diff
    rad = term1 * term1 - (diff * diff) / math.pi
    if rad >= 0.0 and (f_disc + k_disc) > 0.0:
        guess = (math.sqrt(2.0 * math.pi) / (f_disc + k_disc)) * (term1 + math.sqrt(rad)) / sqrt_t
        if math.isfinite(guess) and guess > 0.0:
            return max(0.01, min(5.0, guess))
    bs_guess = math.sqrt(2.0 * math.pi) * (market_price / spot) / sqrt_t
    if math.isfinite(bs_guess) and bs_guess > 0.0:
        return max(0.01, min(5.0, bs_guess))
    return 0.25


def implied_volatility_bsm(
    option_type: OptionType,
    market_price: float,
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    dividend_yield: float = 0.0,
) -> float | None:
    """Safeguarded Corrado-Miller + Halley/Newton + bisection IV solver (1:1 with Rust)."""
    ot = _normalize_option_type(option_type)
    if (
        not _all_finite(market_price, spot, strike, t_years, rate, dividend_yield)
        or market_price <= 0.0
        or spot <= 0.0
        or strike <= 0.0
        or t_years <= 0.0
    ):
        return None
    sqrt_t = math.sqrt(t_years)
    df_q = math.exp(-dividend_yield * t_years)
    df_r = math.exp(-rate * t_years)
    if ot == "call":
        lower = max(0.0, spot * df_q - strike * df_r)
        upper = spot * df_q
    else:
        lower = max(0.0, strike * df_r - spot * df_q)
        upper = strike * df_r
    if market_price <= lower + 1e-8 or market_price >= upper - 1e-8:
        return None

    lo, hi = 1e-4, 10.0
    p_lo, _, _ = _bsm_price_vega_vomma(ot, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, lo)
    p_hi, _, _ = _bsm_price_vega_vomma(ot, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, hi)
    if (p_lo - market_price) * (p_hi - market_price) > 0.0:
        return None

    sigma = max(lo + 1e-6, min(hi - 1e-6, _corrado_miller_seed(ot, market_price, spot, strike, sqrt_t, df_q, df_r)))
    for _ in range(64):
        price, vega, vomma = _bsm_price_vega_vomma(
            ot, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, sigma
        )
        diff = price - market_price
        if abs(diff) < 1e-9 or (hi - lo) < 1e-9:
            return sigma
        if diff < 0.0:
            lo = sigma
        else:
            hi = sigma

        nxt = 0.5 * (lo + hi)
        if vega > 1e-10:
            denom = vega - 0.5 * diff * (vomma / vega)
            cand = (sigma - diff / denom) if (math.isfinite(denom) and abs(denom) > 1e-10) else (sigma - diff / vega)
            if math.isfinite(cand) and lo < cand < hi:
                nxt = cand
            else:
                newton = sigma - diff / vega
                if math.isfinite(newton) and lo < newton < hi:
                    nxt = newton
        sigma = nxt
    return 0.5 * (lo + hi)


def has_american_ex_div_early_assignment_risk(
    option_type: OptionType,
    extrinsic: float,
    upcoming_dividend_usd: float,
    days_to_ex_div: float,
    dte_days: float,
) -> bool:
    """American ex-dividend early-assignment risk check for short calls (1:1 with Rust)."""
    ot = _normalize_option_type(option_type)
    if ot != "call":
        return False
    if not _all_finite(extrinsic, upcoming_dividend_usd, days_to_ex_div, dte_days):
        return True
    if upcoming_dividend_usd <= 0.0:
        return False
    return 0.0 <= days_to_ex_div <= dte_days and extrinsic <= upcoming_dividend_usd


def find_strike_for_delta(
    option_type: OptionType,
    spot: float,
    target_abs_delta: float,
    t_years: float,
    rate: float,
    dividend_yield: float,
    sigma: float,
    step: float = 1.0,
) -> float:
    """Find nearest strike snapped to `step` whose |delta| matches `target_abs_delta` (1:1 with Rust)."""
    ot = _normalize_option_type(option_type)
    st = max(0.01, float(step)) if math.isfinite(step) else 0.01
    if (
        not _all_finite(spot, target_abs_delta, t_years, rate, dividend_yield, sigma)
        or spot <= 0.0
        or t_years <= 0.0
        or sigma <= 0.0
    ):
        return st
    target = max(0.02, min(0.95, float(target_abs_delta)))
    if ot == "put":
        lo, hi = max(st, spot * 0.10), spot * 3.00
    else:
        lo, hi = max(st, spot * 0.25), spot * 4.00

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        abs_d = abs(bsm_price_and_greeks(ot, spot, mid, t_years, rate, dividend_yield, sigma).delta)
        if ot == "put":
            if abs_d < target:
                lo = mid
            else:
                hi = mid
        else:
            if abs_d > target:
                lo = mid
            else:
                hi = mid
    raw = 0.5 * (lo + hi)
    return max(st, round(raw / st) * st)


def evaluate_option_quote(
    val: OptionValuation,
    strike: float,
    dte_days: float,
    bid: float,
    ask: float,
    cfg: OptionQuoteGateConfig | None = None,
) -> OptionDecision:
    """Deterministic, strictly passive, zero-leverage option quote gate (1:1 with Rust)."""
    c = cfg or OptionQuoteGateConfig()

    def _no_trade(reason: str) -> OptionDecision:
        return OptionDecision("NO_TRADE", None, 0, 0.0, 0.0, 0.0, 0.0, 0.0, reason)

    if not _all_finite(
        val.price,
        val.delta,
        val.gamma,
        val.theta_per_day,
        val.vega_per_1pct,
        val.vanna,
        val.charm_per_day,
        val.vomma,
        strike,
        dte_days,
        bid,
        ask,
        c.min_net_edge_usd_per_share,
        c.max_spread_pct,
        c.min_dte_days,
        c.max_dte_days,
        c.min_abs_delta,
        c.max_abs_delta,
        c.commission_per_contract_usd,
        c.cash_collateral_budget_usd,
        c.max_abs_vanna,
        c.upcoming_dividend_usd,
        c.days_to_ex_div,
    ):
        return _no_trade("non_finite_input")
    if c.contracts <= 0:
        return _no_trade("invalid_contract_qty")
    if strike <= 0.0:
        return _no_trade("invalid_strike")
    if bid <= 0.0 or ask <= 0.0 or ask <= bid:
        return _no_trade("invalid_or_crossed_option_quote")
    if dte_days < c.min_dte_days or dte_days > c.max_dte_days:
        return _no_trade("dte_out_of_bounds")
    abs_d = abs(val.delta)
    if abs_d < c.min_abs_delta or abs_d > c.max_abs_delta:
        return _no_trade("delta_out_of_bounds")
    if c.max_abs_vanna > 0.0 and abs(val.vanna) > c.max_abs_vanna:
        return _no_trade("vanna_crash_risk_exceeded")

    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid
    if spread_pct > c.max_spread_pct:
        return _no_trade("spread_too_wide")

    comm_per_share = c.commission_per_contract_usd / CONTRACT_MULTIPLIER
    passive_buy_px = math.floor(((bid + mid) * 0.5) * 100.0) / 100.0
    passive_sell_px = math.ceil(((ask + mid) * 0.5) * 100.0) / 100.0

    buy_net_edge = val.price - passive_buy_px - comm_per_share
    sell_net_edge = passive_sell_px - val.price - comm_per_share
    qty_f = float(c.contracts)

    if sell_net_edge >= c.min_net_edge_usd_per_share and sell_net_edge >= buy_net_edge:
        if val.option_type == "call":
            if has_american_ex_div_early_assignment_risk(
                val.option_type,
                val.extrinsic,
                c.upcoming_dividend_usd,
                c.days_to_ex_div,
                dte_days,
            ):
                return _no_trade("american_ex_div_early_assignment_risk")
            required_shares = int(c.contracts) * int(CONTRACT_MULTIPLIER)
            if int(c.owned_underlying_shares) < required_shares:
                return _no_trade("uncovered_short_call_blocked_zero_leverage")
            collateral = 0.0
        else:
            collateral = strike * CONTRACT_MULTIPLIER * qty_f
            if collateral > c.cash_collateral_budget_usd:
                return _no_trade("insufficient_cash_collateral_zero_leverage")
        return OptionDecision(
            action="PASSIVE_SELL_LIMIT",
            limit_price=passive_sell_px,
            contracts=c.contracts,
            net_edge_usd_total=sell_net_edge * CONTRACT_MULTIPLIER * qty_f,
            collateral_required_usd=collateral,
            position_delta_shares=-val.delta * CONTRACT_MULTIPLIER * qty_f,
            position_theta_usd_day=-val.theta_per_day * CONTRACT_MULTIPLIER * qty_f,
            position_vega_usd_1pct=-val.vega_per_1pct * CONTRACT_MULTIPLIER * qty_f,
            reason="overpriced_vs_bsm_fair_value",
        )

    if buy_net_edge >= c.min_net_edge_usd_per_share:
        if passive_buy_px <= 0.0:
            return _no_trade("invalid_passive_limit_price")
        premium_cost = passive_buy_px * CONTRACT_MULTIPLIER * qty_f + c.commission_per_contract_usd * qty_f
        if premium_cost > c.cash_collateral_budget_usd:
            return _no_trade("insufficient_cash_for_long_premium")
        return OptionDecision(
            action="PASSIVE_BUY_LIMIT",
            limit_price=passive_buy_px,
            contracts=c.contracts,
            net_edge_usd_total=buy_net_edge * CONTRACT_MULTIPLIER * qty_f,
            collateral_required_usd=premium_cost,
            position_delta_shares=val.delta * CONTRACT_MULTIPLIER * qty_f,
            position_theta_usd_day=val.theta_per_day * CONTRACT_MULTIPLIER * qty_f,
            position_vega_usd_1pct=val.vega_per_1pct * CONTRACT_MULTIPLIER * qty_f,
            reason="underpriced_vs_bsm_fair_value",
        )

    return _no_trade("insufficient_edge_after_fees")
