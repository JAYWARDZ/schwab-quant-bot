//! 1:1 Rust Black-Scholes-Merton (BSM) vanilla equity/ETF options pricing, full Greeks,
//! implied volatility solver, delta-strike selector, and passive cash-secured quote gate.
//!
//! Zero external crates (`std` only) — strictly valuation & deterministic decision gating
//! (no brokerage/HTTP execution).

use std::f64::consts::{PI, SQRT_2};

pub const CONTRACT_MULTIPLIER: f64 = 100.0;
pub const SCHWAB_OPTION_COMMISSION_USD: f64 = 0.65;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionType {
    Call,
    Put,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionValuation {
    pub option_type: OptionType,
    pub price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub theta_per_day: f64,
    pub vega_per_1pct: f64,
    pub rho_per_1pct: f64,
    pub vanna: f64,
    pub charm_per_day: f64,
    pub vomma: f64,
    pub intrinsic: f64,
    pub extrinsic: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionQuoteGateConfig {
    pub min_net_edge_usd_per_share: f64,
    pub max_spread_pct: f64,
    pub min_dte_days: f64,
    pub max_dte_days: f64,
    pub min_abs_delta: f64,
    pub max_abs_delta: f64,
    pub commission_per_contract_usd: f64,
    pub cash_collateral_budget_usd: f64,
    pub contracts: i64,
    pub owned_underlying_shares: i64,
    /// Optional Wheel crash safety limit on |vanna| (0.0 disables).
    pub max_abs_vanna: f64,
    /// Upcoming discrete cash dividend per share before expiration (0.0 disables ex-div guard).
    pub upcoming_dividend_usd: f64,
    /// Calendar days until ex-dividend date (checked when upcoming_dividend_usd > 0.0).
    pub days_to_ex_div: f64,
}

impl Default for OptionQuoteGateConfig {
    fn default() -> Self {
        Self {
            min_net_edge_usd_per_share: 0.05,
            max_spread_pct: 0.12,
            min_dte_days: 7.0,
            max_dte_days: 60.0,
            min_abs_delta: 0.15,
            max_abs_delta: 0.40,
            commission_per_contract_usd: SCHWAB_OPTION_COMMISSION_USD,
            cash_collateral_budget_usd: 5_500.0,
            contracts: 1,
            owned_underlying_shares: 0,
            max_abs_vanna: 0.0,
            upcoming_dividend_usd: 0.0,
            days_to_ex_div: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OptionDecision {
    pub action: String, // "PASSIVE_BUY_LIMIT", "PASSIVE_SELL_LIMIT", or "NO_TRADE"
    pub limit_price: Option<f64>,
    pub contracts: i64,
    pub net_edge_usd_total: f64,
    pub collateral_required_usd: f64,
    pub position_delta_shares: f64,
    pub position_theta_usd_day: f64,
    pub position_vega_usd_1pct: f64,
    pub reason: String,
}

/// Pure-std Abramowitz & Stegun 7.1.26 approximation to erf(x) (max error < 1.5e-7).
#[inline]
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x / SQRT_2))
}

#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// Full Black-Scholes-Merton European option valuation + all 5 Greeks with continuous dividend yield `q`.
pub fn bsm_price_and_greeks(
    option_type: OptionType,
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    dividend_yield: f64,
    sigma: f64,
) -> OptionValuation {
    if !spot.is_finite()
        || !strike.is_finite()
        || !t_years.is_finite()
        || !rate.is_finite()
        || !dividend_yield.is_finite()
        || !sigma.is_finite()
        || spot <= 0.0
        || strike <= 0.0
    {
        return OptionValuation {
            option_type,
            price: 0.0,
            delta: 0.0,
            gamma: 0.0,
            theta_per_day: 0.0,
            vega_per_1pct: 0.0,
            rho_per_1pct: 0.0,
            vanna: 0.0,
            charm_per_day: 0.0,
            vomma: 0.0,
            intrinsic: 0.0,
            extrinsic: 0.0,
        };
    }
    let intrinsic = match option_type {
        OptionType::Call => (spot - strike).max(0.0),
        OptionType::Put => (strike - spot).max(0.0),
    };

    if t_years <= 0.0 || sigma <= 0.0 {
        let df_q = (-dividend_yield * t_years.max(0.0)).exp();
        let df_r = (-rate * t_years.max(0.0)).exp();
        let price = match option_type {
            OptionType::Call => (spot * df_q - strike * df_r).max(0.0),
            OptionType::Put => (strike * df_r - spot * df_q).max(0.0),
        };
        let delta = match option_type {
            OptionType::Call => {
                if spot > strike {
                    df_q
                } else {
                    0.0
                }
            }
            OptionType::Put => {
                if spot < strike {
                    -df_q
                } else {
                    0.0
                }
            }
        };
        return OptionValuation {
            option_type,
            price,
            delta,
            gamma: 0.0,
            theta_per_day: 0.0,
            vega_per_1pct: 0.0,
            rho_per_1pct: 0.0,
            vanna: 0.0,
            charm_per_day: 0.0,
            vomma: 0.0,
            intrinsic,
            extrinsic: (price - intrinsic).max(0.0),
        };
    }

    let sqrt_t = t_years.sqrt();
    let vol_sqrt_t = sigma * sqrt_t;
    let d1 = ((spot / strike).ln() + (rate - dividend_yield + 0.5 * sigma * sigma) * t_years)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;

    let df_q = (-dividend_yield * t_years).exp();
    let df_r = (-rate * t_years).exp();
    let pdf_d1 = norm_pdf(d1);
    let cdf_d1 = norm_cdf(d1);
    let cdf_d2 = norm_cdf(d2);
    let d1_dt = (2.0 * (rate - dividend_yield) * t_years - d2 * vol_sqrt_t)
        / (2.0 * t_years * vol_sqrt_t);

    let (price, delta, theta_annual, rho_annual, charm_annual) = match option_type {
        OptionType::Call => {
            let p = (spot * df_q * cdf_d1 - strike * df_r * cdf_d2).max(0.0);
            let d = df_q * cdf_d1;
            let th = -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
                - rate * strike * df_r * cdf_d2
                + dividend_yield * spot * df_q * cdf_d1;
            let rh = strike * t_years * df_r * cdf_d2;
            let ch = dividend_yield * df_q * cdf_d1 - df_q * pdf_d1 * d1_dt;
            (p, d, th, rh, ch)
        }
        OptionType::Put => {
            let cdf_neg_d1 = norm_cdf(-d1);
            let cdf_neg_d2 = norm_cdf(-d2);
            let p = (strike * df_r * cdf_neg_d2 - spot * df_q * cdf_neg_d1).max(0.0);
            // Symmetric tail-safe put delta (avoids catastrophic cancellation in cdf_d1 - 1.0)
            let d = -df_q * cdf_neg_d1;
            let th = -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
                + rate * strike * df_r * cdf_neg_d2
                - dividend_yield * spot * df_q * cdf_neg_d1;
            let rh = -strike * t_years * df_r * cdf_neg_d2;
            let ch = -dividend_yield * df_q * cdf_neg_d1 - df_q * pdf_d1 * d1_dt;
            (p, d, th, rh, ch)
        }
    };

    let gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t);
    let vega_annual = spot * df_q * pdf_d1 * sqrt_t;
    let vanna = -df_q * pdf_d1 * d2 / sigma;
    let vomma = vega_annual * d1 * d2 / sigma;

    OptionValuation {
        option_type,
        price,
        delta,
        gamma,
        theta_per_day: theta_annual / 365.0,
        vega_per_1pct: vega_annual / 100.0,
        rho_per_1pct: rho_annual / 100.0,
        vanna,
        charm_per_day: charm_annual / 365.0,
        vomma,
        intrinsic,
        extrinsic: (price - intrinsic).max(0.0),
    }
}

/// Lightweight price + vega + vomma helper for fast IV inversion without computing unused Greeks.
#[inline]
fn bsm_price_vega_vomma(
    option_type: OptionType,
    spot: f64,
    strike: f64,
    t_years: f64,
    sqrt_t: f64,
    rate: f64,
    dividend_yield: f64,
    df_q: f64,
    df_r: f64,
    sigma: f64,
) -> (f64, f64, f64) {
    let vol_sqrt_t = sigma * sqrt_t;
    let d1 = ((spot / strike).ln() + (rate - dividend_yield + 0.5 * sigma * sigma) * t_years)
        / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let price = match option_type {
        OptionType::Call => (spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)).max(0.0),
        OptionType::Put => (strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1)).max(0.0),
    };
    let vega = spot * df_q * norm_pdf(d1) * sqrt_t;
    let vomma = vega * d1 * d2 / sigma;
    (price, vega, vomma)
}

/// Modified Corrado-Miller closed-form initial seed for IV inversion (gleaned clean-room).
#[inline]
fn corrado_miller_seed(
    option_type: OptionType,
    market_price: f64,
    spot: f64,
    strike: f64,
    sqrt_t: f64,
    df_q: f64,
    df_r: f64,
) -> f64 {
    let f_disc = spot * df_q;
    let k_disc = strike * df_r;
    // Map put to equivalent call via put-call parity for symmetric Corrado-Miller seed
    let call_eq = match option_type {
        OptionType::Call => market_price,
        OptionType::Put => market_price + f_disc - k_disc,
    };
    let diff = f_disc - k_disc;
    let term1 = call_eq - 0.5 * diff;
    let rad = term1 * term1 - (diff * diff) / PI;
    if rad >= 0.0 && (f_disc + k_disc) > 0.0 {
        let sqrt_2pi = (2.0 * PI).sqrt();
        let guess = (sqrt_2pi / (f_disc + k_disc)) * (term1 + rad.sqrt()) / sqrt_t;
        if guess.is_finite() && guess > 0.0 {
            return guess.clamp(0.01, 5.0);
        }
    }
    // Fallback Brenner-Subrahmanyam ATM approximation
    let bs_guess = (2.0 * PI).sqrt() * (market_price / spot) / sqrt_t;
    if bs_guess.is_finite() && bs_guess > 0.0 {
        bs_guess.clamp(0.01, 5.0)
    } else {
        0.25
    }
}

/// Safeguarded Corrado-Miller + Halley/Newton + bisection Implied Volatility (IV) solver.
pub fn implied_volatility_bsm(
    option_type: OptionType,
    market_price: f64,
    spot: f64,
    strike: f64,
    t_years: f64,
    rate: f64,
    dividend_yield: f64,
) -> Option<f64> {
    if !market_price.is_finite()
        || !spot.is_finite()
        || !strike.is_finite()
        || !t_years.is_finite()
        || !rate.is_finite()
        || !dividend_yield.is_finite()
        || market_price <= 0.0
        || spot <= 0.0
        || strike <= 0.0
        || t_years <= 0.0
    {
        return None;
    }
    let sqrt_t = t_years.sqrt();
    let df_q = (-dividend_yield * t_years).exp();
    let df_r = (-rate * t_years).exp();
    let lower = match option_type {
        OptionType::Call => (spot * df_q - strike * df_r).max(0.0),
        OptionType::Put => (strike * df_r - spot * df_q).max(0.0),
    };
    let upper = match option_type {
        OptionType::Call => spot * df_q,
        OptionType::Put => strike * df_r,
    };
    if market_price <= lower + 1e-8 || market_price >= upper - 1e-8 {
        return None;
    }

    let mut lo = 1e-4_f64;
    let mut hi = 10.0_f64;
    let (p_lo, _, _) = bsm_price_vega_vomma(
        option_type, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, lo,
    );
    let (p_hi, _, _) = bsm_price_vega_vomma(
        option_type, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, hi,
    );
    let f_lo = p_lo - market_price;
    let f_hi = p_hi - market_price;
    if f_lo * f_hi > 0.0 {
        return None;
    }

    let mut sigma = corrado_miller_seed(option_type, market_price, spot, strike, sqrt_t, df_q, df_r)
        .clamp(lo + 1e-6, hi - 1e-6);

    // Bracketed Halley/Newton with guaranteed bisection fallback on every wing step
    for _ in 0..64 {
        let (price, vega, vomma) = bsm_price_vega_vomma(
            option_type, spot, strike, t_years, sqrt_t, rate, dividend_yield, df_q, df_r, sigma,
        );
        let diff = price - market_price;
        if diff.abs() < 1e-9 || (hi - lo) < 1e-9 {
            return Some(sigma);
        }
        if diff < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }

        let mut next = 0.5 * (lo + hi);
        if vega > 1e-10 {
            // Try 3rd-order Halley step first, fall back to Newton if denominator ill-conditioned
            let denom = vega - 0.5 * diff * (vomma / vega);
            let candidate = if denom.is_finite() && denom.abs() > 1e-10 {
                sigma - diff / denom
            } else {
                sigma - diff / vega
            };
            if candidate.is_finite() && candidate > lo && candidate < hi {
                next = candidate;
            } else {
                let newton = sigma - diff / vega;
                if newton.is_finite() && newton > lo && newton < hi {
                    next = newton;
                }
            }
        }
        sigma = next;
    }
    Some(0.5 * (lo + hi))
}

/// American ex-dividend early-assignment risk check for short calls.
/// Returns `true` when extrinsic value is less than or equal to an upcoming cash dividend
/// occurring before option expiration (classic early-exercise trap on ETF/equity covered calls).
pub fn has_american_ex_div_early_assignment_risk(
    option_type: OptionType,
    extrinsic: f64,
    upcoming_dividend_usd: f64,
    days_to_ex_div: f64,
    dte_days: f64,
) -> bool {
    if option_type != OptionType::Call {
        return false;
    }
    if !extrinsic.is_finite()
        || !upcoming_dividend_usd.is_finite()
        || !days_to_ex_div.is_finite()
        || !dte_days.is_finite()
    {
        return true;
    }
    if upcoming_dividend_usd <= 0.0 {
        return false;
    }
    days_to_ex_div >= 0.0 && days_to_ex_div <= dte_days && extrinsic <= upcoming_dividend_usd
}

/// Find nearest strike (snapped to `step`) whose |delta| matches `target_abs_delta`.
pub fn find_strike_for_delta(
    option_type: OptionType,
    spot: f64,
    target_abs_delta: f64,
    t_years: f64,
    rate: f64,
    dividend_yield: f64,
    sigma: f64,
    step: f64,
) -> f64 {
    let step = if step.is_finite() { step.max(0.01) } else { 0.01 };
    if !spot.is_finite()
        || !target_abs_delta.is_finite()
        || !t_years.is_finite()
        || !rate.is_finite()
        || !dividend_yield.is_finite()
        || !sigma.is_finite()
        || spot <= 0.0
        || t_years <= 0.0
        || sigma <= 0.0
    {
        return step;
    }
    let target = target_abs_delta.clamp(0.02, 0.95);
    let (mut lo, mut hi) = match option_type {
        OptionType::Put => ((spot * 0.10).max(step), spot * 3.00),
        OptionType::Call => ((spot * 0.25).max(step), spot * 4.00),
    };
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let abs_d = bsm_price_and_greeks(option_type, spot, mid, t_years, rate, dividend_yield, sigma)
            .delta
            .abs();
        match option_type {
            // Put |delta| increases monotonically with strike K
            OptionType::Put => {
                if abs_d < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            // Call |delta| decreases monotonically with strike K
            OptionType::Call => {
                if abs_d > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
        }
    }
    let raw = 0.5 * (lo + hi);
    ((raw / step).round() * step).max(step)
}

/// Deterministic, strictly-passive, zero-leverage option quote gate (research/paper only).
pub fn evaluate_option_quote(
    val: OptionValuation,
    strike: f64,
    dte_days: f64,
    bid: f64,
    ask: f64,
    cfg: OptionQuoteGateConfig,
) -> OptionDecision {
    let no_trade = |reason: &str| OptionDecision {
        action: "NO_TRADE".to_string(),
        limit_price: None,
        contracts: 0,
        net_edge_usd_total: 0.0,
        collateral_required_usd: 0.0,
        position_delta_shares: 0.0,
        position_theta_usd_day: 0.0,
        position_vega_usd_1pct: 0.0,
        reason: reason.to_string(),
    };

    if !val.price.is_finite()
        || !val.delta.is_finite()
        || !val.gamma.is_finite()
        || !val.theta_per_day.is_finite()
        || !val.vega_per_1pct.is_finite()
        || !val.vanna.is_finite()
        || !val.charm_per_day.is_finite()
        || !val.vomma.is_finite()
        || !strike.is_finite()
        || !dte_days.is_finite()
        || !bid.is_finite()
        || !ask.is_finite()
        || !cfg.min_net_edge_usd_per_share.is_finite()
        || !cfg.max_spread_pct.is_finite()
        || !cfg.min_dte_days.is_finite()
        || !cfg.max_dte_days.is_finite()
        || !cfg.min_abs_delta.is_finite()
        || !cfg.max_abs_delta.is_finite()
        || !cfg.commission_per_contract_usd.is_finite()
        || !cfg.cash_collateral_budget_usd.is_finite()
        || !cfg.max_abs_vanna.is_finite()
        || !cfg.upcoming_dividend_usd.is_finite()
        || !cfg.days_to_ex_div.is_finite()
    {
        return no_trade("non_finite_input");
    }
    if cfg.contracts <= 0 {
        return no_trade("invalid_contract_qty");
    }
    if strike <= 0.0 {
        return no_trade("invalid_strike");
    }
    if bid <= 0.0 || ask <= 0.0 || ask <= bid {
        return no_trade("invalid_or_crossed_option_quote");
    }
    if dte_days < cfg.min_dte_days || dte_days > cfg.max_dte_days {
        return no_trade("dte_out_of_bounds");
    }
    let abs_d = val.delta.abs();
    if abs_d < cfg.min_abs_delta || abs_d > cfg.max_abs_delta {
        return no_trade("delta_out_of_bounds");
    }
    if cfg.max_abs_vanna > 0.0 && val.vanna.abs() > cfg.max_abs_vanna {
        return no_trade("vanna_crash_risk_exceeded");
    }

    let mid = 0.5 * (bid + ask);
    let spread_pct = (ask - bid) / mid;
    if spread_pct > cfg.max_spread_pct {
        return no_trade("spread_too_wide");
    }

    let comm_per_share = cfg.commission_per_contract_usd / CONTRACT_MULTIPLIER;
    // Strictly passive midpoint/inside-spread LIMIT pricing (zero MARKET orders)
    let passive_buy_px = ((bid + mid) * 0.5 * 100.0).floor() / 100.0;
    let passive_sell_px = ((ask + mid) * 0.5 * 100.0).ceil() / 100.0;

    let buy_net_edge = val.price - passive_buy_px - comm_per_share;
    let sell_net_edge = passive_sell_px - val.price - comm_per_share;

    let qty_f = cfg.contracts as f64;
    if sell_net_edge >= cfg.min_net_edge_usd_per_share && sell_net_edge >= buy_net_edge {
        // Strictly cash-secured for short puts; short calls require covered underlying shares (zero naked calls)
        let collateral = match val.option_type {
            OptionType::Call => {
                if has_american_ex_div_early_assignment_risk(
                    val.option_type,
                    val.extrinsic,
                    cfg.upcoming_dividend_usd,
                    cfg.days_to_ex_div,
                    dte_days,
                ) {
                    return no_trade("american_ex_div_early_assignment_risk");
                }
                let required_shares = cfg.contracts.saturating_mul(CONTRACT_MULTIPLIER as i64);
                if cfg.owned_underlying_shares < required_shares {
                    return no_trade("uncovered_short_call_blocked_zero_leverage");
                }
                0.0
            }
            OptionType::Put => {
                let c = strike * CONTRACT_MULTIPLIER * qty_f;
                if c > cfg.cash_collateral_budget_usd {
                    return no_trade("insufficient_cash_collateral_zero_leverage");
                }
                c
            }
        };
        return OptionDecision {
            action: "PASSIVE_SELL_LIMIT".to_string(),
            limit_price: Some(passive_sell_px),
            contracts: cfg.contracts,
            net_edge_usd_total: sell_net_edge * CONTRACT_MULTIPLIER * qty_f,
            collateral_required_usd: collateral,
            position_delta_shares: -val.delta * CONTRACT_MULTIPLIER * qty_f,
            position_theta_usd_day: -val.theta_per_day * CONTRACT_MULTIPLIER * qty_f,
            position_vega_usd_1pct: -val.vega_per_1pct * CONTRACT_MULTIPLIER * qty_f,
            reason: "overpriced_vs_bsm_fair_value".to_string(),
        };
    }

    if buy_net_edge >= cfg.min_net_edge_usd_per_share {
        if passive_buy_px <= 0.0 {
            return no_trade("invalid_passive_limit_price");
        }
        let premium_cost = passive_buy_px * CONTRACT_MULTIPLIER * qty_f
            + cfg.commission_per_contract_usd * qty_f;
        if premium_cost > cfg.cash_collateral_budget_usd {
            return no_trade("insufficient_cash_for_long_premium");
        }
        return OptionDecision {
            action: "PASSIVE_BUY_LIMIT".to_string(),
            limit_price: Some(passive_buy_px),
            contracts: cfg.contracts,
            net_edge_usd_total: buy_net_edge * CONTRACT_MULTIPLIER * qty_f,
            collateral_required_usd: premium_cost,
            position_delta_shares: val.delta * CONTRACT_MULTIPLIER * qty_f,
            position_theta_usd_day: val.theta_per_day * CONTRACT_MULTIPLIER * qty_f,
            position_vega_usd_1pct: val.vega_per_1pct * CONTRACT_MULTIPLIER * qty_f,
            reason: "underpriced_vs_bsm_fair_value".to_string(),
        };
    }

    no_trade("insufficient_edge_after_fees")
}

/// Single leg specification for multi-leg European options structures
/// (verticals, iron condors, jade lizards, calendars, and diagonals/PMCC).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OptionLegSpec {
    pub option_type: OptionType,
    pub strike: f64,
    pub t_years: f64,
    pub sigma: f64,
    /// Signed contract count (`+N` long, `-N` short).
    pub quantity: i64,
}

/// Aggregated Black-Scholes-Merton valuation & portfolio Greeks across a multi-leg structure.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MultiLegValuation {
    /// Net mark-to-market price per share (`> 0` net debit/asset, `< 0` net credit/liability).
    pub net_price_per_share: f64,
    /// Net mark-to-market value in USD (`net_price_per_share * CONTRACT_MULTIPLIER`).
    pub net_value_usd: f64,
    /// Net delta in underlying share equivalents.
    pub delta_shares: f64,
    /// Net gamma in share equivalents per $1 spot move.
    pub gamma_shares: f64,
    /// Net daily theta decay in USD/day.
    pub theta_usd_per_day: f64,
    /// Net vega in USD per +1 vol point.
    pub vega_usd_per_1pct: f64,
    /// Net rho in USD per +1% interest rate move.
    pub rho_usd_per_1pct: f64,
    /// Net vanna in share equivalents per +1.0 vol.
    pub vanna_shares: f64,
    /// Net daily charm in share equivalents per day.
    pub charm_shares_per_day: f64,
    /// Net vomma in USD.
    pub vomma_usd: f64,
    /// Signed net intrinsic value per share.
    pub net_intrinsic_per_share: f64,
    /// Signed net extrinsic value per share.
    pub net_extrinsic_per_share: f64,
    /// Sum of `|leg.quantity|` across all legs.
    pub total_contracts: i64,
}

/// Pure-std Black-Scholes-Merton multi-leg valuation and Greek aggregation.
///
/// Sign convention:
/// - `leg.quantity > 0`: long leg (`+price`, `+gamma`, `+vega`, typically `-theta`).
/// - `leg.quantity < 0`: short leg (`-price`, `-gamma`, `-vega`, typically `+theta`).
/// - Returns zeroed `MultiLegValuation` when `spot <= 0.0` or inputs are non-finite.
pub fn price_multi_leg_bsm(
    spot: f64,
    rate: f64,
    dividend_yield: f64,
    legs: &[OptionLegSpec],
) -> MultiLegValuation {
    if !spot.is_finite()
        || !rate.is_finite()
        || !dividend_yield.is_finite()
        || spot <= 0.0
        || legs.is_empty()
    {
        return MultiLegValuation::default();
    }

    let mut out = MultiLegValuation::default();
    for leg in legs {
        if leg.quantity == 0
            || !leg.strike.is_finite()
            || !leg.t_years.is_finite()
            || !leg.sigma.is_finite()
            || leg.strike <= 0.0
        {
            continue;
        }
        let val = bsm_price_and_greeks(
            leg.option_type,
            spot,
            leg.strike,
            leg.t_years,
            rate,
            dividend_yield,
            leg.sigma,
        );
        let qf = leg.quantity as f64;
        let qm = qf * CONTRACT_MULTIPLIER;

        out.net_price_per_share += qf * val.price;
        out.net_value_usd += qm * val.price;
        out.delta_shares += qm * val.delta;
        out.gamma_shares += qm * val.gamma;
        out.theta_usd_per_day += qm * val.theta_per_day;
        out.vega_usd_per_1pct += qm * val.vega_per_1pct;
        out.rho_usd_per_1pct += qm * val.rho_per_1pct;
        out.vanna_shares += qm * val.vanna;
        out.charm_shares_per_day += qm * val.charm_per_day;
        out.vomma_usd += qm * val.vomma;
        out.net_intrinsic_per_share += qf * val.intrinsic;
        out.net_extrinsic_per_share += qf * val.extrinsic;
        out.total_contracts = out.total_contracts.saturating_add(leg.quantity.abs());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bsm_put_call_parity_and_finite_difference_greeks() {
        let s = 100.0;
        let k = 105.0;
        let t = 30.0 / 365.0;
        let r = 0.045;
        let q = 0.015;
        let sig = 0.22;

        let call = bsm_price_and_greeks(OptionType::Call, s, k, t, r, q, sig);
        let put = bsm_price_and_greeks(OptionType::Put, s, k, t, r, q, sig);

        // Put-call parity: C - P = S*e^(-qT) - K*e^(-rT)
        let lhs = call.price - put.price;
        let rhs = s * (-q * t).exp() - k * (-r * t).exp();
        assert!((lhs - rhs).abs() < 1e-6, "Put-call parity failed: {lhs} vs {rhs}");
        assert!((call.gamma - put.gamma).abs() < 1e-9);
        assert!((call.vega_per_1pct - put.vega_per_1pct).abs() < 1e-9);

        // Finite-difference Greek verification on Call
        let ds = 1e-3;
        let c_up = bsm_price_and_greeks(OptionType::Call, s + ds, k, t, r, q, sig).price;
        let c_dn = bsm_price_and_greeks(OptionType::Call, s - ds, k, t, r, q, sig).price;
        let fd_delta = (c_up - c_dn) / (2.0 * ds);
        let fd_gamma = (c_up - 2.0 * call.price + c_dn) / (ds * ds);
        assert!((call.delta - fd_delta).abs() < 1e-5);
        assert!((call.gamma - fd_gamma).abs() < 1e-4);

        let dv = 1e-4;
        let c_vup = bsm_price_and_greeks(OptionType::Call, s, k, t, r, q, sig + dv).price;
        let c_vdn = bsm_price_and_greeks(OptionType::Call, s, k, t, r, q, sig - dv).price;
        let fd_vega_1pct = ((c_vup - c_vdn) / (2.0 * dv)) / 100.0;
        assert!((call.vega_per_1pct - fd_vega_1pct).abs() < 1e-5);

        let dr = 1e-4;
        let c_rup = bsm_price_and_greeks(OptionType::Call, s, k, t, r + dr, q, sig).price;
        let c_rdn = bsm_price_and_greeks(OptionType::Call, s, k, t, r - dr, q, sig).price;
        let fd_rho_1pct = ((c_rup - c_rdn) / (2.0 * dr)) / 100.0;
        assert!((call.rho_per_1pct - fd_rho_1pct).abs() < 1e-5);

        let dt = 1.0 / 36500.0;
        let c_t = bsm_price_and_greeks(OptionType::Call, s, k, t - dt, r, q, sig).price;
        let fd_theta_day = ((c_t - call.price) / dt) / 365.0;
        assert!((call.theta_per_day - fd_theta_day).abs() < 1e-3);

        // 2nd-order Greek finite-difference checks (Vanna, Charm, Vomma) on Call & Put
        for (ot, val) in [(OptionType::Call, call), (OptionType::Put, put)] {
            let v_up = bsm_price_and_greeks(ot, s, k, t, r, q, sig + dv);
            let v_dn = bsm_price_and_greeks(ot, s, k, t, r, q, sig - dv);
            let fd_vanna = (v_up.delta - v_dn.delta) / (2.0 * dv);
            let fd_vomma = ((v_up.vega_per_1pct - v_dn.vega_per_1pct) * 100.0) / (2.0 * dv);
            let t_dn = bsm_price_and_greeks(ot, s, k, t - dt, r, q, sig);
            let fd_charm_day = ((t_dn.delta - val.delta) / dt) / 365.0;
            assert!((val.vanna - fd_vanna).abs() < 1e-3, "vanna mismatch: {} vs {fd_vanna}", val.vanna);
            assert!((val.vomma - fd_vomma).abs() < 1e-2, "vomma mismatch: {} vs {fd_vomma}", val.vomma);
            assert!(
                (val.charm_per_day - fd_charm_day).abs() < 1e-4,
                "charm mismatch: {} vs {fd_charm_day}",
                val.charm_per_day
            );
        }
    }

    #[test]
    fn test_wing_iv_solver_vanna_and_ex_div_guards() {
        // Extreme OTM wing & short-DTE IV recovery (where hardcoded 0.25 Newton fails)
        let s = 100.0;
        let k = 75.0;
        let t = 7.0 / 365.0;
        let true_sig = 0.85;
        let wing_put = bsm_price_and_greeks(OptionType::Put, s, k, t, 0.045, 0.015, true_sig);
        let solved = implied_volatility_bsm(OptionType::Put, wing_put.price, s, k, t, 0.045, 0.015)
            .expect("wing IV must converge");
        assert!((solved - true_sig).abs() < 1e-5, "wing IV mismatch: {solved}");

        // Deep-OTM put delta must stay finite and negative without cancellation artifacts
        let deep_otm = bsm_price_and_greeks(OptionType::Put, 100.0, 50.0, 14.0 / 365.0, 0.045, 0.01, 0.20);
        assert!(deep_otm.delta <= 0.0 && deep_otm.delta.is_finite());

        // Vanna safety gate blocks excessive crash-sensitivity short puts
        let put_val = bsm_price_and_greeks(OptionType::Put, 53.0, 50.0, 30.0 / 365.0, 0.045, 0.015, 0.24);
        let vanna_cfg = OptionQuoteGateConfig {
            max_abs_vanna: 0.05,
            ..Default::default()
        };
        let blocked = evaluate_option_quote(
            put_val,
            50.0,
            30.0,
            put_val.price + 0.08,
            put_val.price + 0.14,
            vanna_cfg,
        );
        assert_eq!(blocked.action, "NO_TRADE");
        assert_eq!(blocked.reason, "vanna_crash_risk_exceeded");

        // American ex-dividend early-assignment gate blocks covered call when extrinsic <= dividend
        let itm_call = bsm_price_and_greeks(OptionType::Call, 100.0, 95.0, 10.0 / 365.0, 0.045, 0.02, 0.20);
        let ex_div_cfg = OptionQuoteGateConfig {
            min_abs_delta: 0.10,
            max_abs_delta: 0.95,
            owned_underlying_shares: 100,
            upcoming_dividend_usd: itm_call.extrinsic + 0.05,
            days_to_ex_div: 3.0,
            ..Default::default()
        };
        let ex_div_rej = evaluate_option_quote(
            itm_call,
            95.0,
            10.0,
            itm_call.price + 0.08,
            itm_call.price + 0.14,
            ex_div_cfg,
        );
        assert_eq!(ex_div_rej.action, "NO_TRADE");
        assert_eq!(ex_div_rej.reason, "american_ex_div_early_assignment_risk");
    }

    #[test]
    fn test_bsm_iv_solver_strike_finder_and_passive_gate() {
        let s = 53.0; // XLF-like ETF
        let t = 30.0 / 365.0;
        let r = 0.045;
        let q = 0.015;
        let true_sig = 0.24;

        let k_put = find_strike_for_delta(OptionType::Put, s, 0.25, t, r, q, true_sig, 1.0);
        let val = bsm_price_and_greeks(OptionType::Put, s, k_put, t, r, q, true_sig);
        assert!(val.delta < -0.15 && val.delta > -0.40);

        let solved_iv = implied_volatility_bsm(OptionType::Put, val.price, s, k_put, t, r, q)
            .expect("expected IV convergence");
        assert!((solved_iv - true_sig).abs() < 1e-5);

        // Overpriced market quote -> passive sell limit accepted when cash collateral ($5,500) covers strike*100
        let cfg = OptionQuoteGateConfig {
            cash_collateral_budget_usd: 5_500.0,
            ..Default::default()
        };
        let dec = evaluate_option_quote(val, k_put, 30.0, val.price + 0.08, val.price + 0.14, cfg);
        assert_eq!(dec.action, "PASSIVE_SELL_LIMIT");
        assert!(dec.net_edge_usd_total > 0.0);
        assert!(dec.position_theta_usd_day > 0.0); // Short option earns positive theta

        // Under-collateralized ($2,000 budget) -> strictly rejected (zero leverage!)
        let small_cfg = OptionQuoteGateConfig {
            cash_collateral_budget_usd: 2_000.0,
            ..cfg
        };
        let rej = evaluate_option_quote(val, k_put, 30.0, val.price + 0.08, val.price + 0.14, small_cfg);
        assert_eq!(rej.action, "NO_TRADE");
        assert_eq!(rej.reason, "insufficient_cash_collateral_zero_leverage");

        // Uncovered short call -> strictly rejected even with large cash budget
        let k_call = find_strike_for_delta(OptionType::Call, s, 0.25, t, r, q, true_sig, 1.0);
        let call_val = bsm_price_and_greeks(OptionType::Call, s, k_call, t, r, q, true_sig);
        let naked_call = evaluate_option_quote(
            call_val,
            k_call,
            30.0,
            call_val.price + 0.08,
            call_val.price + 0.14,
            OptionQuoteGateConfig {
                cash_collateral_budget_usd: 20_000.0,
                owned_underlying_shares: 0,
                ..cfg
            },
        );
        assert_eq!(naked_call.action, "NO_TRADE");
        assert_eq!(naked_call.reason, "uncovered_short_call_blocked_zero_leverage");

        // Covered short call (100 owned shares) -> accepted with $0 additional cash collateral
        let covered_call = evaluate_option_quote(
            call_val,
            k_call,
            30.0,
            call_val.price + 0.08,
            call_val.price + 0.14,
            OptionQuoteGateConfig {
                cash_collateral_budget_usd: 0.0,
                owned_underlying_shares: 100,
                ..cfg
            },
        );
        assert_eq!(covered_call.action, "PASSIVE_SELL_LIMIT");
        assert_eq!(covered_call.collateral_required_usd, 0.0);

        // NaN inputs must never bypass DTE or Delta gates
        let nan_dte = evaluate_option_quote(val, k_put, f64::NAN, val.price + 0.08, val.price + 0.14, cfg);
        assert_eq!(nan_dte.action, "NO_TRADE");
        assert_eq!(nan_dte.reason, "non_finite_input");
    }

    #[test]
    fn test_multi_leg_bsm_condor_and_jade_lizard() {
        let r = 0.045;
        let q = 0.013;
        let t = 28.0 / 252.0;

        // 1. Short 16-delta Iron Condor on SPY ($5 wings)
        let s_ic = 500.0;
        let iv_atm = 0.20;
        let k_sp = find_strike_for_delta(OptionType::Put, s_ic, 0.16, t, r, q, iv_atm, 1.0);
        let k_lp = k_sp - 5.0;
        let k_sc = find_strike_for_delta(OptionType::Call, s_ic, 0.16, t, r, q, iv_atm, 1.0);
        let k_lc = k_sc + 5.0;

        let condor_legs = [
            OptionLegSpec {
                option_type: OptionType::Put,
                strike: k_sp,
                t_years: t,
                sigma: iv_atm + 0.50 * ((s_ic - k_sp) / s_ic).max(0.0),
                quantity: -1,
            },
            OptionLegSpec {
                option_type: OptionType::Put,
                strike: k_lp,
                t_years: t,
                sigma: iv_atm + 0.50 * ((s_ic - k_lp) / s_ic).max(0.0),
                quantity: 1,
            },
            OptionLegSpec {
                option_type: OptionType::Call,
                strike: k_sc,
                t_years: t,
                sigma: (iv_atm - 0.15 * ((k_sc - s_ic) / s_ic).max(0.0)).max(0.10),
                quantity: -1,
            },
            OptionLegSpec {
                option_type: OptionType::Call,
                strike: k_lc,
                t_years: t,
                sigma: (iv_atm - 0.15 * ((k_lc - s_ic) / s_ic).max(0.0)).max(0.10),
                quantity: 1,
            },
        ];

        let ic = price_multi_leg_bsm(s_ic, r, q, &condor_legs);
        let ic_credit = -ic.net_price_per_share;
        assert!(ic_credit > 0.50 && ic_credit < 5.0, "unexpected IC credit: {ic_credit}");
        assert!((ic.net_value_usd - ic.net_price_per_share * CONTRACT_MULTIPLIER).abs() < 1e-9);
        assert!(ic.theta_usd_per_day > 0.0, "short IC must earn positive theta");
        assert!(ic.gamma_shares < 0.0, "short IC must be negative gamma");
        assert!(ic.vega_usd_per_1pct < 0.0, "short IC must be negative vega");
        assert!(ic.delta_shares.abs() < 15.0, "balanced 16d IC must be near delta-neutral: {}", ic.delta_shares);
        assert_eq!(ic.total_contracts, 4);

        // Finite-difference delta verification across all 4 legs simultaneously
        let ds = 1e-2;
        let ic_up = price_multi_leg_bsm(s_ic + ds, r, q, &condor_legs);
        let ic_dn = price_multi_leg_bsm(s_ic - ds, r, q, &condor_legs);
        let fd_delta_shares = (ic_up.net_value_usd - ic_dn.net_value_usd) / (2.0 * ds);
        assert!(
            (ic.delta_shares - fd_delta_shares).abs() < 1e-2,
            "IC multi-leg delta mismatch: {} vs {fd_delta_shares}",
            ic.delta_shares
        );

        // 2. Jade Lizard: short 22-delta put + short 20-delta call / long K_sc+$2 call
        let s_jl = 200.0;
        let iv_jl = 0.24;
        let w_c = 2.0;
        let jl_ksp = find_strike_for_delta(OptionType::Put, s_jl, 0.22, t, r, q, iv_jl, 1.0);
        let jl_ksc = find_strike_for_delta(OptionType::Call, s_jl, 0.20, t, r, q, iv_jl, 1.0);
        let jl_klc = jl_ksc + w_c;

        let jl_legs = [
            OptionLegSpec {
                option_type: OptionType::Put,
                strike: jl_ksp,
                t_years: t,
                sigma: iv_jl + 0.50 * ((s_jl - jl_ksp) / s_jl).max(0.0),
                quantity: -1,
            },
            OptionLegSpec {
                option_type: OptionType::Call,
                strike: jl_ksc,
                t_years: t,
                sigma: (iv_jl - 0.15 * ((jl_ksc - s_jl) / s_jl).max(0.0)).max(0.10),
                quantity: -1,
            },
            OptionLegSpec {
                option_type: OptionType::Call,
                strike: jl_klc,
                t_years: t,
                sigma: (iv_jl - 0.15 * ((jl_klc - s_jl) / s_jl).max(0.0)).max(0.10),
                quantity: 1,
            },
        ];

        let jl = price_multi_leg_bsm(s_jl, r, q, &jl_legs);
        let jl_credit = -jl.net_price_per_share;
        assert!(
            jl_credit > w_c,
            "Jade Lizard invariant violated: credit {jl_credit} must exceed call width {w_c}"
        );
        assert!(jl.theta_usd_per_day > 0.0);
        assert!(jl.vega_usd_per_1pct < 0.0);
        assert_eq!(jl.total_contracts, 3);

        // Verify zero upside risk at expiry under extreme +50% rally
        let jl_exp_legs = jl_legs.map(|mut l| {
            l.t_years = 0.0;
            l
        });
        let jl_rally = price_multi_leg_bsm(s_jl * 1.50, r, q, &jl_exp_legs);
        let net_upside_pnl_per_share = jl_credit + jl_rally.net_price_per_share;
        assert!(
            net_upside_pnl_per_share > 0.0,
            "Jade Lizard must have strictly positive PnL on extreme upside: {net_upside_pnl_per_share}"
        );

        // Non-finite spot returns safe zeroed valuation
        let invalid = price_multi_leg_bsm(f64::NAN, r, q, &jl_legs);
        assert_eq!(invalid.total_contracts, 0);
        assert_eq!(invalid.net_value_usd, 0.0);
    }
}
