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

    let (price, delta, theta_annual, rho_annual) = match option_type {
        OptionType::Call => {
            let p = (spot * df_q * cdf_d1 - strike * df_r * cdf_d2).max(0.0);
            let d = df_q * cdf_d1;
            let th = -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
                - rate * strike * df_r * cdf_d2
                + dividend_yield * spot * df_q * cdf_d1;
            let rh = strike * t_years * df_r * cdf_d2;
            (p, d, th, rh)
        }
        OptionType::Put => {
            let cdf_neg_d1 = norm_cdf(-d1);
            let cdf_neg_d2 = norm_cdf(-d2);
            let p = (strike * df_r * cdf_neg_d2 - spot * df_q * cdf_neg_d1).max(0.0);
            let d = df_q * (cdf_d1 - 1.0);
            let th = -(spot * df_q * pdf_d1 * sigma) / (2.0 * sqrt_t)
                + rate * strike * df_r * cdf_neg_d2
                - dividend_yield * spot * df_q * cdf_neg_d1;
            let rh = -strike * t_years * df_r * cdf_neg_d2;
            (p, d, th, rh)
        }
    };

    let gamma = (df_q * pdf_d1) / (spot * vol_sqrt_t);
    let vega_annual = spot * df_q * pdf_d1 * sqrt_t;

    OptionValuation {
        option_type,
        price,
        delta,
        gamma,
        theta_per_day: theta_annual / 365.0,
        vega_per_1pct: vega_annual / 100.0,
        rho_per_1pct: rho_annual / 100.0,
        intrinsic,
        extrinsic: (price - intrinsic).max(0.0),
    }
}

/// Hybrid Newton-Raphson + bisection Implied Volatility (IV) solver for European calls/puts.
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

    // 1. Try fast Newton-Raphson from Brenner-Subrahmanyam-like seed
    let mut sigma = 0.25_f64;
    for _ in 0..16 {
        let val = bsm_price_and_greeks(option_type, spot, strike, t_years, rate, dividend_yield, sigma);
        let diff = val.price - market_price;
        if diff.abs() < 1e-7 {
            return Some(sigma);
        }
        let vega = val.vega_per_1pct * 100.0;
        if vega < 1e-8 {
            break;
        }
        let next = sigma - diff / vega;
        if !(0.001..=5.0).contains(&next) {
            break;
        }
        sigma = next;
    }

    // 2. Guaranteed-convergence bisection fallback over [0.001, 5.0]
    let mut lo = 0.001_f64;
    let mut hi = 5.0_f64;
    let f_lo = bsm_price_and_greeks(option_type, spot, strike, t_years, rate, dividend_yield, lo).price
        - market_price;
    let f_hi = bsm_price_and_greeks(option_type, spot, strike, t_years, rate, dividend_yield, hi).price
        - market_price;
    if f_lo * f_hi > 0.0 {
        return None;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let f_mid = bsm_price_and_greeks(option_type, spot, strike, t_years, rate, dividend_yield, mid).price
            - market_price;
        if f_mid.abs() < 1e-7 {
            return Some(mid);
        }
        if f_lo * f_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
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
}
