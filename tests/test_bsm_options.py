"""Unit & 1:1 Rust parity tests for Black-Scholes-Merton vanilla options + Greeks + passive quote gate."""

from __future__ import annotations

import math

import pytest

from schwab_bot.options import (
    OptionQuoteGateConfig,
    bsm_price_and_greeks,
    evaluate_option_quote,
    find_strike_for_delta,
    implied_volatility_bsm,
)


def test_bsm_put_call_parity_and_all_five_greeks_finite_difference():
    s, k, t, r, q, sig = 100.0, 105.0, 30.0 / 365.0, 0.045, 0.015, 0.22
    call = bsm_price_and_greeks("call", s, k, t, r, q, sig)
    put = bsm_price_and_greeks("put", s, k, t, r, q, sig)

    # Put-call parity with continuous dividend yield q: C - P = S*e^(-qT) - K*e^(-rT)
    lhs = call.price - put.price
    rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
    assert lhs == pytest.approx(rhs, abs=1e-7)
    assert call.gamma == pytest.approx(put.gamma, abs=1e-9)
    assert call.vega_per_1pct == pytest.approx(put.vega_per_1pct, abs=1e-9)
    assert call.delta - put.delta == pytest.approx(math.exp(-q * t), abs=1e-7)

    # Finite-difference checks for Delta, Gamma, Vega, Rho, Theta on BOTH Call and Put
    for ot, val in (("call", call), ("put", put)):
        ds = 1e-3
        p_up = bsm_price_and_greeks(ot, s + ds, k, t, r, q, sig).price
        p_dn = bsm_price_and_greeks(ot, s - ds, k, t, r, q, sig).price
        assert val.delta == pytest.approx((p_up - p_dn) / (2.0 * ds), abs=1e-5)
        assert val.gamma == pytest.approx((p_up - 2.0 * val.price + p_dn) / (ds * ds), abs=1e-4)

        dv = 1e-4
        v_up = bsm_price_and_greeks(ot, s, k, t, r, q, sig + dv).price
        v_dn = bsm_price_and_greeks(ot, s, k, t, r, q, sig - dv).price
        assert val.vega_per_1pct == pytest.approx(((v_up - v_dn) / (2.0 * dv)) / 100.0, abs=1e-5)

        dr = 1e-4
        r_up = bsm_price_and_greeks(ot, s, k, t, r + dr, q, sig).price
        r_dn = bsm_price_and_greeks(ot, s, k, t, r - dr, q, sig).price
        assert val.rho_per_1pct == pytest.approx(((r_up - r_dn) / (2.0 * dr)) / 100.0, abs=1e-5)

        dt = 1.0 / 36500.0
        p_t = bsm_price_and_greeks(ot, s, k, t - dt, r, q, sig).price
        assert val.theta_per_day == pytest.approx(((p_t - val.price) / dt) / 365.0, abs=1e-3)


def test_bsm_iv_solver_strike_by_delta_and_zero_leverage_passive_gate():
    s, t, r, q, true_sig = 53.0, 30.0 / 365.0, 0.045, 0.015, 0.24

    # 1. Put & Call 25-delta strike discovery
    k_put = find_strike_for_delta("put", s, 0.25, t, r, q, true_sig, step=1.0)
    k_call = find_strike_for_delta("call", s, 0.25, t, r, q, true_sig, step=1.0)
    assert k_put < s < k_call

    put_val = bsm_price_and_greeks("put", s, k_put, t, r, q, true_sig)
    call_val = bsm_price_and_greeks("call", s, k_call, t, r, q, true_sig)
    assert -0.40 < put_val.delta < -0.15
    assert 0.15 < call_val.delta < 0.40

    # 2. IV solver recovers exact sigma on both calls & puts and rejects arbitrage-violating quotes
    assert implied_volatility_bsm("put", put_val.price, s, k_put, t, r, q) == pytest.approx(true_sig, abs=1e-5)
    assert implied_volatility_bsm("call", call_val.price, s, k_call, t, r, q) == pytest.approx(true_sig, abs=1e-5)
    assert implied_volatility_bsm("call", 0.0, s, k_call, t, r, q) is None
    assert implied_volatility_bsm("call", s + 1.0, s, k_call, t, r, q) is None

    # 3. Overpriced put quote passes cash-secured passive sell gate at $5,500 budget
    cfg = OptionQuoteGateConfig(cash_collateral_budget_usd=5_500.0)
    dec = evaluate_option_quote(put_val, k_put, 30.0, put_val.price + 0.08, put_val.price + 0.14, cfg)
    assert dec.action == "PASSIVE_SELL_LIMIT"
    assert dec.limit_price is not None and dec.limit_price > put_val.price
    assert dec.net_edge_usd_total > 0.0
    assert dec.position_theta_usd_day > 0.0
    assert dec.collateral_required_usd == pytest.approx(k_put * 100.0)

    # 4. Strictly zero-leverage rejection at $2,000 budget
    small_cfg = OptionQuoteGateConfig(cash_collateral_budget_usd=2_000.0)
    rej = evaluate_option_quote(put_val, k_put, 30.0, put_val.price + 0.08, put_val.price + 0.14, small_cfg)
    assert rej.action == "NO_TRADE"
    assert rej.reason == "insufficient_cash_collateral_zero_leverage"

    # 5. Wide spread (>12%) rejected
    wide = evaluate_option_quote(put_val, k_put, 30.0, 0.50, 1.00, cfg)
    assert wide.action == "NO_TRADE"
    assert wide.reason == "spread_too_wide"


def test_bsm_hardening_uncovered_calls_nan_guards_and_input_validation():
    s, t, r, q, sig = 53.0, 30.0 / 365.0, 0.045, 0.015, 0.24
    k_call = find_strike_for_delta("call", s, 0.25, t, r, q, sig, step=1.0)
    call_val = bsm_price_and_greeks("call", s, k_call, t, r, q, sig)

    # Uncovered short call must be blocked even with ample cash budget
    naked_cfg = OptionQuoteGateConfig(cash_collateral_budget_usd=20_000.0, owned_underlying_shares=0)
    naked = evaluate_option_quote(call_val, k_call, 30.0, call_val.price + 0.08, call_val.price + 0.14, naked_cfg)
    assert naked.action == "NO_TRADE"
    assert naked.reason == "uncovered_short_call_blocked_zero_leverage"

    # Covered short call (100 shares owned) passes with $0 cash collateral required
    cov_cfg = OptionQuoteGateConfig(cash_collateral_budget_usd=0.0, owned_underlying_shares=100)
    cov = evaluate_option_quote(call_val, k_call, 30.0, call_val.price + 0.08, call_val.price + 0.14, cov_cfg)
    assert cov.action == "PASSIVE_SELL_LIMIT"
    assert cov.collateral_required_usd == 0.0

    # NaN / Inf inputs must never bypass DTE or Delta checks
    nan_dte = evaluate_option_quote(call_val, k_call, float("nan"), call_val.price + 0.08, call_val.price + 0.14, cov_cfg)
    assert nan_dte.action == "NO_TRADE"
    assert nan_dte.reason == "non_finite_input"

    nan_delta_val = bsm_price_and_greeks("put", s, 51.0, t, r, q, sig)
    nan_delta_val = type(nan_delta_val)(**{**nan_delta_val.to_dict(), "delta": float("nan")})
    nan_delta = evaluate_option_quote(nan_delta_val, 51.0, 30.0, nan_delta_val.price + 0.08, nan_delta_val.price + 0.14, OptionQuoteGateConfig())
    assert nan_delta.action == "NO_TRADE"
    assert nan_delta.reason == "non_finite_input"

    # Invalid option_type raises ValueError instead of silently falling back to put
    with pytest.raises(ValueError, match="Invalid option_type"):
        bsm_price_and_greeks("cal", s, k_call, t, r, q, sig)  # type: ignore[arg-type]

    # Sub-penny bid flooring passive_buy_px to $0.00 is rejected
    sub_penny = evaluate_option_quote(
        call_val,
        k_call,
        30.0,
        0.004,
        0.0044,
        OptionQuoteGateConfig(min_net_edge_usd_per_share=0.01, max_spread_pct=0.20, cash_collateral_budget_usd=500.0),
    )
    assert sub_penny.action == "NO_TRADE"
    assert sub_penny.reason == "invalid_passive_limit_price"

    # Wide bracket strike search finds deep-ITM / high-vol 80-delta call without clamping at 0.85*S
    k_deep = find_strike_for_delta("call", 100.0, 0.80, 180.0 / 365.0, 0.045, 0.01, 0.65, step=1.0)
    deep_d = bsm_price_and_greeks("call", 100.0, k_deep, 180.0 / 365.0, 0.045, 0.01, 0.65).delta
    assert deep_d == pytest.approx(0.80, abs=0.03)
