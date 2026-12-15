"""Unit tests for Iteration 3 DMA flywheel compounding calculator and broker tier definitions."""

from __future__ import annotations

from schwab_bot.analytics import BROKER_TIERS, DARWINEX_GRADUATION_GATES, project_dma_timeline


def test_dma_flywheel_timeline_math_2k_to_50k_and_50k_to_1m():
    # Pure compounding: $50k -> $1M at 15%/yr is ~21.4 yrs (ln(20)/ln(1.15) = 21.42 yrs)
    p_1m = project_dma_timeline(starting_equity_usd=50_000.0, target_equity_usd=1_000_000.0, monthly_deposit_usd=0.0, annual_cagr=0.15)
    assert 21.0 <= p_1m.years_required <= 22.0
    assert p_1m.ending_equity_usd >= 1_000_000.0

    # With $1,000/mo deposits: $2k -> $50k at 12%/yr takes ~3.3-3.5 yrs
    p_50k = project_dma_timeline(starting_equity_usd=2_000.0, target_equity_usd=50_000.0, monthly_deposit_usd=1_000.0, annual_cagr=0.12)
    assert 3.0 <= p_50k.years_required <= 3.7
    assert p_50k.total_trading_profit_usd > 0.0

    # Already at target returns 0 months
    p_done = project_dma_timeline(starting_equity_usd=60_000.0, target_equity_usd=50_000.0)
    assert p_done.months_required == 0


def test_broker_tiers_and_darwinex_gates_defined():
    assert len(BROKER_TIERS) >= 4
    assert any(t.min_equity_usd == 50_000.0 for t in BROKER_TIERS)
    assert len(DARWINEX_GRADUATION_GATES["mandatory_gates_before_paying_eval_fee"]) >= 4
