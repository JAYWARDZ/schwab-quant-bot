"""Iteration 3 Mission Gate module: #5 IBKR Bridge, #6 External/Prop Capital Gates, #7 DMA Flywheel.

Quantifies exact capital milestones ($2k -> $50k Sponsored DMA -> $1M+), compares retail vs.
Solo Pro-Grade broker economics, and enforces strict pre-evaluation gates before risking any
evaluation fee on external-capital platforms (Darwinex Zero / regulated CME prop firms).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BrokerTierSpec:
    """Capital milestone and execution economics along the path to DMA."""

    tier_name: str
    min_equity_usd: float
    brokers: str
    stock_etf_fee: str
    option_fee_per_contract: str
    futures_micro_fee_rt: str
    key_unlocks: str


BROKER_TIERS: tuple[BrokerTierSpec, ...] = (
    BrokerTierSpec(
        tier_name="Starter Retail ($2k+)",
        min_equity_usd=2_000.0,
        brokers="Charles Schwab (Cash T+1)",
        stock_etf_fee="$0.00",
        option_fee_per_contract="$0.65",
        futures_micro_fee_rt="n/a (use AMP/Tradovate ~$1.30-$2.50)",
        key_unlocks="Track A 9-ETF Swing + Method #3a Daily Macro Trend + SGOV 4.5% Treasury sweep ($0 fees)",
    ),
    BrokerTierSpec(
        tier_name="Direct-Routing Bridge ($2k-$25k)",
        min_equity_usd=2_000.0,
        brokers="Interactive Brokers (IBKR Pro Tiered)",
        stock_etf_fee="$0.0035/sh (maker rebates available)",
        option_fee_per_contract="$0.25-$0.65 (tiered)",
        futures_micro_fee_rt="~$1.30-$1.70 RT",
        key_unlocks="Direct exchange routing (IEX/NASDAQ/NYSE/CBOE/CME, 20-60ms), maker rebates, bridge to FIX",
    ),
    BrokerTierSpec(
        tier_name="Solo Pro-Grade / Sponsored DMA ($50k+)",
        min_equity_usd=50_000.0,
        brokers="IBKR Pro FIX, Lightspeed, CenterPoint",
        stock_etf_fee="Tiered + maker rebates",
        option_fee_per_contract="$0.15-$0.35 (wider 15-25pt SPX/XSP spreads)",
        futures_micro_fee_rt="~$1.10-$1.50 RT",
        key_unlocks="Clears $25k PDT with $25k buffer, Sponsored DMA/FIX, 1-leg ETF Wheels (TLT/IWM/XLF/GLD), profitable wider spreads",
    ),
    BrokerTierSpec(
        tier_name="Portfolio Margin & Direct Clearing ($110k-$250k+)",
        min_equity_usd=110_000.0,
        brokers="IBKR Portfolio Margin ($110k+), Clear Street / Lime / AMP Institutional ($250k+)",
        stock_etf_fee="Direct clearing + rebates",
        option_fee_per_contract="$0.10-$0.25",
        futures_micro_fee_rt="~$0.80-$1.10 RT",
        key_unlocks="Risk-based Portfolio Margin, multi-strategy capital efficiency, LLC direct clearing desks",
    ),
)

DARWINEX_GRADUATION_GATES: dict[str, Any] = {
    "purpose": "Scale proven low-drawdown algorithms with external investor capital (15% performance fee) without over-leveraging personal cash.",
    "mandatory_gates_before_paying_eval_fee": [
        "Stage 1 multi-year backtest Sharpe >= 0.85 and Max Drawdown <= 15%",
        "Stage 2 live paper/small-real track record >= 3 consecutive months with zero risk-guard violations",
        "Positive net expectancy after realistic commissions + slippage in Out-of-Sample window",
        "Automated daily kill-switch and zero overnight unhedged gap exposure",
    ],
    "example_payout_math": "$500k external allocation * 12%/yr return * 15% performance fee = $9,000/yr swept into personal DMA reserve.",
}


@dataclass(frozen=True)
class FlywheelProjection:
    """Exact monthly compounding projection toward a capital milestone."""

    starting_equity_usd: float
    target_equity_usd: float
    monthly_deposit_usd: float
    annual_cagr_pct: float
    months_required: int
    years_required: float
    total_contributed_usd: float
    total_trading_profit_usd: float
    ending_equity_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def project_dma_timeline(
    *,
    starting_equity_usd: float,
    target_equity_usd: float,
    monthly_deposit_usd: float = 0.0,
    annual_cagr: float = 0.10,
    max_years: int = 80,
) -> FlywheelProjection:
    """Compute exact months/years to compound from `starting_equity_usd` to `target_equity_usd`."""
    if starting_equity_usd <= 0.0 or target_equity_usd <= 0.0:
        raise ValueError("starting_equity_usd and target_equity_usd must be > 0")
    if monthly_deposit_usd < 0.0:
        raise ValueError("monthly_deposit_usd must be >= 0")

    eq = float(starting_equity_usd)
    contributed = float(starting_equity_usd)
    if eq >= target_equity_usd:
        return FlywheelProjection(
            starting_equity_usd=round(starting_equity_usd, 2),
            target_equity_usd=round(target_equity_usd, 2),
            monthly_deposit_usd=round(monthly_deposit_usd, 2),
            annual_cagr_pct=round(annual_cagr * 100.0, 2),
            months_required=0,
            years_required=0.0,
            total_contributed_usd=round(contributed, 2),
            total_trading_profit_usd=0.0,
            ending_equity_usd=round(eq, 2),
        )

    monthly_rate = (1.0 + annual_cagr) ** (1.0 / 12.0) - 1.0
    max_months = max(1, int(max_years) * 12)
    months = 0
    while eq < target_equity_usd and months < max_months:
        eq = eq * (1.0 + monthly_rate) + monthly_deposit_usd
        contributed += monthly_deposit_usd
        months += 1

    return FlywheelProjection(
        starting_equity_usd=round(starting_equity_usd, 2),
        target_equity_usd=round(target_equity_usd, 2),
        monthly_deposit_usd=round(monthly_deposit_usd, 2),
        annual_cagr_pct=round(annual_cagr * 100.0, 2),
        months_required=months,
        years_required=round(months / 12.0, 2),
        total_contributed_usd=round(contributed, 2),
        total_trading_profit_usd=round(eq - contributed, 2),
        ending_equity_usd=round(eq, 2),
    )
