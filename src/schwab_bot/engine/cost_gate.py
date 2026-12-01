"""Pre-trade spread, commission, and reward-to-cost expectancy gate."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel

from schwab_bot.config import BotConfig, commission_for_venue
from schwab_bot.explainability.models import CostCheckSnapshot


class QuoteSnapshot(BaseModel):
    """Point-in-time L1 quote snapshot used for pre-trade cost evaluation."""

    symbol: str
    venue: str | None
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    ts_utc: datetime


class CostGateDecision(BaseModel):
    """Result of pre-trade spread, freshness, and reward-to-cost gating."""

    passed: bool
    reason: str
    snapshot: CostCheckSnapshot


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evaluate_cost_gate(
    quote: QuoteSnapshot,
    shares: int,
    target_move_per_share: float,
    now_utc: datetime,
    config: BotConfig,
) -> CostGateDecision:
    """Validate quote quality, spread limit, price cap, and reward-to-cost expectancy."""
    age_ms = (_ensure_utc(now_utc) - _ensure_utc(quote.ts_utc)).total_seconds() * 1000.0
    spread_dollars = quote.ask - quote.bid
    spread_pct = spread_dollars / quote.ask if quote.ask > 0.0 else 0.0
    venue_commission = commission_for_venue(quote.venue)

    effective_shares = max(0, shares)
    round_trip_cost = max(0.0, spread_dollars) * effective_shares + 2.0 * venue_commission
    expected_gross_profit = max(0.0, target_move_per_share) * effective_shares
    if round_trip_cost > 0.0:
        reward_to_cost_ratio = expected_gross_profit / round_trip_cost
    else:
        reward_to_cost_ratio = 999_999.0 if expected_gross_profit > 0.0 else 0.0

    reason = "ok"
    passed = True
    if age_ms > config.max_quote_age_ms:
        passed = False
        reason = f"stale quote ({age_ms:.0f}ms > {config.max_quote_age_ms}ms)"
    elif quote.bid <= 0.0 or quote.ask <= 0.0:
        passed = False
        reason = "non-positive quote price"
    elif quote.ask < quote.bid:
        passed = False
        reason = "inverted quote (ask < bid)"
    elif quote.ask >= config.max_price:
        passed = False
        reason = f"ask ${quote.ask:.2f} >= max_price ${config.max_price:.2f}"
    elif spread_pct > config.max_spread_pct:
        passed = False
        reason = f"spread {spread_pct * 100:.2f}% > max {config.max_spread_pct * 100:.2f}%"
    elif shares <= 0 or target_move_per_share <= 0.0:
        passed = False
        reason = "non-positive shares or target move"
    elif expected_gross_profit < round_trip_cost * config.min_reward_to_cost_ratio:
        passed = False
        reason = (
            f"reward/cost {reward_to_cost_ratio:.2f}x < "
            f"min {config.min_reward_to_cost_ratio:.2f}x"
        )

    snapshot = CostCheckSnapshot(
        bid=quote.bid,
        ask=quote.ask,
        spread_dollars=spread_dollars,
        spread_pct=spread_pct,
        venue_commission=venue_commission,
        round_trip_cost=round_trip_cost,
        expected_gross_profit=expected_gross_profit,
        reward_to_cost_ratio=reward_to_cost_ratio,
        passed=passed,
    )
    return CostGateDecision(passed=passed, reason=reason, snapshot=snapshot)
