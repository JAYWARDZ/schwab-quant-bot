"""Pre-trade spread, commission, and reward-to-cost expectancy gate."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from pydantic import BaseModel

from schwab_bot.config import BotConfig, commission_for_venue
from schwab_bot.engine.ticks import TICKS_PER_DOLLAR, dollars_to_ticks, notional_ticks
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
    timestamp_missing: bool = False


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
    *,
    min_ask_depth_shares: int = 0,
) -> CostGateDecision:
    """Validate quote quality, spread limit, price cap, and reward-to-cost expectancy."""
    age_ms = (_ensure_utc(now_utc) - _ensure_utc(quote.ts_utc)).total_seconds() * 1000.0
    finite_inputs = (
        math.isfinite(quote.bid)
        and math.isfinite(quote.ask)
        and math.isfinite(target_move_per_share)
    )
    bid_val = float(quote.bid) if math.isfinite(quote.bid) else 0.0
    ask_val = float(quote.ask) if math.isfinite(quote.ask) else 0.0
    target_val = float(target_move_per_share) if math.isfinite(target_move_per_share) else 0.0

    spread_dollars = ask_val - bid_val
    venue_commission = commission_for_venue(quote.venue)
    effective_shares = max(0, shares)

    bid_ticks = dollars_to_ticks(bid_val) if bid_val > 0.0 else 0
    ask_ticks = dollars_to_ticks(ask_val) if ask_val > 0.0 else 0
    target_ticks = dollars_to_ticks(target_val) if target_val > 0.0 else 0
    max_price_ticks = dollars_to_ticks(config.max_price)
    comm_ticks = dollars_to_ticks(venue_commission)
    spread_ticks = ask_ticks - bid_ticks if (ask_ticks > 0 and bid_ticks > 0) else 0
    spread_pct = (spread_ticks / ask_ticks) if ask_ticks > 0 else 0.0

    round_trip_cost_ticks = (
        notional_ticks(effective_shares, max(0, spread_ticks)) + 2 * comm_ticks
    )
    expected_gross_ticks = notional_ticks(effective_shares, max(0, target_ticks))

    round_trip_cost = round_trip_cost_ticks / TICKS_PER_DOLLAR
    expected_gross_profit = expected_gross_ticks / TICKS_PER_DOLLAR
    if round_trip_cost_ticks > 0:
        reward_to_cost_ratio = expected_gross_ticks / round_trip_cost_ticks
    else:
        reward_to_cost_ratio = 999_999.0 if expected_gross_ticks > 0 else 0.0

    reason = "ok"
    passed = True
    if not finite_inputs:
        passed = False
        reason = "non-finite quote or target move"
    elif quote.timestamp_missing:
        passed = False
        reason = "missing or zero quote timestamp"
    elif age_ms < -2000.0:
        passed = False
        reason = f"future quote timestamp clock skew ({age_ms:.0f}ms < -2000ms)"
    elif age_ms > config.max_quote_age_ms:
        passed = False
        reason = f"stale quote ({age_ms:.0f}ms > {config.max_quote_age_ms}ms)"
    elif bid_val <= 0.0 or ask_val <= 0.0 or bid_ticks <= 0 or ask_ticks <= 0:
        passed = False
        reason = "non-positive quote price"
    elif ask_ticks < bid_ticks:
        passed = False
        reason = "inverted quote (ask < bid)"
    elif ask_ticks >= max_price_ticks:
        passed = False
        reason = f"ask ${ask_val:.2f} >= max_price ${config.max_price:.2f}"
    elif spread_pct > config.max_spread_pct + 1e-12:
        passed = False
        reason = f"spread {spread_pct * 100:.2f}% > max {config.max_spread_pct * 100:.2f}%"
    elif min_ask_depth_shares > 0 and quote.ask_size < min_ask_depth_shares:
        passed = False
        reason = f"insufficient ask depth ({quote.ask_size} < {min_ask_depth_shares} shares)"
    elif shares <= 0 or target_ticks <= 0:
        passed = False
        reason = "non-positive shares or target move"
    elif expected_gross_ticks + 1e-9 < round_trip_cost_ticks * config.min_reward_to_cost_ratio:
        passed = False
        reason = (
            f"reward/cost {reward_to_cost_ratio:.2f}x < "
            f"min {config.min_reward_to_cost_ratio:.2f}x"
        )

    snapshot = CostCheckSnapshot(
        bid=bid_val,
        ask=ask_val,
        spread_dollars=spread_dollars,
        spread_pct=spread_pct,
        venue_commission=venue_commission,
        round_trip_cost=round_trip_cost,
        expected_gross_profit=expected_gross_profit,
        reward_to_cost_ratio=reward_to_cost_ratio,
        passed=passed,
    )
    return CostGateDecision(passed=passed, reason=reason, snapshot=snapshot)
