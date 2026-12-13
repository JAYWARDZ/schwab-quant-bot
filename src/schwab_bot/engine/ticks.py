"""Fixed-point integer sub-penny tick math (pure Python stdlib, 1:1 Rust-portable).

All internal price, spread, stop, target, and notional calculations use signed integer
sub-penny ticks where ``1 tick = $0.0001`` (``TICKS_PER_DOLLAR = 10_000``).
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

TICKS_PER_DOLLAR: int = 10_000
DOLLAR_TICKS: int = 10_000
PENNY_TICKS: int = 100
SUBPENNY_TICKS: int = 1

_DECIMAL_SCALE = Decimal(TICKS_PER_DOLLAR)


def price_to_ticks(price: float) -> int:
    """Convert a strictly positive finite USD price into integer sub-penny ticks ($0.0001)."""
    if not isinstance(price, (int, float)) or isinstance(price, bool):
        raise ValueError("price must be numeric")
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"price must be finite and positive (got {price!r})")
    ticks = int((Decimal(str(price)) * _DECIMAL_SCALE).to_integral_value(rounding=ROUND_HALF_UP))
    if ticks <= 0:
        raise ValueError(f"price rounds to non-positive ticks (got {price!r})")
    return ticks


def dollars_to_ticks(amount: float) -> int:
    """Convert any finite USD dollar amount (including 0 or negative) into integer ticks."""
    if not isinstance(amount, (int, float)) or isinstance(amount, bool):
        raise ValueError("amount must be numeric")
    if not math.isfinite(amount):
        raise ValueError(f"amount must be finite (got {amount!r})")
    return int((Decimal(str(amount)) * _DECIMAL_SCALE).to_integral_value(rounding=ROUND_HALF_UP))


def ticks_to_price(ticks: int) -> float:
    """Convert integer sub-penny ticks back to a rounded USD float."""
    if ticks >= DOLLAR_TICKS and ticks % PENNY_TICKS == 0:
        return round(ticks / TICKS_PER_DOLLAR, 2)
    return round(ticks / TICKS_PER_DOLLAR, 4)


def tick_increment_for_ticks(
    price_ticks: int,
    min_increment_ticks: int | None = None,
) -> int:
    """Return Reg NMS Rule 612 tick increment in ticks, respecting coarser instrument ticks."""
    rule_612 = PENNY_TICKS if price_ticks >= DOLLAR_TICKS else SUBPENNY_TICKS
    if min_increment_ticks is not None and min_increment_ticks > rule_612:
        return int(min_increment_ticks)
    return rule_612


def marketable_buy_limit_ticks(
    ask_ticks: int,
    min_increment_ticks: int | None = None,
) -> int:
    """Return ceiling-rounded valid marketable BUY limit price in ticks."""
    if ask_ticks <= 0:
        raise ValueError(f"ask_ticks must be positive (got {ask_ticks})")
    inc = tick_increment_for_ticks(ask_ticks, min_increment_ticks)
    rounded = ((ask_ticks + inc - 1) // inc) * inc
    # If rounding pushed across the $1.00 boundary, re-align to >= $1.00 increment.
    inc_after = tick_increment_for_ticks(rounded, min_increment_ticks)
    if inc_after > inc:
        rounded = ((rounded + inc_after - 1) // inc_after) * inc_after
    return rounded


def marketable_sell_limit_ticks(
    bid_ticks: int,
    slippage_pct: float,
    min_increment_ticks: int | None = None,
) -> int:
    """Return floor-rounded valid marketable SELL limit price in ticks."""
    if bid_ticks <= 0:
        raise ValueError(f"bid_ticks must be positive (got {bid_ticks})")
    if not math.isfinite(slippage_pct) or slippage_pct < 0.0:
        raise ValueError(f"slippage_pct must be finite and non-negative (got {slippage_pct!r})")
    slip = min(1.0, float(slippage_pct))
    scaled = round(bid_ticks * (1.0 - slip), 6)
    raw_ticks = max(SUBPENNY_TICKS, math.floor(scaled))
    inc = tick_increment_for_ticks(raw_ticks, min_increment_ticks)
    floored = (raw_ticks // inc) * inc
    return max(inc, floored)


def stop_price_ticks(ref_ticks: int, stop_pct: float) -> int:
    """Compute protective stop price in ticks from a reference fill/high price."""
    if ref_ticks <= 0:
        raise ValueError(f"ref_ticks must be positive (got {ref_ticks})")
    if not math.isfinite(stop_pct) or stop_pct < 0.0:
        raise ValueError(f"stop_pct must be finite and non-negative (got {stop_pct!r})")
    raw = round(ref_ticks * (1.0 - float(stop_pct)))
    return max(SUBPENNY_TICKS, int(raw))


def target_price_ticks(entry_ticks: int, target_move_ticks: int) -> int:
    """Compute profit target price in ticks from entry price and target move."""
    if entry_ticks <= 0:
        raise ValueError(f"entry_ticks must be positive (got {entry_ticks})")
    return max(entry_ticks + SUBPENNY_TICKS, entry_ticks + max(0, int(target_move_ticks)))


def notional_ticks(shares: int, price_ticks: int) -> int:
    """Return exact order notional in sub-penny ticks ($0.0001 units)."""
    if shares < 0 or price_ticks < 0:
        raise ValueError("shares and price_ticks must be non-negative")
    return int(shares) * int(price_ticks)
