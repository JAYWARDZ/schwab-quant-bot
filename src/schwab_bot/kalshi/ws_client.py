"""Kalshi L2 WebSocket message parser & connection configuration (read-only / paper-ready)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS
from schwab_bot.kalshi.engine import ContractSide, KalshiL2Book


@dataclass(frozen=True)
class KalshiWsConfig:
    """Configuration for Kalshi v2 WebSocket L2 market-data streaming."""

    ws_url: str = "wss://api.elections.kalshi.com/trade-api/ws/v2"
    demo_ws_url: str = "wss://demo-api.kalshi.co/trade-api/ws/v2"
    use_demo: bool = True
    api_key_id: str = ""
    private_key_path: str = ""

    @property
    def active_ws_url(self) -> str:
        return self.demo_ws_url if self.use_demo else self.ws_url

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> KalshiWsConfig:
        src = os.environ if env is None else env
        use_demo = src.get("KALSHI_USE_DEMO", "true").strip().lower() != "false"
        return cls(
            use_demo=use_demo,
            api_key_id=src.get("KALSHI_API_KEY_ID", "").strip(),
            private_key_path=src.get("KALSHI_PRIVATE_KEY_PATH", "").strip(),
        )


def parse_kalshi_price_to_ticks(raw_price: int | float | str) -> int:
    """Convert Kalshi cent integer (1..99) or fixed-point dollar string ('0.5200') to 10,000-tick grid."""
    if isinstance(raw_price, str):
        cleaned = raw_price.strip()
        val = float(cleaned)
        if val <= 1.0:
            return int(round(val * DOLLAR_TICKS))
        return int(round(val * PENNY_TICKS))
    if isinstance(raw_price, int):
        return int(raw_price) * PENNY_TICKS
    val = float(raw_price)
    if val <= 1.0:
        return int(round(val * DOLLAR_TICKS))
    return int(round(val * PENNY_TICKS))


def _parse_levels(raw_levels: list[Any] | None) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in raw_levels or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        px_ticks = parse_kalshi_price_to_ticks(item[0])
        qty = int(round(float(item[1])))
        out.append((px_ticks, qty))
    return out


def apply_kalshi_ws_message(
    book: KalshiL2Book,
    message: Mapping[str, Any],
    *,
    strict_seq: bool = False,
) -> bool:
    """Apply a Kalshi v2 WebSocket `orderbook_snapshot` or `orderbook_delta` JSON message.

    When ``strict_seq=True``, ``orderbook_delta`` frames are applied via ``apply_delta_strict()``,
    raising ``ValueError`` on any sequence gap/duplicate/missing sequence so callers can
    immediately trigger ``CANCEL_ALL`` and re-sync from a fresh L2 snapshot.
    """
    msg_type = str(message.get("type", "")).strip().lower()
    raw_seq = message.get("seq")
    if raw_seq is None:
        seq = 0 if (strict_seq and msg_type == "orderbook_delta") else int(book.last_seq + 1)
    else:
        seq = int(raw_seq or 0)
    payload = message.get("msg")
    if not isinstance(payload, Mapping):
        return False

    ticker = str(payload.get("market_ticker", "")).strip()
    if ticker and ticker != book.market_ticker:
        return False

    if msg_type == "orderbook_snapshot":
        yes_raw = (
            payload.get("yes_dollars_fp")
            or payload.get("yes_dollars")
            or payload.get("yes")
            or []
        )
        no_raw = (
            payload.get("no_dollars_fp")
            or payload.get("no_dollars")
            or payload.get("no")
            or []
        )
        book.apply_snapshot(_parse_levels(yes_raw), _parse_levels(no_raw), seq=seq)
        return True

    if msg_type == "orderbook_delta":
        raw_side = str(payload.get("side", "")).strip().lower()
        if raw_side not in ("yes", "no"):
            return False
        raw_price = payload.get("price_dollars")
        if raw_price is None:
            raw_price = payload.get("price")
        if raw_price is None:
            return False
        delta = int(round(float(payload.get("delta_fp", payload.get("delta", 0)) or 0)))
        delta_fn = book.apply_delta_strict if strict_seq else book.apply_delta
        delta_fn(
            ContractSide.YES if raw_side == "yes" else ContractSide.NO,
            parse_kalshi_price_to_ticks(raw_price),
            delta,
            seq=seq,
        )
        return True

    return False
