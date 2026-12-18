"""Kalshi v2 RSA-PSS authenticated Demo REST client & WebSocket L2 order-book streamer.

Defaults strictly to Kalshi's free play-money sandbox (`demo-api.kalshi.co`).
Production execution stays locked unless `allow_live=True` AND `LIVE_TRADING_CONFIRMED=true`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from schwab_bot.kalshi.engine import (
    KalshiL2Book,
    MmQuoteAction,
    PassiveMarketMaker,
    PassiveMmConfig,
)
from schwab_bot.kalshi.scanner import (
    DEFAULT_KALSHI_DEMO_BASE_URL,
    DEFAULT_KALSHI_PUBLIC_BASE_URL,
)
from schwab_bot.kalshi.ws_client import KalshiWsConfig, apply_kalshi_ws_message


class KalshiLiveLockedError(RuntimeError):
    """Raised when attempting live production Kalshi trading without explicit unlock."""


def sign_kalshi_request(
    private_key_pem: bytes | str,
    timestamp_ms: int | str,
    method: str,
    path: str,
) -> str:
    """Compute Kalshi v2 RSA-PSS-SHA256 base64 request signature.

    Signs ``f"{timestamp_ms}{METHOD}{path_without_query}"`` using PSS with MGF1(SHA256)
    and salt_length = SHA256 digest length per Kalshi v2 API specification.
    """
    pem_bytes = private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
    private_key = serialization.load_pem_private_key(pem_bytes, password=None)
    clean_path = path.split("?", maxsplit=1)[0]
    message = f"{timestamp_ms}{method.strip().upper()}{clean_path}".encode("utf-8")
    sig = private_key.sign(  # type: ignore[union-attr]
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(sig).decode("ascii")


def build_kalshi_auth_headers(
    api_key_id: str,
    private_key_pem: bytes | str,
    method: str,
    path: str,
    *,
    timestamp_ms: int | None = None,
) -> dict[str, str]:
    """Build Kalshi v2 `KALSHI-ACCESS-*` authentication headers."""
    ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    sig = sign_kalshi_request(private_key_pem, ts, method, path)
    return {
        "KALSHI-ACCESS-KEY": api_key_id.strip(),
        "KALSHI-ACCESS-TIMESTAMP": str(ts),
        "KALSHI-ACCESS-SIGNATURE": sig,
    }


class KalshiDemoRestClient:
    """RSA-PSS authenticated Kalshi REST client (strictly Demo sandbox by default)."""

    def __init__(
        self,
        api_key_id: str,
        private_key_path: Path | str,
        *,
        use_demo: bool = True,
        allow_live: bool = False,
        env: Mapping[str, str] | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        if not api_key_id.strip():
            raise ValueError("KALSHI_API_KEY_ID is required")
        key_path = Path(private_key_path)
        if not key_path.exists():
            raise FileNotFoundError(f"Kalshi RSA private key not found: {key_path}")

        env_map = os.environ if env is None else env
        if not use_demo:
            if not allow_live or env_map.get("LIVE_TRADING_CONFIRMED", "").strip().lower() != "true":
                raise KalshiLiveLockedError(
                    "Kalshi production trading is locked: set use_demo=True for free demo.kalshi.co "
                    "paper trading, or explicitly pass allow_live=True with LIVE_TRADING_CONFIRMED=true."
                )

        self.api_key_id = api_key_id.strip()
        self._private_key_pem = key_path.read_bytes()
        self.use_demo = use_demo
        self.base_url = (
            DEFAULT_KALSHI_DEMO_BASE_URL if use_demo else DEFAULT_KALSHI_PUBLIC_BASE_URL
        ).rstrip("/")
        self._base_path = urlparse(self.base_url).path.rstrip("/")
        self.timeout_sec = float(timeout_sec)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        allow_live: bool = False,
    ) -> KalshiDemoRestClient:
        src = os.environ if env is None else env
        cfg = KalshiWsConfig.from_env(src)
        return cls(
            api_key_id=cfg.api_key_id,
            private_key_path=cfg.private_key_path,
            use_demo=cfg.use_demo,
            allow_live=allow_live,
            env=src,
        )

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        full_path = f"{self._base_path}{ep}"
        headers = build_kalshi_auth_headers(self.api_key_id, self._private_key_pem, method, full_path)
        url = f"{self.base_url}{ep}"
        with httpx.Client(timeout=self.timeout_sec, follow_redirects=False) as client:
            resp = client.request(method.upper(), url, params=params, json=json_body, headers=headers)
            if resp.is_error or (300 <= resp.status_code < 400):
                detail = resp.text.strip()[:300]
                raise httpx.HTTPStatusError(
                    f"Kalshi HTTP {resp.status_code} for {method.upper()} {ep}: {detail}",
                    request=resp.request,
                    response=resp,
                )
            return dict(resp.json() or {})

    def get_balance(self) -> dict[str, Any]:
        """Read account balance & portfolio value (cents -> USD helper fields included)."""
        data = self._request("GET", "/portfolio/balance")
        bal_cents = float(data.get("balance", 0) or 0)
        port_cents = float(data.get("portfolio_value", 0) or 0)
        return {
            "balance_usd": round(bal_cents / 100.0, 2),
            "portfolio_value_usd": round(port_cents / 100.0, 2),
            "raw": data,
        }

    def get_positions(self) -> list[dict[str, Any]]:
        """Read open binary contract positions."""
        data = self._request("GET", "/portfolio/positions")
        return list(data.get("market_positions") or [])

    def get_fills(
        self,
        *,
        ticker: str | None = None,
        min_ts: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Read recent executed fills for reconciliation & realized P&L verification."""
        params: dict[str, Any] = {"limit": max(1, min(1000, int(limit)))}
        if ticker:
            params["ticker"] = ticker.strip()
        if min_ts is not None:
            params["min_ts"] = int(min_ts)
        data = self._request("GET", "/portfolio/fills", params=params)
        return list(data.get("fills") or [])

    def place_passive_limit_order(
        self,
        ticker: str,
        side: Literal["yes", "no"],
        count: int,
        price_cents: int,
        *,
        post_only: bool = True,
        client_order_id: str | None = None,
        expiration_ts: int | None = None,
    ) -> dict[str, Any]:
        """Submit a strictly passive V2 single-book LIMIT order (`post_only=True`).

        Uses Kalshi's V2 `/portfolio/events/orders` endpoint:
        - BUY YES at ``p`` cents -> ``side="bid"``, ``price=f"{p/100:.4f}"``
        - BUY NO  at ``p`` cents -> ``side="ask"``, ``price=f"{(100-p)/100:.4f}"``
        - Optional ``expiration_ts`` (Unix epoch seconds) enforces exchange-side TTL so
          stale passive quotes auto-expire if the client disconnects.
        """
        if count <= 0:
            raise ValueError("count must be positive")
        if not (1 <= int(price_cents) <= 99):
            raise ValueError(f"price_cents must be in [1, 99] (got {price_cents})")
        if expiration_ts is not None and int(expiration_ts) <= 0:
            raise ValueError(f"expiration_ts must be positive Unix epoch seconds (got {expiration_ts})")
        if side == "yes":
            book_side = "bid"
            price_dollars = f"{int(price_cents) / 100.0:.4f}"
        elif side == "no":
            book_side = "ask"
            price_dollars = f"{(100 - int(price_cents)) / 100.0:.4f}"
        else:
            raise ValueError(f"side must be 'yes' or 'no' (got {side!r})")

        body: dict[str, Any] = {
            "ticker": ticker.strip(),
            "side": book_side,
            "count": str(int(count)),
            "price": price_dollars,
            "time_in_force": "good_till_canceled",
            "post_only": bool(post_only),
            "self_trade_prevention_type": "taker_at_cross",
        }
        if client_order_id:
            body["client_order_id"] = client_order_id
        if expiration_ts is not None:
            body["expiration_ts"] = int(expiration_ts)
        return self._request("POST", "/portfolio/events/orders", json_body=body)

    def cancel_order(self, order_id: str, *, market_ticker: str | None = None) -> dict[str, Any]:
        """Cancel a resting V2 event-market order (Kalshi charges $0 cancel fees).

        Passing ``market_ticker`` enables Kalshi shard auto-routing so cancellations
        do not return 404 when the order rests on a non-default exchange shard.
        """
        params = {"market_ticker": market_ticker.strip()} if market_ticker else None
        return self._request(
            "DELETE",
            f"/portfolio/events/orders/{order_id.strip()}",
            params=params,
        )


async def stream_kalshi_ws_l2(
    tickers: list[str],
    *,
    config: KalshiWsConfig,
    max_messages: int = 50,
    timeout_sec: float = 15.0,
    mm_config: PassiveMmConfig | None = None,
    on_decision: Callable[[str, KalshiL2Book, MmQuoteAction], None] | None = None,
) -> dict[str, Any]:
    """Connect to Kalshi v2 WebSocket L2 feed, maintain live books, and evaluate PassiveMarketMaker."""
    import websockets

    if not config.api_key_id or not config.private_key_path:
        raise ValueError("KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH are required for WS streaming")
    pem_bytes = Path(config.private_key_path).read_bytes()
    ws_url = config.active_ws_url
    ws_path = urlparse(ws_url).path or "/trade-api/ws/v2"
    headers = build_kalshi_auth_headers(config.api_key_id, pem_bytes, "GET", ws_path)

    books = {t: KalshiL2Book(t) for t in tickers}
    makers = {t: PassiveMarketMaker(mm_config or PassiveMmConfig()) for t in tickers}
    processed = 0
    quote_actions = 0
    cancel_actions = 0

    async with websockets.connect(ws_url, additional_headers=headers, open_timeout=timeout_sec) as ws:
        sub_msg = {
            "id": 1,
            "cmd": "subscribe",
            "params": {
                "channels": ["orderbook_delta"],
                "market_tickers": list(tickers),
            },
        }
        await ws.send(json.dumps(sub_msg))
        deadline = time.monotonic() + timeout_sec
        while processed < max_messages and time.monotonic() < deadline:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            msg = json.loads(raw)
            payload = msg.get("msg") if isinstance(msg, dict) else None
            ticker = str(payload.get("market_ticker", "")) if isinstance(payload, dict) else ""
            if ticker in books and apply_kalshi_ws_message(books[ticker], msg):
                processed += 1
                now_ms = int(time.time() * 1000)
                act = makers[ticker].on_book_update(books[ticker], net_yes_inventory=0, now_ms=now_ms)
                if act.action == "QUOTE":
                    quote_actions += 1
                else:
                    cancel_actions += 1
                if on_decision is not None:
                    on_decision(ticker, books[ticker], act)

    return {
        "ws_url": ws_url,
        "tickers": list(tickers),
        "book_updates_processed": processed,
        "quote_actions": quote_actions,
        "cancel_actions": cancel_actions,
        "tops": {
            t: {
                "best_yes_bid": b.best_yes_bid(),
                "best_yes_ask": b.best_yes_ask(),
                "spread_ticks": b.yes_spread_ticks(),
            }
            for t, b in books.items()
        },
    }
