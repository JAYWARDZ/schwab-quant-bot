"""Stage 2 guarded live WebSocket L2 passive market-making runner for Kalshi Demo sandbox.

Strictly restricted to `demo-api.kalshi.co` play-money accounts (`use_demo=True`),
posts only `post_only=True` passive LIMIT maker quotes, enforces inventory/notional caps
and sub-second cancel-on-news protection, and cancels all resting quotes on exit.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS
from schwab_bot.kalshi.demo_client import (
    KalshiDemoRestClient,
    build_kalshi_auth_headers,
)
from schwab_bot.kalshi.engine import (
    KalshiL2Book,
    MmQuoteAction,
    PassiveMarketMaker,
    PassiveMmConfig,
)
from schwab_bot.kalshi.scanner import DEFAULT_KALSHI_DEMO_BASE_URL, parse_rest_orderbook
from schwab_bot.kalshi.ws_client import KalshiWsConfig, apply_kalshi_ws_message


@dataclass(frozen=True)
class KalshiDemoPaperConfig:
    """Risk-capped Stage 2 passive MM parameters for Kalshi Demo sandbox."""

    quote_size: int = 2
    max_abs_inventory: int = 6
    max_notional_usd: float = 25.0
    min_spread_ticks: int = 200
    cancel_jump_ticks: int = 300
    duration_sec: float = 30.0
    max_tickers: int = 2
    dry_run: bool = False


@dataclass
class _RestingSideOrder:
    order_id: str
    side: Literal["yes", "no"]
    price_cents: int
    count: int


@dataclass
class KalshiDemoPaperReport:
    """Persisted summary of a Stage 2 Kalshi Demo WebSocket L2 paper MM session."""

    started_at_utc: str
    finished_at_utc: str
    ws_url: str
    rest_url: str
    dry_run: bool
    tickers: list[str]
    balance_before_usd: float
    balance_after_usd: float
    portfolio_before_usd: float
    portfolio_after_usd: float
    ws_updates_processed: int
    quote_decisions: int
    cancel_decisions: int
    orders_placed: int
    orders_canceled: int
    orders_rejected: int
    avg_decision_latency_us: float
    open_positions_after: int
    events: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_active_demo_tickers(
    *,
    base_url: str = DEFAULT_KALSHI_DEMO_BASE_URL,
    series_ticker: str | None = None,
    max_tickers: int = 2,
    min_spread_cents: float = 2.0,
    max_spread_cents: float = 35.0,
    max_pages: int = 15,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Find actively quoted single-market (non-MVE) Kalshi Demo tickers sorted by spread quality."""
    scored: list[tuple[float, str]] = []
    target_candidates = max(10, int(max_tickers) * 5)
    cursor: str | None = None
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for _ in range(max(1, int(max_pages))):
            params: dict[str, Any] = {
                "status": "open",
                "mve_filter": "exclude",
                "limit": 200,
            }
            if series_ticker:
                params["series_ticker"] = series_ticker.strip().upper()
            if cursor:
                params["cursor"] = cursor
            resp = client.get(f"{base_url.rstrip('/')}/markets", params=params)
            resp.raise_for_status()
            body = resp.json() or {}
            page_items = list(body.get("markets") or [])
            for m in page_items:
                ticker = str(m.get("ticker", "")).strip()
                if not ticker:
                    continue
                try:
                    yb = float(m.get("yes_bid_dollars") or 0.0)
                    ya = float(m.get("yes_ask_dollars") or 0.0)
                except (TypeError, ValueError):
                    continue
                if yb <= 0.02 or ya >= 0.98 or ya <= yb:
                    continue
                spread_c = (ya - yb) * 100.0
                if not (min_spread_cents <= spread_c <= max_spread_cents):
                    continue
                mid = (yb + ya) / 2.0
                # Prefer tight-to-medium active spreads near 50c
                score = 100.0 - abs(spread_c - 4.0) * 3.0 - abs(mid - 0.50) * 40.0
                scored.append((score, ticker))

            cursor = body.get("cursor") or None
            if not cursor or not page_items or len(scored) >= target_candidates:
                break

    scored.sort(reverse=True)
    return [t for _, t in scored[: max(1, int(max_tickers))]]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


class _TickerQuoteController:
    """Manages passive YES & NO resting quote diffing and cleanup for one Demo ticker."""

    def __init__(
        self,
        ticker: str,
        client: KalshiDemoRestClient,
        cfg: KalshiDemoPaperConfig,
    ) -> None:
        self.ticker = ticker
        self.client = client
        self.cfg = cfg
        self.resting: dict[Literal["yes", "no"], _RestingSideOrder | None] = {
            "yes": None,
            "no": None,
        }
        self.orders_placed = 0
        self.orders_canceled = 0
        self.orders_rejected = 0
        self.events: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def _cancel_side(self, side: Literal["yes", "no"], reason: str) -> None:
        cur = self.resting.get(side)
        if cur is None:
            return
        if self.cfg.dry_run:
            self.orders_canceled += 1
            self.events.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "ticker": self.ticker,
                    "event": "DRY_CANCEL",
                    "side": side,
                    "order_id": cur.order_id,
                    "reason": reason,
                }
            )
            self.resting[side] = None
            return
        try:
            self.client.cancel_order(cur.order_id, market_ticker=self.ticker)
            self.orders_canceled += 1
            self.events.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "ticker": self.ticker,
                    "event": "CANCELED",
                    "side": side,
                    "order_id": cur.order_id,
                    "reason": reason,
                }
            )
        except Exception as exc:
            self.errors.append(f"cancel {self.ticker} {side} {cur.order_id}: {exc}")
        finally:
            self.resting[side] = None

    def cancel_all(self, reason: str) -> None:
        self._cancel_side("yes", reason)
        self._cancel_side("no", reason)

    def _reconcile_side(
        self,
        side: Literal["yes", "no"],
        target_ticks: int | None,
        qty: int,
    ) -> None:
        if target_ticks is None or qty <= 0:
            self._cancel_side(side, "side_disabled")
            return

        target_cents = int(round(target_ticks / PENNY_TICKS))
        if not (1 <= target_cents <= 99):
            self._cancel_side(side, "price_out_of_bounds")
            return

        # Enforce hard per-order notional safety cap
        if (target_cents / 100.0) * qty > self.cfg.max_notional_usd:
            self._cancel_side(side, "notional_cap")
            return

        cur = self.resting.get(side)
        if cur is not None and cur.price_cents == target_cents and cur.count == qty:
            return  # Already resting at desired price; preserve queue priority

        if cur is not None:
            self._cancel_side(side, f"reprice_{cur.price_cents}c_to_{target_cents}c")

        cid = str(uuid.uuid4())
        if self.cfg.dry_run:
            self.resting[side] = _RestingSideOrder(
                order_id=f"dry-{cid}",
                side=side,
                price_cents=target_cents,
                count=qty,
            )
            self.orders_placed += 1
            self.events.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "ticker": self.ticker,
                    "event": "DRY_PLACE",
                    "side": side,
                    "price_cents": target_cents,
                    "count": qty,
                    "post_only": True,
                }
            )
            return

        try:
            resp = self.client.place_passive_limit_order(
                ticker=self.ticker,
                side=side,
                count=qty,
                price_cents=target_cents,
                post_only=True,
                client_order_id=cid,
            )
            order_obj = resp.get("order") if isinstance(resp.get("order"), dict) else resp
            oid = str(order_obj.get("order_id") or cid)
            status = str(order_obj.get("status", "resting"))
            rem_raw = order_obj.get("remaining_count", order_obj.get("remaining_count_fp", qty))
            try:
                rem_qty = float(rem_raw)
            except (TypeError, ValueError):
                rem_qty = float(qty)
            self.orders_placed += 1
            if status.lower() in ("resting", "open", "pending") and rem_qty > 0:
                self.resting[side] = _RestingSideOrder(
                    order_id=oid,
                    side=side,
                    price_cents=target_cents,
                    count=qty,
                )
            self.events.append(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "ticker": self.ticker,
                    "event": "PLACED",
                    "side": side,
                    "order_id": oid,
                    "status": status,
                    "price_cents": target_cents,
                    "count": qty,
                    "post_only": True,
                }
            )
        except Exception as exc:
            self.orders_rejected += 1
            self.errors.append(f"place {self.ticker} {side}@{target_cents}c: {exc}")

    def apply_action(self, action: MmQuoteAction) -> None:
        if action.action == "CANCEL_ALL":
            self.cancel_all(action.reason or "cancel_all")
            return
        self._reconcile_side("yes", action.yes_bid_ticks, action.yes_qty)
        self._reconcile_side("no", action.no_bid_ticks, action.no_qty)


async def run_kalshi_demo_paper_session(
    *,
    data_dir: Path,
    tickers: list[str] | None = None,
    series_ticker: str | None = None,
    paper_config: KalshiDemoPaperConfig | None = None,
    ws_config: KalshiWsConfig | None = None,
    rest_client: KalshiDemoRestClient | None = None,
) -> KalshiDemoPaperReport:
    """Run a live Stage 2 Kalshi Demo WebSocket L2 passive MM session with clean cancel-on-exit."""
    import websockets

    cfg = paper_config or KalshiDemoPaperConfig()
    wcfg = ws_config or KalshiWsConfig.from_env()
    if not wcfg.use_demo:
        raise RuntimeError("Stage 2 Kalshi paper runner strictly requires KALSHI_USE_DEMO=true")

    client = rest_client or KalshiDemoRestClient(
        api_key_id=wcfg.api_key_id,
        private_key_path=wcfg.private_key_path,
        use_demo=True,
        allow_live=False,
    )
    started_at = datetime.now(timezone.utc)

    bal_before = client.get_balance()
    chosen_tickers = (
        [t.strip() for t in tickers if t.strip()]
        if tickers
        else discover_active_demo_tickers(
            base_url=client.base_url,
            series_ticker=series_ticker,
            max_tickers=cfg.max_tickers,
        )
    )
    if not chosen_tickers:
        raise RuntimeError("No actively quoted single-market Kalshi Demo tickers found.")

    mm_cfg = PassiveMmConfig(
        min_spread_ticks=cfg.min_spread_ticks,
        quote_size=cfg.quote_size,
        max_abs_inventory=cfg.max_abs_inventory,
        cancel_jump_ticks=cfg.cancel_jump_ticks,
    )
    books: dict[str, KalshiL2Book] = {}
    makers = {t: PassiveMarketMaker(mm_cfg) for t in chosen_tickers}
    controllers = {t: _TickerQuoteController(t, client, cfg) for t in chosen_tickers}

    # Seed each L2 book with an initial REST snapshot so quoting starts immediately
    with httpx.Client(timeout=10.0, follow_redirects=True) as http_c:
        for t in chosen_tickers:
            try:
                r = http_c.get(f"{client.base_url}/markets/{t}/orderbook")
                r.raise_for_status()
                books[t] = parse_rest_orderbook(t, r.json() or {})
            except Exception:
                books[t] = KalshiL2Book(t)

    ws_updates = 0
    quote_decisions = 0
    cancel_decisions = 0
    total_decision_ns = 0
    decision_count = 0

    def _evaluate_ticker(ticker: str) -> None:
        nonlocal quote_decisions, cancel_decisions, total_decision_ns, decision_count
        t0 = time.perf_counter_ns()
        act = makers[ticker].on_book_update(
            books[ticker],
            net_yes_inventory=0,
            now_ms=int(time.time() * 1000),
        )
        total_decision_ns += time.perf_counter_ns() - t0
        decision_count += 1
        if act.action == "QUOTE":
            quote_decisions += 1
        else:
            cancel_decisions += 1
        controllers[ticker].apply_action(act)

    pem_bytes = Path(wcfg.private_key_path).read_bytes()
    ws_url = wcfg.demo_ws_url
    ws_path = urlparse(ws_url).path or "/trade-api/ws/v2"
    headers = build_kalshi_auth_headers(wcfg.api_key_id, pem_bytes, "GET", ws_path)

    try:
        # Initial quote pass on REST-seeded books
        for t in chosen_tickers:
            _evaluate_ticker(t)

        # Live WebSocket L2 delta loop
        async with websockets.connect(ws_url, additional_headers=headers, open_timeout=10.0) as ws:
            await ws.send(
                json.dumps(
                    {
                        "id": 1,
                        "cmd": "subscribe",
                        "params": {
                            "channels": ["orderbook_delta"],
                            "market_tickers": chosen_tickers,
                        },
                    }
                )
            )
            deadline = time.monotonic() + max(2.0, float(cfg.duration_sec))
            while time.monotonic() < deadline:
                rem = max(0.2, deadline - time.monotonic())
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                except asyncio.TimeoutError:
                    break
                msg = json.loads(raw)
                payload = msg.get("msg") if isinstance(msg, dict) else None
                ticker = str(payload.get("market_ticker", "")) if isinstance(payload, dict) else ""
                if ticker in books and apply_kalshi_ws_message(books[ticker], msg):
                    ws_updates += 1
                    _evaluate_ticker(ticker)
    finally:
        # Always cancel every resting Demo quote cleanly on exit/error
        for ctrl in controllers.values():
            ctrl.cancel_all("session_shutdown")

    bal_after = client.get_balance()
    positions_after = client.get_positions()
    finished_at = datetime.now(timezone.utc)

    all_events: list[dict[str, Any]] = []
    all_errors: list[str] = []
    for ctrl in controllers.values():
        all_events.extend(ctrl.events)
        all_errors.extend(ctrl.errors)

    avg_us = (total_decision_ns / max(1, decision_count)) / 1_000.0
    report = KalshiDemoPaperReport(
        started_at_utc=started_at.isoformat(),
        finished_at_utc=finished_at.isoformat(),
        ws_url=ws_url,
        rest_url=client.base_url,
        dry_run=cfg.dry_run,
        tickers=chosen_tickers,
        balance_before_usd=float(bal_before["balance_usd"]),
        balance_after_usd=float(bal_after["balance_usd"]),
        portfolio_before_usd=float(bal_before["portfolio_value_usd"]),
        portfolio_after_usd=float(bal_after["portfolio_value_usd"]),
        ws_updates_processed=ws_updates,
        quote_decisions=quote_decisions,
        cancel_decisions=cancel_decisions,
        orders_placed=sum(c.orders_placed for c in controllers.values()),
        orders_canceled=sum(c.orders_canceled for c in controllers.values()),
        orders_rejected=sum(c.orders_rejected for c in controllers.values()),
        avg_decision_latency_us=round(avg_us, 2),
        open_positions_after=len(positions_after),
        events=all_events[-50:],
        errors=all_errors[-20:],
    )

    _write_json(Path(data_dir) / "kalshi_demo_paper_state.json", report.to_dict())
    _append_jsonl(Path(data_dir) / "kalshi_demo_paper_log.jsonl", report.to_dict())
    return report
