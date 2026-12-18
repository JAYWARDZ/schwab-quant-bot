"""Stage 2 guarded live WebSocket L2 passive market-making runner for Kalshi Demo sandbox.

Strictly restricted to `demo-api.kalshi.co` play-money accounts (`use_demo=True`),
posts only `post_only=True` passive LIMIT maker quotes, enforces inventory/notional caps
and sub-second cancel-on-news protection, and cancels all resting quotes on exit.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
import uuid
from collections.abc import Mapping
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
from schwab_bot.kalshi.scanner import (
    DEFAULT_FINANCIAL_SERIES,
    DEFAULT_KALSHI_DEMO_BASE_URL,
    is_traditional_financial_ticker,
    parse_rest_orderbook,
)
from schwab_bot.kalshi.ws_client import (
    KalshiWsConfig,
    apply_kalshi_ws_message,
    parse_kalshi_price_to_ticks,
)


@dataclass(frozen=True)
class KalshiDemoPaperConfig:
    """Risk-capped Stage 2 passive MM parameters for Kalshi Demo sandbox."""

    quote_size: int = 2
    max_abs_inventory: int = 6
    max_notional_usd: float = 25.0
    min_spread_ticks: int = 200
    cancel_jump_ticks: int = 300
    penny_improve_min_spread_ticks: int = 0
    duration_sec: float = 30.0
    max_tickers: int = 2
    order_ttl_sec: int = 30
    dry_run: bool = False


@dataclass
class _RestingSideOrder:
    order_id: str
    side: Literal["yes", "no"]
    price_cents: int
    count: int
    cancel_pending: bool = False


@dataclass
class KalshiFillRecord:
    """Normalized Kalshi fill in YES-contract coordinates (10,000 ticks/$)."""

    trade_id: str
    order_id: str
    ticker: str
    ts_ms: int
    delta_yes: int
    count: int
    yes_price_ticks: int
    fee_usd: float = 0.0
    is_taker: bool = False
    mid_at_fill_ticks: int | None = None


@dataclass
class _TickerInventoryState:
    net_yes_qty: int = 0
    avg_entry_yes_ticks: float = 0.0
    realized_pnl_usd: float = 0.0
    fees_paid_usd: float = 0.0
    fills_count: int = 0
    volume_contracts: int = 0


def parse_kalshi_fill_payload(raw_msg: Mapping[str, Any]) -> KalshiFillRecord | None:
    """Parse a Kalshi v2 WebSocket `fill` envelope or REST `/portfolio/fills` record."""
    if not isinstance(raw_msg, Mapping):
        return None
    if "msg" in raw_msg and isinstance(raw_msg.get("msg"), Mapping):
        if str(raw_msg.get("type", "")).strip().lower() not in ("", "fill"):
            return None
        payload: Mapping[str, Any] = raw_msg["msg"]
    else:
        payload = raw_msg

    ticker = str(payload.get("market_ticker") or payload.get("ticker") or "").strip()
    if not ticker:
        return None

    raw_count = payload.get("count_fp", payload.get("count", 0))
    try:
        count = int(round(float(raw_count or 0)))
    except (TypeError, ValueError):
        return None
    if count <= 0:
        return None

    yes_price_ticks: int | None = None
    if payload.get("yes_price_dollars") is not None:
        yes_price_ticks = parse_kalshi_price_to_ticks(payload["yes_price_dollars"])
    elif payload.get("yes_price") is not None:
        yes_price_ticks = parse_kalshi_price_to_ticks(payload["yes_price"])
    elif payload.get("no_price_dollars") is not None:
        yes_price_ticks = DOLLAR_TICKS - parse_kalshi_price_to_ticks(payload["no_price_dollars"])
    elif payload.get("no_price") is not None:
        yes_price_ticks = DOLLAR_TICKS - parse_kalshi_price_to_ticks(payload["no_price"])
    elif payload.get("price") is not None:
        yes_price_ticks = parse_kalshi_price_to_ticks(payload["price"])
    if yes_price_ticks is None or not (0 < yes_price_ticks < DOLLAR_TICKS):
        return None

    book_side = str(payload.get("book_side") or "").strip().lower()
    side = str(payload.get("side") or "").strip().lower()
    action = str(payload.get("action") or "buy").strip().lower()
    if book_side == "bid":
        delta_yes = count
    elif book_side == "ask":
        delta_yes = -count
    elif (side == "yes" and action == "buy") or (side == "no" and action == "sell"):
        delta_yes = count
    elif (side == "no" and action == "buy") or (side == "yes" and action == "sell"):
        delta_yes = -count
    else:
        return None

    try:
        fee_usd = float(payload.get("fee_cost") or 0.0)
    except (TypeError, ValueError):
        fee_usd = 0.0

    raw_ts_ms = payload.get("ts_ms")
    if raw_ts_ms is not None:
        ts_ms = int(float(raw_ts_ms))
    elif payload.get("ts") is not None:
        ts_ms = int(float(payload["ts"]) * 1000)
    else:
        ts_ms = int(time.time() * 1000)

    order_id = str(payload.get("order_id") or "").strip()
    trade_id = str(
        payload.get("trade_id")
        or payload.get("fill_id")
        or f"{order_id}:{ts_ms}:{delta_yes}:{yes_price_ticks}"
    ).strip()

    return KalshiFillRecord(
        trade_id=trade_id,
        order_id=order_id,
        ticker=ticker,
        ts_ms=ts_ms,
        delta_yes=delta_yes,
        count=count,
        yes_price_ticks=yes_price_ticks,
        fee_usd=fee_usd,
        is_taker=bool(payload.get("is_taker", False)),
    )


class KalshiInventoryTracker:
    """Real-time YES-space inventory, realized/unrealized P&L, and fixed-horizon markout tracker."""

    def __init__(self) -> None:
        self._states: dict[str, _TickerInventoryState] = {}
        self._seen_trade_ids: set[str] = set()
        self.fills: list[KalshiFillRecord] = []
        self._mid_history: dict[str, list[tuple[int, int]]] = {}

    def record_mid_snapshot(self, ticker: str, ts_ms: int, mid_ticks: int) -> None:
        """Record a chronological mid-price observation for fixed-horizon markout attribution."""
        hist = self._mid_history.setdefault(ticker, [])
        if hist and hist[-1][0] == ts_ms:
            hist[-1] = (ts_ms, int(mid_ticks))
        else:
            hist.append((int(ts_ms), int(mid_ticks)))
            if len(hist) > 10_000:
                del hist[:2_000]

    def _mid_at_or_after(self, ticker: str, target_ts_ms: int) -> int | None:
        hist = self._mid_history.get(ticker)
        if not hist:
            return None
        for ts_ms, mid in hist:
            if ts_ms >= target_ts_ms:
                return mid
        return None

    def net_yes_inventory(self, ticker: str) -> int:
        st = self._states.get(ticker)
        return st.net_yes_qty if st is not None else 0

    def apply_fill(
        self,
        fill: KalshiFillRecord,
        *,
        current_mid_ticks: int | None = None,
    ) -> bool:
        """Apply a deduplicated fill and update weighted-average cost & realized P&L."""
        if fill.trade_id in self._seen_trade_ids:
            return False
        self._seen_trade_ids.add(fill.trade_id)

        st = self._states.setdefault(fill.ticker, _TickerInventoryState())
        old_qty = st.net_yes_qty
        dq = fill.delta_yes
        px = float(fill.yes_price_ticks)

        if old_qty == 0 or (old_qty > 0 and dq > 0) or (old_qty < 0 and dq < 0):
            new_qty = old_qty + dq
            st.avg_entry_yes_ticks = (
                (abs(old_qty) * st.avg_entry_yes_ticks) + (abs(dq) * px)
            ) / abs(new_qty)
            st.net_yes_qty = new_qty
        else:
            closed = min(abs(old_qty), abs(dq))
            if old_qty > 0:
                pnl_ticks = closed * (px - st.avg_entry_yes_ticks)
            else:
                pnl_ticks = closed * (st.avg_entry_yes_ticks - px)
            st.realized_pnl_usd += pnl_ticks / DOLLAR_TICKS
            new_qty = old_qty + dq
            if new_qty == 0:
                st.avg_entry_yes_ticks = 0.0
            elif (new_qty > 0) != (old_qty > 0):
                st.avg_entry_yes_ticks = px
            st.net_yes_qty = new_qty

        st.fees_paid_usd += fill.fee_usd
        st.fills_count += 1
        st.volume_contracts += fill.count
        if current_mid_ticks is not None and fill.mid_at_fill_ticks is None:
            fill.mid_at_fill_ticks = int(current_mid_ticks)
        self.fills.append(fill)
        return True

    def snapshot_pnl(self, books: Mapping[str, KalshiL2Book]) -> dict[str, Any]:
        """Compute mark-to-market unrealized P&L, realized P&L, fees, and fill markout."""
        mids: dict[str, int] = {}
        for ticker, book in books.items():
            bid = book.best_yes_bid()
            ask = book.best_yes_ask()
            if bid is not None and ask is not None:
                mids[ticker] = (bid[0] + ask[0]) // 2

        realized_total = 0.0
        unrealized_total = 0.0
        fees_total = 0.0
        fills_total = 0
        vol_total = 0
        inv_by_ticker: dict[str, int] = {}

        for ticker, st in self._states.items():
            realized_total += st.realized_pnl_usd
            fees_total += st.fees_paid_usd
            fills_total += st.fills_count
            vol_total += st.volume_contracts
            inv_by_ticker[ticker] = st.net_yes_qty
            if st.net_yes_qty != 0:
                mark_mid = float(mids.get(ticker, st.avg_entry_yes_ticks))
                unrealized_total += st.net_yes_qty * (mark_mid - st.avg_entry_yes_ticks) / DOLLAR_TICKS

        markout_weighted_sum = 0.0
        markout_weight = 0
        horizon_ms = ((5, 5_000), (15, 15_000), (30, 30_000))
        horizon_sums: dict[int, float] = {h: 0.0 for h, _ in horizon_ms}
        horizon_weights: dict[int, int] = {h: 0 for h, _ in horizon_ms}
        fill_dicts: list[dict[str, Any]] = []
        for f in self.fills:
            sign = 1 if f.delta_yes > 0 else -1
            mark_mid = mids.get(f.ticker, f.mid_at_fill_ticks)
            markout_c: float | None = None
            if mark_mid is not None:
                mk_ticks = sign * (mark_mid - f.yes_price_ticks)
                markout_c = round(mk_ticks / PENNY_TICKS, 2)
                markout_weighted_sum += mk_ticks * f.count
                markout_weight += f.count
            fill_horizons: dict[str, float | None] = {}
            for sec, delta_ms in horizon_ms:
                h_mid = self._mid_at_or_after(f.ticker, f.ts_ms + delta_ms)
                if h_mid is not None:
                    h_ticks = sign * (h_mid - f.yes_price_ticks)
                    fill_horizons[f"markout_{sec}s_cents"] = round(h_ticks / PENNY_TICKS, 2)
                    horizon_sums[sec] += h_ticks * f.count
                    horizon_weights[sec] += f.count
                else:
                    fill_horizons[f"markout_{sec}s_cents"] = None
            fill_dicts.append(
                {
                    "trade_id": f.trade_id,
                    "order_id": f.order_id,
                    "ticker": f.ticker,
                    "ts_ms": f.ts_ms,
                    "side": "yes" if f.delta_yes > 0 else "no",
                    "delta_yes": f.delta_yes,
                    "count": f.count,
                    "yes_price_cents": round(f.yes_price_ticks / PENNY_TICKS, 2),
                    "fee_usd": round(f.fee_usd, 6),
                    "is_taker": f.is_taker,
                    "markout_cents": markout_c,
                    **fill_horizons,
                }
            )

        avg_markout_c = (
            round((markout_weighted_sum / markout_weight) / PENNY_TICKS, 2)
            if markout_weight > 0
            else None
        )
        avg_h = {
            sec: (
                round((horizon_sums[sec] / horizon_weights[sec]) / PENNY_TICKS, 2)
                if horizon_weights[sec] > 0
                else None
            )
            for sec, _ in horizon_ms
        }
        net_pnl = realized_total + unrealized_total - fees_total
        return {
            "fills_count": fills_total,
            "volume_contracts": vol_total,
            "realized_pnl_usd": round(realized_total, 4),
            "unrealized_pnl_usd": round(unrealized_total, 4),
            "fees_paid_usd": round(fees_total, 4),
            "net_pnl_usd": round(net_pnl, 4),
            "avg_markout_cents": avg_markout_c,
            "avg_markout_5s_cents": avg_h[5],
            "avg_markout_15s_cents": avg_h[15],
            "avg_markout_30s_cents": avg_h[30],
            "net_yes_inventory": inv_by_ticker,
            "fills": fill_dicts[-50:],
        }


def book_excluding_own_orders(
    book: KalshiL2Book,
    *,
    own_yes: tuple[int, int] | None = None,
    own_no: tuple[int, int] | None = None,
) -> KalshiL2Book:
    """Return a shallow L2 book view with our own resting quotes subtracted to prevent self-stepping loops."""
    ext = KalshiL2Book(book.market_ticker)
    yes_levels = dict(book.yes_bids)
    no_levels = dict(book.no_bids)
    if own_yes is not None:
        px, qty = own_yes
        if px in yes_levels:
            rem = yes_levels[px] - max(0, int(qty))
            if rem > 0:
                yes_levels[px] = rem
            else:
                del yes_levels[px]
    if own_no is not None:
        px, qty = own_no
        if px in no_levels:
            rem = no_levels[px] - max(0, int(qty))
            if rem > 0:
                no_levels[px] = rem
            else:
                del no_levels[px]
    ext.yes_bids = yes_levels
    ext.no_bids = no_levels
    ext.last_seq = book.last_seq
    return ext


def apply_passive_penny_improve(
    action: MmQuoteAction,
    book: KalshiL2Book,
    *,
    min_spread_ticks: int,
) -> MmQuoteAction:
    """Optionally step +1c inside wide spreads while strictly guaranteeing non-crossing `post_only`."""
    if min_spread_ticks <= 0 or action.action != "QUOTE":
        return action
    bid_pair = book.best_yes_bid()
    ask_pair = book.best_yes_ask()
    if bid_pair is None or ask_pair is None:
        return action
    best_bid, _ = bid_pair
    best_ask, _ = ask_pair
    if (best_ask - best_bid) < min_spread_ticks:
        return action

    new_yes = action.yes_bid_ticks
    if new_yes is not None and (new_yes + PENNY_TICKS) < best_ask:
        new_yes = new_yes + PENNY_TICKS

    new_no = action.no_bid_ticks
    if new_no is not None:
        cand_no = new_no + PENNY_TICKS
        cand_yes_ask = DOLLAR_TICKS - cand_no
        if cand_yes_ask > best_bid and (new_yes is None or (new_yes + cand_no) < DOLLAR_TICKS):
            new_no = cand_no

    return MmQuoteAction(
        action="QUOTE",
        yes_bid_ticks=new_yes,
        yes_qty=action.yes_qty,
        no_bid_ticks=new_no,
        no_qty=action.no_qty,
        reason=action.reason,
    )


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
    fills_count: int = 0
    volume_contracts: int = 0
    realized_pnl_usd: float = 0.0
    unrealized_pnl_usd: float = 0.0
    fees_paid_usd: float = 0.0
    net_pnl_usd: float = 0.0
    avg_markout_cents: float | None = None
    net_yes_inventory: dict[str, int] = field(default_factory=dict)
    fills: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_active_demo_tickers(
    *,
    base_url: str = DEFAULT_KALSHI_DEMO_BASE_URL,
    series_ticker: str | None = None,
    financial_only: bool = True,
    max_tickers: int = 2,
    min_spread_cents: float = 2.0,
    max_spread_cents: float = 35.0,
    min_seconds_to_expiry: int = 300,
    max_tickers_per_event: int = 1,
    max_pages: int = 15,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Find actively quoted, uncorrelated, non-expiring Kalshi Demo tickers (traditional financials by default)."""
    from schwab_bot.kalshi.shadow_sim import extract_market_expiry_ms, select_uncorrelated_tickers

    scored: list[tuple[float, str, str]] = []
    target_candidates = max(10, int(max_tickers) * 5)
    now_ms = int(time.time() * 1000)
    min_exp_ms = max(0, int(min_seconds_to_expiry)) * 1000

    def _ingest_markets(page_items: list[Mapping[str, Any]], *, enforce_financial: bool) -> None:
        for m in page_items:
            ticker = str(m.get("ticker", "")).strip()
            if not ticker:
                continue
            if enforce_financial and not is_traditional_financial_ticker(ticker):
                continue
            exp_ms = extract_market_expiry_ms(m)
            if exp_ms is not None and (exp_ms - now_ms) < min_exp_ms:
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
            score = 100.0 - abs(spread_c - 4.0) * 3.0 - abs(mid - 0.50) * 40.0
            event_key = str(m.get("event_ticker") or ticker.rsplit("-", 1)[0])
            scored.append((score, ticker, event_key))

    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        if series_ticker:
            series_list: tuple[str, ...] = (series_ticker.strip().upper(),)
        elif financial_only:
            series_list = DEFAULT_FINANCIAL_SERIES
        else:
            series_list = ()

        if series_list:
            for ser in series_list:
                try:
                    resp = client.get(
                        f"{base_url.rstrip('/')}/markets",
                        params={"status": "open", "series_ticker": ser, "limit": 200},
                    )
                    resp.raise_for_status()
                    body = resp.json() or {}
                    _ingest_markets(list(body.get("markets") or []), enforce_financial=False)
                except Exception:
                    continue
                if len(scored) >= target_candidates:
                    break
        else:
            cursor: str | None = None
            for _ in range(max(1, int(max_pages))):
                params: dict[str, Any] = {
                    "status": "open",
                    "mve_filter": "exclude",
                    "limit": 200,
                }
                if cursor:
                    params["cursor"] = cursor
                resp = client.get(f"{base_url.rstrip('/')}/markets", params=params)
                resp.raise_for_status()
                body = resp.json() or {}
                page_items = list(body.get("markets") or [])
                _ingest_markets(page_items, enforce_financial=financial_only)
                cursor = body.get("cursor") or None
                if not cursor or not page_items or len(scored) >= target_candidates:
                    break

    return select_uncorrelated_tickers(
        scored,
        max_tickers=max_tickers,
        max_tickers_per_event=max_tickers_per_event,
    )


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

    def _cancel_side(self, side: Literal["yes", "no"], reason: str) -> bool:
        cur = self.resting.get(side)
        if cur is None:
            return True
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
            return True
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
            self.resting[side] = None
            return True
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404:
                # Order already gone/filled/expired server-side -> clear local resting state
                # so the controller recovers cleanly instead of sticking in cancel_pending forever.
                self.resting[side] = None
                self.events.append(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "ticker": self.ticker,
                        "event": "CANCELED_404_ALREADY_GONE",
                        "side": side,
                        "order_id": cur.order_id,
                        "reason": reason,
                    }
                )
                return True
            # FAIL CLOSED for all other errors (5xx, 429, timeout, network):
            # NEVER wipe self.resting[side] when cancel fails!
            cur.cancel_pending = True
            self.errors.append(f"cancel {self.ticker} {side} {cur.order_id}: {exc}")
            return False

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
        if (
            cur is not None
            and not cur.cancel_pending
            and cur.price_cents == target_cents
            and cur.count == qty
        ):
            return  # Already resting at desired price; preserve queue priority

        if cur is not None:
            cancel_reason = (
                f"retry_cancel_{cur.price_cents}c_to_{target_cents}c"
                if cur.cancel_pending
                else f"reprice_{cur.price_cents}c_to_{target_cents}c"
            )
            if not self._cancel_side(side, cancel_reason):
                # Do NOT place a replacement order while prior resting order failed to cancel!
                return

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
            place_kwargs: dict[str, Any] = {
                "ticker": self.ticker,
                "side": side,
                "count": qty,
                "price_cents": target_cents,
                "post_only": True,
                "client_order_id": cid,
            }
            if int(self.cfg.order_ttl_sec) > 0:
                exp_ts = int(time.time()) + int(self.cfg.order_ttl_sec)
                try:
                    sig = inspect.signature(self.client.place_passive_limit_order)
                    accepts_exp = "expiration_ts" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_exp = False
                if accepts_exp:
                    place_kwargs["expiration_ts"] = exp_ts
            resp = self.client.place_passive_limit_order(**place_kwargs)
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

    def on_fill(self, fill: KalshiFillRecord) -> None:
        """Update resting order quantity when a WebSocket fill hits our passive quote."""
        side: Literal["yes", "no"] = "yes" if fill.delta_yes > 0 else "no"
        cur = self.resting.get(side)
        if cur is not None and (not fill.order_id or cur.order_id == fill.order_id):
            cur.count -= fill.count
            if cur.count <= 0:
                self.resting[side] = None
        self.events.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "ticker": self.ticker,
                "event": "FILL",
                "side": side,
                "order_id": fill.order_id,
                "trade_id": fill.trade_id,
                "price_cents": round(fill.yes_price_ticks / PENNY_TICKS, 2),
                "count": fill.count,
                "fee_usd": round(fill.fee_usd, 6),
            }
        )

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
    session_start_ts = int(started_at.timestamp())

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
    tracker = KalshiInventoryTracker()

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

    def _book_mid_ticks(ticker: str) -> int | None:
        bk = books.get(ticker)
        if bk is None:
            return None
        bid = bk.best_yes_bid()
        ask = bk.best_yes_ask()
        if bid is None or ask is None:
            return None
        return (bid[0] + ask[0]) // 2

    def _external_book(ticker: str) -> KalshiL2Book:
        ctrl = controllers[ticker]
        ry = ctrl.resting.get("yes")
        rn = ctrl.resting.get("no")
        own_yes = (ry.price_cents * PENNY_TICKS, ry.count) if ry is not None else None
        own_no = (rn.price_cents * PENNY_TICKS, rn.count) if rn is not None else None
        return book_excluding_own_orders(books[ticker], own_yes=own_yes, own_no=own_no)

    def _evaluate_ticker(ticker: str) -> None:
        nonlocal quote_decisions, cancel_decisions, total_decision_ns, decision_count
        ext_book = _external_book(ticker)
        t0 = time.perf_counter_ns()
        act = makers[ticker].on_book_update(
            ext_book,
            net_yes_inventory=tracker.net_yes_inventory(ticker),
            now_ms=int(time.time() * 1000),
        )
        if cfg.penny_improve_min_spread_ticks > 0:
            act = apply_passive_penny_improve(
                act,
                ext_book,
                min_spread_ticks=cfg.penny_improve_min_spread_ticks,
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

        # Live WebSocket L2 delta + private fill channel loop
        async with websockets.connect(ws_url, additional_headers=headers, open_timeout=10.0) as ws:
            await ws.send(
                json.dumps(
                    {
                        "id": 1,
                        "cmd": "subscribe",
                        "params": {
                            "channels": ["orderbook_delta", "fill"],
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
                msg_type = str(msg.get("type", "")).strip().lower() if isinstance(msg, dict) else ""
                if msg_type == "fill":
                    fill_rec = parse_kalshi_fill_payload(msg)
                    if fill_rec is not None and fill_rec.ticker in books:
                        if tracker.apply_fill(fill_rec, current_mid_ticks=_book_mid_ticks(fill_rec.ticker)):
                            controllers[fill_rec.ticker].on_fill(fill_rec)
                            _evaluate_ticker(fill_rec.ticker)
                    continue

                payload = msg.get("msg") if isinstance(msg, dict) else None
                ticker = str(payload.get("market_ticker", "")) if isinstance(payload, dict) else ""
                if ticker in books and apply_kalshi_ws_message(books[ticker], msg):
                    ws_updates += 1
                    _evaluate_ticker(ticker)
    finally:
        # Always cancel every resting Demo quote cleanly on exit/error
        for ctrl in controllers.values():
            ctrl.cancel_all("session_shutdown")

    # Reconcile any fills via REST `/portfolio/fills` so nothing is missed during shutdown
    if not cfg.dry_run:
        try:
            rest_fills = client.get_fills(min_ts=session_start_ts, limit=200)
            for raw_f in rest_fills:
                fill_rec = parse_kalshi_fill_payload(raw_f)
                if fill_rec is not None and fill_rec.ticker in books:
                    tracker.apply_fill(fill_rec, current_mid_ticks=_book_mid_ticks(fill_rec.ticker))
        except Exception as exc:
            controllers[chosen_tickers[0]].errors.append(f"reconcile_fills: {exc}")

    bal_after = client.get_balance()
    positions_after = client.get_positions()
    pnl_snap = tracker.snapshot_pnl(books)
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
        fills_count=int(pnl_snap["fills_count"]),
        volume_contracts=int(pnl_snap["volume_contracts"]),
        realized_pnl_usd=float(pnl_snap["realized_pnl_usd"]),
        unrealized_pnl_usd=float(pnl_snap["unrealized_pnl_usd"]),
        fees_paid_usd=float(pnl_snap["fees_paid_usd"]),
        net_pnl_usd=float(pnl_snap["net_pnl_usd"]),
        avg_markout_cents=pnl_snap["avg_markout_cents"],
        net_yes_inventory=dict(pnl_snap["net_yes_inventory"]),
        fills=list(pnl_snap["fills"]),
        events=all_events[-50:],
        errors=all_errors[-20:],
    )

    _write_json(Path(data_dir) / "kalshi_demo_paper_state.json", report.to_dict())
    _append_jsonl(Path(data_dir) / "kalshi_demo_paper_log.jsonl", report.to_dict())
    return report
