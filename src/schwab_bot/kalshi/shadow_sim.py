"""Read-only Kalshi production-tape shadow recorder & queue-priority passive MM simulator.

Connects strictly to Kalshi's public read-only REST endpoints (`api.elections.kalshi.com`)
with zero credentials and zero capital at risk, records real L2 order books + live trade
prints to JSONL, and simulates strictly conservative queue-priority passive fills,
latency race windows, inventory skew, realized/unrealized P&L, adverse-selection markout,
and net expectancy under both 0c maker and 1.75% parabolic maker fee schedules.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS
from schwab_bot.kalshi.demo_paper import (
    KalshiFillRecord,
    KalshiInventoryTracker,
    apply_passive_penny_improve,
)
from schwab_bot.kalshi.engine import (
    KALSHI_MAKER_FEE_RATE_BPS,
    KalshiL2Book,
    MmQuoteAction,
    PassiveMarketMaker,
    PassiveMmConfig,
    kalshi_fee_ticks,
)
from schwab_bot.kalshi.scanner import (
    DEFAULT_FINANCIAL_SERIES,
    DEFAULT_KALSHI_PUBLIC_BASE_URL,
    is_traditional_financial_ticker,
    parse_rest_orderbook,
)
from schwab_bot.kalshi.ws_client import parse_kalshi_price_to_ticks


@dataclass(frozen=True)
class KalshiPublicTrade:
    """Normalized public production trade print from Kalshi `/markets/trades`."""

    trade_id: str
    ticker: str
    ts_ms: int
    yes_price_ticks: int
    count: int
    taker_book_side: Literal["bid", "ask"]


@dataclass(frozen=True)
class KalshiShadowSimConfig:
    """Configuration for read-only production-tape shadow MM simulation."""

    quote_size: int = 2
    max_abs_inventory: int = 6
    min_spread_ticks: int = 200
    cancel_jump_ticks: int = 300
    penny_improve_min_spread_ticks: int = 400
    quote_latency_ms: int = 100
    maker_fee_rate_bps: int = 0
    min_seconds_to_expiry: int = 300
    max_tickers_per_event: int = 1
    financial_only: bool = True
    duration_sec: float = 60.0
    poll_interval_sec: float = 1.0
    max_tickers: int = 3


@dataclass
class _ShadowRestingOrder:
    order_id: str
    side: Literal["yes", "no"]
    price_ticks: int
    qty: int
    queue_ahead: int
    active_at_ms: int


@dataclass
class KalshiShadowSimReport:
    """Persisted summary of a read-only production-tape shadow MM simulation."""

    started_at_utc: str
    finished_at_utc: str
    base_url: str
    mode: Literal["LIVE_PUBLIC_TAPE", "REPLAY_TAPE"]
    tickers: list[str]
    tape_path: str
    book_snapshots_processed: int
    public_trades_processed: int
    quote_decisions: int
    cancel_decisions: int
    shadow_orders_placed: int
    shadow_orders_canceled: int
    fills_count: int
    volume_contracts: int
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    fees_0c_usd: float
    net_pnl_0c_maker_usd: float
    fees_parabolic_maker_usd: float
    net_pnl_parabolic_maker_usd: float
    avg_markout_cents: float | None
    avg_decision_latency_us: float
    avg_markout_5s_cents: float | None = None
    avg_markout_15s_cents: float | None = None
    avg_markout_30s_cents: float | None = None
    expiry_cutoffs_triggered: int = 0
    net_yes_inventory: dict[str, int] = field(default_factory=dict)
    per_ticker_trades_seen: dict[str, int] = field(default_factory=dict)
    fills: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_iso_to_ms(raw_ts: Any) -> int | None:
    if isinstance(raw_ts, (int, float)):
        v = float(raw_ts)
        return int(v if v > 1e12 else v * 1000.0)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except ValueError:
            return None
    return None


def extract_market_expiry_ms(market: Mapping[str, Any]) -> int | None:
    """Return earliest known settlement/close timestamp (ms) for conservative expiry-cliff protection."""
    candidates: list[int] = []
    for key in ("expected_expiration_time", "close_time", "expiration_time"):
        ts = _parse_iso_to_ms(market.get(key))
        if ts is not None and ts > 0:
            candidates.append(ts)
    return min(candidates) if candidates else None


def select_uncorrelated_tickers(
    scored_items: list[tuple[float, str, str]],
    *,
    max_tickers: int,
    max_tickers_per_event: int = 1,
) -> list[str]:
    """Select top-scoring tickers while capping correlated markets sharing the same event_ticker."""
    per_event_cap = max(1, int(max_tickers_per_event))
    event_counts: Counter[str] = Counter()
    chosen: list[str] = []
    for _, ticker, event_key in sorted(scored_items, key=lambda x: x[0], reverse=True):
        ek = event_key.strip().upper() if event_key else ticker.rsplit("-", 1)[0].upper()
        if event_counts[ek] >= per_event_cap:
            continue
        event_counts[ek] += 1
        chosen.append(ticker)
        if len(chosen) >= max(1, int(max_tickers)):
            break
    return chosen


def parse_public_trade(raw: Mapping[str, Any]) -> KalshiPublicTrade | None:
    """Parse a Kalshi v2 public `/markets/trades` trade print."""
    ticker = str(raw.get("ticker") or raw.get("market_ticker") or "").strip()
    trade_id = str(raw.get("trade_id") or "").strip()
    if not ticker or not trade_id:
        return None

    raw_count = raw.get("count_fp", raw.get("count", 0))
    try:
        # Conservative floor to whole contracts (minimum 1 if > 0.5)
        cnt_f = float(raw_count or 0.0)
        count = int(cnt_f)
        if count <= 0 and cnt_f >= 0.5:
            count = 1
    except (TypeError, ValueError):
        return None
    if count <= 0:
        return None

    yes_px: int | None = None
    if raw.get("yes_price_dollars") is not None:
        yes_px = parse_kalshi_price_to_ticks(raw["yes_price_dollars"])
    elif raw.get("yes_price") is not None:
        yes_px = parse_kalshi_price_to_ticks(raw["yes_price"])
    elif raw.get("no_price_dollars") is not None:
        yes_px = DOLLAR_TICKS - parse_kalshi_price_to_ticks(raw["no_price_dollars"])
    if yes_px is None or not (0 < yes_px < DOLLAR_TICKS):
        return None

    book_side = str(raw.get("taker_book_side") or "").strip().lower()
    if book_side not in ("bid", "ask"):
        taker_side = str(raw.get("taker_side") or "").strip().lower()
        book_side = "bid" if taker_side == "yes" else "ask"

    if raw.get("ts_ms") is not None:
        ts_ms = int(float(raw["ts_ms"]))
    else:
        parsed_ts = _parse_iso_to_ms(raw.get("created_time") or raw.get("ts"))
        ts_ms = parsed_ts if parsed_ts is not None else int(time.time() * 1000)
    return KalshiPublicTrade(
        trade_id=trade_id,
        ticker=ticker,
        ts_ms=ts_ms,
        yes_price_ticks=yes_px,
        count=count,
        taker_book_side="bid" if book_side == "bid" else "ask",
    )


def fetch_market_expiry_map(
    tickers: list[str],
    *,
    base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    timeout_sec: float = 10.0,
) -> dict[str, int]:
    """Batch-fetch earliest expiry timestamps (ms) for tickers via public `/markets?tickers=...`."""
    clean = [t.strip() for t in tickers if t.strip()]
    if not clean:
        return {}
    out: dict[str, int] = {}
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        try:
            resp = client.get(
                f"{base_url.rstrip('/')}/markets",
                params={"tickers": ",".join(clean), "limit": max(20, len(clean))},
            )
            resp.raise_for_status()
            for m in (resp.json() or {}).get("markets") or []:
                tk = str(m.get("ticker", "")).strip()
                exp_ms = extract_market_expiry_ms(m)
                if tk and exp_ms is not None:
                    out[tk] = exp_ms
        except Exception:
            pass
    return out


async def fetch_public_trades_paginated(
    client: httpx.AsyncClient,
    base_url: str,
    ticker: str,
    min_ts_sec: int,
    *,
    page_limit: int = 200,
    max_pages: int = 5,
) -> list[dict[str, Any]]:
    """Fetch public Kalshi trades since `min_ts_sec` following cursor pagination so bursts are never truncated."""
    base = base_url.rstrip("/")
    all_trades: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(max(1, int(max_pages))):
        params: dict[str, Any] = {
            "ticker": ticker,
            "min_ts": max(0, int(min_ts_sec)),
            "limit": max(1, min(1000, int(page_limit))),
        }
        if cursor:
            params["cursor"] = cursor
        resp = await client.get(f"{base}/markets/trades", params=params)
        resp.raise_for_status()
        body = resp.json() or {}
        batch = list(body.get("trades") or [])
        all_trades.extend(batch)
        cursor = body.get("cursor") or None
        if not cursor or len(batch) < params["limit"]:
            break
    return all_trades


def discover_hot_production_tickers(
    *,
    base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    prefix: str | None = None,
    financial_only: bool = True,
    max_tickers: int = 3,
    min_spread_ticks: int = 200,
    max_spread_ticks: int = 2500,
    min_seconds_to_expiry: int = 300,
    max_tickers_per_event: int = 1,
    trades_sample_limit: int = 200,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Discover the most actively traded, uncorrelated, non-expiring Kalshi production tickers.

    Defaults to `financial_only=True` (strictly traditional financial markets: S&P 500,
    Nasdaq-100, WTI Crude, G10 FX, and Fed Rates — never sports betting or crypto).
    """
    pref = prefix.strip().upper() if prefix else ""
    now_ms = int(time.time() * 1000)
    min_exp_ms = max(0, int(min_seconds_to_expiry)) * 1000

    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        candidates: list[tuple[float, str, str]] = []

        if financial_only and not pref:
            # Query traditional financial series directly so overnight runs never drift into sports/crypto
            raw_markets: list[dict[str, Any]] = []
            for ser in DEFAULT_FINANCIAL_SERIES:
                try:
                    m_resp = client.get(
                        f"{base_url.rstrip('/')}/markets",
                        params={"series_ticker": ser, "status": "open", "limit": 100},
                    )
                    m_resp.raise_for_status()
                    raw_markets.extend(list((m_resp.json() or {}).get("markets") or []))
                except Exception:
                    continue

            scored_meta: list[tuple[float, dict[str, Any]]] = []
            for m in raw_markets:
                tk = str(m.get("ticker") or "").strip()
                if not tk or not is_traditional_financial_ticker(tk):
                    continue
                exp_ms = extract_market_expiry_ms(m)
                if exp_ms is not None and (exp_ms - now_ms) < min_exp_ms:
                    continue
                try:
                    yb = float(m.get("yes_bid_dollars") or 0.0)
                    ya = float(m.get("yes_ask_dollars") or 0.0)
                    vol = float(m.get("volume_24h_fp") or m.get("volume_24h") or 0.0)
                except (TypeError, ValueError):
                    continue
                if not (0.05 <= yb < ya <= 0.95):
                    continue
                spread_ticks = int(round((ya - yb) * DOLLAR_TICKS))
                if not (min_spread_ticks <= spread_ticks <= max_spread_ticks):
                    continue
                mid = 0.5 * (yb + ya)
                # Prefer active 24h volume + near-ATM + tight spread
                pre_score = vol * 0.05 + (100.0 if vol > 0 else 0.0) - abs(mid - 0.50) * 80.0 - abs(spread_ticks - 400) / 100.0
                scored_meta.append((pre_score, m))

            scored_meta.sort(key=lambda x: x[0], reverse=True)
            for pre_score, meta in scored_meta[: max(12, max_tickers * 6)]:
                ticker = str(meta.get("ticker") or "").strip()
                event_key = str(meta.get("event_ticker") or ticker.rsplit("-", 1)[0])
                try:
                    ob_resp = client.get(f"{base_url.rstrip('/')}/markets/{ticker}/orderbook")
                    ob_resp.raise_for_status()
                    bk = parse_rest_orderbook(ticker, ob_resp.json() or {})
                except Exception:
                    continue
                bid = bk.best_yes_bid()
                ask = bk.best_yes_ask()
                if bid is None or ask is None:
                    continue
                spread = ask[0] - bid[0]
                if bid[0] < 500 or ask[0] > 9_500:
                    continue
                if not (min_spread_ticks <= spread <= max_spread_ticks):
                    continue
                candidates.append((pre_score, ticker, event_key))
                if len(candidates) >= max(10, max_tickers * 4):
                    break

            return select_uncorrelated_tickers(
                candidates,
                max_tickers=max_tickers,
                max_tickers_per_event=max_tickers_per_event,
            )

        resp = client.get(
            f"{base_url.rstrip('/')}/markets/trades",
            params={"limit": max(20, min(1000, int(trades_sample_limit)))},
        )
        resp.raise_for_status()
        trades = list((resp.json() or {}).get("trades") or [])

        counts: Counter[str] = Counter()
        for raw_t in trades:
            t = parse_public_trade(raw_t)
            if t is None:
                continue
            if pref and not t.ticker.upper().startswith(pref):
                continue
            if financial_only and not pref and not is_traditional_financial_ticker(t.ticker):
                continue
            counts[t.ticker] += 1

        top_ranked = counts.most_common(30)
        if not top_ranked:
            return []

        # Single batch metadata lookup for event_ticker dedup & pre-expiry cliff filtering
        meta_by_ticker: dict[str, dict[str, Any]] = {}
        try:
            m_resp = client.get(
                f"{base_url.rstrip('/')}/markets",
                params={"tickers": ",".join(t for t, _ in top_ranked), "limit": 50},
            )
            m_resp.raise_for_status()
            for m in (m_resp.json() or {}).get("markets") or []:
                tk = str(m.get("ticker", "")).strip()
                if tk:
                    meta_by_ticker[tk] = m
        except Exception:
            pass

        for ticker, trade_cnt in top_ranked:
            meta = meta_by_ticker.get(ticker, {})
            exp_ms = extract_market_expiry_ms(meta)
            if exp_ms is not None and (exp_ms - now_ms) < min_exp_ms:
                continue  # Skip gamma/expiry cliff markets
            event_key = str(meta.get("event_ticker") or ticker.rsplit("-", 1)[0])

            try:
                ob_resp = client.get(f"{base_url.rstrip('/')}/markets/{ticker}/orderbook")
                ob_resp.raise_for_status()
                bk = parse_rest_orderbook(ticker, ob_resp.json() or {})
            except Exception:
                continue
            bid = bk.best_yes_bid()
            ask = bk.best_yes_ask()
            if bid is None or ask is None:
                continue
            spread = ask[0] - bid[0]
            if bid[0] < 500 or ask[0] > 9_500:
                continue
            if not (min_spread_ticks <= spread <= max_spread_ticks):
                continue
            score = trade_cnt * 10.0 - abs(spread - 400) / 100.0
            candidates.append((score, ticker, event_key))
            if len(candidates) >= max(10, max_tickers * 4):
                break

    return select_uncorrelated_tickers(
        candidates,
        max_tickers=max_tickers,
        max_tickers_per_event=max_tickers_per_event,
    )


class ShadowMmSimulator:
    """Queue-priority shadow passive market-making simulator driven by real L2 books & trade prints."""

    def __init__(
        self,
        tickers: list[str],
        config: KalshiShadowSimConfig | None = None,
        *,
        expiry_ms_by_ticker: Mapping[str, int] | None = None,
    ) -> None:
        self.config = config or KalshiShadowSimConfig()
        self.tickers = list(tickers)
        self.expiry_ms_by_ticker: dict[str, int] = dict(expiry_ms_by_ticker or {})
        mm_cfg = PassiveMmConfig(
            min_spread_ticks=self.config.min_spread_ticks,
            quote_size=self.config.quote_size,
            max_abs_inventory=self.config.max_abs_inventory,
            cancel_jump_ticks=self.config.cancel_jump_ticks,
        )
        self.books: dict[str, KalshiL2Book] = {t: KalshiL2Book(t) for t in self.tickers}
        self.makers: dict[str, PassiveMarketMaker] = {t: PassiveMarketMaker(mm_cfg) for t in self.tickers}
        self.resting: dict[str, dict[Literal["yes", "no"], _ShadowRestingOrder | None]] = {
            t: {"yes": None, "no": None} for t in self.tickers
        }
        self.tracker = KalshiInventoryTracker()
        self.seen_trade_ids: set[str] = set()
        self.per_ticker_trades_seen: dict[str, int] = {t: 0 for t in self.tickers}

        self.book_snapshots_processed = 0
        self.public_trades_processed = 0
        self.quote_decisions = 0
        self.cancel_decisions = 0
        self.expiry_cutoffs_triggered = 0
        self.shadow_orders_placed = 0
        self.shadow_orders_canceled = 0
        self.total_decision_ns = 0
        self.decision_count = 0
        self.parabolic_maker_fees_usd = 0.0
        self._order_seq = 0

    def _book_mid_ticks(self, ticker: str) -> int | None:
        bk = self.books.get(ticker)
        if bk is None:
            return None
        bid = bk.best_yes_bid()
        ask = bk.best_yes_ask()
        if bid is None or ask is None:
            return None
        return (bid[0] + ask[0]) // 2

    def _cancel_side(self, ticker: str, side: Literal["yes", "no"]) -> None:
        if self.resting[ticker][side] is not None:
            self.resting[ticker][side] = None
            self.shadow_orders_canceled += 1

    def _reconcile_side(
        self,
        ticker: str,
        side: Literal["yes", "no"],
        target_ticks: int | None,
        qty: int,
        now_ms: int,
    ) -> None:
        if target_ticks is None or qty <= 0:
            self._cancel_side(ticker, side)
            return

        cur = self.resting[ticker][side]
        if cur is not None and cur.price_ticks == target_ticks and cur.qty == qty:
            return  # Preserve existing queue priority

        if cur is not None:
            self._cancel_side(ticker, side)

        bk = self.books[ticker]
        if side == "yes":
            # If strictly improving top of book, queue_ahead = 0; otherwise sit at back of existing level
            queue_ahead = int(bk.yes_bids.get(target_ticks, 0))
        else:
            queue_ahead = int(bk.no_bids.get(target_ticks, 0))

        self._order_seq += 1
        self.resting[ticker][side] = _ShadowRestingOrder(
            order_id=f"sh-{self._order_seq}",
            side=side,
            price_ticks=target_ticks,
            qty=qty,
            queue_ahead=queue_ahead,
            active_at_ms=now_ms + max(0, int(self.config.quote_latency_ms)),
        )
        self.shadow_orders_placed += 1

    def _evaluate_ticker(self, ticker: str, now_ms: int) -> None:
        # Hard pre-expiry gamma-cliff guard: pull all resting quotes before settlement window
        exp_ms = self.expiry_ms_by_ticker.get(ticker)
        cutoff_ms = max(0, int(self.config.min_seconds_to_expiry)) * 1000
        if exp_ms is not None and cutoff_ms > 0 and (exp_ms - now_ms) <= cutoff_ms:
            self.cancel_decisions += 1
            self.expiry_cutoffs_triggered += 1
            self._cancel_side(ticker, "yes")
            self._cancel_side(ticker, "no")
            return

        t0 = time.perf_counter_ns()
        act = self.makers[ticker].on_book_update(
            self.books[ticker],
            net_yes_inventory=self.tracker.net_yes_inventory(ticker),
            now_ms=now_ms,
        )
        if self.config.penny_improve_min_spread_ticks > 0:
            act = apply_passive_penny_improve(
                act,
                self.books[ticker],
                min_spread_ticks=self.config.penny_improve_min_spread_ticks,
            )
        self.total_decision_ns += time.perf_counter_ns() - t0
        self.decision_count += 1

        if act.action == "CANCEL_ALL":
            self.cancel_decisions += 1
            self._cancel_side(ticker, "yes")
            self._cancel_side(ticker, "no")
            return

        self.quote_decisions += 1
        self._reconcile_side(ticker, "yes", act.yes_bid_ticks, act.yes_qty, now_ms)
        self._reconcile_side(ticker, "no", act.no_bid_ticks, act.no_qty, now_ms)

    def on_book_snapshot(self, ticker: str, book: KalshiL2Book, now_ms: int) -> None:
        """Ingest a real production L2 book snapshot and update shadow quotes."""
        if ticker not in self.books:
            return
        self.books[ticker] = book
        self.book_snapshots_processed += 1
        mid = self._book_mid_ticks(ticker)
        if mid is not None:
            self.tracker.record_mid_snapshot(ticker, now_ms, mid)
        self._evaluate_ticker(ticker, now_ms)

    def _record_shadow_fill(
        self,
        *,
        trade: KalshiPublicTrade,
        order: _ShadowRestingOrder,
        filled_qty: int,
        yes_fill_ticks: int,
        delta_yes: int,
    ) -> None:
        fee_0_ticks = kalshi_fee_ticks(filled_qty, yes_fill_ticks, self.config.maker_fee_rate_bps)
        fee_parab_ticks = kalshi_fee_ticks(filled_qty, yes_fill_ticks, KALSHI_MAKER_FEE_RATE_BPS)
        self.parabolic_maker_fees_usd += fee_parab_ticks / DOLLAR_TICKS

        fill = KalshiFillRecord(
            trade_id=f"{trade.trade_id}:{order.order_id}",
            order_id=order.order_id,
            ticker=trade.ticker,
            ts_ms=trade.ts_ms,
            delta_yes=delta_yes,
            count=filled_qty,
            yes_price_ticks=yes_fill_ticks,
            fee_usd=fee_0_ticks / DOLLAR_TICKS,
            is_taker=False,
        )
        self.tracker.apply_fill(fill, current_mid_ticks=self._book_mid_ticks(trade.ticker))

    def on_public_trade(self, trade: KalshiPublicTrade, *, re_evaluate_on_fill: bool = True) -> int:
        """Process one real production trade print against active shadow quotes with queue priority."""
        if trade.ticker not in self.books or trade.trade_id in self.seen_trade_ids:
            return 0
        self.seen_trade_ids.add(trade.trade_id)
        self.public_trades_processed += 1
        self.per_ticker_trades_seen[trade.ticker] = self.per_ticker_trades_seen.get(trade.ticker, 0) + 1

        fills_this_trade = 0

        # 1. Check resting passive YES bid (filled if market trades strictly below our bid,
        #    or if a taker sells at our exact bid price after clearing queue_ahead)
        yes_ord = self.resting[trade.ticker]["yes"]
        if yes_ord is not None and trade.ts_ms >= yes_ord.active_at_ms:
            filled = 0
            if trade.yes_price_ticks < yes_ord.price_ticks:
                filled = yes_ord.qty
            elif trade.yes_price_ticks == yes_ord.price_ticks and trade.taker_book_side == "ask":
                if trade.count > yes_ord.queue_ahead:
                    avail = trade.count - yes_ord.queue_ahead
                    yes_ord.queue_ahead = 0
                    filled = min(yes_ord.qty, avail)
                else:
                    yes_ord.queue_ahead -= trade.count
            if filled > 0:
                self._record_shadow_fill(
                    trade=trade,
                    order=yes_ord,
                    filled_qty=filled,
                    yes_fill_ticks=yes_ord.price_ticks,
                    delta_yes=filled,
                )
                yes_ord.qty -= filled
                fills_this_trade += filled
                if yes_ord.qty <= 0:
                    self.resting[trade.ticker]["yes"] = None

        # 2. Check resting passive NO bid (= YES ask at 10_000 - no_bid_ticks)
        no_ord = self.resting[trade.ticker]["no"]
        if no_ord is not None and trade.ts_ms >= no_ord.active_at_ms:
            yes_ask_ticks = DOLLAR_TICKS - no_ord.price_ticks
            filled = 0
            if trade.yes_price_ticks > yes_ask_ticks:
                filled = no_ord.qty
            elif trade.yes_price_ticks == yes_ask_ticks and trade.taker_book_side == "bid":
                if trade.count > no_ord.queue_ahead:
                    avail = trade.count - no_ord.queue_ahead
                    no_ord.queue_ahead = 0
                    filled = min(no_ord.qty, avail)
                else:
                    no_ord.queue_ahead -= trade.count
            if filled > 0:
                self._record_shadow_fill(
                    trade=trade,
                    order=no_ord,
                    filled_qty=filled,
                    yes_fill_ticks=yes_ask_ticks,
                    delta_yes=-filled,
                )
                no_ord.qty -= filled
                fills_this_trade += filled
                if no_ord.qty <= 0:
                    self.resting[trade.ticker]["no"] = None

        if fills_this_trade > 0 and re_evaluate_on_fill:
            self._evaluate_ticker(trade.ticker, trade.ts_ms)
        return fills_this_trade

    def build_report(
        self,
        *,
        started_at: datetime,
        finished_at: datetime,
        base_url: str,
        mode: Literal["LIVE_PUBLIC_TAPE", "REPLAY_TAPE"],
        tape_path: Path,
        errors: list[str],
    ) -> KalshiShadowSimReport:
        pnl = self.tracker.snapshot_pnl(self.books)
        realized = float(pnl["realized_pnl_usd"])
        unrealized = float(pnl["unrealized_pnl_usd"])
        fees_0 = float(pnl["fees_paid_usd"])
        parab_fees = round(self.parabolic_maker_fees_usd, 4)
        avg_us = (self.total_decision_ns / max(1, self.decision_count)) / 1_000.0
        return KalshiShadowSimReport(
            started_at_utc=started_at.isoformat(),
            finished_at_utc=finished_at.isoformat(),
            base_url=base_url,
            mode=mode,
            tickers=list(self.tickers),
            tape_path=str(tape_path),
            book_snapshots_processed=self.book_snapshots_processed,
            public_trades_processed=self.public_trades_processed,
            quote_decisions=self.quote_decisions,
            cancel_decisions=self.cancel_decisions,
            shadow_orders_placed=self.shadow_orders_placed,
            shadow_orders_canceled=self.shadow_orders_canceled,
            fills_count=int(pnl["fills_count"]),
            volume_contracts=int(pnl["volume_contracts"]),
            realized_pnl_usd=round(realized, 4),
            unrealized_pnl_usd=round(unrealized, 4),
            fees_0c_usd=round(fees_0, 4),
            net_pnl_0c_maker_usd=round(realized + unrealized - fees_0, 4),
            fees_parabolic_maker_usd=parab_fees,
            net_pnl_parabolic_maker_usd=round(realized + unrealized - parab_fees, 4),
            avg_markout_cents=pnl["avg_markout_cents"],
            avg_markout_5s_cents=pnl.get("avg_markout_5s_cents"),
            avg_markout_15s_cents=pnl.get("avg_markout_15s_cents"),
            avg_markout_30s_cents=pnl.get("avg_markout_30s_cents"),
            avg_decision_latency_us=round(avg_us, 2),
            expiry_cutoffs_triggered=self.expiry_cutoffs_triggered,
            net_yes_inventory=dict(pnl["net_yes_inventory"]),
            per_ticker_trades_seen=dict(self.per_ticker_trades_seen),
            fills=list(pnl["fills"]),
            errors=errors[-20:],
        )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_kalshi_production_shadow_sim(
    *,
    data_dir: Path,
    tickers: list[str] | None = None,
    prefix: str | None = None,
    config: KalshiShadowSimConfig | None = None,
    base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
) -> KalshiShadowSimReport:
    """Record live public Kalshi production books & trades (0 risk, 0 keys) and run shadow MM."""
    cfg = config or KalshiShadowSimConfig()
    started_at = datetime.now(timezone.utc)
    chosen_tickers = (
        [t.strip() for t in tickers if t.strip()]
        if tickers
        else discover_hot_production_tickers(
            base_url=base_url,
            prefix=prefix,
            financial_only=cfg.financial_only,
            max_tickers=cfg.max_tickers,
            min_spread_ticks=cfg.min_spread_ticks,
            min_seconds_to_expiry=cfg.min_seconds_to_expiry,
            max_tickers_per_event=cfg.max_tickers_per_event,
        )
    )
    if not chosen_tickers:
        raise RuntimeError("No actively traded two-sided Kalshi production tickers found.")

    expiry_map = fetch_market_expiry_map(chosen_tickers, base_url=base_url)
    sim = ShadowMmSimulator(chosen_tickers, cfg, expiry_ms_by_ticker=expiry_map)
    tape_path = Path(data_dir) / "kalshi_shadow_tape.jsonl"
    tape_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    min_ts_sec = int(time.time())
    deadline = time.monotonic() + max(3.0, float(cfg.duration_sec))
    base = base_url.rstrip("/")

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        with tape_path.open("a", encoding="utf-8") as tape_fh:
            while time.monotonic() < deadline:
                loop_start = time.monotonic()
                now_ms = int(time.time() * 1000)

                async def _fetch_ticker(t: str) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], str | None]:
                    try:
                        ob_resp, raw_trades = await asyncio.gather(
                            client.get(f"{base}/markets/{t}/orderbook"),
                            fetch_public_trades_paginated(
                                client,
                                base,
                                t,
                                min_ts_sec=max(0, min_ts_sec - 2),
                                page_limit=200,
                                max_pages=5,
                            ),
                        )
                        ob_resp.raise_for_status()
                        return t, ob_resp.json() or {}, raw_trades, None
                    except Exception as exc:
                        return t, None, [], f"{t}: {exc}"

                results = await asyncio.gather(*(_fetch_ticker(t) for t in chosen_tickers))
                hit_rate_limit = False
                for t, ob_json, raw_trades, err in results:
                    if err:
                        if "429" in err:
                            hit_rate_limit = True
                        errors.append(err)
                        continue
                    # Strict chronological zero-lookahead order:
                    # 1. Process real trades that occurred BEFORE this book snapshot against resting quotes
                    parsed_trades = [pt for pt in (parse_public_trade(r) for r in raw_trades) if pt is not None]
                    parsed_trades.sort(key=lambda x: x.ts_ms)
                    for pt in parsed_trades:
                        if pt.trade_id not in sim.seen_trade_ids:
                            tape_fh.write(
                                json.dumps(
                                    {
                                        "kind": "trade",
                                        "ts_ms": pt.ts_ms,
                                        "ticker": pt.ticker,
                                        "trade": {
                                            "trade_id": pt.trade_id,
                                            "ticker": pt.ticker,
                                            "ts_ms": pt.ts_ms,
                                            "yes_price_dollars": f"{pt.yes_price_ticks / DOLLAR_TICKS:.4f}",
                                            "count": pt.count,
                                            "taker_book_side": pt.taker_book_side,
                                        },
                                    }
                                )
                                + "\n"
                            )
                            sim.on_public_trade(pt)
                    # 2. Apply the new book snapshot at `now_ms` and update quotes for the next interval
                    if ob_json is not None:
                        bk = parse_rest_orderbook(t, ob_json)
                        sim.on_book_snapshot(t, bk, now_ms=now_ms)
                        tape_fh.write(
                            json.dumps(
                                {
                                    "kind": "book",
                                    "ts_ms": now_ms,
                                    "ticker": t,
                                    "orderbook": ob_json,
                                }
                            )
                            + "\n"
                        )
                tape_fh.flush()
                min_ts_sec = int(time.time())
                elapsed = time.monotonic() - loop_start
                base_wait = max(float(cfg.poll_interval_sec), 1.5) if hit_rate_limit else float(cfg.poll_interval_sec)
                sleep_for = max(0.05, base_wait - elapsed)
                if time.monotonic() + sleep_for < deadline:
                    await asyncio.sleep(sleep_for)
                else:
                    break

    finished_at = datetime.now(timezone.utc)
    report = sim.build_report(
        started_at=started_at,
        finished_at=finished_at,
        base_url=base_url,
        mode="LIVE_PUBLIC_TAPE",
        tape_path=tape_path,
        errors=errors,
    )
    _write_json(Path(data_dir) / "kalshi_shadow_sim_state.json", report.to_dict())
    return report


def replay_kalshi_shadow_tape(
    tape_path: Path,
    *,
    config: KalshiShadowSimConfig | None = None,
    data_dir: Path | None = None,
) -> KalshiShadowSimReport:
    """Deterministically replay a recorded `kalshi_shadow_tape.jsonl` file offline."""
    cfg = config or KalshiShadowSimConfig()
    started_at = datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    tickers_seen: list[str] = []
    for line in Path(tape_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rows.append(obj)
        t = str(obj.get("ticker", "")).strip()
        if t and t not in tickers_seen:
            tickers_seen.append(t)

    sim = ShadowMmSimulator(tickers_seen, cfg)
    for row in rows:
        kind = row.get("kind")
        t = str(row.get("ticker", "")).strip()
        ts_ms = int(row.get("ts_ms") or 0)
        if kind == "book" and isinstance(row.get("orderbook"), Mapping):
            bk = parse_rest_orderbook(t, row["orderbook"])
            sim.on_book_snapshot(t, bk, now_ms=ts_ms)
        elif kind == "trade" and isinstance(row.get("trade"), Mapping):
            pt = parse_public_trade(row["trade"])
            if pt is not None:
                sim.on_public_trade(pt)

    finished_at = datetime.now(timezone.utc)
    report = sim.build_report(
        started_at=started_at,
        finished_at=finished_at,
        base_url="replay://offline",
        mode="REPLAY_TAPE",
        tape_path=Path(tape_path),
        errors=[],
    )
    if data_dir is not None:
        _write_json(Path(data_dir) / "kalshi_shadow_sim_state.json", report.to_dict())
    return report
