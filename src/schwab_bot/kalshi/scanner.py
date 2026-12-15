"""Read-only live public Kalshi v2 market discovery, L2 book loader, and fee-exact arb/MM scanner."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from schwab_bot.engine.ticks import DOLLAR_TICKS
from schwab_bot.kalshi.engine import (
    KALSHI_TAKER_FEE_RATE_BPS,
    KalshiL2Book,
    PassiveMarketMaker,
    PassiveMmConfig,
    kalshi_fee_ticks,
)
from schwab_bot.kalshi.ws_client import parse_kalshi_price_to_ticks

DEFAULT_KALSHI_PUBLIC_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
DEFAULT_KALSHI_DEMO_BASE_URL = "https://demo-api.kalshi.co/trade-api/v2"
# Strict traditional financial markets only (equity indices, energy/commodities, G10 FX, rates).
# Excludes sports betting and crypto by default.
DEFAULT_FINANCIAL_SERIES: tuple[str, ...] = (
    "KXINXU",
    "KXINX",
    "KXINXY",
    "KXNASDAQ100U",
    "KXNASDAQ100",
    "KXWTI",
    "KXEURUSD",
    "KXUSDJPY",
    "KXFED",
    "KXFEDDECISION",
)

TRADITIONAL_FINANCIAL_PREFIXES: tuple[str, ...] = (
    "KXINX",
    "KXNASDAQ100",
    "KXSPX",
    "KXNDX",
    "KXDOW",
    "KXRUT",
    "KXWTI",
    "KXGOLD",
    "KXSILVER",
    "KXNGAS",
    "KXEURUSD",
    "KXUSDJPY",
    "KXGBPUSD",
    "KXFED",
    "KXTNOTE",
    "KX5YRRATE",
    "KX10Y",
    "KXCPI",
    "KXGDP",
    "KXPCE",
    "KXNFP",
    "KXUNRATE",
)


def is_traditional_financial_ticker(ticker: str) -> bool:
    """Return True if a Kalshi ticker belongs to regulated traditional financial/macro markets."""
    up = str(ticker or "").strip().upper()
    return any(up.startswith(pref) for pref in TRADITIONAL_FINANCIAL_PREFIXES)


def is_exhaustive_numeric_partition(raw_markets: list[Mapping[str, Any]]) -> bool:
    """Return True only when markets form a contiguous (-inf, +inf) numeric bracket partition.

    Prevents false BUY_ALL_YES arbs on non-exhaustive named-candidate events (e.g. KXNEWPOPE)
    where an unlisted candidate can win and settle every listed YES contract to $0.00.
    """
    if len(raw_markets) < 2:
        return False
    has_less = False
    has_greater = False
    valid_types = {"less", "between", "greater"}
    for m in raw_markets:
        st = str(m.get("strike_type", "")).strip().lower()
        if st not in valid_types:
            return False
        if st == "less" and m.get("cap_strike") is not None:
            has_less = True
        elif st == "greater" and m.get("floor_strike") is not None:
            has_greater = True
    return has_less and has_greater


def _parse_iso_utc(raw_ts: Any) -> datetime | None:
    if not raw_ts:
        return None
    s = str(raw_ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _market_priority_key(m: Mapping[str, Any]) -> tuple[int, float, float]:
    """Rank near-the-money liquid markets first so L2 scans target active strikes."""
    try:
        yb = float(m.get("yes_bid_dollars") or 0.0)
        ya = float(m.get("yes_ask_dollars") or 0.0)
    except (TypeError, ValueError):
        yb, ya = 0.0, 0.0
    mid = (yb + ya) / 2.0 if (yb > 0.0 and ya > 0.0) else (yb or ya)
    in_sweet_spot = 1 if (0.12 <= mid <= 0.88) else 0
    dist_from_50 = abs(0.50 - mid) if mid > 0.0 else 1.0
    try:
        vol = float(m.get("volume_24h_fp") or m.get("volume_24h") or m.get("volume_fp") or m.get("volume") or 0.0)
    except (TypeError, ValueError):
        vol = 0.0
    return (in_sweet_spot, vol, -dist_from_50)


@dataclass(frozen=True)
class KalshiMmCandidate:
    """Live market scored for 0c passive market-making suitability."""

    ticker: str
    event_ticker: str
    title: str
    best_yes_bid_usd: float
    best_yes_ask_usd: float
    spread_cents: float
    top_bid_qty: int
    top_ask_qty: int
    proposed_yes_bid_usd: float | None
    proposed_no_bid_usd: float | None
    imbalance: float


@dataclass(frozen=True)
class KalshiBracketEventScan:
    """Fee-exact sum-to-$1.00 analysis for a mutually exclusive multi-bracket Kalshi event."""

    event_ticker: str
    title: str
    leg_count: int
    complete_ask_legs: int
    is_exhaustive: bool
    sum_yes_asks_usd: float | None
    sum_yes_bids_usd: float | None
    taker_fee_10_sets_usd: float | None
    underround_net_edge_10_sets_usd: float | None
    overround_net_edge_10_sets_usd: float | None
    min_ask_depth: int
    arb_signal: str


@dataclass(frozen=True)
class KalshiScanReport:
    """Output of a read-only live Kalshi public market & L2 order-book scan."""

    scanned_at_utc: str
    base_url: str
    events_scanned: int
    books_fetched: int
    mm_candidates: list[KalshiMmCandidate] = field(default_factory=list)
    bracket_events: list[KalshiBracketEventScan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_floor_levels(raw_levels: list[Any] | None) -> list[tuple[int, int]]:
    """Parse Kalshi [price, count] pairs conservatively flooring fractional contract counts."""
    out: list[tuple[int, int]] = []
    for item in raw_levels or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            px_ticks = parse_kalshi_price_to_ticks(item[0])
            qty = math.floor(float(item[1]))
        except (TypeError, ValueError):
            continue
        if qty > 0:
            out.append((px_ticks, qty))
    return out


def parse_rest_orderbook(ticker: str, payload: Mapping[str, Any]) -> KalshiL2Book:
    """Parse Kalshi v2 `GET /markets/{ticker}/orderbook` JSON into a deterministic KalshiL2Book."""
    book = KalshiL2Book(ticker)
    ob = payload.get("orderbook_fp") or payload.get("orderbook") or payload
    if isinstance(ob, Mapping):
        yes_raw = ob.get("yes_dollars") or ob.get("yes") or []
        no_raw = ob.get("no_dollars") or ob.get("no") or []
        book.apply_snapshot(_parse_floor_levels(yes_raw), _parse_floor_levels(no_raw), seq=1)
    return book


def evaluate_bracket_event_exact_fees(
    event_ticker: str,
    title: str,
    books: list[KalshiL2Book],
    *,
    is_exhaustive: bool = True,
    eval_sets: int = 10,
    taker_fee_rate_bps: int = KALSHI_TAKER_FEE_RATE_BPS,
) -> KalshiBracketEventScan:
    """Evaluate exact net-of-Kalshi-taker-fee underround and overround edges for an event.

    BUY_ALL_YES_ARB is only emitted when ``is_exhaustive=True`` (prevents non-exhaustive
    named-candidate traps). BUY_ALL_NO_ARB is valid on any mutually exclusive event.
    """
    n = len(books)
    ask_legs = [b.best_yes_ask() for b in books]
    bid_legs = [b.best_yes_bid() for b in books]
    complete_asks = sum(1 for a in ask_legs if a is not None)

    sum_yes_asks_usd: float | None = None
    taker_fee_usd: float | None = None
    under_net_usd: float | None = None
    min_ask_depth = 0
    arb_signal = "INCOMPLETE_BOOK"

    if n >= 2 and complete_asks == n:
        asks = [a for a in ask_legs if a is not None]
        sum_ask_ticks = sum(px for px, _ in asks)
        min_ask_depth = min(q for _, q in asks)
        sum_yes_asks_usd = round(sum_ask_ticks / DOLLAR_TICKS, 4)

        sets = max(1, int(eval_sets))
        total_taker_fee_ticks = sum(
            kalshi_fee_ticks(sets, px, taker_fee_rate_bps) for px, _ in asks
        )
        taker_fee_usd = round(total_taker_fee_ticks / DOLLAR_TICKS, 4)
        gross_under_ticks = (DOLLAR_TICKS - sum_ask_ticks) * sets
        under_net_ticks = gross_under_ticks - total_taker_fee_ticks
        under_net_usd = round(under_net_ticks / DOLLAR_TICKS, 4)
        if is_exhaustive and under_net_ticks > 0 and min_ask_depth > 0:
            arb_signal = "BUY_ALL_YES_ARB"
        elif not is_exhaustive and under_net_ticks > 0:
            arb_signal = "NON_EXHAUSTIVE_SKIPPED"
        else:
            arb_signal = "NONE"

    sum_yes_bids_usd: float | None = None
    over_net_usd: float | None = None
    if n >= 2 and all(b is not None for b in bid_legs):
        bids = [b for b in bid_legs if b is not None]
        sum_bid_ticks = sum(px for px, _ in bids)
        sum_yes_bids_usd = round(sum_bid_ticks / DOLLAR_TICKS, 4)
        no_asks = [DOLLAR_TICKS - px for px, _ in bids]
        sets = max(1, int(eval_sets))
        no_fee_ticks = sum(kalshi_fee_ticks(sets, no_px, taker_fee_rate_bps) for no_px in no_asks)
        guaranteed_payout = (n - 1) * DOLLAR_TICKS * sets
        over_net_ticks = guaranteed_payout - (sum(no_asks) * sets) - no_fee_ticks
        over_net_usd = round(over_net_ticks / DOLLAR_TICKS, 4)
        if over_net_ticks > 0 and arb_signal in ("NONE", "NON_EXHAUSTIVE_SKIPPED"):
            arb_signal = "BUY_ALL_NO_ARB"

    return KalshiBracketEventScan(
        event_ticker=event_ticker,
        title=title,
        leg_count=n,
        complete_ask_legs=complete_asks,
        is_exhaustive=is_exhaustive,
        sum_yes_asks_usd=sum_yes_asks_usd,
        sum_yes_bids_usd=sum_yes_bids_usd,
        taker_fee_10_sets_usd=taker_fee_usd,
        underround_net_edge_10_sets_usd=under_net_usd,
        overround_net_edge_10_sets_usd=over_net_usd,
        min_ask_depth=min_ask_depth,
        arb_signal=arb_signal,
    )


class KalshiPublicScanner:
    """Zero-credential read-only scanner for live Kalshi v2 events and L2 order books."""

    def __init__(
        self,
        base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
        *,
        timeout_sec: float = 10.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self._external_client = client

    def _client(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        return httpx.Client(timeout=self.timeout_sec, follow_redirects=True)

    def fetch_open_events(
        self,
        *,
        limit: int = 20,
        series_ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "status": "open",
            "with_nested_markets": "true",
            "limit": int(limit),
        }
        if series_ticker:
            params["series_ticker"] = series_ticker.strip().upper()
        client = self._client()
        try:
            resp = client.get(f"{self.base_url}/events", params=params)
            resp.raise_for_status()
            data = resp.json() or {}
            return list(data.get("events") or [])
        finally:
            if self._external_client is None:
                client.close()

    def fetch_orderbook(self, ticker: str, *, client: httpx.Client | None = None) -> KalshiL2Book:
        c = client or self._client()
        try:
            resp = c.get(f"{self.base_url}/markets/{ticker}/orderbook")
            resp.raise_for_status()
            return parse_rest_orderbook(ticker, resp.json() or {})
        finally:
            if client is None and self._external_client is None:
                c.close()

    def scan_live(
        self,
        *,
        max_events: int = 12,
        max_markets_per_event: int = 10,
        series_ticker: str | None = None,
        series_list: tuple[str, ...] | None = None,
        max_days_to_expiry: float | None = 14.0,
        min_mm_spread_ticks: int = 200,
        max_mm_spread_ticks: int = 1_500,
        min_top_depth: int = 5,
        request_delay_sec: float = 0.05,
    ) -> KalshiScanReport:
        """Scan open public Kalshi events and L2 order books (100% read-only)."""
        now_utc = datetime.now(timezone.utc)
        events: list[dict[str, Any]] = []
        if series_list:
            per_series = max(1, max_events // max(1, len(series_list)))
            for s in series_list:
                try:
                    events.extend(self.fetch_open_events(limit=per_series, series_ticker=s))
                except Exception:
                    continue
        else:
            events = self.fetch_open_events(limit=max_events, series_ticker=series_ticker)
        mm_cfg = PassiveMmConfig(min_spread_ticks=min_mm_spread_ticks)

        mm_candidates: list[KalshiMmCandidate] = []
        bracket_events: list[KalshiBracketEventScan] = []
        books_fetched = 0

        client = self._client()
        try:
            for ev in events:
                ev_ticker = str(ev.get("event_ticker", ""))
                ev_title = str(ev.get("title", ev_ticker))
                mutually_exclusive = bool(ev.get("mutually_exclusive", False))
                all_active = [
                    m
                    for m in (ev.get("markets") or [])
                    if str(m.get("status", "active")).lower() in ("active", "open")
                ]
                if not all_active:
                    continue

                if max_days_to_expiry is not None:
                    filtered_active = []
                    for m in all_active:
                        close_dt = _parse_iso_utc(m.get("close_time") or m.get("expiration_time"))
                        if close_dt is None:
                            filtered_active.append(m)
                            continue
                        days_rem = (close_dt - now_utc).total_seconds() / 86400.0
                        if 0.0 <= days_rem <= float(max_days_to_expiry):
                            filtered_active.append(m)
                    if not filtered_active:
                        continue
                    raw_markets = filtered_active
                else:
                    raw_markets = all_active

                exhaustive = is_exhaustive_numeric_partition(all_active)
                ev_books: list[KalshiL2Book] = []
                ranked_markets = sorted(raw_markets, key=_market_priority_key, reverse=True)
                target_markets = ranked_markets[:max_markets_per_event]
                for mkt in target_markets:
                    ticker = str(mkt.get("ticker", "")).strip()
                    if not ticker:
                        continue
                    try:
                        book = self.fetch_orderbook(ticker, client=client)
                        books_fetched += 1
                    except Exception:
                        continue
                    ev_books.append(book)
                    if request_delay_sec > 0.0:
                        time.sleep(request_delay_sec)

                    bid = book.best_yes_bid()
                    ask = book.best_yes_ask()
                    spread = book.yes_spread_ticks()
                    if (
                        bid is not None
                        and ask is not None
                        and spread is not None
                        and min_mm_spread_ticks <= spread <= max_mm_spread_ticks
                        and bid[1] >= min_top_depth
                        and ask[1] >= min_top_depth
                    ):
                        mm = PassiveMarketMaker(mm_cfg)
                        act = mm.on_book_update(book, net_yes_inventory=0, now_ms=1_000)
                        mm_candidates.append(
                            KalshiMmCandidate(
                                ticker=ticker,
                                event_ticker=ev_ticker,
                                title=str(mkt.get("title", ev_title))[:80],
                                best_yes_bid_usd=round(bid[0] / DOLLAR_TICKS, 4),
                                best_yes_ask_usd=round(ask[0] / DOLLAR_TICKS, 4),
                                spread_cents=round(spread / 100.0, 2),
                                top_bid_qty=bid[1],
                                top_ask_qty=ask[1],
                                proposed_yes_bid_usd=(
                                    round(act.yes_bid_ticks / DOLLAR_TICKS, 4)
                                    if act.action == "QUOTE" and act.yes_bid_ticks is not None
                                    else None
                                ),
                                proposed_no_bid_usd=(
                                    round(act.no_bid_ticks / DOLLAR_TICKS, 4)
                                    if act.action == "QUOTE" and act.no_bid_ticks is not None
                                    else None
                                ),
                                imbalance=round(book.imbalance(levels=3), 3),
                            )
                        )

                # Evaluate mutually exclusive bracket events when we fetched every active leg
                if mutually_exclusive and len(ev_books) >= 2 and len(ev_books) == len(all_active):
                    bracket_events.append(
                        evaluate_bracket_event_exact_fees(
                            ev_ticker,
                            ev_title[:80],
                            ev_books,
                            is_exhaustive=exhaustive,
                        )
                    )
        finally:
            if self._external_client is None:
                client.close()

        mm_candidates.sort(key=lambda c: (c.spread_cents, min(c.top_bid_qty, c.top_ask_qty)), reverse=True)
        bracket_events.sort(
            key=lambda b: b.underround_net_edge_10_sets_usd
            if b.underround_net_edge_10_sets_usd is not None
            else -999.0,
            reverse=True,
        )

        return KalshiScanReport(
            scanned_at_utc=now_utc.isoformat(),
            base_url=self.base_url,
            events_scanned=len(events),
            books_fetched=books_fetched,
            mm_candidates=mm_candidates,
            bracket_events=bracket_events,
        )
