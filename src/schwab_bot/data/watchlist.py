"""Automated daily universe scanner and SQLite-backed editable watchlist."""

from __future__ import annotations

import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from polygon import RESTClient
from polygon.exceptions import BadResponse
from pydantic import BaseModel

from schwab_bot.config import BotConfig, commission_for_venue
from schwab_bot.engine.ledger import UsMarketCalendar

logger = logging.getLogger(__name__)
_ET_TZ = ZoneInfo("America/New_York")

PRIMARY_MIN_VOLUME = 500_000
PENNY_MIN_VOLUME = 500_000
PENNY_MIN_RVOL = 2.0
PENNY_MAX_SPREAD_PCT = 0.03

_TAPE_TO_VENUE = {
    1: "NYSE",
    2: "ARCA",
    3: "NASDAQ",
}

_EXCHANGE_TO_VENUE: dict[str, str] = {
    "XNAS": "NASDAQ",
    "XNYS": "NYSE",
    "ARCX": "ARCA",
    "XASE": "AMEX",
    "BATS": "BATS",
    "BZX": "BATS",
    "IEXG": "IEX",
    "MEMX": "MEMX",
    "EDGX": "EDGX",
    "EDGA": "EDGA",
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "ARCA": "ARCA",
    "AMEX": "AMEX",
    "IEX": "IEX",
    "TXSE": "TXSE",
}

# 5-letter Nasdaq/OTC fifth-letter suffixes for foreign ordinaries ($50 Schwab fee),
# OTC ADRs, bankruptcies, warrants, rights, and units.
RESTRICTED_5CHAR_SUFFIXES: frozenset[str] = frozenset({"F", "Y", "Q", "W", "R", "U"})
_RESTRICTED_SYMBOL_DELIMITERS: frozenset[str] = frozenset({".", "-", "+", "/"})


def is_restricted_symbol(symbol: str) -> bool:
    """Return True if symbol contains non-alpha warrant/unit delimiters (., -, +, /) or 5-letter F/Y/Q/W/R/U suffix."""
    clean = (symbol or "").strip().upper()
    if not clean:
        return True
    if any(ch in _RESTRICTED_SYMBOL_DELIMITERS for ch in clean):
        return True
    return len(clean) == 5 and clean.isalpha() and clean[-1] in RESTRICTED_5CHAR_SUFFIXES


def _resolve_grouped_daily_venue(agg: object) -> str:
    """Resolve venue strictly from verified exchange/tape metadata; never fabricate NASDAQ."""
    if getattr(agg, "otc", False):
        return "OTC"
    for attr in ("primary_exchange", "exchange", "venue"):
        raw_ex = getattr(agg, attr, None)
        if raw_ex:
            mapped = _EXCHANGE_TO_VENUE.get(str(raw_ex).strip().upper())
            if mapped:
                return mapped
    tape = getattr(agg, "tape", None)
    if tape in _TAPE_TO_VENUE:
        return _TAPE_TO_VENUE[tape]
    return "UNKNOWN"


class ScannerCandidate(BaseModel):
    """Normalized candidate emitted by the daily pre-market/intraday scanner."""

    symbol: str
    venue: str
    price: float
    volume: int
    rvol: float
    spread_pct: float
    tier: Literal["PRIMARY_6_8", "PENNY_UNDER_6"]
    commission: float
    prev_volume: int | None = None
    daily_range_pct: float | None = None


class WatchlistEntry(BaseModel):
    """Persisted watchlist entry combining scanner output and manual overrides."""

    symbol: str
    venue: str
    source: Literal["SCANNER", "MANUAL"]
    pinned: bool
    blacklisted: bool
    last_price: float


class WatchlistStore:
    """SQLite-persisted watchlist supporting pin, manual add, remove, and blacklist."""

    def __init__(self, db_path: Path, max_active: int = 50) -> None:
        if max_active < 1:
            raise ValueError("max_active must be >= 1")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_active = max_active
        self._init_schema()

    def _connect(self) -> closing[sqlite3.Connection]:
        return closing(sqlite3.connect(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS watchlist (
                        symbol TEXT PRIMARY KEY,
                        venue TEXT NOT NULL,
                        source TEXT NOT NULL,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        blacklisted INTEGER NOT NULL DEFAULT 0,
                        last_price REAL NOT NULL,
                        sort_order INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )

    @staticmethod
    def _norm_symbol(symbol: str) -> str:
        clean = symbol.strip().upper()
        if not clean:
            raise ValueError("symbol cannot be empty")
        return clean

    @staticmethod
    def _norm_venue(venue: str | None) -> str:
        clean = (venue or "").strip().upper()
        return clean or "UNKNOWN"

    def apply_scan(self, candidates: list[ScannerCandidate]) -> list[WatchlistEntry]:
        """Merge latest scanner candidates while preserving pinned/manual/blacklisted rules."""
        with self._connect() as conn:
            with conn:
                conn.execute(
                    "DELETE FROM watchlist WHERE source = 'SCANNER' AND pinned = 0 AND blacklisted = 0"
                )
                blacklisted = {
                    row[0]
                    for row in conn.execute(
                        "SELECT symbol FROM watchlist WHERE blacklisted = 1"
                    ).fetchall()
                }
                for idx, cand in enumerate(candidates):
                    sym = self._norm_symbol(cand.symbol)
                    if sym in blacklisted:
                        continue
                    venue = self._norm_venue(cand.venue)
                    conn.execute(
                        """
                        INSERT INTO watchlist (
                            symbol, venue, source, pinned, blacklisted, last_price, sort_order
                        )
                        VALUES (?, ?, 'SCANNER', 0, 0, ?, ?)
                        ON CONFLICT(symbol) DO UPDATE SET
                            venue = excluded.venue,
                            last_price = excluded.last_price,
                            sort_order = excluded.sort_order
                        """,
                        (sym, venue, float(cand.price), idx),
                    )
        return self.active_symbols()

    def pin(self, symbol: str) -> None:
        """Pin an existing watchlist symbol so it stays at the top across scans."""
        sym = self._norm_symbol(symbol)
        with self._connect() as conn:
            with conn:
                conn.execute(
                    "UPDATE watchlist SET pinned = 1, blacklisted = 0 WHERE symbol = ?",
                    (sym,),
                )

    def add_manual(self, symbol: str, venue: str, price: float) -> None:
        """Add or update a manual watchlist entry and clear any prior blacklist."""
        sym = self._norm_symbol(symbol)
        norm_venue = self._norm_venue(venue)
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO watchlist (
                        symbol, venue, source, pinned, blacklisted, last_price, sort_order
                    )
                    VALUES (?, ?, 'MANUAL', 0, 0, ?, 0)
                    ON CONFLICT(symbol) DO UPDATE SET
                        venue = excluded.venue,
                        source = 'MANUAL',
                        blacklisted = 0,
                        last_price = excluded.last_price
                    """,
                    (sym, norm_venue, float(price)),
                )

    def remove(self, symbol: str) -> None:
        """Delete a symbol from the watchlist store."""
        sym = self._norm_symbol(symbol)
        with self._connect() as conn:
            with conn:
                conn.execute("DELETE FROM watchlist WHERE symbol = ?", (sym,))

    def blacklist(self, symbol: str) -> None:
        """Mark a symbol as blacklisted so scanner updates ignore it."""
        sym = self._norm_symbol(symbol)
        with self._connect() as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO watchlist (
                        symbol, venue, source, pinned, blacklisted, last_price, sort_order
                    )
                    VALUES (?, 'UNKNOWN', 'MANUAL', 0, 1, 0.0, 0)
                    ON CONFLICT(symbol) DO UPDATE SET
                        pinned = 0,
                        blacklisted = 1
                    """,
                    (sym,),
                )

    def active_symbols(self) -> list[WatchlistEntry]:
        """Return active (non-blacklisted) entries with pinned first, capped at max_active."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT symbol, venue, source, pinned, blacklisted, last_price
                FROM watchlist
                WHERE blacklisted = 0
                ORDER BY
                    pinned DESC,
                    CASE WHEN source = 'MANUAL' THEN 0 ELSE 1 END ASC,
                    sort_order ASC,
                    symbol ASC
                LIMIT ?
                """,
                (self.max_active,),
            ).fetchall()
        return [
            WatchlistEntry(
                symbol=row[0],
                venue=row[1],
                source=row[2],
                pinned=bool(row[3]),
                blacklisted=bool(row[4]),
                last_price=float(row[5]),
            )
            for row in rows
        ]


def _extract_spread_pct(item: dict) -> float | None:
    bid = item.get("bid")
    ask = item.get("ask")
    if bid is not None and ask is not None:
        bid_f = float(bid)
        ask_f = float(ask)
        if bid_f <= 0.0 or ask_f <= 0.0 or ask_f < bid_f:
            return None
        return (ask_f - bid_f) / ask_f
    if item.get("spread_pct") is not None:
        spread = float(item["spread_pct"])
        return spread if spread >= 0.0 else None
    return None


def _extract_daily_range_pct(item: dict, price: float) -> float | None:
    if item.get("daily_range_pct") is not None:
        rng = float(item["daily_range_pct"])
        return rng if rng >= 0.0 else None
    high = item.get("high")
    low = item.get("low")
    if high is not None and low is not None and price > 0.0:
        high_f = float(high)
        low_f = float(low)
        if high_f > 0.0 and low_f > 0.0 and high_f >= low_f:
            return (high_f - low_f) / price
    return None


def _recent_us_trading_days(count: int = 4) -> list[date]:
    cal = UsMarketCalendar()
    cursor = datetime.now(_ET_TZ).date() - timedelta(days=1)
    days: list[date] = []
    for _ in range(21):
        if cal.is_trading_day(cursor):
            days.append(cursor)
            if len(days) >= count:
                break
        cursor -= timedelta(days=1)
    return days


def _fetch_polygon_grouped_daily(client: RESTClient) -> list[dict]:
    """Free-tier Polygon fallback using national-exchange grouped daily aggs."""
    trading_days = _recent_us_trading_days(count=5)
    latest_rows: list = []
    latest_idx = -1
    for idx, day in enumerate(trading_days):
        rows = list(
            client.get_grouped_daily_aggs(date=day.isoformat(), include_otc=False) or []
        )
        if rows:
            latest_rows = rows
            latest_idx = idx
            break
    if not latest_rows:
        return []

    prev_vol_by_ticker: dict[str, float] = {}
    prev_range_by_ticker: dict[str, float] = {}
    has_prev_day = False
    if latest_idx + 1 < len(trading_days):
        prev_day = trading_days[latest_idx + 1]
        prev_rows = list(
            client.get_grouped_daily_aggs(date=prev_day.isoformat(), include_otc=False)
            or []
        )
        has_prev_day = bool(prev_rows)
        for agg in prev_rows:
            sym = str(getattr(agg, "ticker", "") or "").strip().upper()
            vol = float(getattr(agg, "volume", 0) or 0.0)
            if sym and vol > 0.0:
                prev_vol_by_ticker[sym] = vol
            p_close = float(getattr(agg, "close", 0.0) or 0.0)
            p_high = getattr(agg, "high", None)
            p_low = getattr(agg, "low", None)
            if sym and p_close > 0.0 and p_high is not None and p_low is not None:
                p_high_f = float(p_high)
                p_low_f = float(p_low)
                if p_high_f >= p_low_f > 0.0:
                    prev_range_by_ticker[sym] = (p_high_f - p_low_f) / p_close

    results: list[dict] = []
    for agg in latest_rows:
        symbol = str(getattr(agg, "ticker", "") or "").strip().upper()
        if not symbol or not symbol.isalpha() or len(symbol) > 5 or is_restricted_symbol(symbol):
            continue
        if getattr(agg, "otc", False):
            continue
        price = float(getattr(agg, "close", 0.0) or 0.0)
        if price <= 0.0:
            continue
        volume = int(getattr(agg, "volume", 0) or 0)
        prev_vol = prev_vol_by_ticker.get(symbol, 0.0)
        rvol = (volume / prev_vol) if prev_vol > 0.0 else 1.0
        spread_pct = (0.01 / price) if price >= 1.0 else max(0.0001, price * 0.005) / price

        raw_high = getattr(agg, "high", None)
        raw_low = getattr(agg, "low", None)
        today_range: float | None = None
        if raw_high is not None and raw_low is not None:
            high_f = float(raw_high)
            low_f = float(raw_low)
            if high_f >= low_f > 0.0:
                today_range = (high_f - low_f) / price
        prev_range = prev_range_by_ticker.get(symbol)
        if today_range is not None and prev_range is not None:
            daily_range_pct: float | None = (today_range + prev_range) * 0.5
        else:
            daily_range_pct = today_range

        results.append(
            {
                "symbol": symbol,
                "venue": _resolve_grouped_daily_venue(agg),
                "price": price,
                "volume": volume,
                "prev_volume": int(prev_vol) if has_prev_day else None,
                "rvol": float(rvol),
                "spread_pct": float(spread_pct),
                "daily_range_pct": daily_range_pct,
            }
        )
    return results


def _fetch_polygon_snapshots() -> list[dict]:
    api_key = os.environ.get("POLYGON_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "POLYGON_API_KEY is not set and no snapshot_provider was supplied"
        )
    client = RESTClient(api_key=api_key)
    try:
        snapshots = client.get_snapshot_all("stocks", include_otc=True)
    except BadResponse as exc:
        logger.warning(
            "Polygon snapshot endpoint unavailable (%s); falling back to grouped daily aggs",
            exc,
        )
        return _fetch_polygon_grouped_daily(client)
    results: list[dict] = []
    for snap in snapshots:
        symbol = getattr(snap, "ticker", None)
        if not symbol:
            continue
        day = getattr(snap, "day", None)
        prev_day = getattr(snap, "prev_day", None)
        last_trade = getattr(snap, "last_trade", None)
        last_quote = getattr(snap, "last_quote", None)
        minute = getattr(snap, "min", None)

        price = (
            getattr(last_trade, "price", None)
            or getattr(day, "close", None)
            or getattr(minute, "close", None)
            or 0.0
        )
        volume = int(getattr(day, "volume", None) or 0)
        raw_prev_volume = getattr(prev_day, "volume", None)
        prev_volume = float(raw_prev_volume or 0.0)
        rvol = (volume / prev_volume) if prev_volume > 0.0 else 1.0
        day_high = getattr(day, "high", None)
        day_low = getattr(day, "low", None)
        raw_bid = getattr(last_quote, "bid_price", None)
        raw_ask = getattr(last_quote, "ask_price", None)
        bid = float(raw_bid) if raw_bid is not None and float(raw_bid) > 0.0 else None
        ask = float(raw_ask) if raw_ask is not None and float(raw_ask) > 0.0 else None
        if getattr(snap, "otc", False) or getattr(day, "otc", False):
            venue = "OTC"
        else:
            tape = getattr(last_trade, "tape", None) or getattr(last_quote, "tape", None)
            venue = _TAPE_TO_VENUE.get(tape, "UNKNOWN")

        results.append(
            {
                "symbol": symbol,
                "venue": venue,
                "price": float(price),
                "high": float(day_high) if day_high is not None and float(day_high) > 0.0 else None,
                "low": float(day_low) if day_low is not None and float(day_low) > 0.0 else None,
                "volume": volume,
                "prev_volume": int(prev_volume) if raw_prev_volume is not None else None,
                "rvol": float(rvol),
                "bid": bid,
                "ask": ask,
            }
        )
    return results


class DailyScanner:
    """Scans universe snapshots into primary ($6-$8) and opportunistic (<$6) candidates."""

    def __init__(
        self,
        config: BotConfig,
        snapshot_provider: Callable[[], list[dict]] | None = None,
    ) -> None:
        self.config = config
        self._snapshot_provider = snapshot_provider

    def scan(self) -> list[ScannerCandidate]:
        """Fetch raw snapshots, enforce price/liquidity/spread filters, and rank."""
        raw_items = (
            self._snapshot_provider()
            if self._snapshot_provider is not None
            else _fetch_polygon_snapshots()
        )
        candidates: list[ScannerCandidate] = []
        for item in raw_items:
            symbol = str(item.get("symbol") or "").strip().upper()
            if not symbol or is_restricted_symbol(symbol):
                continue
            price = float(item.get("price") or 0.0)
            if price <= 0.0 or price >= self.config.max_price:
                continue

            volume = int(item.get("volume") or 0)
            raw_prev_vol = item.get("prev_volume")
            prev_volume = int(raw_prev_vol) if raw_prev_vol is not None else None
            rvol = float(item.get("rvol") or 1.0)
            spread_pct = _extract_spread_pct(item)
            if spread_pct is None:
                continue
            daily_range_pct = _extract_daily_range_pct(item, price)

            if prev_volume is not None and prev_volume < self.config.scanner_min_prev_volume:
                continue
            if (
                daily_range_pct is not None
                and daily_range_pct < self.config.scanner_min_daily_range_pct
            ):
                continue

            min_vol = max(PRIMARY_MIN_VOLUME, self.config.scanner_min_volume)
            max_primary_spread = min(
                self.config.max_spread_pct, self.config.scanner_max_spread_pct
            )
            if price >= self.config.primary_min_price:
                if volume < min_vol or spread_pct > max_primary_spread:
                    continue
                tier: Literal["PRIMARY_6_8", "PENNY_UNDER_6"] = "PRIMARY_6_8"
            else:
                if (
                    volume < max(PENNY_MIN_VOLUME, self.config.scanner_min_volume)
                    or rvol < PENNY_MIN_RVOL
                    or spread_pct > PENNY_MAX_SPREAD_PCT
                ):
                    continue
                tier = "PENNY_UNDER_6"

            venue = str(item.get("venue") or "UNKNOWN").strip().upper() or "UNKNOWN"
            candidates.append(
                ScannerCandidate(
                    symbol=symbol,
                    venue=venue,
                    price=price,
                    volume=volume,
                    rvol=rvol,
                    spread_pct=spread_pct,
                    tier=tier,
                    commission=commission_for_venue(venue),
                    prev_volume=prev_volume,
                    daily_range_pct=daily_range_pct,
                )
            )

        candidates.sort(
            key=lambda c: (0 if c.tier == "PRIMARY_6_8" else 1, -c.rvol, -c.volume, c.symbol)
        )
        return candidates
