"""Parquet-cached daily OHLCV loader & incremental refresh for the ETF swing universe."""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import pandas as pd

from schwab_bot.engine.etf_swing import DEFAULT_CASH_ETF, DEFAULT_ETF_UNIVERSE, DailyBar

logger = logging.getLogger(__name__)

EtfRefreshSource = Literal["cache", "auto", "polygon", "stooq"]

_STOOQ_URL_TEMPLATE = "https://stooq.com/q/d/l/?s={sym}.us&i=d"


def _normalize_bars(bars: list[DailyBar]) -> list[DailyBar]:
    """Deduplicate by trade_date (keeping newest) and sort chronologically."""
    by_date: dict[date, DailyBar] = {}
    for bar in bars:
        if bar.close > 0.0 and bar.high >= bar.low and bar.high > 0.0 and bar.low > 0.0:
            by_date[bar.trade_date] = bar
    return [by_date[d] for d in sorted(by_date)]


def _bars_to_dataframe(bars: list[DailyBar]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": [b.trade_date for b in bars],
            "open": [float(b.open) for b in bars],
            "high": [float(b.high) for b in bars],
            "low": [float(b.low) for b in bars],
            "close": [float(b.close) for b in bars],
            "volume": [float(b.volume) for b in bars],
        }
    )


def _dataframe_to_bars(df: pd.DataFrame) -> list[DailyBar]:
    if df.empty:
        return []
    bars: list[DailyBar] = []
    for r in df.itertuples(index=False):
        raw_date = getattr(r, "date", None)
        if raw_date is None:
            continue
        td = raw_date if isinstance(raw_date, date) and not isinstance(raw_date, datetime) else pd.Timestamp(raw_date).date()
        bars.append(
            DailyBar(
                trade_date=td,
                open=float(r.open),
                high=float(r.high),
                low=float(r.low),
                close=float(r.close),
                volume=float(getattr(r, "volume", 0.0) or 0.0),
            )
        )
    return _normalize_bars(bars)


def parse_stooq_daily_csv(csv_text: str) -> list[DailyBar]:
    """Parse Stooq daily OHLCV CSV text into chronologically sorted DailyBar records."""
    bars: list[DailyBar] = []
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    for row in reader:
        raw_date = (row.get("Date") or "").strip()
        if not raw_date or raw_date.lower() == "no data":
            continue
        try:
            td = date.fromisoformat(raw_date)
            o = float(row["Open"])
            h = float(row["High"])
            l_px = float(row["Low"])
            c = float(row["Close"])
            vol = float(row.get("Volume") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if c <= 0.0 or h < l_px:
            continue
        bars.append(DailyBar(trade_date=td, open=o, high=h, low=l_px, close=c, volume=vol))
    return _normalize_bars(bars)


def _fetch_stooq_bars(symbol: str, timeout_sec: float = 15.0) -> list[DailyBar]:
    url = _STOOQ_URL_TEMPLATE.format(sym=symbol.strip().lower())
    resp = httpx.get(url, timeout=timeout_sec, follow_redirects=True)
    resp.raise_for_status()
    return parse_stooq_daily_csv(resp.text)


def _fetch_polygon_daily_bars(
    symbol: str,
    start: date,
    end: date,
    api_key: str,
) -> list[DailyBar]:
    from polygon import RESTClient

    client = RESTClient(api_key=api_key)
    aggs = client.list_aggs(
        ticker=symbol.strip().upper(),
        multiplier=1,
        timespan="day",
        from_=start.isoformat(),
        to=end.isoformat(),
        adjusted=True,
        sort="asc",
        limit=50000,
    )
    bars: list[DailyBar] = []
    for item in aggs:
        ts_ms = getattr(item, "timestamp", None)
        if ts_ms is None:
            continue
        td = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc).date()
        o = float(getattr(item, "open", 0.0) or 0.0)
        h = float(getattr(item, "high", 0.0) or 0.0)
        l_px = float(getattr(item, "low", 0.0) or 0.0)
        c = float(getattr(item, "close", 0.0) or 0.0)
        vol = float(getattr(item, "volume", 0.0) or 0.0)
        if c > 0.0 and h >= l_px:
            bars.append(DailyBar(trade_date=td, open=o, high=h, low=l_px, close=c, volume=vol))
    return _normalize_bars(bars)


class EtfDailyDataLoader:
    """Loads cached ETF daily Parquet histories and incrementally refreshes new sessions."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        stooq_fetcher: Callable[[str], list[DailyBar]] | None = None,
        polygon_fetcher: Callable[[str, date, date, str], list[DailyBar]] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._stooq_fetcher = stooq_fetcher or _fetch_stooq_bars
        self._polygon_fetcher = polygon_fetcher or _fetch_polygon_daily_bars

    def _find_cache_file(self, symbol: str) -> Path | None:
        sym = symbol.strip().upper()
        matches = sorted(self.cache_dir.glob(f"{sym}_*.parquet"))
        return matches[-1] if matches else None

    def _write_cache_file(self, path: Path, bars: list[DailyBar]) -> None:
        tmp = path.with_suffix(".parquet.tmp")
        _bars_to_dataframe(bars).to_parquet(tmp, index=False)
        tmp.replace(path)

    def load_symbol(
        self,
        symbol: str,
        *,
        refresh: bool = False,
        source: EtfRefreshSource = "cache",
        as_of: date | None = None,
    ) -> list[DailyBar]:
        """Load cached daily bars for ``symbol``, optionally refreshing through ``as_of``."""
        sym = symbol.strip().upper()
        end_date = as_of or date.today()
        existing_path = self._find_cache_file(sym)
        cached_bars: list[DailyBar] = []
        if existing_path is not None and existing_path.exists():
            cached_bars = _dataframe_to_bars(pd.read_parquet(existing_path))

        effective_source: Literal["cache", "polygon", "stooq"]
        if not refresh or source == "cache":
            effective_source = "cache"
        elif source == "auto":
            effective_source = "polygon" if os.environ.get("POLYGON_API_KEY", "").strip() else "stooq"
        else:
            effective_source = source

        if effective_source == "cache":
            return cached_bars

        last_cached = cached_bars[-1].trade_date if cached_bars else None
        if last_cached is not None and last_cached >= end_date:
            return cached_bars

        fetch_start = (last_cached + timedelta(days=1)) if last_cached is not None else (end_date - timedelta(days=365 * 2))
        fetched: list[DailyBar] = []
        try:
            if effective_source == "polygon":
                api_key = os.environ.get("POLYGON_API_KEY", "").strip()
                if not api_key:
                    raise RuntimeError("POLYGON_API_KEY is not configured")
                fetched = self._polygon_fetcher(sym, fetch_start, end_date, api_key)
            elif effective_source == "stooq":
                all_stooq = self._stooq_fetcher(sym)
                fetched = [b for b in all_stooq if fetch_start <= b.trade_date <= end_date]
        except Exception as exc:
            logger.warning("ETF daily refresh failed for %s (%s): %s; using cached history", sym, effective_source, exc)
            return cached_bars

        if not fetched:
            return cached_bars

        merged = _normalize_bars(cached_bars + fetched)
        target_path = existing_path or (self.cache_dir / f"{sym}_daily.parquet")
        self._write_cache_file(target_path, merged)
        return merged

    def load_universe(
        self,
        symbols: tuple[str, ...] = DEFAULT_ETF_UNIVERSE,
        *,
        refresh: bool = False,
        source: EtfRefreshSource = "cache",
        as_of: date | None = None,
    ) -> dict[str, list[DailyBar]]:
        """Load daily bar series for all available symbols in ``symbols``."""
        frames: dict[str, list[DailyBar]] = {}
        for sym in symbols:
            bars = self.load_symbol(sym, refresh=refresh, source=source, as_of=as_of)
            if bars:
                frames[sym.strip().upper()] = bars
        return frames

    def resolve_cash_etf_price(
        self,
        cash_symbol: str = DEFAULT_CASH_ETF,
        *,
        refresh: bool = False,
        source: EtfRefreshSource = "cache",
        as_of: date | None = None,
        fallback: float = 100.0,
    ) -> float:
        """Resolve latest close price for the Treasury cash-park ETF (e.g. SGOV)."""
        bars = self.load_symbol(cash_symbol, refresh=refresh, source=source, as_of=as_of)
        if bars:
            return float(bars[-1].close)
        return float(fallback)

    @staticmethod
    def overlay_live_quote_bar(
        bars: list[DailyBar],
        trade_date: date,
        quote_price: float,
        *,
        day_open: float | None = None,
        day_high: float | None = None,
        day_low: float | None = None,
    ) -> list[DailyBar]:
        """Append or update ``trade_date`` using a live EOD quote (e.g. at 15:50 ET)."""
        if quote_price <= 0.0:
            return bars
        o = float(day_open) if day_open and day_open > 0.0 else float(quote_price)
        h = max(o, float(quote_price), float(day_high) if day_high and day_high > 0.0 else float(quote_price))
        l_px = min(o, float(quote_price), float(day_low) if day_low and day_low > 0.0 else float(quote_price))
        live_bar = DailyBar(
            trade_date=trade_date,
            open=o,
            high=h,
            low=l_px,
            close=float(quote_price),
            volume=0.0,
        )
        return _normalize_bars(list(bars) + [live_bar])
