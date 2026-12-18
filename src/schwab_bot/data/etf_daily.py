"""Parquet-cached daily OHLCV loader & incremental refresh for the ETF swing universe."""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from schwab_bot.engine.etf_swing import DEFAULT_CASH_ETF, DEFAULT_ETF_UNIVERSE, DailyBar
from schwab_bot.engine.ledger import UsMarketCalendar

logger = logging.getLogger(__name__)

EtfRefreshSource = Literal["cache", "auto", "yahoo", "polygon", "stooq"]

_ET_TZ = ZoneInfo("America/New_York")
_STOOQ_URL_TEMPLATE = "https://stooq.com/q/d/l/?s={sym}.us&i=d"
_YAHOO_CHART_URL_TEMPLATE = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"


def _latest_finalized_eod_date(now_et: datetime) -> date:
    """Return the latest date whose official consolidated NYSE close is finalized.

    Prevents intraday partial bars fetched at 15:50 ET (or 12:50 ET on half-days)
    from being permanently written into the official daily Parquet cache before
    consolidated prints settle (16:30 ET regular / 13:30 ET early close).
    """
    cal = UsMarketCalendar()
    today = now_et.date()
    if not cal.is_trading_day(today):
        return today
    cutoff = time(13, 30) if cal.is_early_close(today) else time(16, 30)
    if now_et.time() >= cutoff:
        return today
    return today - timedelta(days=1)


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
            raw_date = getattr(r, "trade_date", None)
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


def parse_yahoo_chart_json(payload: dict[str, Any]) -> list[DailyBar]:
    """Parse Yahoo Finance v8 chart JSON into adjusted chronologically sorted DailyBar records."""
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return []
    res = results[0] or {}
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0] or {}
    adj_list = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    vols = quotes.get("volume") or []

    bars: list[DailyBar] = []
    for idx, ts in enumerate(timestamps):
        if ts is None:
            continue
        try:
            o = opens[idx]
            h = highs[idx]
            l_px = lows[idx]
            c = closes[idx]
            if o is None or h is None or l_px is None or c is None:
                continue
            o_f, h_f, l_f, c_f = float(o), float(h), float(l_px), float(c)
            if c_f <= 0.0 or h_f < l_f:
                continue
            adj = adj_list[idx] if idx < len(adj_list) else None
            if adj is not None and float(adj) > 0.0 and c_f > 0.0:
                ratio = float(adj) / c_f
                o_f, h_f, l_f, c_f = o_f * ratio, h_f * ratio, l_f * ratio, float(adj)
            vol = float(vols[idx] or 0.0) if idx < len(vols) else 0.0
            td = datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(_ET_TZ).date()
        except (IndexError, TypeError, ValueError):
            continue
        bars.append(DailyBar(trade_date=td, open=o_f, high=h_f, low=l_f, close=c_f, volume=vol))
    return _normalize_bars(bars)


def _fetch_yahoo_daily_bars(
    symbol: str,
    start: date,
    end: date,
    timeout_sec: float = 15.0,
) -> list[DailyBar]:
    p1_dt = datetime(start.year, start.month, start.day, tzinfo=timezone.utc) - timedelta(days=5)
    p2_dt = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=2)
    p1 = max(0, int(p1_dt.timestamp()))
    p2 = max(p1 + 86400, int(p2_dt.timestamp()))
    url = _YAHOO_CHART_URL_TEMPLATE.format(sym=symbol.strip().upper())
    resp = httpx.get(
        url,
        params={"period1": p1, "period2": p2, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout_sec,
        follow_redirects=False,
    )
    resp.raise_for_status()
    bars = parse_yahoo_chart_json(resp.json())
    return [b for b in bars if start <= b.trade_date <= end]


def _fetch_stooq_bars(symbol: str, timeout_sec: float = 15.0) -> list[DailyBar]:
    url = _STOOQ_URL_TEMPLATE.format(sym=symbol.strip().lower())
    resp = httpx.get(url, timeout=timeout_sec, follow_redirects=False)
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
        yahoo_fetcher: Callable[[str, date, date], list[DailyBar]] | None = None,
        stooq_fetcher: Callable[[str], list[DailyBar]] | None = None,
        polygon_fetcher: Callable[[str, date, date, str], list[DailyBar]] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._yahoo_fetcher = yahoo_fetcher or _fetch_yahoo_daily_bars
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
        now_et: datetime | None = None,
    ) -> list[DailyBar]:
        """Load cached daily bars for ``symbol``, optionally refreshing through ``as_of``."""
        sym = symbol.strip().upper()
        cur_et = (
            now_et.astimezone(_ET_TZ)
            if now_et is not None
            else datetime.now(timezone.utc).astimezone(_ET_TZ)
        )
        end_date = as_of or cur_et.date()
        finalized_cutoff = _latest_finalized_eod_date(cur_et)
        existing_path = self._find_cache_file(sym)
        cached_bars: list[DailyBar] = []
        if existing_path is not None and existing_path.exists():
            cached_bars = _dataframe_to_bars(pd.read_parquet(existing_path))

        if not refresh or source == "cache":
            return cached_bars

        last_cached = cached_bars[-1].trade_date if cached_bars else None
        if last_cached is not None and last_cached >= end_date and last_cached <= finalized_cutoff:
            return cached_bars

        if last_cached is not None:
            # Overlap the last 5 cached trading days so retroactive ex-dividend / split
            # adjustments in adjusted-close history are detected immediately.
            overlap_bars = cached_bars[-5:]
            fetch_start = min(overlap_bars[0].trade_date, finalized_cutoff)
        else:
            fetch_start = end_date - timedelta(days=365 * 2)
        fetched: list[DailyBar] = []
        winning_src: Literal["yahoo", "polygon", "stooq"] | None = None
        all_stooq_cache: list[DailyBar] = []
        sources_to_try: list[Literal["yahoo", "polygon", "stooq"]]
        if source == "auto":
            sources_to_try = ["yahoo"]
            if os.environ.get("POLYGON_API_KEY", "").strip():
                sources_to_try.append("polygon")
        else:
            sources_to_try = [source]

        for src in sources_to_try:
            try:
                if src == "yahoo":
                    fetched = self._yahoo_fetcher(sym, fetch_start, end_date)
                elif src == "polygon":
                    api_key = os.environ.get("POLYGON_API_KEY", "").strip()
                    if not api_key:
                        raise RuntimeError("POLYGON_API_KEY is not configured")
                    fetched = self._polygon_fetcher(sym, fetch_start, end_date, api_key)
                elif src == "stooq":
                    all_stooq_cache = self._stooq_fetcher(sym)
                    fetched = [b for b in all_stooq_cache if fetch_start <= b.trade_date <= end_date]
                if fetched:
                    winning_src = src
                    break
            except Exception as exc:
                logger.warning("ETF daily refresh failed for %s (%s): %s", sym, src, exc)

        if not fetched:
            return cached_bars

        adjustment_detected = False
        if cached_bars:
            cached_by_date = {b.trade_date: b for b in cached_bars}
            for fb in fetched:
                cb = cached_by_date.get(fb.trade_date)
                if cb is not None and cb.close > 0.0 and abs((fb.close / cb.close) - 1.0) > 1e-4:
                    adjustment_detected = True
                    logger.info(
                        "Adjusted-close drift detected for %s on %s (cached=%.4f vs fetched=%.4f); "
                        "triggering clean full-history re-download.",
                        sym,
                        fb.trade_date.isoformat(),
                        cb.close,
                        fb.close,
                    )
                    break

        merged: list[DailyBar] | None = None
        if adjustment_detected and cached_bars and winning_src is not None:
            full_start = min(cached_bars[0].trade_date, end_date - timedelta(days=365 * 2))
            try:
                full_fetched: list[DailyBar] = []
                if winning_src == "yahoo":
                    full_fetched = self._yahoo_fetcher(sym, full_start, end_date)
                elif winning_src == "polygon":
                    api_key = os.environ.get("POLYGON_API_KEY", "").strip()
                    if api_key:
                        full_fetched = self._polygon_fetcher(sym, full_start, end_date, api_key)
                elif winning_src == "stooq":
                    full_fetched = [b for b in all_stooq_cache if full_start <= b.trade_date <= end_date]
                if full_fetched:
                    merged = _normalize_bars(full_fetched)
            except Exception as exc:
                logger.warning(
                    "Full-history re-download failed for %s (%s) after adjustment drift: %s",
                    sym,
                    winning_src,
                    exc,
                )

        if merged is None:
            merged = _normalize_bars(cached_bars + fetched)
        # Only persist finalized EOD bars to Parquet; keep unfinalized intraday bars in-memory only
        finalized_bars = [b for b in merged if b.trade_date <= finalized_cutoff]
        if finalized_bars:
            target_path = existing_path or (self.cache_dir / f"{sym}_daily.parquet")
            self._write_cache_file(target_path, finalized_bars)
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


def fetch_or_load_irx_yield_series(
    cache_dir: Path,
    *,
    start_date: str = "2007-01-01",
    refresh: bool = False,
    timeout_sec: float = 15.0,
) -> dict[date, float]:
    """Fetch/load historical 13-week US T-bill annualized yield (`^IRX`) as decimal (e.g. 0.0425).

    Used to replace flat 4.5% historical cash assumptions with real historical risk-free rates
    (e.g., ~0.0%-0.5% during 2009-2021, ~4.3%-5.3% in 2023-2026). Falls back cleanly to cached
    Parquet on transient network failures.
    """
    cache_path = Path(cache_dir) / "IRX_daily.parquet"
    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        return {
            pd.Timestamp(r.trade_date).date(): float(r.yield_annual)
            for r in df.itertuples(index=False)
        }

    p1 = int(datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp())
    try:
        with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
            resp = client.get(
                _YAHOO_CHART_URL_TEMPLATE.format(sym="^IRX"),
                params={"period1": p1, "period2": p2, "interval": "1d"},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()
            res = (((resp.json() or {}).get("chart") or {}).get("result") or [{}])[0]
            ts = res.get("timestamp") or []
            closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    except (httpx.HTTPError, OSError, ValueError):
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
            return {
                pd.Timestamp(r.trade_date).date(): float(r.yield_annual)
                for r in df.itertuples(index=False)
            }
        raise

    rows: list[dict[str, Any]] = []
    for raw_t, raw_c in zip(ts, closes):
        if raw_c is None:
            continue
        # ^IRX is quoted in annualized percentage points (e.g. 4.275 => 0.04275 decimal)
        y_dec = max(0.0, min(0.25, float(raw_c) / 100.0))
        d = datetime.fromtimestamp(int(raw_t), tz=_ET_TZ).date()
        rows.append({"trade_date": d.isoformat(), "yield_annual": y_dec})

    if rows:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".parquet.tmp")
        pd.DataFrame(rows).drop_duplicates(subset=["trade_date"], keep="last").to_parquet(tmp, index=False)
        tmp.replace(cache_path)
    return {date.fromisoformat(r["trade_date"]): float(r["yield_annual"]) for r in rows}
