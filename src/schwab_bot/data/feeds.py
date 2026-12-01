"""Parquet-cached historical bars and L1 tick loader (Polygon, Databento, synthetic)."""

from __future__ import annotations

import itertools
import logging
import os
import re
import zlib
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from databento import BentoError, Historical as DatabentoHistorical
from polygon import RESTClient
from polygon.exceptions import BadResponse

from schwab_bot.engine.ledger import UsMarketCalendar

logger = logging.getLogger(__name__)
_MAX_POLYGON_QUOTES = 50_000

ET_TZ = ZoneInfo("America/New_York")

BAR_COLUMNS = [
    "ts_utc",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "venue",
]

L1_COLUMNS = [
    "ts_utc",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "last_price",
    "last_size",
    "venue",
]

_INTERVAL_RE = re.compile(r"^(\d+)([mhd])$")
_POLYGON_TIMESPAN = {"m": "minute", "h": "hour", "d": "day"}
_PANDAS_FREQ = {"m": "min", "h": "h", "d": "D"}

_SYNTHETIC_ANCHOR = 6.95
_SYNTHETIC_MIN_LOW = 6.08
_SYNTHETIC_MAX_HIGH = 7.90
_SYNTHETIC_MIN_BID = 6.05
_SYNTHETIC_MAX_ASK = 7.94


def _sanitize_symbol(symbol: str) -> str:
    clean = symbol.strip().upper()
    if not clean:
        raise ValueError("symbol cannot be empty")
    return re.sub(r"[^A-Z0-9._-]", "_", clean)


def _parse_interval(interval: str) -> tuple[int, str]:
    match = _INTERVAL_RE.match(interval.strip().lower())
    if not match:
        raise ValueError(f"Unsupported interval {interval!r}; expected e.g. '1m', '5m', '1h', '1d'")
    return int(match.group(1)), match.group(2)


def _resample_bars(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    mult, unit = _parse_interval(interval)
    if mult == 1 and unit == "m":
        return df
    if df.empty:
        return df
    freq = f"{mult}{_PANDAS_FREQ[unit]}"
    indexed = df.set_index("ts_utc")
    agg = indexed.resample(freq, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "bid": "last",
            "ask": "last",
            "bid_size": "last",
            "ask_size": "last",
            "venue": "first",
        }
    )
    agg = agg.dropna(subset=["open", "close"]).reset_index()
    agg["volume"] = agg["volume"].astype("int64")
    agg["bid_size"] = agg["bid_size"].astype("int64")
    agg["ask_size"] = agg["ask_size"].astype("int64")
    return agg[BAR_COLUMNS]


def _to_utc_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def _normalize_bars_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        empty = pd.DataFrame(columns=BAR_COLUMNS)
        empty["ts_utc"] = pd.to_datetime(empty["ts_utc"], utc=True).dt.as_unit("ns")
        return empty
    out = df[BAR_COLUMNS].copy()
    out["ts_utc"] = _to_utc_ns(out["ts_utc"])
    for col in ("open", "high", "low", "close", "bid", "ask"):
        out[col] = out[col].astype("float64")
    for col in ("volume", "bid_size", "ask_size"):
        out[col] = out[col].astype("int64")
    out["venue"] = out["venue"].astype(str)
    return out.sort_values("ts_utc").reset_index(drop=True)


def _normalize_l1_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        empty = pd.DataFrame(columns=L1_COLUMNS)
        empty["ts_utc"] = pd.to_datetime(empty["ts_utc"], utc=True).dt.as_unit("ns")
        return empty
    out = df[L1_COLUMNS].copy()
    out["ts_utc"] = _to_utc_ns(out["ts_utc"])
    for col in ("bid", "ask", "last_price"):
        out[col] = out[col].astype("float64")
    for col in ("bid_size", "ask_size", "last_size"):
        out[col] = out[col].astype("int64")
    out["venue"] = out["venue"].astype(str)
    return out.sort_values("ts_utc").reset_index(drop=True)


def _enrich_bars_with_quotes(bars_df: pd.DataFrame, quotes_df: pd.DataFrame) -> pd.DataFrame:
    """Align L1 NBBO quotes onto OHLCV bars via backward merge_asof with safe fallbacks."""
    if bars_df.empty or quotes_df.empty:
        return bars_df
    q_df = quotes_df[["ts_utc", "bid", "ask", "bid_size", "ask_size"]].copy()
    q_df["ts_utc"] = _to_utc_ns(q_df["ts_utc"])
    q_df["bid"] = q_df["bid"].astype("float64")
    q_df["ask"] = q_df["ask"].astype("float64")
    q_df = q_df[(q_df["bid"] > 0.0) & (q_df["ask"] > 0.0)].sort_values("ts_utc")
    if q_df.empty:
        return bars_df
    merged = pd.merge_asof(
        bars_df.drop(columns=["bid", "ask", "bid_size", "ask_size"]).sort_values("ts_utc"),
        q_df,
        on="ts_utc",
        direction="backward",
    )
    fallback_bid = np.maximum(1e-4, np.maximum(merged["close"] - 0.01, merged["close"] * 0.99))
    merged["bid"] = np.maximum(1e-4, merged["bid"].fillna(fallback_bid).astype("float64"))
    fallback_ask = np.maximum(merged["bid"], merged["close"] + 0.01)
    merged["ask"] = np.maximum(merged["bid"], merged["ask"].fillna(fallback_ask).astype("float64"))
    merged["bid_size"] = merged["bid_size"].fillna(100).astype("int64")
    merged["ask_size"] = merged["ask_size"].fillna(100).astype("int64")
    return _normalize_bars_df(merged)


class HistoricalDataLoader:
    """Parquet-backed historical OHLCV + L1 quote loader across Polygon, Databento, and synthetic fixtures."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._calendar = UsMarketCalendar()

    def _resolve_bar_source(
        self, source: Literal["auto", "polygon", "databento", "synthetic"]
    ) -> Literal["polygon", "databento", "synthetic"]:
        if source != "auto":
            return source
        if os.environ.get("POLYGON_API_KEY", "").strip():
            return "polygon"
        if os.environ.get("DATABENTO_API_KEY", "").strip():
            return "databento"
        return "synthetic"

    def _resolve_l1_source(
        self, source: Literal["auto", "databento", "synthetic"]
    ) -> Literal["databento", "synthetic"]:
        if source != "auto":
            return source
        if os.environ.get("DATABENTO_API_KEY", "").strip():
            return "databento"
        return "synthetic"

    def _bars_cache_path(
        self, symbol: str, start: date, end: date, interval: str, source: str
    ) -> Path:
        safe = _sanitize_symbol(symbol)
        return (
            self.cache_dir
            / f"bars_{safe}_{interval}_{start.isoformat()}_{end.isoformat()}_{source}.parquet"
        )

    def _l1_cache_path(self, symbol: str, start: date, end: date, source: str) -> Path:
        safe = _sanitize_symbol(symbol)
        return (
            self.cache_dir
            / f"l1_{safe}_{start.isoformat()}_{end.isoformat()}_{source}.parquet"
        )

    def load_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "1m",
        source: Literal["auto", "polygon", "databento", "synthetic"] = "auto",
    ) -> pd.DataFrame:
        """Load OHLCV + L1-enriched bars from Parquet cache or upstream source."""
        if end < start:
            raise ValueError(f"end ({end}) must be >= start ({start})")
        resolved = self._resolve_bar_source(source)
        cache_path = self._bars_cache_path(symbol, start, end, interval, resolved)
        if cache_path.exists():
            return _normalize_bars_df(pd.read_parquet(cache_path))

        if resolved == "synthetic":
            df = self._generate_synthetic_range(symbol, start, end, interval=interval)
        elif resolved == "polygon":
            df = self._fetch_polygon_bars(symbol, start, end, interval=interval)
        else:
            df = self._fetch_databento_bars(symbol, start, end, interval=interval)

        normalized = _normalize_bars_df(df)
        normalized.to_parquet(cache_path, index=False)
        return normalized

    def load_l1_ticks(
        self,
        symbol: str,
        start: date,
        end: date,
        source: Literal["auto", "databento", "synthetic"] = "auto",
    ) -> pd.DataFrame:
        """Load L1 MBP-1/TBBO quote ticks from Parquet cache, Databento, or synthetic generator."""
        if end < start:
            raise ValueError(f"end ({end}) must be >= start ({start})")
        resolved = self._resolve_l1_source(source)
        cache_path = self._l1_cache_path(symbol, start, end, resolved)
        if cache_path.exists():
            return _normalize_l1_df(pd.read_parquet(cache_path))

        if resolved == "databento":
            df = self._fetch_databento_l1(symbol, start, end)
        else:
            df = self._generate_synthetic_l1(symbol, start, end)

        normalized = _normalize_l1_df(df)
        normalized.to_parquet(cache_path, index=False)
        return normalized

    def generate_synthetic_fixture(
        self,
        symbol: str,
        venue: str = "NASDAQ",
        weeks: int = 6,
        seed: int = 42,
        start_date: date | None = None,
    ) -> pd.DataFrame:
        """Generate deterministic RTH 1-minute bars with VWAP, ORB, mean-reversion, and volume-burst regimes."""
        if weeks < 1:
            raise ValueError("weeks must be >= 1")
        clean_sym = _sanitize_symbol(symbol)
        clean_venue = venue.strip().upper() or "NASDAQ"
        sym_hash = zlib.crc32(clean_sym.encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng((int(seed) ^ sym_hash) & 0xFFFFFFFF)

        target_days = weeks * 5
        cur_day = start_date or date(2026, 9, 1)
        trading_days: list[date] = []
        while len(trading_days) < target_days:
            if self._calendar.is_trading_day(cur_day):
                trading_days.append(cur_day)
            cur_day += timedelta(days=1)

        return self._simulate_days(clean_sym, clean_venue, trading_days, rng)

    def _generate_synthetic_range(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "1m",
        venue: str = "NASDAQ",
        seed: int = 42,
    ) -> pd.DataFrame:
        clean_sym = _sanitize_symbol(symbol)
        sym_hash = zlib.crc32(clean_sym.encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng((int(seed) ^ sym_hash) & 0xFFFFFFFF)

        trading_days: list[date] = []
        cur = start
        while cur <= end:
            if self._calendar.is_trading_day(cur):
                trading_days.append(cur)
            cur += timedelta(days=1)

        bars_1m = self._simulate_days(clean_sym, venue, trading_days, rng)
        return _resample_bars(bars_1m, interval)

    def _simulate_days(
        self,
        symbol: str,
        venue: str,
        trading_days: list[date],
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        if not trading_days:
            return _normalize_bars_df(pd.DataFrame(columns=BAR_COLUMNS))

        bars_per_day = 390
        minute_idx = np.arange(bars_per_day, dtype=np.float64)
        # U-shaped intraday volume multiplier: elevated at open & close, quieter midday.
        u_curve = 1.0 + 1.6 * np.exp(-minute_idx / 28.0) + 1.2 * np.exp(-(389.0 - minute_idx) / 30.0)

        chunks: list[pd.DataFrame] = []
        prev_close = float(np.clip(_SYNTHETIC_ANCHOR + rng.normal(0.0, 0.12), 6.55, 7.35))

        for day_idx, day in enumerate(trading_days):
            regime = day_idx % 4
            # Smooth overnight gap reverted toward synthetic anchor so multi-week prices stay in ($6, $7.95).
            anchor_pull = 0.28 * (_SYNTHETIC_ANCHOR - prev_close)
            day_open = float(np.clip(prev_close + anchor_pull + rng.normal(0.0, 0.04), 6.40, 7.50))

            drift = np.zeros(bars_per_day, dtype=np.float64)
            vol_mult = u_curve.copy()

            if regime == 0:
                # Morning impulse -> controlled VWAP pullback -> midday continuation rally
                drift[:45] = 0.0022
                drift[45:120] = -0.0011
                drift[120:280] = 0.0010
                drift[280:] = -0.0002
                vol_mult[165:190] *= 3.8
            elif regime == 1:
                # Opening range consolidation -> high-volume ORB breakout -> steady hold
                drift[:30] = 0.0001
                drift[30:95] = 0.0028
                drift[95:240] = -0.0003
                drift[240:] = 0.0004
                vol_mult[30:55] *= 4.6
            elif regime == 2:
                # Mean-reversion oscillations around daily open
                phase = np.linspace(0.0, 4.5 * np.pi, bars_per_day)
                wave = 0.08 * np.sin(phase)
                drift = np.diff(np.concatenate(([0.0], wave)))
                vol_mult[95:115] *= 3.4
                vol_mult[250:270] *= 3.4
            else:
                # Soft morning drift -> midday volume-burst reversal -> secondary push
                drift[:120] = -0.0009
                drift[120:210] = 0.0024
                drift[210:310] = -0.0003
                drift[310:] = 0.0008
                vol_mult[120:150] *= 5.2

            noise = rng.normal(0.0, 0.009, size=bars_per_day)
            raw_deltas = drift + noise

            opens = np.empty(bars_per_day, dtype=np.float64)
            closes = np.empty(bars_per_day, dtype=np.float64)
            running = day_open
            for i in range(bars_per_day):
                opens[i] = running
                nxt = running + raw_deltas[i]
                # Soft reflective bounds inside ($6.15, $7.82)
                if nxt > 7.78:
                    nxt = 7.78 - abs(nxt - 7.78) * 0.5
                elif nxt < 6.18:
                    nxt = 6.18 + abs(6.18 - nxt) * 0.5
                nxt = float(np.clip(nxt, 6.14, 7.84))
                closes[i] = nxt
                running = nxt

            opens = np.round(opens, 2)
            closes = np.round(closes, 2)
            wick_up = np.round(rng.uniform(0.00, 0.03, size=bars_per_day), 2)
            wick_dn = np.round(rng.uniform(0.00, 0.03, size=bars_per_day), 2)
            highs = np.round(np.minimum(_SYNTHETIC_MAX_HIGH, np.maximum(opens, closes) + wick_up), 2)
            lows = np.round(np.maximum(_SYNTHETIC_MIN_LOW, np.minimum(opens, closes) - wick_dn), 2)

            spreads = np.round(rng.uniform(0.01, 0.03, size=bars_per_day), 2)
            bids = np.round(np.maximum(_SYNTHETIC_MIN_BID, closes - spreads * 0.5), 2)
            asks = np.round(np.minimum(_SYNTHETIC_MAX_ASK, bids + spreads), 2)
            bids = np.minimum(bids, asks)

            base_vol = rng.integers(1400, 2600, size=bars_per_day)
            volumes = np.maximum(100, (base_vol * vol_mult).astype(np.int64))
            bid_sizes = rng.integers(2, 25, size=bars_per_day, dtype=np.int64) * 100
            ask_sizes = rng.integers(2, 25, size=bars_per_day, dtype=np.int64) * 100

            start_et = datetime.combine(day, time(9, 30), tzinfo=ET_TZ)
            ts_utc = pd.date_range(
                start=start_et.astimezone(timezone.utc),
                periods=bars_per_day,
                freq="1min",
            )

            chunks.append(
                pd.DataFrame(
                    {
                        "ts_utc": ts_utc,
                        "open": opens,
                        "high": highs,
                        "low": lows,
                        "close": closes,
                        "volume": volumes,
                        "bid": bids,
                        "ask": asks,
                        "bid_size": bid_sizes,
                        "ask_size": ask_sizes,
                        "venue": venue,
                    }
                )
            )
            prev_close = float(closes[-1])

        return _normalize_bars_df(pd.concat(chunks, ignore_index=True))

    def _generate_synthetic_l1(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        bars = self._generate_synthetic_range(symbol, start, end, interval="1m")
        if bars.empty:
            return _normalize_l1_df(pd.DataFrame(columns=L1_COLUMNS))

        sym_hash = zlib.crc32(_sanitize_symbol(symbol).encode("utf-8")) & 0xFFFFFFFF
        rng = np.random.default_rng(sym_hash)
        n = len(bars)

        ts_open = pd.to_datetime(bars["ts_utc"], utc=True)
        ts_mid = ts_open + pd.Timedelta(seconds=30)

        open_bid = np.round(np.maximum(_SYNTHETIC_MIN_BID, bars["open"].to_numpy() - 0.01), 2)
        open_ask = np.round(np.minimum(_SYNTHETIC_MAX_ASK, open_bid + 0.02), 2)
        close_bid = bars["bid"].to_numpy()
        close_ask = bars["ask"].to_numpy()

        df_open = pd.DataFrame(
            {
                "ts_utc": ts_open,
                "bid": open_bid,
                "ask": np.maximum(open_bid, open_ask),
                "bid_size": bars["bid_size"].to_numpy(),
                "ask_size": bars["ask_size"].to_numpy(),
                "last_price": bars["open"].to_numpy(),
                "last_size": np.maximum(100, (bars["volume"].to_numpy() // 4)).astype("int64"),
                "venue": bars["venue"].to_numpy(),
            }
        )
        jitter = rng.integers(1, 5, size=n, dtype=np.int64) * 100
        df_mid = pd.DataFrame(
            {
                "ts_utc": ts_mid,
                "bid": close_bid,
                "ask": np.maximum(close_bid, close_ask),
                "bid_size": jitter,
                "ask_size": bars["ask_size"].to_numpy(),
                "last_price": bars["close"].to_numpy(),
                "last_size": np.maximum(100, (bars["volume"].to_numpy() // 3)).astype("int64"),
                "venue": bars["venue"].to_numpy(),
            }
        )
        return _normalize_l1_df(pd.concat([df_open, df_mid], ignore_index=True))

    def _fetch_polygon_bars(
        self, symbol: str, start: date, end: date, interval: str = "1m"
    ) -> pd.DataFrame:
        api_key = os.environ.get("POLYGON_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("POLYGON_API_KEY is required for source='polygon'")
        mult, unit = _parse_interval(interval)
        timespan = _POLYGON_TIMESPAN[unit]
        client = RESTClient(api_key=api_key)
        aggs = list(
            client.list_aggs(
                ticker=symbol,
                multiplier=mult,
                timespan=timespan,
                from_=start.isoformat(),
                to=end.isoformat(),
                adjusted=True,
                sort="asc",
                limit=50000,
            )
        )
        if not aggs:
            return _normalize_bars_df(pd.DataFrame(columns=BAR_COLUMNS))

        bar_rows: list[dict] = []
        for agg in aggs:
            ts = pd.to_datetime(int(agg.timestamp), unit="ms", utc=True)
            close_px = float(agg.close)
            fallback_bid = round(max(1e-4, max(close_px - 0.01, close_px * 0.99)), 4)
            bar_rows.append(
                {
                    "ts_utc": ts,
                    "open": float(agg.open),
                    "high": float(agg.high),
                    "low": float(agg.low),
                    "close": close_px,
                    "volume": int(agg.volume or 0),
                    "bid": fallback_bid,
                    "ask": max(fallback_bid, round(close_px + 0.01, 4)),
                    "bid_size": 100,
                    "ask_size": 100,
                    "venue": "OTC" if getattr(agg, "otc", False) else "NASDAQ",
                }
            )
        bars_df = _normalize_bars_df(pd.DataFrame(bar_rows))

        # Enrich bars with bounded NBBO quotes via merge_asof when available.
        try:
            quotes_iter = client.list_quotes(
                ticker=symbol,
                timestamp_gte=start.isoformat(),
                timestamp_lte=end.isoformat(),
                sort="timestamp",
                order="asc",
                limit=_MAX_POLYGON_QUOTES,
            )
            quotes = list(itertools.islice(quotes_iter, _MAX_POLYGON_QUOTES))
        except (BadResponse, OSError, TimeoutError) as exc:
            logger.warning(
                "Polygon quote enrichment unavailable for %s (%s..%s): %s",
                symbol,
                start.isoformat(),
                end.isoformat(),
                exc,
            )
            quotes = []

        if quotes:
            q_rows = [
                {
                    "ts_utc": pd.to_datetime(int(q.sip_timestamp), unit="ns", utc=True),
                    "bid": float(q.bid_price),
                    "ask": float(q.ask_price),
                    "bid_size": int(q.bid_size or 100),
                    "ask_size": int(q.ask_size or 100),
                }
                for q in quotes
                if getattr(q, "sip_timestamp", None) is not None
                and getattr(q, "bid_price", None)
                and getattr(q, "ask_price", None)
            ]
            if q_rows:
                bars_df = _enrich_bars_with_quotes(bars_df, pd.DataFrame(q_rows))

        return bars_df

    def _fetch_databento_l1(
        self, symbol: str, start: date, end: date, dataset: str = "EQUS.MINI"
    ) -> pd.DataFrame:
        api_key = os.environ.get("DATABENTO_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DATABENTO_API_KEY is required for source='databento'")
        client = DatabentoHistorical(key=api_key)
        end_exclusive = (end + timedelta(days=1)).isoformat()
        store = client.timeseries.get_range(
            dataset=dataset,
            start=start.isoformat(),
            end=end_exclusive,
            symbols=[symbol],
            schema="mbp-1",
        )
        raw = store.to_df()
        if raw.empty:
            return _normalize_l1_df(pd.DataFrame(columns=L1_COLUMNS))

        raw = raw.reset_index()
        ts_col = "ts_event" if "ts_event" in raw.columns else raw.columns[0]
        bid_col = "bid_px_00" if "bid_px_00" in raw.columns else "bid"
        ask_col = "ask_px_00" if "ask_px_00" in raw.columns else "ask"
        bsz_col = "bid_sz_00" if "bid_sz_00" in raw.columns else "bid_size"
        asz_col = "ask_sz_00" if "ask_sz_00" in raw.columns else "ask_size"

        out = pd.DataFrame(
            {
                "ts_utc": pd.to_datetime(raw[ts_col], utc=True),
                "bid": raw[bid_col].astype("float64"),
                "ask": raw[ask_col].astype("float64"),
                "bid_size": raw[bsz_col].astype("int64"),
                "ask_size": raw[asz_col].astype("int64"),
                "last_price": (
                    raw["price"].astype("float64")
                    if "price" in raw.columns
                    else (raw[bid_col] + raw[ask_col]) * 0.5
                ),
                "last_size": raw["size"].astype("int64") if "size" in raw.columns else 0,
                "venue": "NASDAQ",
            }
        )
        return _normalize_l1_df(out)

    def _fetch_databento_bars(
        self,
        symbol: str,
        start: date,
        end: date,
        interval: str = "1m",
        dataset: str = "EQUS.MINI",
    ) -> pd.DataFrame:
        api_key = os.environ.get("DATABENTO_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DATABENTO_API_KEY is required for source='databento'")
        client = DatabentoHistorical(key=api_key)
        end_exclusive = (end + timedelta(days=1)).isoformat()
        store = client.timeseries.get_range(
            dataset=dataset,
            start=start.isoformat(),
            end=end_exclusive,
            symbols=[symbol],
            schema="ohlcv-1m",
        )
        raw = store.to_df()
        if raw.empty:
            return _normalize_bars_df(pd.DataFrame(columns=BAR_COLUMNS))

        raw = raw.reset_index()
        ts_col = "ts_event" if "ts_event" in raw.columns else raw.columns[0]
        close_series = raw["close"].astype("float64")
        fallback_bid = np.maximum(1e-4, np.maximum(close_series - 0.01, close_series * 0.99))
        bars_df = pd.DataFrame(
            {
                "ts_utc": pd.to_datetime(raw[ts_col], utc=True),
                "open": raw["open"].astype("float64"),
                "high": raw["high"].astype("float64"),
                "low": raw["low"].astype("float64"),
                "close": close_series,
                "volume": raw["volume"].astype("int64"),
                "bid": fallback_bid,
                "ask": np.maximum(fallback_bid, close_series + 0.01),
                "bid_size": 100,
                "ask_size": 100,
                "venue": "NASDAQ",
            }
        )
        try:
            l1 = self.load_l1_ticks(symbol, start, end, source="databento")
        except (BentoError, OSError, TimeoutError) as exc:
            logger.warning(
                "Databento L1 enrichment unavailable for %s (%s..%s): %s",
                symbol,
                start.isoformat(),
                end.isoformat(),
                exc,
            )
            l1 = pd.DataFrame()
        if not l1.empty:
            bars_df = _enrich_bars_with_quotes(bars_df, l1)

        return _resample_bars(_normalize_bars_df(bars_df), interval)
