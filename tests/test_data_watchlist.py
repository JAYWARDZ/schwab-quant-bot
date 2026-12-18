from datetime import date, time
import logging
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from polygon.exceptions import AuthError, BadResponse

from schwab_bot.config import BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader, _enrich_bars_with_quotes
from schwab_bot.data.watchlist import DailyScanner, ScannerCandidate, WatchlistStore


def test_daily_scanner_filters_price_tiers_and_respects_watchlist_edits(tmp_path: Path):
    raw = [
        {"symbol": "GOOD", "venue": "NASDAQ", "price": 7.10, "volume": 1_200_000, "rvol": 2.3, "bid": 7.09, "ask": 7.11},
        {"symbol": "PENX", "venue": "OTC", "price": 2.10, "volume": 900_000, "rvol": 4.5, "bid": 2.08, "ask": 2.12},
        {"symbol": "TOOHIGH", "venue": "NYSE", "price": 8.25, "volume": 5_000_000, "rvol": 3.0, "bid": 8.24, "ask": 8.26},
        {"symbol": "ILLIQ", "venue": "NASDAQ", "price": 6.50, "volume": 50_000, "rvol": 1.0, "bid": 6.40, "ask": 6.60},
    ]
    scanner = DailyScanner(BotConfig(), snapshot_provider=lambda: raw)
    candidates = scanner.scan()
    by_sym = {c.symbol: c for c in candidates}
    assert set(by_sym) == {"GOOD", "PENX"}
    assert by_sym["GOOD"].tier == "PRIMARY_6_8" and by_sym["GOOD"].commission == 0.0
    assert by_sym["PENX"].tier == "PENNY_UNDER_6" and by_sym["PENX"].commission == 6.95

    store = WatchlistStore(tmp_path / "wl.db", max_active=2)
    store.blacklist("PENX")
    store.add_manual("PINNED", "TXSE", 6.90)
    store.pin("PINNED")
    active = store.apply_scan(candidates)
    assert [e.symbol for e in active] == ["PINNED", "GOOD"]


def test_daily_scanner_edge_cases_and_polygon_default(monkeypatch: pytest.MonkeyPatch):
    raw = [
        # Exactly $8.00 must be excluded (< max_price)
        {"symbol": "ATCAP", "venue": "NASDAQ", "price": 8.00, "volume": 2_000_000, "rvol": 3.0, "bid": 7.99, "ask": 8.01},
        # Primary spread > 1.5% rejected
        {"symbol": "WIDEP", "venue": "NYSE", "price": 6.50, "volume": 1_000_000, "rvol": 2.5, "bid": 6.40, "ask": 6.52},
        # Penny with rvol < 2.0 rejected
        {"symbol": "LOWRVOL", "venue": "NASDAQ", "price": 3.50, "volume": 1_000_000, "rvol": 1.5, "bid": 3.48, "ask": 3.50},
        # Penny with spread > 3.0% rejected
        {"symbol": "WIDEPENNY", "venue": "NASDAQ", "price": 3.00, "volume": 1_000_000, "rvol": 3.5, "bid": 2.90, "ask": 3.05},
        # Inverted quote rejected
        {"symbol": "INVERT", "venue": "NASDAQ", "price": 7.00, "volume": 1_000_000, "rvol": 3.0, "bid": 7.05, "ask": 7.00},
        # Valid primary at $6.00 boundary
        {"symbol": "EDGE6", "venue": "ARCA", "price": 6.00, "volume": 500_000, "rvol": 1.1, "bid": 5.99, "ask": 6.01},
    ]
    scanner = DailyScanner(BotConfig(), snapshot_provider=lambda: raw)
    candidates = scanner.scan()
    assert [c.symbol for c in candidates] == ["EDGE6"]
    assert candidates[0].tier == "PRIMARY_6_8"

    # Without provider and without POLYGON_API_KEY, raises clear error
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="POLYGON_API_KEY"):
        DailyScanner(BotConfig()).scan()

    # With POLYGON_API_KEY set, uses RESTClient.get_snapshot_all
    class FakeSnapClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            return [
                SimpleNamespace(
                    ticker="POLY",
                    day=SimpleNamespace(close=7.25, volume=1_400_000, otc=False),
                    prev_day=SimpleNamespace(volume=600_000),
                    last_trade=SimpleNamespace(price=7.26, tape=3),
                    last_quote=SimpleNamespace(bid_price=7.25, ask_price=7.27, tape=3),
                    min=None,
                )
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "test-poly-key")
    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", FakeSnapClient)
    poly_candidates = DailyScanner(BotConfig()).scan()
    assert len(poly_candidates) == 1
    assert poly_candidates[0].symbol == "POLY"
    assert poly_candidates[0].venue == "NASDAQ"
    assert poly_candidates[0].tier == "PRIMARY_6_8"


def test_watchlist_store_persistence_remove_readd_and_replace_stale(tmp_path: Path):
    db_path = tmp_path / "wl.db"
    store = WatchlistStore(db_path, max_active=3)

    c1 = ScannerCandidate(
        symbol="OLD1", venue="NASDAQ", price=6.5, volume=900_000, rvol=2.0,
        spread_pct=0.003, tier="PRIMARY_6_8", commission=0.0,
    )
    c2 = ScannerCandidate(
        symbol="KEEP", venue="NYSE", price=7.2, volume=1_100_000, rvol=2.5,
        spread_pct=0.002, tier="PRIMARY_6_8", commission=0.0,
    )
    store.apply_scan([c1, c2])
    store.pin("KEEP")
    store.add_manual("MAN1", "IEX", 6.80)

    # New scan drops OLD1, adds NEW1 and NEW2; pinned KEEP stays first, MAN1 stays, cap=3
    new1 = ScannerCandidate(
        symbol="NEW1", venue="NASDAQ", price=6.9, volume=1_500_000, rvol=3.1,
        spread_pct=0.002, tier="PRIMARY_6_8", commission=0.0,
    )
    new2 = ScannerCandidate(
        symbol="NEW2", venue="NASDAQ", price=7.1, volume=1_200_000, rvol=2.2,
        spread_pct=0.003, tier="PRIMARY_6_8", commission=0.0,
    )
    active = store.apply_scan([new1, new2])
    assert [e.symbol for e in active] == ["KEEP", "MAN1", "NEW1"]
    assert active[0].pinned is True
    assert active[1].source == "MANUAL"

    # Reopen from SQLite to confirm persistence, then remove MAN1
    reopened = WatchlistStore(db_path, max_active=3)
    assert [e.symbol for e in reopened.active_symbols()] == ["KEEP", "MAN1", "NEW1"]
    reopened.remove("MAN1")
    assert [e.symbol for e in reopened.active_symbols()] == ["KEEP", "NEW1", "NEW2"]


def test_historical_loader_caches_parquet_and_generates_multiweek_l1_fixture(tmp_path: Path):
    loader = HistoricalDataLoader(tmp_path / "cache")
    df = loader.load_bars("XYZ", date(2026, 9, 1), date(2026, 10, 15), source="synthetic")
    assert {"ts_utc", "open", "high", "low", "close", "volume", "bid", "ask", "bid_size", "ask_size", "venue"} <= set(df.columns)
    assert (df["ask"] >= df["bid"]).all() and (df["close"] < 8.0).all()
    assert len(list((tmp_path / "cache").glob("*.parquet"))) >= 1
    df2 = loader.load_bars("XYZ", date(2026, 9, 1), date(2026, 10, 15), source="synthetic")
    assert len(df2) == len(df)


def test_synthetic_fixture_rth_bounds_determinism_and_l1_ticks(tmp_path: Path):
    loader = HistoricalDataLoader(tmp_path / "cache")
    f1 = loader.generate_synthetic_fixture("ABCD", "NASDAQ", weeks=6, seed=42)
    f2 = loader.generate_synthetic_fixture("ABCD", "NASDAQ", weeks=6, seed=42)
    pd.testing.assert_frame_equal(f1, f2)

    # 6 weeks of RTH trading days (~29-30 days * 390 1-minute bars)
    assert len(f1) >= 28 * 390
    assert (f1["low"] > 6.00).all() and (f1["high"] < 7.95).all()
    assert (f1["bid"] > 6.00).all() and (f1["ask"] < 7.95).all()
    assert (f1["ask"] >= f1["bid"]).all()
    assert (f1["high"] >= f1["open"]).all() and (f1["high"] >= f1["close"]).all()
    assert (f1["low"] <= f1["open"]).all() and (f1["low"] <= f1["close"]).all()
    assert (f1["volume"] > 0).all()
    assert (f1["venue"] == "NASDAQ").all()

    # Strictly RTH 09:30-15:59 ET on Mon-Fri
    ts_et = pd.to_datetime(f1["ts_utc"], utc=True).dt.tz_convert(ZoneInfo("America/New_York"))
    assert (ts_et.dt.day_of_week < 5).all()
    assert (ts_et.dt.time >= time(9, 30)).all()
    assert (ts_et.dt.time <= time(15, 59)).all()

    # Resampling to 5m preserves schema and volume totals
    df_5m = loader.load_bars("ABCD", date(2026, 9, 1), date(2026, 9, 4), interval="5m", source="synthetic")
    df_1m = loader.load_bars("ABCD", date(2026, 9, 1), date(2026, 9, 4), interval="1m", source="synthetic")
    assert len(df_5m) == len(df_1m) // 5
    assert df_5m["volume"].sum() == df_1m["volume"].sum()

    # Volume-burst dynamics exist (max bar volume >= 3x median bar volume)
    assert f1["volume"].max() >= f1["volume"].median() * 3.0

    # L1 ticks caching and schema
    ticks = loader.load_l1_ticks("ABCD", date(2026, 9, 1), date(2026, 9, 10), source="synthetic")
    assert {"ts_utc", "bid", "ask", "bid_size", "ask_size", "venue"} <= set(ticks.columns)
    assert (ticks["ask"] >= ticks["bid"]).all()
    assert len(ticks) > 0
    ticks2 = loader.load_l1_ticks("ABCD", date(2026, 9, 1), date(2026, 9, 10), source="synthetic")
    assert len(ticks2) == len(ticks)

    # Missing explicit API keys raise cleanly
    with pytest.raises(RuntimeError, match="POLYGON_API_KEY"):
        loader.load_bars("ABCD", date(2026, 9, 1), date(2026, 9, 2), source="polygon")
    with pytest.raises(RuntimeError, match="DATABENTO_API_KEY"):
        loader.load_l1_ticks("ABCD", date(2026, 9, 1), date(2026, 9, 2), source="databento")


def test_polygon_and_databento_adapters_normalize_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    loader = HistoricalDataLoader(tmp_path / "cache")

    # Mock polygon.RESTClient
    class FakePolygonClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def list_aggs(self, ticker, multiplier, timespan, from_, to, **kwargs):
            return [
                SimpleNamespace(
                    timestamp=1788269400000,  # 2026-09-01 13:30:00 UTC
                    open=6.80,
                    high=6.85,
                    low=6.78,
                    close=6.83,
                    volume=12000,
                    otc=False,
                )
            ]

        def list_quotes(self, ticker, **kwargs):
            return [
                SimpleNamespace(
                    sip_timestamp=1788269400000000000,
                    bid_price=6.82,
                    ask_price=6.84,
                    bid_size=300,
                    ask_size=400,
                )
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "test-poly-key")
    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", FakePolygonClient)
    poly_df = loader.load_bars("XYZ", date(2026, 9, 1), date(2026, 9, 1), source="polygon")
    assert len(poly_df) == 1
    assert poly_df.iloc[0]["bid"] == pytest.approx(6.82)
    assert poly_df.iloc[0]["ask"] == pytest.approx(6.84)

    # Mock databento.Historical
    class FakeStore:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def to_df(self) -> pd.DataFrame:
            return self._df

    class FakeTimeseries:
        def get_range(self, dataset, start, end, symbols, schema, **kwargs):
            idx = pd.to_datetime(["2026-09-01T13:30:00Z"], utc=True)
            return FakeStore(
                pd.DataFrame(
                    {
                        "bid_px_00": [6.91],
                        "ask_px_00": [6.93],
                        "bid_sz_00": [500],
                        "ask_sz_00": [600],
                        "price": [6.92],
                        "size": [100],
                        "publisher_id": [1],
                    },
                    index=idx,
                )
            )

    class FakeDatabentoHistorical:
        def __init__(self, key: str) -> None:
            self.key = key
            self.timeseries = FakeTimeseries()

    monkeypatch.setenv("DATABENTO_API_KEY", "test-db-key")
    monkeypatch.setattr("schwab_bot.data.feeds.DatabentoHistorical", FakeDatabentoHistorical)
    ticks_df = loader.load_l1_ticks("XYZ", date(2026, 9, 1), date(2026, 9, 1), source="databento")
    assert len(ticks_df) == 1
    assert ticks_df.iloc[0]["bid"] == pytest.approx(6.91)
    assert ticks_df.iloc[0]["ask"] == pytest.approx(6.93)


def test_polygon_snapshots_do_not_default_unknown_venue_to_nasdaq_or_fabricate_quotes(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeSnapClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            return [
                # Missing tape -> must become UNKNOWN ($6.95), never NASDAQ ($0.00)
                SimpleNamespace(
                    ticker="NOTAPE",
                    otc=False,
                    day=SimpleNamespace(close=7.10, volume=1_200_000, otc=False),
                    prev_day=SimpleNamespace(volume=800_000),
                    last_trade=SimpleNamespace(price=7.10, tape=None),
                    last_quote=SimpleNamespace(bid_price=7.09, ask_price=7.11, tape=None),
                    min=None,
                ),
                # Top-level snap.otc=True even if day.otc is False
                SimpleNamespace(
                    ticker="TOPOTC",
                    otc=True,
                    day=SimpleNamespace(close=6.50, volume=1_000_000, otc=False),
                    prev_day=SimpleNamespace(volume=500_000),
                    last_trade=SimpleNamespace(price=6.50, tape=None),
                    last_quote=SimpleNamespace(bid_price=6.49, ask_price=6.51, tape=None),
                    min=None,
                ),
                # Missing/zero last_quote -> must NOT fabricate 0.0 spread; must be skipped
                SimpleNamespace(
                    ticker="UNQUOTED",
                    otc=False,
                    day=SimpleNamespace(close=6.80, volume=1_500_000, otc=False),
                    prev_day=SimpleNamespace(volume=600_000),
                    last_trade=SimpleNamespace(price=6.80, tape=3),
                    last_quote=SimpleNamespace(bid_price=0.0, ask_price=None, tape=3),
                    min=None,
                ),
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "test-poly-key")
    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", FakeSnapClient)
    by_sym = {c.symbol: c for c in DailyScanner(BotConfig()).scan()}
    assert set(by_sym) == {"NOTAPE", "TOPOTC"}
    assert by_sym["NOTAPE"].venue == "UNKNOWN" and by_sym["NOTAPE"].commission == 6.95
    assert by_sym["TOPOTC"].venue == "OTC" and by_sym["TOPOTC"].commission == 6.95


def test_polygon_quote_enrichment_is_bounded_sanitized_and_narrow_on_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    loader = HistoricalDataLoader(tmp_path / "cache")
    monkeypatch.setenv("POLYGON_API_KEY", "test-poly-key")
    monkeypatch.setattr("schwab_bot.data.feeds._MAX_POLYGON_QUOTES", 2)

    consumed = 0

    class BoundedQuoteClient:
        def __init__(self, api_key: str) -> None:
            pass

        def list_aggs(self, ticker, multiplier, timespan, from_, to, **kwargs):
            return [
                SimpleNamespace(
                    timestamp=1788269400000,
                    open=0.005,
                    high=0.006,
                    low=0.004,
                    close=0.005,
                    volume=5000,
                    otc=True,
                ),
                SimpleNamespace(
                    timestamp=1788269460000,
                    open=6.80,
                    high=6.85,
                    low=6.78,
                    close=6.82,
                    volume=9000,
                    otc=False,
                ),
            ]

        def list_quotes(self, ticker, **kwargs):
            nonlocal consumed
            # 1st quote is crossed (ask < bid); 2nd is valid; 3rd+ must never be consumed
            items = [
                SimpleNamespace(
                    sip_timestamp=1788269460000000000,
                    bid_price=6.85,
                    ask_price=6.80,
                    bid_size=100,
                    ask_size=100,
                ),
                SimpleNamespace(
                    sip_timestamp=1788269465000000000,
                    bid_price=6.81,
                    ask_price=6.83,
                    bid_size=200,
                    ask_size=200,
                ),
                SimpleNamespace(
                    sip_timestamp=1788269470000000000,
                    bid_price=6.82,
                    ask_price=6.84,
                    bid_size=200,
                    ask_size=200,
                ),
            ]
            for item in items:
                consumed += 1
                yield item

    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", BoundedQuoteClient)
    df = loader.load_bars("SUBP", date(2026, 9, 1), date(2026, 9, 1), source="polygon")
    assert consumed == 2
    assert (df["bid"] > 0.0).all()
    assert (df["ask"] >= df["bid"]).all()

    # Crossed/sub-zero quote enrichment direct sanitization check
    quotes_bad = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2026-09-01T13:30:00Z", "2026-09-01T13:31:00Z"], utc=True),
            "bid": [0.0, 6.85],
            "ask": [6.80, 6.80],
            "bid_size": [100, 100],
            "ask_size": [100, 100],
        }
    )
    sanitized = _enrich_bars_with_quotes(df, quotes_bad)
    assert (sanitized["bid"] > 0.0).all()
    assert (sanitized["ask"] >= sanitized["bid"]).all()

    # Expected BadResponse logs a warning and falls back cleanly
    class BadRespQuoteClient(BoundedQuoteClient):
        def list_quotes(self, ticker, **kwargs):
            raise BadResponse("not entitled to quotes")

    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", BadRespQuoteClient)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="schwab_bot.data.feeds"):
        fallback_df = loader.load_bars("FALLB", date(2026, 9, 1), date(2026, 9, 1), source="polygon")
    assert len(fallback_df) == 2
    assert (fallback_df["bid"] > 0.0).all()
    assert "Polygon quote enrichment unavailable" in caplog.text

    # AuthError and programming errors (TypeError) must propagate instead of being swallowed
    class AuthFailQuoteClient(BoundedQuoteClient):
        def list_quotes(self, ticker, **kwargs):
            raise AuthError("invalid API key")

    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", AuthFailQuoteClient)
    with pytest.raises(AuthError):
        loader.load_bars("AUTHFAIL", date(2026, 9, 1), date(2026, 9, 1), source="polygon")

    class BuggyQuoteClient(BoundedQuoteClient):
        def list_quotes(self, ticker, **kwargs):
            raise TypeError("bug in client call")

    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", BuggyQuoteClient)
    with pytest.raises(TypeError):
        loader.load_bars("BUGFAIL", date(2026, 9, 1), date(2026, 9, 1), source="polygon")


def test_polygon_multiday_quotes_not_starved_asof_tolerance_and_databento_sanitization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    loader = HistoricalDataLoader(tmp_path / "cache")

    # 1) _enrich_bars_with_quotes: 5-min tolerance & drop inverted/NaN instead of forging 0-spread
    t_day1_open = pd.Timestamp("2026-09-01T13:30:00Z")
    t_day1_late = pd.Timestamp("2026-09-01T15:30:00Z")  # 2h later -> outside 5min tolerance
    t_day2_open = pd.Timestamp("2026-09-02T13:30:00Z")
    bars_in = pd.DataFrame(
        {
            "ts_utc": [t_day1_open, t_day1_late, t_day2_open],
            "open": [6.80, 7.10, 7.20],
            "high": [6.82, 7.12, 7.22],
            "low": [6.78, 7.08, 7.18],
            "close": [6.80, 7.10, 7.20],
            "volume": [1000, 1000, 1000],
            "bid": [6.79, 7.09, 7.19],
            "ask": [6.81, 7.11, 7.21],
            "bid_size": [100, 100, 100],
            "ask_size": [100, 100, 100],
            "venue": ["NASDAQ", "NASDAQ", "NASDAQ"],
        }
    )
    quotes_in = pd.DataFrame(
        {
            "ts_utc": [
                t_day1_open - pd.Timedelta(seconds=10),
                t_day1_late - pd.Timedelta(seconds=5),  # Inverted -> MUST be dropped, NOT clamped to 0-spread!
                t_day2_open - pd.Timedelta(seconds=5),  # NaN -> MUST be dropped
            ],
            "bid": [6.77, 7.15, float("nan")],
            "ask": [6.83, 7.05, 7.25],
            "bid_size": [300, 200, 100],
            "ask_size": [400, 200, 100],
        }
    )
    enriched = _enrich_bars_with_quotes(bars_in, quotes_in)
    # Bar 0 gets fresh Day-1 quote (6.77 / 6.83)
    assert enriched.loc[0, "bid"] == pytest.approx(6.77)
    assert enriched.loc[0, "ask"] == pytest.approx(6.83)
    # Bar 1 must NOT get stale Bar 0 quote (2h old) and must NOT forge 7.15/7.15 from inverted quote; uses Bar 1 fallback
    assert enriched.loc[1, "bid"] == pytest.approx(7.09)
    assert enriched.loc[1, "ask"] == pytest.approx(7.11)
    # Bar 2 must NOT get stale Day-1 quote across days; uses Bar 2 fallback
    assert enriched.loc[2, "bid"] == pytest.approx(7.19)
    assert enriched.loc[2, "ask"] == pytest.approx(7.21)

    # 2) Multi-day Polygon fetch chunks windows so Day 1 volume doesn't starve Day 2 quotes
    monkeypatch.setenv("POLYGON_API_KEY", "test-poly-key")
    monkeypatch.setattr("schwab_bot.data.feeds._MAX_POLYGON_QUOTES", 2)

    class MultiDayPolygonClient:
        def __init__(self, api_key: str) -> None:
            pass

        def list_aggs(self, ticker, multiplier, timespan, from_, to, **kwargs):
            return [
                SimpleNamespace(
                    timestamp=int(t_day1_open.timestamp() * 1000),
                    open=6.80, high=6.82, low=6.78, close=6.80, volume=5000, otc=False,
                ),
                SimpleNamespace(
                    timestamp=int(t_day2_open.timestamp() * 1000),
                    open=7.20, high=7.22, low=7.18, close=7.20, volume=5000, otc=False,
                ),
            ]

        def list_quotes(self, ticker, timestamp_gte=None, timestamp_lte=None, timestamp_lt=None, **kwargs):
            gte_ts = pd.Timestamp(timestamp_gte)
            if gte_ts.tzinfo is None:
                gte_ts = gte_ts.tz_localize("UTC")
            day1_quotes = [
                SimpleNamespace(sip_timestamp=int((t_day1_open - pd.Timedelta(seconds=3)).value), bid_price=6.76, ask_price=6.84, bid_size=300, ask_size=300),
                SimpleNamespace(sip_timestamp=int((t_day1_open - pd.Timedelta(seconds=2)).value), bid_price=6.77, ask_price=6.83, bid_size=300, ask_size=300),
                SimpleNamespace(sip_timestamp=int((t_day1_open - pd.Timedelta(seconds=1)).value), bid_price=6.78, ask_price=6.82, bid_size=300, ask_size=300),
            ]
            day2_quotes = [
                SimpleNamespace(sip_timestamp=int((t_day2_open - pd.Timedelta(seconds=2)).value), bid_price=7.16, ask_price=7.24, bid_size=500, ask_size=500),
            ]
            # If called with full range starting on Day 1, Day 1 floods limit=2 and starves Day 2
            if gte_ts.date() <= date(2026, 9, 1):
                return day1_quotes + day2_quotes
            return day2_quotes

    monkeypatch.setattr("schwab_bot.data.feeds.RESTClient", MultiDayPolygonClient)
    multi_df = loader.load_bars("MULTI", date(2026, 9, 1), date(2026, 9, 2), source="polygon")
    assert len(multi_df) == 2
    assert multi_df.loc[1, "bid"] == pytest.approx(7.16)
    assert multi_df.loc[1, "ask"] == pytest.approx(7.24)

    # 3) Databento L1 & OHLCV loaders sanitize NaN, one-sided, non-positive, and inverted quotes/bars
    class FakeStore:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def to_df(self) -> pd.DataFrame:
            return self._df

    class DirtyDatabentoTimeseries:
        def get_range(self, dataset, start, end, symbols, schema, **kwargs):
            if schema == "mbp-1":
                idx = pd.to_datetime(
                    [
                        "2026-09-01T13:30:00Z",  # NaN bid (one-sided)
                        "2026-09-01T13:30:10Z",  # zero ask
                        "2026-09-01T13:30:20Z",  # inverted (bid > ask)
                        "2026-09-01T13:30:30Z",  # valid quote with NaN sizes/price
                    ],
                    utc=True,
                )
                return FakeStore(
                    pd.DataFrame(
                        {
                            "bid_px_00": [float("nan"), 6.80, 6.90, 6.82],
                            "ask_px_00": [6.85, 0.0, 6.80, 6.84],
                            "bid_sz_00": [100.0, 100.0, 100.0, float("nan")],
                            "ask_sz_00": [100.0, 100.0, 100.0, 200.0],
                            "price": [6.85, 6.80, 6.85, float("nan")],
                            "size": [10.0, 10.0, 10.0, float("nan")],
                        },
                        index=idx,
                    )
                )
            idx_bars = pd.to_datetime(["2026-09-01T13:30:00Z", "2026-09-01T13:31:00Z"], utc=True)
            return FakeStore(
                pd.DataFrame(
                    {
                        "open": [float("nan"), 6.81],
                        "high": [6.85, 6.85],
                        "low": [6.79, 6.80],
                        "close": [0.0, 6.83],
                        "volume": [float("nan"), 1200.0],
                    },
                    index=idx_bars,
                )
            )

    class DirtyDatabentoHistorical:
        def __init__(self, key: str) -> None:
            self.timeseries = DirtyDatabentoTimeseries()

    monkeypatch.setenv("DATABENTO_API_KEY", "test-db-key")
    monkeypatch.setattr("schwab_bot.data.feeds.DatabentoHistorical", DirtyDatabentoHistorical)
    clean_l1 = loader.load_l1_ticks("DIRTY", date(2026, 9, 1), date(2026, 9, 1), source="databento")
    assert len(clean_l1) == 1
    assert clean_l1.loc[0, "bid"] == pytest.approx(6.82)
    assert clean_l1.loc[0, "ask"] == pytest.approx(6.84)
    assert clean_l1.loc[0, "last_price"] == pytest.approx(6.83)

    clean_bars = loader.load_bars("DIRTY", date(2026, 9, 1), date(2026, 9, 1), source="databento")
    assert len(clean_bars) == 1
    assert clean_bars.loc[0, "bid"] == pytest.approx(6.82)
    assert clean_bars.loc[0, "ask"] == pytest.approx(6.84)


def test_polygon_scanner_falls_back_to_grouped_daily_on_not_authorized_and_propagates_auth_error(
    monkeypatch: pytest.MonkeyPatch,
):
    dates_queried: list[str] = []

    class FreeTierPolygonClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            raise BadResponse("NOT_AUTHORIZED: upgrade plan for snapshots")

        def get_grouped_daily_aggs(self, date: str, include_otc: bool = False, **kwargs):
            assert include_otc is False
            dates_queried.append(date)
            if len(dates_queried) == 1:
                # Latest trading day
                return [
                    SimpleNamespace(ticker="GOOD", close=7.10, volume=1_500_000, otc=False),
                    SimpleNamespace(ticker="PENY", close=3.40, volume=2_400_000, otc=False),
                    SimpleNamespace(ticker="HIGH", close=12.50, volume=5_000_000, otc=False),
                    SimpleNamespace(ticker="THIN", close=6.50, volume=100_000, otc=False),
                    SimpleNamespace(ticker="OTCX", close=6.50, volume=2_000_000, otc=True),
                    SimpleNamespace(ticker="ABC.W", close=6.50, volume=2_000_000, otc=False),
                ]
            # Previous trading day for RVOL
            return [
                SimpleNamespace(ticker="GOOD", close=7.00, volume=750_000, otc=False),
                SimpleNamespace(ticker="PENY", close=3.10, volume=800_000, otc=False),
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "free-tier-key")
    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", FreeTierPolygonClient)

    candidates = DailyScanner(BotConfig()).scan()
    assert len(dates_queried) == 2
    assert [c.symbol for c in candidates] == ["GOOD", "PENY"]
    assert candidates[0].tier == "PRIMARY_6_8"
    assert candidates[0].rvol == pytest.approx(2.0)
    assert candidates[0].venue == "UNKNOWN"
    assert candidates[0].commission == 6.95
    assert candidates[1].tier == "PENNY_UNDER_6"
    assert candidates[1].rvol == pytest.approx(3.0)
    assert candidates[1].venue == "UNKNOWN"
    assert candidates[1].commission == 6.95

    # AuthError must NOT be swallowed by the free-tier fallback
    class InvalidKeyPolygonClient:
        def __init__(self, api_key: str) -> None:
            pass

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            raise AuthError("invalid API key")

    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", InvalidKeyPolygonClient)
    with pytest.raises(AuthError):
        DailyScanner(BotConfig()).scan()


def test_databento_bars_prefers_bbo_1m_over_mbp_1_and_caches_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    loader = HistoricalDataLoader(tmp_path / "cache")
    schemas_requested: list[str] = []

    class FakeStore:
        def __init__(self, df: pd.DataFrame) -> None:
            self._df = df

        def to_df(self) -> pd.DataFrame:
            return self._df

    class BboFirstTimeseries:
        def get_range(self, dataset, start, end, symbols, schema, **kwargs):
            schemas_requested.append(schema)
            if schema == "ohlcv-1m":
                idx = pd.to_datetime(["2026-09-01T13:30:00Z", "2026-09-01T13:31:00Z"], utc=True)
                return FakeStore(
                    pd.DataFrame(
                        {
                            "open": [6.80, 6.84],
                            "high": [6.85, 6.88],
                            "low": [6.79, 6.83],
                            "close": [6.84, 6.87],
                            "volume": [10_000, 15_000],
                        },
                        index=idx,
                    )
                )
            if schema == "bbo-1m":
                idx = pd.to_datetime(["2026-09-01T13:30:00Z", "2026-09-01T13:31:00Z"], utc=True)
                idx.name = "ts_recv"
                return FakeStore(
                    pd.DataFrame(
                        {
                            "bid_px_00": [6.83, 6.86],
                            "ask_px_00": [6.85, 6.88],
                            "bid_sz_00": [400, 700],
                            "ask_sz_00": [500, 300],
                        },
                        index=idx,
                    )
                )
            raise AssertionError(f"Expensive schema {schema!r} must not be requested when bbo-1m succeeds")

    class FakeBboHistorical:
        def __init__(self, key: str) -> None:
            self.timeseries = BboFirstTimeseries()

    monkeypatch.setenv("DATABENTO_API_KEY", "test-db-key")
    monkeypatch.setattr("schwab_bot.data.feeds.DatabentoHistorical", FakeBboHistorical)

    df = loader.load_bars("SOFI", date(2026, 9, 1), date(2026, 9, 1), source="databento")
    assert schemas_requested == ["ohlcv-1m", "bbo-1m"]
    assert len(df) == 2
    assert df.loc[0, "bid"] == pytest.approx(6.83)
    assert df.loc[0, "ask"] == pytest.approx(6.85)
    assert int(df.loc[0, "bid_size"]) == 400
    assert int(df.loc[1, "ask_size"]) == 300
    assert len(list((tmp_path / "cache").glob("bbo1m_SOFI_*.parquet"))) == 1


def test_daily_scanner_hardened_liquidity_spread_and_range_filters(
    monkeypatch: pytest.MonkeyPatch,
):
    """Hardened scanner rejects KVHI-style 1-day spikes, >0.50% spreads, and NOK/ITUB-style low range."""
    raw = [
        # Ideal CIFR-like candidate: $6.80, tight 0.15% spread, strong 2-day vol, 11% daily range
        {
            "symbol": "CIFR",
            "venue": "NASDAQ",
            "price": 6.80,
            "high": 7.20,
            "low": 6.45,
            "volume": 4_500_000,
            "prev_volume": 3_800_000,
            "rvol": 1.18,
            "bid": 6.80,
            "ask": 6.81,
        },
        # KVHI-style 1-day volume spike trap: today 600k, yesterday 8k -> MUST reject
        {
            "symbol": "KVHI",
            "venue": "NASDAQ",
            "price": 6.50,
            "high": 7.10,
            "low": 6.20,
            "volume": 600_000,
            "prev_volume": 8_000,
            "rvol": 75.0,
            "bid": 6.49,
            "ask": 6.51,
        },
        # Wide spread primary (>0.50%): $6.00 with $0.05 spread = 0.83% -> MUST reject
        {
            "symbol": "WIDE5",
            "venue": "NASDAQ",
            "price": 6.00,
            "high": 6.40,
            "low": 5.90,
            "volume": 1_200_000,
            "prev_volume": 900_000,
            "rvol": 1.33,
            "bid": 5.98,
            "ask": 6.03,
        },
        # NOK/ITUB-style flat stock: 3.0% daily range (<6.0% floor) -> MUST reject
        {
            "symbol": "FLAT",
            "venue": "NYSE",
            "price": 6.60,
            "high": 6.70,
            "low": 6.50,
            "volume": 8_000_000,
            "prev_volume": 7_500_000,
            "rvol": 1.07,
            "bid": 6.59,
            "ask": 6.60,
        },
    ]
    cfg = BotConfig()
    assert cfg.scanner_max_spread_pct == pytest.approx(0.005)
    assert cfg.scanner_min_volume == 500_000
    assert cfg.scanner_min_prev_volume == 250_000
    assert cfg.scanner_min_daily_range_pct == pytest.approx(0.06)

    candidates = DailyScanner(cfg, snapshot_provider=lambda: raw).scan()
    assert [c.symbol for c in candidates] == ["CIFR"]
    assert candidates[0].daily_range_pct == pytest.approx((7.20 - 6.45) / 6.80)
    assert candidates[0].prev_volume == 3_800_000

    # Grouped-daily Polygon fallback also enforces 2-day volume & daily range when high/low present
    calls = 0

    class HardenedGroupedClient:
        def __init__(self, api_key: str) -> None:
            pass

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            raise BadResponse("NOT_AUTHORIZED")

        def get_grouped_daily_aggs(self, date: str, include_otc: bool = False, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return [
                    SimpleNamespace(ticker="HOTX", open=6.50, high=7.20, low=6.40, close=6.90, volume=2_500_000, otc=False),
                    SimpleNamespace(ticker="SPIK", open=6.40, high=7.10, low=6.20, close=6.80, volume=900_000, otc=False),
                    SimpleNamespace(ticker="SLOW", open=6.55, high=6.70, low=6.50, close=6.60, volume=6_000_000, otc=False),
                ]
            return [
                SimpleNamespace(ticker="HOTX", open=6.30, high=6.85, low=6.20, close=6.55, volume=1_800_000, otc=False),
                SimpleNamespace(ticker="SPIK", open=6.30, high=6.50, low=6.25, close=6.40, volume=12_000, otc=False),
                SimpleNamespace(ticker="SLOW", open=6.50, high=6.62, low=6.46, close=6.55, volume=5_500_000, otc=False),
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "test-key")
    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", HardenedGroupedClient)
    grouped_candidates = DailyScanner(cfg).scan()
    assert [c.symbol for c in grouped_candidates] == ["HOTX"]
    assert grouped_candidates[0].daily_range_pct is not None
    assert grouped_candidates[0].daily_range_pct >= 0.06


def test_enrich_bars_with_quotes_uses_bar_close_quote_not_bar_open_lookahead():
    """Bar [15:05:00, 15:06:00) must match the 15:05:59 close quote, NOT 15:04:58 open quote."""
    bars_in = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2026-09-14T15:05:00Z", "2026-09-14T15:06:00Z"], utc=True),
            "open": [15.775, 15.880],
            "high": [15.900, 16.020],
            "low": [15.775, 15.880],
            "close": [15.880, 15.950],
            "volume": [10000, 12000],
            "bid": [15.87, 15.94],
            "ask": [15.89, 15.96],
            "bid_size": [100, 100],
            "ask_size": [100, 100],
            "venue": ["NASDAQ", "NASDAQ"],
        }
    )
    quotes_in = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(
                [
                    "2026-09-14T15:04:58.323Z",  # Prior bar close (= 15:05 OPEN) -> MUST NOT match 15:05 bar!
                    "2026-09-14T15:05:59.440Z",  # Real 15:05 bar close quote -> MUST match 15:05 bar!
                    "2026-09-14T15:06:00.000Z",  # Start of 15:06 bar -> MUST NOT leak into 15:05 bar!
                    "2026-09-14T15:06:59.588Z",  # Real 15:06 bar close quote -> MUST match 15:06 bar!
                ],
                utc=True,
            ),
            "bid": [15.78, 15.87, 15.99, 15.94],
            "ask": [15.79, 15.89, 16.01, 15.96],
            "bid_size": [100, 200, 300, 400],
            "ask_size": [100, 250, 350, 450],
        }
    )
    enriched = _enrich_bars_with_quotes(bars_in, quotes_in)
    assert enriched.loc[0, "bid"] == pytest.approx(15.87)
    assert enriched.loc[0, "ask"] == pytest.approx(15.89)
    assert int(enriched.loc[0, "bid_size"]) == 200
    assert enriched.loc[1, "bid"] == pytest.approx(15.94)
    assert enriched.loc[1, "ask"] == pytest.approx(15.96)
    assert int(enriched.loc[1, "bid_size"]) == 400




