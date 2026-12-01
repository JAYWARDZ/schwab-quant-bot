from datetime import date, time
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from schwab_bot.config import BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import DailyScanner, ScannerCandidate, WatchlistStore


def test_daily_scanner_filters_price_tiers_and_respects_watchlist_edits(tmp_path: Path):
    raw = [
        {"symbol": "GOOD", "venue": "NASDAQ", "price": 7.10, "volume": 1_200_000, "rvol": 2.3, "bid": 7.09, "ask": 7.11},
        {"symbol": "PENNY", "venue": "OTC", "price": 2.10, "volume": 900_000, "rvol": 4.5, "bid": 2.08, "ask": 2.12},
        {"symbol": "TOOHIGH", "venue": "NYSE", "price": 8.25, "volume": 5_000_000, "rvol": 3.0, "bid": 8.24, "ask": 8.26},
        {"symbol": "ILLIQ", "venue": "NASDAQ", "price": 6.50, "volume": 50_000, "rvol": 1.0, "bid": 6.40, "ask": 6.60},
    ]
    scanner = DailyScanner(BotConfig(), snapshot_provider=lambda: raw)
    candidates = scanner.scan()
    by_sym = {c.symbol: c for c in candidates}
    assert set(by_sym) == {"GOOD", "PENNY"}
    assert by_sym["GOOD"].tier == "PRIMARY_6_8" and by_sym["GOOD"].commission == 0.0
    assert by_sym["PENNY"].tier == "PENNY_UNDER_6" and by_sym["PENNY"].commission == 6.95

    store = WatchlistStore(tmp_path / "wl.db", max_active=2)
    store.blacklist("PENNY")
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
