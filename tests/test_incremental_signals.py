"""Bar-for-bar parity and edge-case tests for O(1) incremental signal engines."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from schwab_bot.config import SessionMode
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.engine.session import SessionPolicy, parse_hhmm_to_sec
from schwab_bot.strategies import STRATEGY_REGISTRY
from schwab_bot.strategies.incremental import (
    BarEvent,
    QuoteEvent,
    create_signal_engine,
)


def _df_to_bar_events(df: pd.DataFrame, venue: str = "NASDAQ") -> list[BarEvent]:
    events: list[BarEvent] = []
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.ts_utc).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        bid = float(getattr(row, "bid", max(1e-4, float(row.close) - 0.01)))
        ask = float(getattr(row, "ask", max(bid, float(row.close) + 0.01)))
        bid_size = int(getattr(row, "bid_size", 100))
        ask_size = int(getattr(row, "ask_size", 100))
        events.append(
            BarEvent.from_utc(
                ts_utc=ts,
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                bid=bid,
                ask=ask,
                bid_size=bid_size,
                ask_size=ask_size,
                venue=venue,
            )
        )
    return events


@pytest.mark.parametrize("strategy_name", sorted(STRATEGY_REGISTRY))
def test_incremental_engine_matches_vectorized_df_bar_for_bar(
    tmp_path,
    strategy_name: str,
) -> None:
    loader = HistoricalDataLoader(tmp_path / "cache")
    df = loader.generate_synthetic_fixture(symbol="XYZ", venue="NASDAQ", weeks=2, seed=42)
    strat_cls = STRATEGY_REGISTRY[strategy_name]
    params = dict(strat_cls.meta().default_params)

    sig_df = strat_cls.evaluate_signals_df(df, params)
    engine = strat_cls.create_signal_engine(params)
    events = _df_to_bar_events(df)

    assert len(events) == len(sig_df)
    for idx, bar in enumerate(events):
        out = engine.on_bar(bar)
        row = sig_df.iloc[idx]
        assert out.enter_long is bool(row["enter_long"]), f"{strategy_name} enter mismatch at {idx}"
        if strategy_name == "rsi_bb_reversion":
            # Incremental emits base_exit = is_eod | (close >= bb_mid); StrategyCore enforces max_hold_bars.
            is_eod = bar.et_seconds_from_midnight >= parse_hhmm_to_sec("15:55")
            bb_mid_ready = idx >= int(params["bb_period"]) - 1
            expected_exit = is_eod or (bb_mid_ready and bar.close >= float(row["bb_mid"]))
            assert out.exit_long is expected_exit, f"rsi_bb base_exit mismatch at {idx}"
        else:
            assert out.exit_long is bool(row["exit_long"]), f"{strategy_name} exit mismatch at {idx}"

        assert out.target_move_per_share == pytest.approx(float(row["target_move_per_share"]), abs=1e-10)
        assert out.stop_pct == pytest.approx(float(row["stop_pct"]), abs=1e-10)

        for key, val in out.indicators.items():
            ref_val = row[key]
            if pd.notna(ref_val):
                assert val == pytest.approx(float(ref_val), abs=1e-10), (
                    f"{strategy_name} indicator {key} mismatch at {idx}: {val} vs {ref_val}"
                )


def test_incremental_subpenny_and_zero_volume_edge_bars() -> None:
    start = datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc)  # 09:30 ET
    rows = []
    for i in range(40):
        px = 0.45 + 0.002 * (i % 7)
        rows.append(
            {
                "ts_utc": start + timedelta(minutes=i),
                "open": px - 0.001,
                "high": px + 0.003,
                "low": px - 0.003,
                "close": px,
                "volume": 0.0 if i in (0, 5, 10) else 5000.0 + i * 200.0,
                "bid": px - 0.0005,
                "ask": px + 0.0005,
                "bid_size": 800,
                "ask_size": 200,
            }
        )
    df = pd.DataFrame(rows)
    for name, strat_cls in STRATEGY_REGISTRY.items():
        params = dict(strat_cls.meta().default_params)
        sig_df = strat_cls.evaluate_signals_df(df, params)
        engine = create_signal_engine(name, params)
        for idx, bar in enumerate(_df_to_bar_events(df)):
            out = engine.on_bar(bar)
            assert out.enter_long is bool(sig_df.iloc[idx]["enter_long"])
            assert out.target_move_per_share == pytest.approx(
                float(sig_df.iloc[idx]["target_move_per_share"]), abs=1e-10
            )


def test_micro_momentum_incremental_quote_entry_hook_within_60s() -> None:
    params = dict(STRATEGY_REGISTRY["micro_momentum"].meta().default_params)
    engine = create_signal_engine("micro_momentum", params)
    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    # Seed 5 low-volume bars then 1 volume-burst bar
    for i in range(5):
        engine.on_bar(
            BarEvent.from_utc(
                ts_utc=base_ts + timedelta(minutes=i),
                open=5.00,
                high=5.02,
                low=4.99,
                close=5.01,
                volume=1000.0,
                bid=5.00,
                ask=5.01,
                bid_size=100,
                ask_size=100,
                venue="NASDAQ",
            )
        )
    burst_ts = base_ts + timedelta(minutes=5)
    engine.on_bar(
        BarEvent.from_utc(
            ts_utc=burst_ts,
            open=5.01,
            high=5.04,
            low=5.00,
            close=5.03,
            volume=5000.0,
            bid=5.02,
            ask=5.03,
            bid_size=100,
            ask_size=100,  # neutral at bar close -> no bar entry
            venue="NASDAQ",
        )
    )
    # 15 seconds later: strong bid imbalance quote triggers quote entry
    q_ok = QuoteEvent(
        ts_utc_ns=int((burst_ts + timedelta(seconds=15)).timestamp() * 1_000_000_000),
        bid_ticks=50_200,
        ask_ticks=50_300,
        bid_size=900,
        ask_size=100,
        venue="NASDAQ",
    )
    sig = engine.evaluate_quote_entry(q_ok)
    assert sig is not None
    assert sig.limit_price_ticks == 50_300
    assert sig.stop_price_ticks > 0

    # 65 seconds later: stale volume burst -> None
    q_late = QuoteEvent(
        ts_utc_ns=int((burst_ts + timedelta(seconds=65)).timestamp() * 1_000_000_000),
        bid_ticks=50_200,
        ask_ticks=50_300,
        bid_size=900,
        ask_size=100,
        venue="NASDAQ",
    )
    assert engine.evaluate_quote_entry(q_late) is None


def test_incremental_engine_supports_overnight_24_5_session_policy() -> None:
    overnight = SessionPolicy(
        mode=SessionMode.CONTINUOUS_24_5,
        entry_start_sec=parse_hhmm_to_sec("20:00"),
        entry_end_sec=parse_hhmm_to_sec("04:00"),
        flatten_sec=None,
        weekend_flatten_weekday=4,
        weekend_flatten_sec=parse_hhmm_to_sec("19:55"),
        vwap_reset_sec=parse_hhmm_to_sec("09:30"),
        order_session="SEAMLESS",
    )
    params = dict(STRATEGY_REGISTRY["micro_momentum"].meta().default_params)
    engine = create_signal_engine("micro_momentum", params, session_policy=overnight)
    # 22:00 ET = 03:00 UTC next day in January (EST = UTC-5)
    ts_utc = datetime(2026, 1, 6, 3, 0, tzinfo=timezone.utc)
    for i in range(4):
        bar = BarEvent.from_utc(
            ts_utc=ts_utc + timedelta(minutes=i),
            open=5.00,
            high=5.02,
            low=4.99,
            close=5.01,
            volume=1000.0 if i < 3 else 4000.0,
            bid=5.00,
            ask=5.01,
            bid_size=800 if i == 3 else 100,
            ask_size=100,
            venue="NASDAQ",
        )
        sig = engine.on_bar(bar)
    assert sig.enter_long is True
    assert sig.exit_long is False
