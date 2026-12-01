from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from schwab_bot.config import AccountMode, BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.engine.risk_guard import ModeSwitchDeniedError
from schwab_bot.explainability.models import DecisionEventType, ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier, SweepCandidate, VectorBTSweeper
from schwab_bot.lab.weekly_metrics import (
    WeeklyScorecard,
    WeeklyWindowResult,
    build_walk_forward_splits,
    compute_weekly_scorecard,
)


def test_weekly_scorecard_gross_to_net_waterfall_and_weekly_win_rate():
    trades = pd.DataFrame(
        [
            {
                "exit_ts": datetime(2026, 10, 6, 15, 0, tzinfo=timezone.utc),
                "gross_pnl": 50.0,
                "spread_cost": 4.0,
                "commission_cost": 0.0,
            },
            {
                "exit_ts": datetime(2026, 10, 7, 15, 0, tzinfo=timezone.utc),
                "gross_pnl": -10.0,
                "spread_cost": 2.0,
                "commission_cost": 0.0,
            },
            {
                "exit_ts": datetime(2026, 10, 14, 15, 0, tzinfo=timezone.utc),
                "gross_pnl": 5.0,
                "spread_cost": 3.0,
                "commission_cost": 13.90,
            },
        ]
    )
    card = compute_weekly_scorecard(trades, starting_equity=2000.0)
    assert isinstance(card, WeeklyScorecard)
    assert len(card.weeks) == 2
    assert isinstance(card.weeks[0], WeeklyWindowResult)
    assert card.weeks[0].net_pnl == pytest.approx(34.0)
    assert card.weeks[0].net_positive is True
    assert card.weeks[1].net_pnl == pytest.approx(-11.90)
    assert card.weeks[1].net_positive is False
    assert card.weekly_win_rate == pytest.approx(0.5)
    assert card.gross_pnl - card.total_spread_cost - card.total_commission_cost == pytest.approx(
        card.total_net_pnl
    )


def test_weekly_scorecard_empty_validation_and_intraday_drawdown():
    empty_card = compute_weekly_scorecard(pd.DataFrame(), starting_equity=2000.0)
    assert empty_card.weeks == []
    assert empty_card.total_net_pnl == 0.0
    assert empty_card.weekly_win_rate == 0.0
    assert empty_card.worst_week_return_pct == 0.0
    assert empty_card.gross_pnl == 0.0
    assert empty_card.total_spread_cost == 0.0
    assert empty_card.total_commission_cost == 0.0

    with pytest.raises(ValueError, match="starting_equity"):
        compute_weekly_scorecard(pd.DataFrame(), starting_equity=0.0)

    # Same-day trades: +40.00 -> -25.00 net => intraday peak 2040.0, trough 2015.0 => DD = 25/2040*100
    same_day = pd.DataFrame(
        [
            {
                "exit_ts": datetime(2026, 10, 5, 14, 30, tzinfo=timezone.utc),
                "gross_pnl": 42.0,
                "spread_cost": 2.0,
                "commission_cost": 0.0,
            },
            {
                "exit_ts": datetime(2026, 10, 5, 16, 0, tzinfo=timezone.utc),
                "gross_pnl": -23.0,
                "spread_cost": 2.0,
                "commission_cost": 0.0,
            },
        ]
    )
    dd_card = compute_weekly_scorecard(same_day, starting_equity=2000.0)
    assert len(dd_card.weeks) == 1
    w0 = dd_card.weeks[0]
    assert w0.week_start == date(2026, 10, 5)
    assert w0.week_end == date(2026, 10, 9)
    assert w0.trades == 2
    assert w0.net_pnl == pytest.approx(15.0)
    assert w0.net_return_pct == pytest.approx(15.0 / 2000.0 * 100.0)
    assert w0.max_intraday_drawdown_pct == pytest.approx(25.0 / 2040.0 * 100.0)
    assert dd_card.worst_week_return_pct == pytest.approx(w0.net_return_pct)


def test_walk_forward_splits_chronological_and_no_leakage(tmp_path: Path):
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture(
        "XYZ", "NASDAQ", weeks=5, seed=11
    )
    splits = build_walk_forward_splits(df, train_weeks=3, test_weeks=1)
    assert len(splits) >= 1
    for train_df, test_df in splits:
        assert not train_df.empty and not test_df.empty
        assert pd.to_datetime(train_df["ts_utc"], utc=True).max() < pd.to_datetime(
            test_df["ts_utc"], utc=True
        ).min()

    # Too few weeks returns empty list cleanly
    short_df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture(
        "XYZ", "NASDAQ", weeks=2, seed=11
    )
    assert build_walk_forward_splits(short_df, train_weeks=3, test_weeks=1) == []


def test_vectorbt_sweep_walk_forward_and_nautilus_verifier_emit_explanations(tmp_path: Path):
    cfg = BotConfig()
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture(
        "XYZ", "NASDAQ", weeks=5, seed=11
    )
    splits = build_walk_forward_splits(df, train_weeks=3, test_weeks=1)
    assert len(splits) >= 1
    sweeper = VectorBTSweeper(cfg)
    results = sweeper.sweep(
        "vwap_pullback", df, starting_equity=2000.0, spread_multipliers=(1.0, 2.0)
    )
    assert len(results) >= 2
    assert all(isinstance(r, SweepCandidate) for r in results)
    assert all(r.out_of_sample_scorecard is not None for r in results)

    # Verify spread stress test increases spread cost per unit for identical params
    by_mult: dict[float, SweepCandidate] = {}
    first_params = results[0].params
    for cand in results:
        if cand.params == first_params:
            by_mult[cand.spread_multiplier] = cand
    assert set(by_mult) == {1.0, 2.0}
    if by_mult[1.0].scorecard.total_spread_cost > 0.0:
        assert by_mult[2.0].scorecard.total_spread_cost >= by_mult[1.0].scorecard.total_spread_cost
        assert by_mult[2.0].scorecard.total_net_pnl <= by_mult[1.0].scorecard.total_net_pnl + 1e-6

    best = results[0]
    store = ExplanationStore(tmp_path / "v.db", tmp_path / "v.jsonl")
    card, explanations = NautilusVerifier(cfg).verify(
        "vwap_pullback", best.params, df, 2000.0, store
    )
    assert len(card.weeks) >= 1
    assert card.gross_pnl - card.total_spread_cost - card.total_commission_cost == pytest.approx(
        card.total_net_pnl
    )
    assert len(explanations) >= 2
    assert all(isinstance(e.narrative, str) and len(e.narrative) > 10 for e in explanations)
    assert len(store.query(symbol="XYZ", limit=500)) == len(explanations)


def test_nautilus_verifier_otc_commissions_and_option_b_pdt_enforcement(tmp_path: Path):
    loader = HistoricalDataLoader(tmp_path / "c")
    df_otc = loader.generate_synthetic_fixture("ABC", "OTC", weeks=1, seed=11)

    # Under default min_reward_to_cost_ratio=2.5, OTC $13.90 RT fee blocks entries cleanly
    store_blocked = ExplanationStore(tmp_path / "otc_blk.db", tmp_path / "otc_blk.jsonl")
    card_blk, exps_blk = NautilusVerifier(BotConfig()).verify(
        "vwap_pullback", {"target_pct": 0.015}, df_otc, 2000.0, store_blocked
    )
    assert card_blk.weeks == []
    assert any(e.event_type == DecisionEventType.SKIPPED_COST_GATE for e in exps_blk)

    # When target_pct clears cost gate, OTC charges exact $6.95/side ($13.90 round trip)
    cfg_otc = BotConfig(min_reward_to_cost_ratio=1.0)
    store_otc = ExplanationStore(tmp_path / "otc.db", tmp_path / "otc.jsonl")
    card_otc, _ = NautilusVerifier(cfg_otc).verify(
        "vwap_pullback", {"target_pct": 0.15}, df_otc, 2000.0, store_otc
    )
    closed_trades = sum(w.trades for w in card_otc.weeks)
    assert closed_trades >= 1
    assert card_otc.total_commission_cost == pytest.approx(closed_trades * 13.90)
    assert card_otc.gross_pnl - card_otc.total_spread_cost - card_otc.total_commission_cost == pytest.approx(
        card_otc.total_net_pnl
    )

    # Option B requires starting_equity >= pdt_unlock_floor ($25,500)
    cfg_b = BotConfig(mode=AccountMode.OPTION_B_HIGH_TURNOVER_1X)
    df_nq = loader.generate_synthetic_fixture("XYZ", "NASDAQ", weeks=1, seed=11)
    with pytest.raises(ModeSwitchDeniedError):
        NautilusVerifier(cfg_b).verify(
            "vwap_pullback",
            {},
            df_nq,
            25000.0,
            ExplanationStore(tmp_path / "b_fail.db", tmp_path / "b_fail.jsonl"),
        )

    store_b = ExplanationStore(tmp_path / "b_ok.db", tmp_path / "b_ok.jsonl")
    card_b, exps_b = NautilusVerifier(cfg_b).verify(
        "vwap_pullback", {}, df_nq, 26000.0, store_b
    )
    assert len(card_b.weeks) >= 1
    assert all(e.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X for e in exps_b)


def test_vectorbt_sweeper_supports_all_four_strategies_and_edge_cases(tmp_path: Path):
    cfg = BotConfig()
    sweeper = VectorBTSweeper(cfg)
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture(
        "XYZ", "NASDAQ", weeks=2, seed=7
    )

    for name in ("vwap_pullback", "orb_breakout", "rsi_bb_reversion", "micro_momentum"):
        cands = sweeper.sweep(name, df, starting_equity=2000.0, spread_multipliers=(1.0,))
        assert len(cands) >= 2
        assert all(c.out_of_sample_scorecard is None for c in cands)
        top = cands[0]
        assert top.scorecard.gross_pnl - top.scorecard.total_spread_cost - top.scorecard.total_commission_cost == pytest.approx(
            top.scorecard.total_net_pnl
        )

    empty_df = df.iloc[0:0].copy()
    empty_cands = sweeper.sweep("orb_breakout", empty_df, starting_equity=2000.0)
    assert len(empty_cands) >= 2
    assert all(c.scorecard.weeks == [] for c in empty_cands)

    with pytest.raises(ValueError, match="Unknown strategy"):
        sweeper.sweep("nonexistent", df, starting_equity=2000.0)

    with pytest.raises(ValueError, match="starting_equity"):
        sweeper.sweep("vwap_pullback", df, starting_equity=0.0)


def test_vectorbt_sweeper_does_not_fallback_to_in_sample_when_oos_has_zero_trades():
    # Direct _rank_key verification: 0 OOS trades must NOT fall back to in-sample scorecard.
    empty_oos = WeeklyScorecard(
        weeks=[],
        total_net_pnl=0.0,
        weekly_win_rate=0.0,
        worst_week_return_pct=0.0,
        gross_pnl=0.0,
        total_spread_cost=0.0,
        total_commission_cost=0.0,
    )
    overfit_zero_oos = SweepCandidate(
        strategy="vwap_pullback",
        params={"min_rvol": 1.8},
        spread_multiplier=1.0,
        scorecard=WeeklyScorecard(
            weeks=[
                WeeklyWindowResult(
                    week_start=date(2026, 10, 5),
                    week_end=date(2026, 10, 9),
                    trades=3,
                    gross_pnl=100.0,
                    spread_cost=1.0,
                    commission_cost=0.0,
                    net_pnl=99.0,
                    net_return_pct=4.95,
                    max_intraday_drawdown_pct=0.0,
                    net_positive=True,
                )
            ],
            total_net_pnl=99.0,
            weekly_win_rate=1.0,
            worst_week_return_pct=4.95,
            gross_pnl=100.0,
            total_spread_cost=1.0,
            total_commission_cost=0.0,
        ),
        out_of_sample_scorecard=empty_oos,
    )
    oos_profitable = SweepCandidate(
        strategy="vwap_pullback",
        params={"min_rvol": 1.1},
        spread_multiplier=1.0,
        scorecard=WeeklyScorecard(
            weeks=[
                WeeklyWindowResult(
                    week_start=date(2026, 10, 5),
                    week_end=date(2026, 10, 9),
                    trades=2,
                    gross_pnl=6.0,
                    spread_cost=1.0,
                    commission_cost=0.0,
                    net_pnl=5.0,
                    net_return_pct=0.25,
                    max_intraday_drawdown_pct=0.0,
                    net_positive=True,
                )
            ],
            total_net_pnl=5.0,
            weekly_win_rate=1.0,
            worst_week_return_pct=0.25,
            gross_pnl=6.0,
            total_spread_cost=1.0,
            total_commission_cost=0.0,
        ),
        out_of_sample_scorecard=WeeklyScorecard(
            weeks=[
                WeeklyWindowResult(
                    week_start=date(2026, 10, 26),
                    week_end=date(2026, 10, 30),
                    trades=1,
                    gross_pnl=12.5,
                    spread_cost=0.5,
                    commission_cost=0.0,
                    net_pnl=12.0,
                    net_return_pct=0.60,
                    max_intraday_drawdown_pct=0.0,
                    net_positive=True,
                )
            ],
            total_net_pnl=12.0,
            weekly_win_rate=1.0,
            worst_week_return_pct=0.60,
            gross_pnl=12.5,
            total_spread_cost=0.5,
            total_commission_cost=0.0,
        ),
    )
    ranked = sorted([overfit_zero_oos, oos_profitable], key=VectorBTSweeper._rank_key)
    assert ranked[0].params["min_rvol"] == pytest.approx(1.1)

    # When out_of_sample_scorecard is None (insufficient weeks for splits), ranking falls back to scorecard.
    no_oos_high = overfit_zero_oos.model_copy(update={"out_of_sample_scorecard": None})
    no_oos_low = oos_profitable.model_copy(update={"out_of_sample_scorecard": None})
    assert sorted([no_oos_low, no_oos_high], key=VectorBTSweeper._rank_key)[0].params[
        "min_rvol"
    ] == pytest.approx(1.8)

    # End-to-end sweep verification across 4 weeks:
    # Weeks 1-3 reward min_rvol=1.8 (high-RVOL gain + low-RVOL loss);
    # Week 4 (OOS) only triggers moderate-RVOL (~1.45x) gain, giving min_rvol=1.8 zero OOS trades.
    et_tz = ZoneInfo("America/New_York")
    mondays = [date(2026, 10, 5) + timedelta(days=7 * w) for w in range(4)]
    bar_rows: list[dict] = []
    for w_idx, day in enumerate(mondays):
        open_et = datetime(day.year, day.month, day.day, 9, 30, tzinfo=et_tz)
        # 25 bars establishing an uptrend (ema_fast > ema_slow) with baseline volume=1000
        for m in range(25):
            px = round(6.50 + 0.02 * m, 2)
            bar_rows.append(
                {
                    "ts_utc": (open_et + timedelta(minutes=m)).astimezone(timezone.utc),
                    "open": px - 0.01,
                    "high": px + 0.01,
                    "low": px - 0.01,
                    "close": px,
                    "volume": 1000,
                    "bid": px - 0.01,
                    "ask": px + 0.01,
                    "bid_size": 500,
                    "ask_size": 500,
                    "venue": "NASDAQ",
                }
            )
        # Bar 25: pullback to VWAP with moderate RVOL (~1.45x)
        # In Weeks 1-3 this loses money; in Week 4 (OOS) it wins.
        vwap_est = 6.74
        bar_rows.append(
            {
                "ts_utc": (open_et + timedelta(minutes=25)).astimezone(timezone.utc),
                "open": 6.95,
                "high": 6.95,
                "low": vwap_est - 0.01,
                "close": vwap_est + 0.01,
                "volume": 1500,
                "bid": vwap_est,
                "ask": vwap_est + 0.02,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            }
        )
        next_close = 6.92 if w_idx == 3 else 6.60
        bar_rows.append(
            {
                "ts_utc": (open_et + timedelta(minutes=26)).astimezone(timezone.utc),
                "open": vwap_est + 0.01,
                "high": max(vwap_est + 0.02, next_close + 0.02),
                "low": min(vwap_est, next_close - 0.01),
                "close": next_close,
                "volume": 1000,
                "bid": next_close - 0.01,
                "ask": next_close + 0.01,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            }
        )
        if w_idx < 3:
            # Recover uptrend and produce a high-RVOL (>= 3x) profitable VWAP pullback in-sample
            for m in range(27, 36):
                px = round(6.85 + 0.02 * (m - 27), 2)
                bar_rows.append(
                    {
                        "ts_utc": (open_et + timedelta(minutes=m)).astimezone(timezone.utc),
                        "open": px - 0.01,
                        "high": px + 0.01,
                        "low": px - 0.01,
                        "close": px,
                        "volume": 1000,
                        "bid": px - 0.01,
                        "ask": px + 0.01,
                        "bid_size": 500,
                        "ask_size": 500,
                        "venue": "NASDAQ",
                    }
                )
            bar_rows.append(
                {
                    "ts_utc": (open_et + timedelta(minutes=36)).astimezone(timezone.utc),
                    "open": 7.00,
                    "high": 7.01,
                    "low": 6.76,
                    "close": 6.80,
                    "volume": 5000,
                    "bid": 6.79,
                    "ask": 6.81,
                    "bid_size": 500,
                    "ask_size": 500,
                    "venue": "NASDAQ",
                }
            )
            bar_rows.append(
                {
                    "ts_utc": (open_et + timedelta(minutes=37)).astimezone(timezone.utc),
                    "open": 6.81,
                    "high": 7.05,
                    "low": 6.81,
                    "close": 7.03,
                    "volume": 1000,
                    "bid": 7.02,
                    "ask": 7.04,
                    "bid_size": 500,
                    "ask_size": 500,
                    "venue": "NASDAQ",
                }
            )
        # 15:55 ET EOD flat bar closes any remaining position cleanly
        eod_et = datetime(day.year, day.month, day.day, 15, 55, tzinfo=et_tz)
        bar_rows.append(
            {
                "ts_utc": eod_et.astimezone(timezone.utc),
                "open": 6.90,
                "high": 6.91,
                "low": 6.89,
                "close": 6.90,
                "volume": 1000,
                "bid": 6.89,
                "ask": 6.91,
                "bid_size": 500,
                "ask_size": 500,
                "venue": "NASDAQ",
            }
        )

    df_4w = pd.DataFrame(bar_rows)
    results = VectorBTSweeper(BotConfig()).sweep(
        "vwap_pullback", df_4w, starting_equity=2000.0, spread_multipliers=(1.0,)
    )
    high_rvol_cands = [r for r in results if r.params["min_rvol"] == 1.8]
    oos_active_cands = [
        r
        for r in results
        if r.out_of_sample_scorecard is not None and r.out_of_sample_scorecard.weeks
    ]
    assert high_rvol_cands and oos_active_cands
    assert all(
        r.out_of_sample_scorecard is not None and not r.out_of_sample_scorecard.weeks
        for r in high_rvol_cands
    )
    assert max(r.scorecard.total_net_pnl for r in high_rvol_cands) > max(
        r.scorecard.total_net_pnl for r in oos_active_cands
    )
    assert results[0].out_of_sample_scorecard is not None
    assert len(results[0].out_of_sample_scorecard.weeks) >= 1
    assert results[0].out_of_sample_scorecard.total_net_pnl > 0.0
    assert results[0].params["min_rvol"] < 1.8


def test_vectorbt_sweeper_prefers_2x_spread_resilient_params_over_fragile_1x_leader(
    monkeypatch: pytest.MonkeyPatch,
):
    from schwab_bot.strategies import STRATEGY_REGISTRY, StrategyMeta

    class _StressCompareStrategy:
        trailing_stop = False

        @classmethod
        def meta(cls) -> StrategyMeta:
            return StrategyMeta(
                name="_stress_cmp",
                display_name="StressCmp",
                archetype="test",
                plain_english_guide="test",
                default_params={"mode_flag": 0.0},
                param_grid={"mode_flag": [0.0, 1.0]},  # 0=fragile high 1x, 1=robust under 2x
            )

        @classmethod
        def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
            n = len(df)
            flag = float(params.get("mode_flag", 0.0))
            enter = [False] * n
            exit_arr = [False] * n
            if flag < 0.5:
                # Fragile: enters wide-spread bars (0->1, 2->3) -> profitable at 1x, negative at 2x
                enter[0] = True
                exit_arr[1] = True
                enter[2] = True
                exit_arr[3] = True
            else:
                # Robust: enters tight-spread bar (4->5) -> slightly lower 1x PnL, stays positive at 2x
                enter[4] = True
                exit_arr[5] = True
            return pd.DataFrame(
                {
                    "enter_long": enter,
                    "exit_long": exit_arr,
                    "reason": ["sig"] * n,
                    "target_move_per_share": [0.50] * n,
                    "stop_pct": [0.0] * n,
                },
                index=df.index,
            )

    monkeypatch.setitem(STRATEGY_REGISTRY, "_stress_cmp", _StressCompareStrategy)
    et_tz = ZoneInfo("America/New_York")
    t0 = datetime(2026, 10, 5, 10, 0, tzinfo=et_tz).astimezone(timezone.utc)
    # Bars 0-3: wide spread (0.08 -> half=0.04) with small mid gain (+0.11/sh):
    #   1.0x net = +0.03/sh * 2 trades; 2.0x net = -0.05/sh * 2 trades (NEGATIVE under 2x!)
    # Bars 4-5: tight spread (0.01 -> half=0.005) with moderate mid gain (+0.05/sh):
    #   1.0x net = +0.04/sh (lower than fragile's 0.06/sh); 2.0x net = +0.03/sh (POSITIVE under 2x!)
    bars = pd.DataFrame(
        [
            {"ts_utc": t0 + timedelta(minutes=0), "open": 6.80, "high": 6.85, "low": 6.75, "close": 6.80, "volume": 1000, "bid": 6.76, "ask": 6.84, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=1), "open": 6.91, "high": 6.96, "low": 6.86, "close": 6.91, "volume": 1000, "bid": 6.87, "ask": 6.95, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=2), "open": 6.80, "high": 6.85, "low": 6.75, "close": 6.80, "volume": 1000, "bid": 6.76, "ask": 6.84, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=3), "open": 6.91, "high": 6.96, "low": 6.86, "close": 6.91, "volume": 1000, "bid": 6.87, "ask": 6.95, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=4), "open": 6.80, "high": 6.81, "low": 6.79, "close": 6.80, "volume": 1000, "bid": 6.795, "ask": 6.805, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=5), "open": 6.85, "high": 6.86, "low": 6.84, "close": 6.85, "volume": 1000, "bid": 6.845, "ask": 6.855, "venue": "NASDAQ"},
        ]
    )

    results = VectorBTSweeper(BotConfig()).sweep(
        "_stress_cmp", bars, starting_equity=2000.0, spread_multipliers=(1.0, 2.0)
    )
    fragile_2x = next(r for r in results if r.params["mode_flag"] == 0.0 and r.spread_multiplier == 2.0)
    fragile_1x = next(r for r in results if r.params["mode_flag"] == 0.0 and r.spread_multiplier == 1.0)
    robust_1x = next(r for r in results if r.params["mode_flag"] == 1.0 and r.spread_multiplier == 1.0)
    robust_2x = next(r for r in results if r.params["mode_flag"] == 1.0 and r.spread_multiplier == 2.0)
    assert fragile_1x.scorecard.total_net_pnl > robust_1x.scorecard.total_net_pnl > 0.0
    assert fragile_2x.scorecard.total_net_pnl < 0.0
    assert robust_2x.scorecard.total_net_pnl > 0.0
    assert results[0].params["mode_flag"] == 1.0


def test_nautilus_verifier_subdollar_4dp_and_preserves_inverted_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from schwab_bot.lab.sweeper import _prepare_market_frame
    from schwab_bot.strategies import BaseExplainableStrategy, STRATEGY_REGISTRY, StrategyMeta

    class _SimpleVerifyStrategy(BaseExplainableStrategy):
        @classmethod
        def meta(cls) -> StrategyMeta:
            return StrategyMeta(
                name="_simple_verify",
                display_name="SimpleVerify",
                archetype="test",
                plain_english_guide="test",
                default_params={"stop_pct": 0.05},
                param_grid={},
            )

        @classmethod
        def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
            n = len(df)
            return pd.DataFrame(
                {
                    "enter_long": [i == 0 for i in range(n)],
                    "exit_long": [i == 1 for i in range(n)],
                    "reason": ["entry" if i == 0 else "exit" for i in range(n)],
                    "target_move_per_share": [0.10] * n,
                    "stop_pct": [0.05] * n,
                },
                index=df.index,
            )

    monkeypatch.setitem(STRATEGY_REGISTRY, "_simple_verify", _SimpleVerifyStrategy)
    et_tz = ZoneInfo("America/New_York")
    t0 = datetime(2026, 10, 5, 10, 0, tzinfo=et_tz).astimezone(timezone.utc)

    # 1) _prepare_market_frame preserves inverted quotes instead of clamping ask = max(bid, ask)
    inv_df = pd.DataFrame(
        [
            {"ts_utc": t0, "open": 6.80, "high": 6.85, "low": 6.75, "close": 6.80, "volume": 1000, "bid": 6.90, "ask": 6.80, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=1), "open": 6.82, "high": 6.85, "low": 6.80, "close": 6.82, "volume": 1000, "bid": 6.81, "ask": 6.83, "venue": "NASDAQ"},
        ]
    )
    prepared = _prepare_market_frame(inv_df)
    assert prepared.loc[0, "bid"] == pytest.approx(6.90)
    assert prepared.loc[0, "ask"] == pytest.approx(6.80)

    store_inv = ExplanationStore(tmp_path / "inv.db", tmp_path / "inv.jsonl")
    card_inv, exps_inv = NautilusVerifier(BotConfig()).verify(
        "_simple_verify", {}, inv_df, starting_equity=2000.0, explanation_store=store_inv, symbol="INV"
    )
    assert card_inv.weeks == []
    assert any(e.event_type == DecisionEventType.SKIPPED_COST_GATE for e in exps_inv)

    # 2) Sub-dollar (< $1.00) 4dp frame succeeds in NautilusVerifier
    sub_df = pd.DataFrame(
        [
            {"ts_utc": t0, "open": 0.4530, "high": 0.4535, "low": 0.4525, "close": 0.4532, "volume": 5000, "bid": 0.4530, "ask": 0.4532, "bid_size": 1000, "ask_size": 1000, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=1), "open": 0.4600, "high": 0.4610, "low": 0.4590, "close": 0.4605, "volume": 5000, "bid": 0.4600, "ask": 0.4605, "bid_size": 1000, "ask_size": 1000, "venue": "NASDAQ"},
            {"ts_utc": t0 + timedelta(minutes=2), "open": 0.4600, "high": 0.4610, "low": 0.4590, "close": 0.4605, "volume": 5000, "bid": 0.4600, "ask": 0.4605, "bid_size": 1000, "ask_size": 1000, "venue": "NASDAQ"},
        ]
    )
    store_sub = ExplanationStore(tmp_path / "sub_v.db", tmp_path / "sub_v.jsonl")
    card_sub, exps_sub = NautilusVerifier(BotConfig()).verify(
        "_simple_verify", {}, sub_df, starting_equity=2000.0, explanation_store=store_sub, symbol="SUB"
    )
    assert len(card_sub.weeks) == 1
    assert card_sub.total_net_pnl > 0.0
    entry_ev = next(e for e in exps_sub if e.event_type == DecisionEventType.ENTRY_FILLED)
    assert entry_ev.limit_price == pytest.approx(0.4532)
