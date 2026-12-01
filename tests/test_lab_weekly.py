from datetime import date, datetime, timezone
from pathlib import Path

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
