"""Unit tests for Track B Kalshi L2 order book, passive MM, cross-bracket arb, and WS parser."""

from __future__ import annotations

import pytest

from schwab_bot.kalshi import (
    ContractSide,
    KalshiL2Book,
    KalshiWsConfig,
    PassiveMarketMaker,
    PassiveMmConfig,
    apply_kalshi_ws_message,
    parse_kalshi_price_to_ticks,
    run_kalshi_paper_sim,
    scan_exhaustive_bracket_arb,
)


def test_kalshi_ws_snapshot_and_delta_parser():
    book = KalshiL2Book("KXSPX-26DEC14-T6000")
    # Integer cent format
    assert apply_kalshi_ws_message(
        book,
        {
            "type": "orderbook_snapshot",
            "seq": 1,
            "msg": {
                "market_ticker": "KXSPX-26DEC14-T6000",
                "yes": [[48, 25], [47, 40]],
                "no": [[49, 30]],
            },
        },
    )
    assert book.best_yes_bid() == (4_800, 25)
    assert book.best_yes_ask() == (5_100, 30)
    assert book.yes_spread_ticks() == 300

    # Fixed-point dollar string delta format
    assert apply_kalshi_ws_message(
        book,
        {
            "type": "orderbook_delta",
            "seq": 2,
            "msg": {
                "market_ticker": "KXSPX-26DEC14-T6000",
                "side": "no",
                "price_dollars": "0.5000",
                "delta_fp": "12",
            },
        },
    )
    assert book.best_yes_ask() == (5_000, 12)
    assert parse_kalshi_price_to_ticks("0.0125") == 125
    assert parse_kalshi_price_to_ticks(52) == 5_200


def test_kalshi_passive_mm_skew_and_cancel_on_news():
    book = KalshiL2Book("KXBTC-26DEC14-T100K")
    book.apply_snapshot([(4_600, 50)], [(5_000, 50)], seq=1)  # 46c / 50c
    mm = PassiveMarketMaker(PassiveMmConfig())

    act = mm.on_book_update(book, net_yes_inventory=0, now_ms=1_000)
    assert act.action == "QUOTE"
    assert act.yes_bid_ticks is not None and act.yes_bid_ticks < 5_000
    assert act.no_bid_ticks is not None and (act.yes_bid_ticks + act.no_bid_ticks) < 10_000

    # News jump (+5c in 150ms) -> immediate cancel
    book.apply_snapshot([(5_100, 50)], [(4_500, 50)], seq=2)
    cancel_act = mm.on_book_update(book, net_yes_inventory=0, now_ms=1_150)
    assert cancel_act.action == "CANCEL_ALL"
    assert "adverse_selection_jump" in cancel_act.reason


def test_kalshi_cross_bracket_underround_and_overround_arb():
    b1 = KalshiL2Book("KXFED-CUT50")
    b2 = KalshiL2Book("KXFED-CUT25")
    b3 = KalshiL2Book("KXFED-HOLD")

    b1.apply_snapshot([(1_800, 40)], [(8_000, 20)], seq=1)
    b2.apply_snapshot([(4_300, 40)], [(5_500, 15)], seq=1)
    b3.apply_snapshot([(2_800, 40)], [(7_000, 30)], seq=1)
    opp = scan_exhaustive_bracket_arb([b1, b2, b3], fee_buffer_ticks_per_leg=50)
    assert opp is not None
    assert opp.kind == "BUY_ALL_YES_UNDERROUND"
    assert opp.max_sets == 15
    assert opp.edge_ticks_per_set == 350

    b1.apply_snapshot([(2_500, 25)], [(7_200, 20)], seq=2)
    b2.apply_snapshot([(4_800, 12)], [(5_000, 20)], seq=2)
    b3.apply_snapshot([(3_200, 18)], [(6_600, 20)], seq=2)
    opp2 = scan_exhaustive_bracket_arb([b1, b2, b3], fee_buffer_ticks_per_leg=50)
    assert opp2 is not None
    assert opp2.kind == "BUY_ALL_NO_OVERROUND"
    assert opp2.max_sets == 12
    assert opp2.edge_ticks_per_set == 350


def test_kalshi_paper_sim_and_cli(tmp_path):
    from schwab_bot.cli import main

    summary = run_kalshi_paper_sim(steps=120)
    assert summary.ticks_processed == 120
    assert summary.mm_quote_updates > 50
    assert summary.mm_cancel_on_news_triggers >= 2
    assert summary.arb_opportunities_detected >= 4
    assert summary.arb_locked_profit_usd > 0.0
    assert summary.mm_realized_pnl_usd >= 0.0

    cfg = KalshiWsConfig.from_env({"KALSHI_USE_DEMO": "true", "KALSHI_API_KEY_ID": "demo-key"})
    assert "demo-api.kalshi.co" in cfg.active_ws_url

    rc = main(["kalshi-sim", "--steps", "100", "--data-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "kalshi_sim_latest.json").exists()
