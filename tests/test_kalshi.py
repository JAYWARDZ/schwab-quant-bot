"""Unit tests for Track B Kalshi L2 order book, passive MM, cross-bracket arb, and WS parser."""

from __future__ import annotations

import pytest

from schwab_bot.kalshi import (
    KALSHI_MAKER_FEE_RATE_BPS,
    KALSHI_TAKER_FEE_RATE_BPS,
    ContractSide,
    KalshiDemoRestClient,
    KalshiL2Book,
    KalshiLiveLockedError,
    KalshiWsConfig,
    PassiveMarketMaker,
    PassiveMmConfig,
    apply_kalshi_ws_message,
    build_kalshi_auth_headers,
    evaluate_bracket_event_exact_fees,
    is_exhaustive_numeric_partition,
    kalshi_fee_ticks,
    parse_kalshi_price_to_ticks,
    parse_rest_orderbook,
    run_kalshi_paper_sim,
    scan_exhaustive_bracket_arb,
    sign_kalshi_request,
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

    # 2026 Kalshi v2 WebSocket fixed-point snapshot keys (yes_dollars_fp / no_dollars_fp)
    assert apply_kalshi_ws_message(
        book,
        {
            "type": "orderbook_snapshot",
            "seq": 3,
            "msg": {
                "market_ticker": "KXSPX-26DEC14-T6000",
                "yes_dollars_fp": [["0.4400", "15.00"], ["0.4200", "20.00"]],
                "no_dollars_fp": [["0.5200", "18.00"]],
            },
        },
    )
    assert book.best_yes_bid() == (4_400, 15)
    assert book.best_yes_ask() == (4_800, 18)
    assert book.yes_spread_ticks() == 400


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


def test_kalshi_exact_fee_math_and_rest_orderbook_bracket_eval():
    # Matches Rust kalshi_fee_ticks 1:1
    assert kalshi_fee_ticks(100, 5_000, KALSHI_TAKER_FEE_RATE_BPS) == 17_500
    assert kalshi_fee_ticks(1, 5_000, KALSHI_TAKER_FEE_RATE_BPS) == 200
    assert kalshi_fee_ticks(10, 1_000, KALSHI_TAKER_FEE_RATE_BPS) == 700
    assert kalshi_fee_ticks(100, 5_000, 0) == 0
    assert kalshi_fee_ticks(100, 5_000, KALSHI_MAKER_FEE_RATE_BPS) == 4_400

    b1 = parse_rest_orderbook(
        "KXFED-CUT50",
        {"orderbook_fp": {"yes_dollars": [["0.1800", "40.50"]], "no_dollars": [["0.8000", "20.90"]]}},
    )
    b2 = parse_rest_orderbook(
        "KXFED-CUT25",
        {"orderbook_fp": {"yes_dollars": [["0.4300", "35.00"]], "no_dollars": [["0.5500", "15.20"]]}},
    )
    b3 = parse_rest_orderbook(
        "KXFED-HOLD",
        {"orderbook_fp": {"yes_dollars": [["0.2800", "30.00"]], "no_dollars": [["0.7000", "25.00"]]}},
    )
    # Conservative whole-contract flooring
    assert b1.best_yes_bid() == (1_800, 40)
    assert b1.best_yes_ask() == (2_000, 20)

    ev_scan = evaluate_bracket_event_exact_fees("KXFED-TEST", "Fed Decision", [b1, b2, b3], eval_sets=10)
    assert ev_scan.sum_yes_asks_usd == pytest.approx(0.95)
    assert ev_scan.arb_signal == "BUY_ALL_YES_ARB"
    assert ev_scan.underround_net_edge_10_sets_usd is not None and ev_scan.underround_net_edge_10_sets_usd > 0.0

    # Non-exhaustive named-candidate list (like KXNEWPOPE) must NOT trigger BUY_ALL_YES_ARB
    non_exh = evaluate_bracket_event_exact_fees(
        "KXNEWPOPE-70", "Next Pope", [b1, b2, b3], is_exhaustive=False, eval_sets=10
    )
    assert non_exh.arb_signal == "NON_EXHAUSTIVE_SKIPPED"

    assert is_exhaustive_numeric_partition(
        [
            {"strike_type": "less", "cap_strike": 38700},
            {"strike_type": "between", "floor_strike": 38700, "cap_strike": 38800},
            {"strike_type": "greater", "floor_strike": 38800},
        ]
    )
    assert not is_exhaustive_numeric_partition(
        [{"strike_type": "custom"}, {"strike_type": "custom"}]
    )


def test_kalshi_rsa_pss_signing_and_demo_live_lock(tmp_path: Path):
    import base64
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_file = tmp_path / "kalshi_demo.pem"
    key_file.write_bytes(pem)

    headers = build_kalshi_auth_headers(
        "key-123",
        pem,
        "GET",
        "/trade-api/v2/portfolio/balance?foo=bar",
        timestamp_ms=1797270000000,
    )
    assert headers["KALSHI-ACCESS-KEY"] == "key-123"
    assert headers["KALSHI-ACCESS-TIMESTAMP"] == "1797270000000"
    sig = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    priv.public_key().verify(
        sig,
        b"1797270000000GET/trade-api/v2/portfolio/balance",
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
        hashes.SHA256(),
    )

    # Demo client constructs cleanly; production stays strictly locked
    demo = KalshiDemoRestClient("key-123", key_file, use_demo=True)
    assert "demo-api.kalshi.co" in demo.base_url

    with pytest.raises(KalshiLiveLockedError):
        KalshiDemoRestClient("key-123", key_file, use_demo=False, allow_live=False, env={})
    with pytest.raises(KalshiLiveLockedError):
        KalshiDemoRestClient("key-123", key_file, use_demo=False, allow_live=True, env={"LIVE_TRADING_CONFIRMED": "false"})


def test_kalshi_demo_quote_controller_diffing_and_cancel_on_shutdown():
    from schwab_bot.kalshi.demo_paper import KalshiDemoPaperConfig, _TickerQuoteController
    from schwab_bot.kalshi.engine import MmQuoteAction

    class _FakeDemoClient:
        def __init__(self) -> None:
            self.placed: list[dict] = []
            self.canceled: list[str] = []

        def place_passive_limit_order(self, ticker, side, count, price_cents, post_only=True, client_order_id=None):
            assert post_only is True
            oid = f"demo-{len(self.placed) + 1}"
            self.placed.append({"order_id": oid, "ticker": ticker, "side": side, "count": count, "price_cents": price_cents})
            return {"order": {"order_id": oid, "status": "resting"}}

        def cancel_order(self, order_id, *, market_ticker=None):
            self.canceled.append((order_id, market_ticker))
            return {"canceled": order_id}

    fake = _FakeDemoClient()
    ctrl = _TickerQuoteController("KXTEST-1", fake, KalshiDemoPaperConfig(quote_size=2, max_notional_usd=25.0))

    # First quote places passive YES & NO orders
    act1 = MmQuoteAction(action="QUOTE", yes_bid_ticks=4_000, yes_qty=2, no_bid_ticks=5_500, no_qty=2)
    ctrl.apply_action(act1)
    assert len(fake.placed) == 2
    assert len(fake.canceled) == 0

    # Same prices again -> zero duplicate cancels/orders (preserves queue priority!)
    ctrl.apply_action(act1)
    assert len(fake.placed) == 2
    assert len(fake.canceled) == 0

    # Reprice YES only -> cancels old YES, leaves NO untouched
    act2 = MmQuoteAction(action="QUOTE", yes_bid_ticks=4_100, yes_qty=2, no_bid_ticks=5_500, no_qty=2)
    ctrl.apply_action(act2)
    assert len(fake.canceled) == 1
    assert len(fake.placed) == 3

    # CancelAll (news jump / shutdown) pulls both resting orders cleanly
    ctrl.apply_action(MmQuoteAction(action="CANCEL_ALL", reason="adverse_selection_jump"))
    assert len(fake.canceled) == 3
    assert all(ticker == "KXTEST-1" for _, ticker in fake.canceled)
    assert ctrl.resting["yes"] is None and ctrl.resting["no"] is None


def test_kalshi_v2_event_order_payload_and_cancel_routing(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_file = tmp_path / "kalshi_demo.pem"
    key_file.write_bytes(pem)

    client = KalshiDemoRestClient("key-v2", key_file, use_demo=True)
    calls: list[dict] = []

    def _fake_request(method, endpoint, *, params=None, json_body=None):
        calls.append({"method": method, "endpoint": endpoint, "params": params, "json_body": json_body})
        return {"order": {"order_id": "ord-123", "status": "resting", "remaining_count": "2"}}

    client._request = _fake_request  # type: ignore[method-assign]

    # BUY YES @ 34c -> V2 single-book bid @ 0.3400
    client.place_passive_limit_order("KXTEST-1", "yes", 2, 34, post_only=True, client_order_id="cid-1")
    assert calls[-1]["method"] == "POST"
    assert calls[-1]["endpoint"] == "/portfolio/events/orders"
    assert calls[-1]["json_body"] == {
        "ticker": "KXTEST-1",
        "side": "bid",
        "count": "2",
        "price": "0.3400",
        "time_in_force": "good_till_canceled",
        "post_only": True,
        "self_trade_prevention_type": "taker_at_cross",
        "client_order_id": "cid-1",
    }

    # BUY NO @ 63c -> V2 single-book ask @ 0.3700 (1.00 - 0.63)
    client.place_passive_limit_order("KXTEST-1", "no", 3, 63, post_only=True, client_order_id="cid-2")
    assert calls[-1]["method"] == "POST"
    assert calls[-1]["endpoint"] == "/portfolio/events/orders"
    assert calls[-1]["json_body"]["side"] == "ask"
    assert calls[-1]["json_body"]["price"] == "0.3700"
    assert calls[-1]["json_body"]["count"] == "3"

    # Cancel Order V2 passes market_ticker query param for shard auto-routing
    client.cancel_order("ord-123", market_ticker="KXTEST-1")
    assert calls[-1]["method"] == "DELETE"
    assert calls[-1]["endpoint"] == "/portfolio/events/orders/ord-123"
    assert calls[-1]["params"] == {"market_ticker": "KXTEST-1"}

    # GET /portfolio/fills passes ticker & min_ts filters cleanly
    client._request = lambda method, endpoint, *, params=None, json_body=None: (  # type: ignore[method-assign]
        calls.append({"method": method, "endpoint": endpoint, "params": params}) or {"fills": []}
    )
    assert client.get_fills(ticker="KXTEST-1", min_ts=1797270000, limit=50) == []
    assert calls[-1]["method"] == "GET"
    assert calls[-1]["endpoint"] == "/portfolio/fills"
    assert calls[-1]["params"] == {"limit": 50, "ticker": "KXTEST-1", "min_ts": 1797270000}


def test_kalshi_fill_parser_inventory_pnl_markout_and_penny_improve():
    from schwab_bot.kalshi import (
        KalshiInventoryTracker,
        MmQuoteAction,
        apply_passive_penny_improve,
        parse_kalshi_fill_payload,
    )

    # 1. WebSocket `fill` envelope: passive BUY YES @ 40c (2 contracts, 0c maker fee)
    f1 = parse_kalshi_fill_payload(
        {
            "type": "fill",
            "msg": {
                "trade_id": "tr-1",
                "order_id": "ord-1",
                "market_ticker": "KXTEST-MM",
                "book_side": "bid",
                "side": "yes",
                "action": "buy",
                "yes_price_dollars": "0.4000",
                "count_fp": "2.00",
                "fee_cost": "0.000000",
                "is_taker": False,
                "ts_ms": 1797270001000,
            },
        }
    )
    assert f1 is not None
    assert f1.delta_yes == 2
    assert f1.yes_price_ticks == 4_000

    # 2. REST fill dict: passive BUY NO @ 55c (= SELL YES @ 45c, 2 contracts) -> locks +$0.10 spread
    f2 = parse_kalshi_fill_payload(
        {
            "trade_id": "tr-2",
            "order_id": "ord-2",
            "ticker": "KXTEST-MM",
            "side": "no",
            "action": "buy",
            "no_price_dollars": "0.5500",
            "count": 2,
            "fee_cost": "0.000000",
            "ts": 1797270005,
        }
    )
    assert f2 is not None
    assert f2.delta_yes == -2
    assert f2.yes_price_ticks == 4_500

    # 3. Third fill: BUY YES @ 44c (3 contracts, open inventory) while book drops to 41c/43c (mid 42c -> -2c sniped)
    f3 = parse_kalshi_fill_payload(
        {
            "trade_id": "tr-3",
            "order_id": "ord-3",
            "market_ticker": "KXTEST-MM",
            "book_side": "bid",
            "yes_price_dollars": "0.4400",
            "count_fp": "3.00",
            "fee_cost": "0.010000",
            "ts_ms": 1797270010000,
        }
    )
    assert f3 is not None

    tracker = KalshiInventoryTracker()
    assert tracker.apply_fill(f1, current_mid_ticks=4_250) is True
    assert tracker.apply_fill(f1, current_mid_ticks=4_250) is False  # deduplicated by trade_id
    assert tracker.net_yes_inventory("KXTEST-MM") == 2

    assert tracker.apply_fill(f2, current_mid_ticks=4_250) is True
    assert tracker.net_yes_inventory("KXTEST-MM") == 0

    assert tracker.apply_fill(f3, current_mid_ticks=4_450) is True
    assert tracker.net_yes_inventory("KXTEST-MM") == 3

    book = KalshiL2Book("KXTEST-MM")
    book.apply_snapshot([(4_100, 10)], [(5_700, 10)], seq=1)  # YES 41c / 43c -> mid 42c
    snap = tracker.snapshot_pnl({"KXTEST-MM": book})

    assert snap["fills_count"] == 3
    assert snap["volume_contracts"] == 7
    assert snap["realized_pnl_usd"] == pytest.approx(0.10)
    # 3 open long YES @ 44c marked at 42c -> -$0.06 unrealized
    assert snap["unrealized_pnl_usd"] == pytest.approx(-0.06)
    assert snap["fees_paid_usd"] == pytest.approx(0.01)
    assert snap["net_pnl_usd"] == pytest.approx(0.03)
    # Weighted markout vs 42c mid: (2*(+2c) + 2*(+3c) + 3*(-2c)) / 7 = +4/7 = +0.57c
    assert snap["avg_markout_cents"] == pytest.approx(0.57, abs=0.01)

    # 4. Passive penny-improve steps +1c inside wide >=4c spread, never crosses
    wide_book = KalshiL2Book("KXWIDE")
    wide_book.apply_snapshot([(4_000, 20)], [(5_400, 20)], seq=1)  # YES 40c / 46c (6c spread)
    base_act = MmQuoteAction(action="QUOTE", yes_bid_ticks=4_000, yes_qty=2, no_bid_ticks=5_400, no_qty=2)
    imp = apply_passive_penny_improve(base_act, wide_book, min_spread_ticks=400)
    assert imp.yes_bid_ticks == 4_100
    assert imp.no_bid_ticks == 5_500
    assert (imp.yes_bid_ticks + imp.no_bid_ticks) < 10_000

    # Narrow 2c book -> untouched
    tight_book = KalshiL2Book("KXTIGHT")
    tight_book.apply_snapshot([(4_400, 20)], [(5_400, 20)], seq=1)  # YES 44c / 46c (2c spread)
    untouched = apply_passive_penny_improve(
        MmQuoteAction(action="QUOTE", yes_bid_ticks=4_400, yes_qty=2, no_bid_ticks=5_400, no_qty=2),
        tight_book,
        min_spread_ticks=400,
    )
    assert untouched.yes_bid_ticks == 4_400
    assert untouched.no_bid_ticks == 5_400

    # 5. Own-quote subtraction prevents self-stepping penny-improve ping-pong
    from schwab_bot.kalshi.demo_paper import book_excluding_own_orders

    echoed = KalshiL2Book("KXWIDE")
    # External 40c/46c + our own echoed +1c quotes at 41c (2 cts) and NO 55c (2 cts)
    echoed.apply_snapshot([(4_100, 2), (4_000, 20)], [(5_500, 2), (5_400, 20)], seq=2)
    ext = book_excluding_own_orders(echoed, own_yes=(4_100, 2), own_no=(5_500, 2))
    assert ext.best_yes_bid() == (4_000, 20)
    assert ext.best_yes_ask() == (4_600, 20)
    # Re-evaluating penny-improve against ext produces identical 41c / NO 55c -> zero ping-pong!
    imp2 = apply_passive_penny_improve(
        MmQuoteAction(action="QUOTE", yes_bid_ticks=4_000, yes_qty=2, no_bid_ticks=5_400, no_qty=2),
        ext,
        min_spread_ticks=400,
    )
    assert imp2.yes_bid_ticks == 4_100
    assert imp2.no_bid_ticks == 5_500


def test_kalshi_shadow_mm_queue_priority_latency_and_tape_replay(tmp_path):
    import json
    from schwab_bot.kalshi import (
        KalshiShadowSimConfig,
        ShadowMmSimulator,
        parse_public_trade,
        replay_kalshi_shadow_tape,
    )

    # 1. Queue-priority join test (penny_improve=0 -> joins 40c bid behind 10 contracts)
    sim = ShadowMmSimulator(
        ["KXPROD-1"],
        KalshiShadowSimConfig(
            quote_size=2,
            penny_improve_min_spread_ticks=0,
            quote_latency_ms=100,
        ),
    )
    bk = KalshiL2Book("KXPROD-1")
    bk.apply_snapshot([(4_000, 10)], [(5_400, 10)], seq=1)  # YES 40c / 46c
    sim.on_book_snapshot("KXPROD-1", bk, now_ms=1_000)

    # Trade at 1,050ms (< 1,100ms active_at_ms) -> MUST NOT fill (zero lookahead!)
    early = parse_public_trade(
        {
            "trade_id": "t-early",
            "ticker": "KXPROD-1",
            "yes_price_dollars": "0.3900",
            "count_fp": "5.00",
            "taker_book_side": "ask",
            "ts_ms": 1_050,
        }
    )
    assert early is not None
    assert sim.on_public_trade(early) == 0

    # Trade at 1,200ms selling 8 contracts @ 40c -> burns queue from 10 to 2, still 0 fills
    t_burn = parse_public_trade(
        {
            "trade_id": "t-burn",
            "ticker": "KXPROD-1",
            "yes_price_dollars": "0.4000",
            "count_fp": "8.00",
            "taker_book_side": "ask",
            "ts_ms": 1_200,
        }
    )
    assert t_burn is not None
    assert sim.on_public_trade(t_burn) == 0
    assert sim.resting["KXPROD-1"]["yes"].queue_ahead == 2

    # Next sell of 4 contracts @ 40c clears remaining 2 queue + fills our 2 contracts!
    t_fill_yes = parse_public_trade(
        {
            "trade_id": "t-yes",
            "ticker": "KXPROD-1",
            "yes_price_dollars": "0.4000",
            "count_fp": "4.00",
            "taker_book_side": "ask",
            "ts_ms": 1_400,
        }
    )
    assert t_fill_yes is not None
    assert sim.on_public_trade(t_fill_yes) == 2
    assert sim.tracker.net_yes_inventory("KXPROD-1") == 2

    # Trade-through above our resting YES ask (46c -> after +2 inventory skew, ask is <= 46c) closes long YES for profit
    t_fill_no = parse_public_trade(
        {
            "trade_id": "t-no",
            "ticker": "KXPROD-1",
            "yes_price_dollars": "0.4800",
            "count_fp": "3.00",
            "taker_book_side": "bid",
            "ts_ms": 2_000,
        }
    )
    assert t_fill_no is not None
    assert sim.on_public_trade(t_fill_no) == 2
    assert sim.tracker.net_yes_inventory("KXPROD-1") == 0

    # 2. Offline JSONL tape replay works deterministically & computes both 0c and 1.75% maker P&L
    tape = tmp_path / "tape.jsonl"
    rows = [
        {
            "kind": "book",
            "ts_ms": 1_000,
            "ticker": "KXPROD-1",
            "orderbook": {"orderbook_fp": {"yes_dollars": [["0.4000", "10.00"]], "no_dollars": [["0.5400", "10.00"]]}},
        },
        {
            "kind": "trade",
            "ts_ms": 1_500,
            "ticker": "KXPROD-1",
            "trade": {
                "trade_id": "r1",
                "ticker": "KXPROD-1",
                "ts_ms": 1_500,
                "yes_price_dollars": "0.4100",
                "count": 3,
                "taker_book_side": "ask",
            },
        },
        {
            "kind": "trade",
            "ts_ms": 2_000,
            "ticker": "KXPROD-1",
            "trade": {
                "trade_id": "r2",
                "ticker": "KXPROD-1",
                "ts_ms": 2_000,
                "yes_price_dollars": "0.4600",
                "count": 3,
                "taker_book_side": "bid",
            },
        },
    ]
    tape.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = replay_kalshi_shadow_tape(
        tape,
        config=KalshiShadowSimConfig(quote_size=2, penny_improve_min_spread_ticks=400, quote_latency_ms=100),
        data_dir=tmp_path,
    )
    assert rep.mode == "REPLAY_TAPE"
    assert rep.fills_count == 2
    assert rep.realized_pnl_usd > 0.0
    assert rep.net_pnl_0c_maker_usd > rep.net_pnl_parabolic_maker_usd
    assert (tmp_path / "kalshi_shadow_sim_state.json").exists()

    # 3. Pre-expiry gamma-cliff cutoff & 1-ticker-per-event deduplication
    from schwab_bot.kalshi.shadow_sim import extract_market_expiry_ms, select_uncorrelated_tickers

    exp_ms = extract_market_expiry_ms(
        {
            "close_time": "2026-12-22T03:00:00Z",
            "expected_expiration_time": "2026-12-15T06:00:00Z",
        }
    )
    assert exp_ms is not None
    # Must pick the earlier expected_expiration_time, not the 7-day-later admin close_time
    assert exp_ms == 1797314400000

    picked = select_uncorrelated_tickers(
        [
            (100.0, "KXNCAAMBGAME-26DEC14MCNSSCU-SCU", "KXNCAAMBGAME-26DEC14MCNSSCU"),
            (95.0, "KXNCAAMBGAME-26DEC14MCNSSCU-MCNS", "KXNCAAMBGAME-26DEC14MCNSSCU"),
            (80.0, "KXBTC15M-26DEC142315-15", "KXBTC15M-26DEC142315"),
            (70.0, "KXGOLDH-26DEC1500-T3200", "KXGOLDH-26DEC1500"),
        ],
        max_tickers=3,
        max_tickers_per_event=1,
    )
    assert picked == [
        "KXNCAAMBGAME-26DEC14MCNSSCU-SCU",
        "KXBTC15M-26DEC142315-15",
        "KXGOLDH-26DEC1500-T3200",
    ]

    # Auto-pulls resting quotes once inside min_seconds_to_expiry (300s = 300_000ms)
    sim_exp = ShadowMmSimulator(
        ["KXEXP-1"],
        KalshiShadowSimConfig(quote_size=2, min_seconds_to_expiry=300),
        expiry_ms_by_ticker={"KXEXP-1": 1_000_000},
    )
    bk_exp = KalshiL2Book("KXEXP-1")
    bk_exp.apply_snapshot([(4_000, 10)], [(5_400, 10)], seq=1)
    # 400s before expiry -> quotes normally
    sim_exp.on_book_snapshot("KXEXP-1", bk_exp, now_ms=600_000)
    assert sim_exp.resting["KXEXP-1"]["yes"] is not None
    assert sim_exp.expiry_cutoffs_triggered == 0
    # 250s before expiry (<= 300s cutoff) -> auto-pulls both resting sides immediately
    sim_exp.on_book_snapshot("KXEXP-1", bk_exp, now_ms=750_000)
    assert sim_exp.resting["KXEXP-1"]["yes"] is None
    assert sim_exp.resting["KXEXP-1"]["no"] is None
    assert sim_exp.expiry_cutoffs_triggered == 1


def test_black_scholes_digital_pricing_iv_anchor_and_fv_mm():
    from schwab_bot.kalshi import (
        EwmaImpliedVolAnchor,
        FairValueMarketMaker,
        FairValueMmConfig,
        StrikeSpec,
        black_scholes_digital_fair_ticks,
        black_scholes_digital_prob,
        implied_vol_digital,
    )

    # 1. Exact partition sum == 1.0 across Less / Between / Greater
    p_lo = black_scholes_digital_prob(45_000.0, StrikeSpec("less", cap_strike=44_000.0), 0.55, 64_800.0)
    p_mid = black_scholes_digital_prob(
        45_000.0, StrikeSpec("between", floor_strike=44_000.0, cap_strike=46_000.0), 0.55, 64_800.0
    )
    p_hi = black_scholes_digital_prob(45_000.0, StrikeSpec("greater", floor_strike=46_000.0), 0.55, 64_800.0)
    assert (p_lo + p_mid + p_hi) == pytest.approx(1.0, abs=1e-6)

    # 2. StrikeSpec parser handles Kalshi's greater_or_equal / between / less shapes
    s_15m = StrikeSpec.from_kalshi_market({"strike_type": "greater_or_equal", "floor_strike": 44701.83})
    assert s_15m == StrikeSpec(kind="greater", floor_strike=44701.83)

    # 3. Implied vol inversion + EWMA anchor calibrates smoothly to true sigma=0.62
    s_otm = StrikeSpec("greater", floor_strike=46_500.0)
    true_fv_ticks = black_scholes_digital_fair_ticks(45_000.0, s_otm, 0.62, 64_800.0)
    iv = implied_vol_digital(true_fv_ticks / 10_000.0, 45_000.0, s_otm, 64_800.0)
    assert iv is not None and abs(iv - 0.62) < 2e-3

    anchor = EwmaImpliedVolAnchor(initial_sigma=0.40, alpha=0.5)
    cal = anchor.update(market_mid_ticks=true_fv_ticks, spot=45_000.0, strike=s_otm, seconds_to_expiry=64_800.0)
    assert abs(cal - 0.62) < 2e-3  # First valid observation seeds anchor directly

    # 4. Informed FairValueMarketMaker matches Rust 1:1 on stale-book protection
    bk = KalshiL2Book("KXBTCD-TEST")
    bk.apply_snapshot([(4_600, 20)], [(5_000, 20)], seq=1)  # Stale 46c/50c book (mid 48c)
    mm = FairValueMarketMaker(FairValueMmConfig())
    act = mm.quote_around_fair_value(bk, fair_value_ticks=5_200, net_yes_inventory=0)
    assert act.action == "QUOTE"
    assert act.yes_bid_ticks == 4_900  # Strictly passive (< 50c ask), stepped up toward 52c FV
    assert act.no_bid_ticks is not None and (10_000 - act.no_bid_ticks) >= 5_300

    # Extreme divergence (>15c) triggers safety circuit breaker instead of blind quoting
    guard = mm.quote_around_fair_value(bk, fair_value_ticks=7_500, net_yes_inventory=0)
    assert guard.action == "CANCEL_ALL"
    assert "fv_divergence_guard" in guard.reason


def test_traditional_financial_defaults_basis_ewma_gamma_and_horizon_markouts():
    from schwab_bot.kalshi import (
        DEFAULT_FINANCIAL_SERIES,
        DEFAULT_FV_FINANCIAL_SERIES,
        EwmaBasisAnchor,
        FairValueMarketMaker,
        FairValueMmConfig,
        KalshiFillRecord,
        KalshiInventoryTracker,
        KalshiL2Book,
        is_traditional_financial_ticker,
        resolve_underlying_spec,
    )

    # 1. Strict traditional financials defaults — zero sports or crypto
    for ser in (*DEFAULT_FINANCIAL_SERIES, *DEFAULT_FV_FINANCIAL_SERIES):
        assert is_traditional_financial_ticker(ser), f"Expected traditional financial series: {ser}"
        assert not ser.startswith(("KXBTC", "KXETH", "KXSOL", "KXNBA", "KXNCAA", "KXNFL"))

    assert is_traditional_financial_ticker("KXINXU-26DEC15H1600-T7000")
    assert is_traditional_financial_ticker("KXWTI-26DEC1514-T77.49")
    assert is_traditional_financial_ticker("KXEURUSD-26DEC1510-B1.073")
    assert is_traditional_financial_ticker("KXFEDDECISION-27JAN-H0")
    assert not is_traditional_financial_ticker("KXNBASPREAD-26DEC14ATLPHX-PHX22")
    assert not is_traditional_financial_ticker("KXNCAAMBTOTAL-26DEC14ASUORST-160")
    assert not is_traditional_financial_ticker("KXBTC15M-26DEC142345-45")

    spx_spec = resolve_underlying_spec("KXINXU")
    assert spx_spec.spot_symbol == "ES=F"
    assert spx_spec.cash_reference_symbol == "^GSPC"
    assert spx_spec.spot_source == "yahoo"
    assert resolve_underlying_spec("KXWTI").spot_symbol == "CL=F"
    assert resolve_underlying_spec("KXEURUSD").spot_symbol == "EURUSD=X"

    # 2. EwmaBasisAnchor removes static futures-vs-cash basis while passing instant spot deltas through
    basis = EwmaBasisAnchor(alpha=0.15, max_abs_bias_ticks=600)
    basis.update(raw_fv_ticks=4_800, market_mid_ticks=5_050)
    assert basis.adjusted_fair_ticks(4_800) == 5_050
    assert basis.adjusted_fair_ticks(5_100) == 5_350

    # 3. Gamma-aware half-edge widening & quadratic inventory flattening (1:1 with Rust)
    mm = FairValueMarketMaker(FairValueMmConfig())
    assert mm.effective_half_edge_ticks(3_600.0) == 150
    assert mm.effective_half_edge_ticks(900.0) == 225
    assert mm.effective_skew_ticks(-6) == -840
    bk_flat = KalshiL2Book("KXINXU-26DEC15H1600-T7000")
    bk_flat.apply_snapshot([(5_700, 20)], [(4_100, 20)], seq=1)  # 57c / 59c
    flat_act = mm.quote_around_fair_value(bk_flat, fair_value_ticks=5_800, net_yes_inventory=-6, seconds_to_expiry=900.0)
    assert flat_act.action == "QUOTE"
    assert flat_act.yes_bid_ticks == 5_800  # Actively flattens short -6 without crossing 59c ask
    assert flat_act.no_bid_ticks is None

    # 4. Fixed-horizon post-fill markouts (+5s, +15s, +30s) separated from end-of-run trend
    tracker = KalshiInventoryTracker()
    tracker.record_mid_snapshot("KXINXU-1", 10_000, 5_000)
    tracker.apply_fill(
        KalshiFillRecord(
            trade_id="t1",
            order_id="o1",
            ticker="KXINXU-1",
            ts_ms=10_000,
            delta_yes=2,
            count=2,
            yes_price_ticks=4_900,
        ),
        current_mid_ticks=5_000,
    )
    tracker.record_mid_snapshot("KXINXU-1", 15_000, 5_100)  # +5s -> +2.0c
    tracker.record_mid_snapshot("KXINXU-1", 25_000, 5_050)  # +15s -> +1.5c
    tracker.record_mid_snapshot("KXINXU-1", 40_000, 4_700)  # +30s -> -2.0c
    bk_end = KalshiL2Book("KXINXU-1")
    bk_end.apply_snapshot([(4_600, 10)], [(5_200, 10)], seq=2)  # end mid 47c -> -2.0c
    snap = tracker.snapshot_pnl({"KXINXU-1": bk_end})
    assert snap["avg_markout_5s_cents"] == 2.0
    assert snap["avg_markout_15s_cents"] == 1.5
    assert snap["avg_markout_30s_cents"] == -2.0
    assert snap["avg_markout_cents"] == -2.0


def test_training_tape_writer_and_sqlite_catalog(tmp_path: Path):
    from datetime import datetime, timezone
    from schwab_bot.kalshi import (
        KalshiTrainingCatalog,
        KalshiTrainingTapeWriter,
        TrainingSessionSummary,
        iter_training_tape,
    )

    ts = datetime(2026, 12, 15, 14, 30, 0, tzinfo=timezone.utc)
    with KalshiTrainingTapeWriter(data_dir=tmp_path, session_window="open", started_at=ts) as writer:
        writer.write_event("meta", {"session_window": "open"})
        writer.write_event("spot", {"ts_ms": 1_000, "symbol": "ES=F", "price": 7105.5})
        writer.write_event("book", {"ts_ms": 1_000, "ticker": "KXINXU-26DEC15H1600-T7000"})
        writer.write_event("trade", {"ts_ms": 1_050, "ticker": "KXINXU-26DEC15H1600-T7000", "count": 5})

    assert writer.path.exists()
    assert writer.path.name.startswith("open_143000Z.jsonl.gz")
    events = list(iter_training_tape(writer.path))
    assert [e["kind"] for e in events] == ["meta", "spot", "book", "trade"]
    assert writer.spot_ticks_written == 1
    assert writer.book_snapshots_written == 1
    assert writer.trades_written == 1

    cat = KalshiTrainingCatalog(tmp_path / "training_catalog.db")
    cat.record_session(
        TrainingSessionSummary(
            session_id=writer.session_id,
            trade_date=writer.trade_date,
            session_window="open",
            strategy="kalshi_fv_shadow",
            started_at_utc=ts.isoformat(),
            finished_at_utc=ts.isoformat(),
            tickers=["KXINXU-26DEC15H1600-T7000"],
            spot_symbols=["ES=F"],
            book_snapshots=1,
            spot_ticks=1,
            public_trades=1,
            fills_count=0,
            volume_contracts=0,
            net_pnl_0c_usd=0.0,
            net_pnl_parabolic_usd=0.0,
            avg_markout_5s_cents=None,
            avg_markout_15s_cents=None,
            avg_markout_30s_cents=None,
            file_path=str(writer.path),
            file_size_bytes=writer.path.stat().st_size,
        )
    )
    rows = cat.list_sessions(session_window="open")
    assert len(rows) == 1
    assert rows[0].session_id == "2026-12-15_open_143000Z"
    assert rows[0].tickers == ["KXINXU-26DEC15H1600-T7000"]








