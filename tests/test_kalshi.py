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




