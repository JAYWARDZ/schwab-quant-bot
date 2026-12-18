"""Defensive regression tests for Superhero Programmer #2 (SentinelExec).

Seals hostile-broker, PFOF/wholesaler, market-data vendor, and Kalshi live execution traps.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from schwab_bot.adapters.schwab_adapter import (
    SchwabExecutionPort,
    SchwabLiveAdapter,
    SchwabPyClientBridge,
    SchwabRateLimitError,
    TokenBucketLimiter,
    UnexpectedShortPositionError,
)
from schwab_bot.config import (
    BotConfig,
    TradingStage,
    VenueClass,
    classify_venue,
    commission_for_venue,
)
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.kalshi.demo_client import KalshiDemoRestClient
from schwab_bot.kalshi.demo_paper import KalshiDemoPaperConfig, _TickerQuoteController
from schwab_bot.kalshi.engine import (
    KALSHI_TAKER_FEE_RATE_BPS,
    ContractSide,
    KalshiL2Book,
    MmQuoteAction,
    run_kalshi_paper_sim,
    scan_exhaustive_bracket_arb,
    scan_exhaustive_bracket_arb_exact_fees,
)
from schwab_bot.kalshi.fair_value import CashRatioCalibrator, KalshiFvShadowConfig
from schwab_bot.kalshi.ws_client import apply_kalshi_ws_message


class _RecordingCore:
    """Minimal StrategyCore stub capturing fill/cancel/expire/reject callbacks."""

    def __init__(self, symbol: str = "XYZ", strategy_name: str = "vwap_pullback") -> None:
        self.symbol = symbol
        self.strategy_name = strategy_name
        self.events: list[tuple[str, Any]] = []

    def on_order_accepted(self, order_id: str) -> None:
        self.events.append(("ACCEPTED", order_id))

    def on_order_filled(self, fill: Any) -> None:
        self.events.append(("FILLED", fill))

    def on_order_canceled(self, order_id: str) -> None:
        self.events.append(("CANCELED", order_id))

    def on_order_expired(self, order_id: str) -> None:
        self.events.append(("EXPIRED", order_id))

    def on_order_rejected(self, order_id: str, reason: str) -> None:
        self.events.append(("REJECTED", (order_id, reason)))


class _BaseMockClient:
    def __init__(self) -> None:
        self.placed: list[dict[str, Any]] = []
        self.canceled: list[str] = []
        self.open_orders: list[dict[str, Any]] = []
        self.positions: list[dict[str, Any]] = []
        self.balances: dict[str, float] = {"settled_cash": 2000.0, "equity": 2000.0}
        self.order_states: dict[str, dict[str, Any]] = {}

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        oid = f"brk-{len(self.placed) + 1}"
        self.placed.append({"order_id": oid, **payload})
        self.order_states[oid] = {"order_id": oid, "status": "WORKING", "filled_qty": 0}
        return {"order_id": oid, "status": "WORKING"}

    def cancel_order(self, order_id: str) -> None:
        self.canceled.append(order_id)

    def get_order(self, order_id: str) -> dict[str, Any]:
        return dict(self.order_states[order_id])

    def get_open_orders(self) -> list[dict[str, Any]]:
        return list(self.open_orders)

    def get_positions(self) -> list[dict[str, Any]]:
        return list(self.positions)

    def get_account_balances(self) -> dict[str, float]:
        return dict(self.balances)


def _make_live_adapter(
    tmp_path: Path,
    client: Any,
    *,
    name: str = "s",
    cfg: BotConfig | None = None,
    managed_by_core: bool = False,
) -> tuple[SchwabLiveAdapter, SettledCashLedger, RiskGuard]:
    conf = cfg or BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / f"{name}.db", 2000.0)
    guard = RiskGuard(conf, ledger, 2000.0)
    adapter = SchwabLiveAdapter(
        conf,
        ledger,
        guard,
        client=client,
        env={"LIVE_TRADING_CONFIRMED": "true"},
        paper_graduated=True,
        managed_by_core=managed_by_core,
    )
    return adapter, ledger, guard


def test_execution_port_cancel_order_dispatches_late_fill_and_blocks_premature_cancel(tmp_path: Path) -> None:
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    # Case 1: Order filled completely in flight while cancel_order was issued
    client = _BaseMockClient()
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="c_full", managed_by_core=True)
    port = SchwabExecutionPort(adapter)
    core = _RecordingCore("XYZ", "vwap_pullback")
    port.register_core(core)

    port.submit_limit_order(
        order_id="cid-1",
        side="BUY",
        shares=40,
        limit_price_ticks=68_000,
        reduce_only=False,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    brk_id = port._client_to_broker["cid-1"]
    client.order_states[brk_id] = {"order_id": brk_id, "status": "FILLED", "filled_qty": 40, "avg_fill_price": 6.80}

    port.cancel_order("cid-1")
    event_kinds = [k for k, _ in core.events]
    assert "FILLED" in event_kinds
    assert "CANCELED" not in event_kinds
    assert adapter._positions.get("XYZ") == 40
    ledger.close()

    # Case 2: Partial late fill + CANCELED -> FILLED dispatched BEFORE CANCELED
    client2 = _BaseMockClient()
    adapter2, ledger2, _ = _make_live_adapter(tmp_path, client2, name="c_part", managed_by_core=True)
    port2 = SchwabExecutionPort(adapter2)
    core2 = _RecordingCore("XYZ", "vwap_pullback")
    port2.register_core(core2)

    port2.submit_limit_order(
        order_id="cid-2",
        side="BUY",
        shares=40,
        limit_price_ticks=68_000,
        reduce_only=False,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    brk_id2 = port2._client_to_broker["cid-2"]
    client2.order_states[brk_id2] = {"order_id": brk_id2, "status": "CANCELED", "filled_qty": 15, "avg_fill_price": 6.80}

    port2.cancel_order("cid-2")
    kinds2 = [k for k, _ in core2.events]
    assert kinds2 == ["ACCEPTED", "FILLED", "CANCELED"]
    assert core2.events[1][1].fill_qty == 15
    assert core2.events[1][1].is_final is False
    ledger2.close()

    # Case 3: Still PENDING_CANCEL -> must NOT fire on_order_canceled yet and keeps order tracked
    client3 = _BaseMockClient()
    adapter3, ledger3, _ = _make_live_adapter(tmp_path, client3, name="c_pend", managed_by_core=True)
    port3 = SchwabExecutionPort(adapter3)
    core3 = _RecordingCore("XYZ", "vwap_pullback")
    port3.register_core(core3)

    port3.submit_limit_order(
        order_id="cid-3",
        side="BUY",
        shares=40,
        limit_price_ticks=68_000,
        reduce_only=False,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    brk_id3 = port3._client_to_broker["cid-3"]
    client3.order_states[brk_id3] = {"order_id": brk_id3, "status": "PENDING_CANCEL", "filled_qty": 0}

    port3.cancel_order("cid-3")
    assert [k for k, _ in core3.events] == ["ACCEPTED"]
    assert brk_id3 in adapter3._working_orders
    ledger3.close()


def test_poll_open_orders_and_reconcile_catch_filled_disaster_stop_limit(tmp_path: Path) -> None:
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    # 1. SchwabExecutionPort.poll_open_orders() MUST detect filled STOP_LIMIT & route fill to core
    client = _BaseMockClient()
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="stop_poll", managed_by_core=True)
    port = SchwabExecutionPort(adapter)
    core = _RecordingCore("XYZ", "vwap_pullback")
    port.register_core(core)

    port.submit_limit_order(
        order_id="buy-1",
        side="BUY",
        shares=40,
        limit_price_ticks=68_000,
        reduce_only=False,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    buy_brk = port._client_to_broker["buy-1"]
    port.ingest_broker_fill(
        order_id=buy_brk, side="BUY", symbol="XYZ", venue="NASDAQ", fill_qty=40, fill_price=6.80, ts_utc=now, is_final=True
    )
    stop_oid = adapter._active_disaster_stops["XYZ"]
    assert port.get_open_position_qty("XYZ", "vwap_pullback") == 40

    # Disaster stop fills asynchronously at broker
    client.order_states[stop_oid] = {"order_id": stop_oid, "status": "FILLED", "filled_qty": 40, "avg_fill_price": 6.45}
    dispatched = port.poll_open_orders(now + timedelta(minutes=2))
    assert dispatched == 1
    assert port.get_open_position_qty("XYZ", "vwap_pullback") == 0
    assert "XYZ" not in adapter._active_disaster_stops
    sell_fills = [ev for kind, ev in core.events if kind == "FILLED" and ev.side == "SELL"]
    assert len(sell_fills) == 1 and sell_fills[0].fill_qty == 40
    ledger.close()

    # 2. SchwabLiveAdapter.reconcile_account() checks get_order(stop_oid) before deleting stop
    client2 = _BaseMockClient()
    adapter2, ledger2, _ = _make_live_adapter(tmp_path, client2, name="stop_rec", managed_by_core=False)
    stop_oid2 = adapter2.on_entry_partial_or_full_fill("b-rec", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop_oid2 is not None
    client2.open_orders = []  # Stop vanished from open orders because it FILLED
    client2.order_states[stop_oid2] = {"order_id": stop_oid2, "status": "FILLED", "filled_qty": 40, "avg_fill_price": 6.45}
    client2.balances = {"settled_cash": 2000.0, "equity": 2000.0}
    client2.positions = []

    adapter2.reconcile_account(date(2026, 11, 10))
    assert "XYZ" not in adapter2._active_disaster_stops
    assert adapter2._positions == {}
    # Next Fedwire settlement day (skipping Nov 11 Veterans Day -> Nov 12) sell proceeds ($258.00 = 40 * 6.45) MUST be booked into ledger!
    assert ledger2.available_settled_cash(date(2026, 11, 12)) == pytest.approx(2000.0 + 40 * 6.45)
    ledger2.close()


def test_sync_positions_detects_unexpected_short_and_halts_new_buys(tmp_path: Path) -> None:
    client = _BaseMockClient()
    client.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": -40}]
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="short_det")

    with pytest.raises(UnexpectedShortPositionError, match="XYZ"):
        adapter.get_account_snapshot()

    assert adapter.unexpected_short_position_detected is True
    assert adapter.unexpected_short_positions["XYZ"] == -40

    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="AAA", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)
    with pytest.raises(UnexpectedShortPositionError):
        adapter.submit_limit_order(
            OrderIntent(
                order_id="buy-after-short",
                symbol="AAA",
                strategy="vwap_pullback",
                side="BUY",
                shares=20,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=now,
            )
        )
    ledger.close()


def test_submit_limit_order_uncertain_timeout_reconciles_before_releasing_reserve_and_lock(tmp_path: Path) -> None:
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    # Case 1: Timeout after broker ACTUALLY accepted the BUY order -> keep T+1 reserve & symbol lock!
    class _TimeoutLandedOpenClient(_BaseMockClient):
        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.open_orders = [{"order_id": "ghost-99", "symbol": "XYZ", "status": "WORKING"}]
            raise TimeoutError("Schwab HTTP 504 gateway timeout")

    c1 = _TimeoutLandedOpenClient()
    a1, l1, g1 = _make_live_adapter(tmp_path, c1, name="to_open")
    with pytest.raises(TimeoutError):
        a1.submit_limit_order(
            OrderIntent(
                order_id="b-to-1", symbol="XYZ", strategy="vwap_pullback", side="BUY",
                shares=50, limit_price=6.80, target_move_per_share=0.20, quote=q, now_utc=now,
            )
        )
    assert l1.available_settled_cash(now.date()) == pytest.approx(2000.0 - 50 * 6.80)
    assert g1.acquire_symbol_lock("XYZ", "orb_breakout") is False
    assert "ghost-99" in a1._working_orders
    l1.close()

    # Case 2: Timeout after broker ACTUALLY filled the BUY order -> book fill & keep lock!
    class _TimeoutLandedFilledClient(_BaseMockClient):
        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            self.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 50, "averagePrice": 6.80}]
            raise ConnectionError("Connection reset by peer")

    c2 = _TimeoutLandedFilledClient()
    a2, l2, g2 = _make_live_adapter(tmp_path, c2, name="to_fill")
    with pytest.raises(ConnectionError):
        a2.submit_limit_order(
            OrderIntent(
                order_id="b-to-2", symbol="XYZ", strategy="vwap_pullback", side="BUY",
                shares=50, limit_price=6.80, target_move_per_share=0.20, quote=q, now_utc=now,
            )
        )
    assert l2.available_settled_cash(now.date()) == pytest.approx(2000.0 - 50 * 6.80)
    assert a2._positions["XYZ"] == 50
    assert g2.acquire_symbol_lock("XYZ", "orb_breakout") is False
    l2.close()

    # Case 3: Timeout AND reconciliation calls also fail -> FAIL CLOSED (keep reserve & lock!)
    class _TotalBlackoutClient(_BaseMockClient):
        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise TimeoutError("Schwab unreachable")

        def get_open_orders(self) -> list[dict[str, Any]]:
            raise ConnectionError("Still down")

        def get_positions(self) -> list[dict[str, Any]]:
            raise ConnectionError("Still down")

    c3 = _TotalBlackoutClient()
    a3, l3, g3 = _make_live_adapter(tmp_path, c3, name="to_down")
    with pytest.raises(TimeoutError):
        a3.submit_limit_order(
            OrderIntent(
                order_id="b-to-3", symbol="XYZ", strategy="vwap_pullback", side="BUY",
                shares=50, limit_price=6.80, target_move_per_share=0.20, quote=q, now_utc=now,
            )
        )
    assert l3.available_settled_cash(now.date()) == pytest.approx(2000.0 - 50 * 6.80)
    assert g3.acquire_symbol_lock("XYZ", "orb_breakout") is False
    assert "b-to-3" in a3._uncertain_orders
    l3.close()


def test_kill_switch_isolates_halted_symbol_and_flattens_remaining_positions(tmp_path: Path) -> None:
    class _ImmediateFillClient(_BaseMockClient):
        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            oid = f"brk-{len(self.placed) + 1}"
            self.placed.append({"order_id": oid, **payload})
            self.order_states[oid] = {"order_id": oid, "status": "FILLED", "filled_qty": payload["quantity"]}
            return {"order_id": oid, "status": "FILLED"}

    client = _ImmediateFillClient()
    client.positions = [
        {"symbol": "HALT1", "venue": "NASDAQ", "qty": 30},
        {"symbol": "GOOD1", "venue": "NASDAQ", "qty": 40},
        {"symbol": "GOOD2", "venue": "NYSE", "qty": 25},
    ]
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="ks_halt")
    now = datetime(2026, 11, 10, 15, 45, tzinfo=timezone.utc)

    def _quote_map(sym: str) -> QuoteSnapshot:
        if sym == "HALT1":
            return QuoteSnapshot(symbol="HALT1", venue="NASDAQ", bid=0.0, ask=0.0, bid_size=0, ask_size=0, ts_utc=now)
        return QuoteSnapshot(symbol=sym, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=500, ask_size=500, ts_utc=now)

    out = adapter.cancel_all_and_flatten(_quote_map)
    assert out["flattened_symbols"] == ["GOOD1", "GOOD2"]
    assert out["failed_symbols"] == ["HALT1"]
    assert len(out["flatten_errors"]) == 1 and out["flatten_errors"][0]["symbol"] == "HALT1"
    ledger.close()


def test_exit_repricing_dwell_and_empty_depth_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import schwab_bot.adapters.schwab_adapter as sa_mod

    slept: list[float] = []
    monkeypatch.setattr(sa_mod.py_time, "sleep", lambda sec: slept.append(float(sec)))

    class _FillOnGetOrderClient(_BaseMockClient):
        def get_order(self, order_id: str) -> dict[str, Any]:
            return {"order_id": order_id, "status": "FILLED", "filled_qty": 40, "avg_fill_price": 6.76}

    client = _FillOnGetOrderClient()
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="dwell")
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.80, ask=6.82, bid_size=300, ask_size=300, ts_utc=now)

    res = adapter.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: q, poll_dwell_sec=0.25)
    assert res["status"] == "FILLED"
    assert slept == [0.25]

    # Empty bid depth (bid_size=0) aborts immediately without burning retries or placing any order
    placed_before = len(client.placed)
    q_empty = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.80, ask=6.82, bid_size=0, ask_size=300, ts_utc=now)
    with pytest.raises(ValueError, match="halted or empty bid depth"):
        adapter.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: q_empty, max_retries=3)
    assert len(client.placed) == placed_before
    ledger.close()


def test_token_bucket_thread_safety_and_25pct_priority_lane(tmp_path: Path) -> None:
    # 1. Thread safety: 200 concurrent threads contending for 50 tokens -> exact 50 successes
    limiter_mt = TokenBucketLimiter(max_per_minute=50)
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda _: limiter_mt.acquire(now_monotonic=100.0), range(200)))
    assert sum(1 for r in results if r) == 50

    # 2. Priority lane reserves 25% exclusively for CANCEL / SELL / cancel_all_and_flatten
    limiter_prio = TokenBucketLimiter(max_per_minute=100, priority_reserve_ratio=0.25)
    assert limiter_prio.priority_reserve == 25
    normal_ok = [limiter_prio.acquire(now_monotonic=50.0, priority=False) for _ in range(80)]
    assert sum(normal_ok) == 75
    assert limiter_prio.acquire(now_monotonic=50.0, priority=False) is False
    # Priority lane still has all 25 reserved tokens!
    prio_ok = [limiter_prio.acquire(now_monotonic=50.0, priority=True) for _ in range(26)]
    assert sum(prio_ok) == 25

    # 3. End-to-end on SchwabLiveAdapter: exhausted normal lane still permits cancel_order & cancel_all_and_flatten
    cfg = BotConfig(stage=TradingStage.LIVE, schwab_max_req_per_min=20)  # 15 normal + 5 priority
    client = _BaseMockClient()
    client.open_orders = [{"order_id": "open-p1", "symbol": "XYZ"}]
    client.positions = []
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="prio_adp", cfg=cfg)
    for _ in range(15):
        assert adapter.rate_limiter.acquire(priority=False) is True
    # Normal reconcile is rate-limited
    with pytest.raises(SchwabRateLimitError):
        adapter.reconcile_account(date(2026, 11, 10))
    # Emergency cancel & kill-switch STILL succeed via reserved 25% priority lane!
    out = adapter.cancel_all_and_flatten(
        lambda s: QuoteSnapshot(
            symbol=s, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=100, ask_size=100, ts_utc=datetime.now(timezone.utc)
        )
    )
    assert "open-p1" in out["canceled_orders"]
    ledger.close()


def test_schwab_bridge_exchange_codes_halt_guard_zero_ts_and_cost_gate_checks() -> None:
    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    # 1. All US national SIP/MIC exchange codes classify as NATIONAL_EXCHANGE ($0.00 commission)
    for code in ("B", "C", "H", "J", "K", "L", "M", "W", "X", "Y", "TXSE"):
        raw = SimpleNamespace(
            get_quote=lambda sym, c=code: _Resp(
                {
                    sym: {
                        "quote": {"bidPrice": 6.80, "askPrice": 6.82, "quoteTimeInLong": 1762786800000},
                        "reference": {"exchange": c},
                    }
                }
            )
        )
        bridge = SchwabPyClientBridge(raw_client=raw, account_hash="H")
        q = bridge.get_quote("XYZ")
        assert classify_venue(q.venue) == VenueClass.NATIONAL_EXCHANGE, f"code={code} -> venue={q.venue}"
        assert commission_for_venue(q.venue) == 0.0

    # 2. securityStatus halt indicators fail closed
    for halted_status in ("Halted", "LUDP", "T1", "SUSPENDED"):
        raw_h = SimpleNamespace(
            get_quote=lambda sym, st=halted_status: _Resp(
                {
                    sym: {
                        "quote": {
                            "bidPrice": 6.80,
                            "askPrice": 6.82,
                            "quoteTimeInLong": 1762786800000,
                            "securityStatus": st,
                        },
                        "reference": {"exchange": "Q"},
                    }
                }
            )
        )
        bridge_h = SchwabPyClientBridge(raw_client=raw_h, account_hash="H")
        with pytest.raises(ValueError, match="halted"):
            bridge_h.get_quote("HALT")

    # 3. quoteTimeInLong=0 marks timestamp_missing=True & stale (-60s) -> cost_gate rejects BUY!
    raw_z = SimpleNamespace(
        get_quote=lambda sym: _Resp(
            {
                sym: {
                    "quote": {"bidPrice": 6.80, "askPrice": 6.82, "quoteTimeInLong": 0, "quoteTime": 0},
                    "reference": {"exchange": "Q"},
                }
            }
        )
    )
    q_zero = SchwabPyClientBridge(raw_client=raw_z, account_hash="H").get_quote("ZERO")
    assert q_zero.timestamp_missing is True
    assert q_zero.ts_utc.year >= 2026
    cfg = BotConfig()
    dec_zero = evaluate_cost_gate(q_zero, shares=30, target_move_per_share=0.25, now_utc=datetime.now(timezone.utc), config=cfg)
    assert dec_zero.passed is False
    assert "timestamp" in dec_zero.reason.lower()

    # 4. cost_gate rejects future quote timestamp clock skew (age_ms < -2000) & enforces min_ask_depth_shares
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_future = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.80, ask=6.82, bid_size=500, ask_size=500, ts_utc=now + timedelta(seconds=5)
    )
    dec_future = evaluate_cost_gate(q_future, shares=30, target_move_per_share=0.25, now_utc=now, config=cfg)
    assert dec_future.passed is False
    assert "skew" in dec_future.reason.lower()

    q_thin = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.80, ask=6.82, bid_size=500, ask_size=10, ts_utc=now)
    # Default min_ask_depth_shares=0 passes (backward-compatible)
    assert evaluate_cost_gate(q_thin, shares=30, target_move_per_share=0.25, now_utc=now, config=cfg).passed is True
    # Explicit min_ask_depth_shares=100 rejects thin ask
    dec_thin = evaluate_cost_gate(
        q_thin, shares=30, target_move_per_share=0.25, now_utc=now, config=cfg, min_ask_depth_shares=100
    )
    assert dec_thin.passed is False
    assert "depth" in dec_thin.reason.lower()


def test_kalshi_live_traps_cancel_fail_no_ghost_stack_redirects_ttl_seq_gap_exact_arb_and_rth_recal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    # 1. demo_paper._TickerQuoteController: failed cancel MUST NOT wipe resting order or stack ghost orders!
    class _FailCancelClient:
        def __init__(self) -> None:
            self.placed: list[dict[str, Any]] = []
            self.cancel_attempts: int = 0
            self.fail_cancel: bool = True

        def place_passive_limit_order(self, ticker, side, count, price_cents, post_only=True, client_order_id=None):
            oid = f"k-{len(self.placed) + 1}"
            self.placed.append({"order_id": oid, "side": side, "price_cents": price_cents})
            return {"order": {"order_id": oid, "status": "resting", "remaining_count": str(count)}}

        def cancel_order(self, order_id, *, market_ticker=None):
            self.cancel_attempts += 1
            if self.fail_cancel:
                raise RuntimeError("503 Kalshi shard timeout")
            return {"canceled": order_id}

    fake_k = _FailCancelClient()
    ctrl = _TickerQuoteController("KXINX-1", fake_k, KalshiDemoPaperConfig(quote_size=2, max_notional_usd=25.0))
    ctrl.apply_action(MmQuoteAction(action="QUOTE", yes_bid_ticks=4_000, yes_qty=2, no_bid_ticks=5_500, no_qty=2))
    assert len(fake_k.placed) == 2

    # Try repricing YES while cancel fails -> resting["yes"] MUST stay tracked & ZERO new ghost order placed!
    ctrl.apply_action(MmQuoteAction(action="QUOTE", yes_bid_ticks=4_100, yes_qty=2, no_bid_ticks=5_500, no_qty=2))
    assert ctrl.resting["yes"] is not None
    assert ctrl.resting["yes"].order_id == "k-1"
    assert ctrl.resting["yes"].cancel_pending is True
    assert len(fake_k.placed) == 2  # Zero ghost orders stacked!

    # Once cancel recovers on next tick, it cancels k-1 cleanly and replaces with 41c
    fake_k.fail_cancel = False
    ctrl.apply_action(MmQuoteAction(action="QUOTE", yes_bid_ticks=4_100, yes_qty=2, no_bid_ticks=5_500, no_qty=2))
    assert len(fake_k.placed) == 3
    assert ctrl.resting["yes"] is not None and ctrl.resting["yes"].price_cents == 41

    # 2. demo_client: follow_redirects=False AND optional expiration_ts TTL
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_file = tmp_path / "k.pem"
    key_file.write_bytes(pem)
    demo_client = KalshiDemoRestClient("k-key", key_file, use_demo=True)

    captured_client_kwargs: dict[str, Any] = {}

    class _MockHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_client_kwargs.update(kwargs)

        def __enter__(self) -> _MockHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            captured_client_kwargs["last_json"] = kwargs.get("json")
            return SimpleNamespace(
                is_error=False,
                status_code=200,
                text="",
                request=httpx.Request(method, url),
                json=lambda: {"order": {"order_id": "o-ttl", "status": "resting"}},
            )

    monkeypatch.setattr(httpx, "Client", _MockHttpxClient)
    demo_client.place_passive_limit_order("KXINX-1", "yes", 2, 42, expiration_ts=1800000123)
    assert captured_client_kwargs["follow_redirects"] is False
    assert captured_client_kwargs["last_json"]["expiration_ts"] == 1800000123
    with pytest.raises(ValueError, match="expiration_ts"):
        demo_client.place_passive_limit_order("KXINX-1", "yes", 2, 42, expiration_ts=0)

    # 3. engine.py: apply_delta_strict rejects seq gaps without mutating book
    bk = KalshiL2Book("KXINX-SEQ")
    bk.apply_snapshot([(4_800, 20)], [(5_000, 20)], seq=5)
    bk.apply_delta_strict(ContractSide.YES, 4_800, 5, seq=6)
    assert bk.best_yes_bid() == (4_800, 25)
    with pytest.raises(ValueError, match="kalshi_seq_gap"):
        bk.apply_delta_strict(ContractSide.YES, 4_800, -25, seq=8)
    assert bk.best_yes_bid() == (4_800, 25)  # Uncorrupted
    assert bk.last_seq == 6

    # 4. engine.py: scan_exhaustive_bracket_arb_exact_fees rejects false 98c arb that 50-tick flat fee accepted
    b1, b2, b3 = KalshiL2Book("B1"), KalshiL2Book("B2"), KalshiL2Book("B3")
    b1.apply_snapshot([(2_800, 20)], [(7_000, 20)], seq=1)  # YES ask 30c
    b2.apply_snapshot([(3_300, 20)], [(6_500, 20)], seq=1)  # YES ask 35c
    b3.apply_snapshot([(3_100, 20)], [(6_700, 20)], seq=1)  # YES ask 33c -> sum 98c
    assert scan_exhaustive_bracket_arb([b1, b2, b3], fee_buffer_ticks_per_leg=50) is not None
    assert scan_exhaustive_bracket_arb_exact_fees([b1, b2, b3], eval_sets=10, rate_bps=KALSHI_TAKER_FEE_RATE_BPS) is None

    # Deep 90c underround still detected after exact parabolic taker fees
    b1.apply_snapshot([(1_800, 20)], [(8_000, 20)], seq=2)  # 20c
    b2.apply_snapshot([(3_800, 20)], [(6_000, 15)], seq=2)  # 40c
    b3.apply_snapshot([(2_800, 20)], [(7_000, 25)], seq=2)  # 30c -> sum 90c
    real_opp = scan_exhaustive_bracket_arb_exact_fees([b1, b2, b3], eval_sets=10, rate_bps=KALSHI_TAKER_FEE_RATE_BPS)
    assert real_opp is not None
    assert real_opp.kind == "BUY_ALL_YES_UNDERROUND"
    assert real_opp.max_sets == 15
    assert real_opp.edge_ticks_per_set > 0

    # 5. fair_value.py: CashRatioCalibrator re-calibrates periodically every 60s (overnight -> live RTH)
    assert KalshiFvShadowConfig().cash_ratio_recalibrate_interval_sec == 60.0
    cal = CashRatioCalibrator(recalibrate_interval_sec=60.0)
    assert cal.needs_recalibration("ES=F", now_monotonic=100.0) is True
    # Pre-market (08:30 ET): cash_ts stale -> uses aligned prior-close ratio (5990 / 6030), NEVER cross-day cash_px/fut_prev
    r_pre = cal.update(
        "ES=F",
        fut_px=6050.0,
        fut_prev=6030.0,
        fut_ts=1_700_050_000,
        cash_px=6000.0,
        cash_prev=5990.0,
        cash_ts=1_700_000_000,
        now_monotonic=100.0,
        now_epoch=1_700_050_010.0,
    )
    assert r_pre == pytest.approx(5990.0 / 6030.0)
    assert cal.last_is_live["ES=F"] is False
    assert cal.needs_recalibration("ES=F", now_monotonic=130.0) is False
    assert cal.needs_recalibration("ES=F", now_monotonic=160.0) is True
    # RTH opens (+60s later): BOTH fut_ts & cash_ts fresh vs now_epoch -> switches to live RTH ratio (6040 / 6060)
    r_rth = cal.update(
        "ES=F",
        fut_px=6060.0,
        fut_prev=6030.0,
        fut_ts=1_700_053_600,
        cash_px=6040.0,
        cash_prev=6000.0,
        cash_ts=1_700_053_590,
        now_monotonic=160.0,
        now_epoch=1_700_053_610.0,
    )
    assert r_rth == pytest.approx(6040.0 / 6060.0)
    assert cal.last_is_live["ES=F"] is True


def test_round2_managed_by_core_uncertain_missing_location_and_stop_attach(tmp_path: Path) -> None:
    """Gap 1: managed_by_core=True BUY missing-Location error reconciles & attaches disaster STOP_LIMIT."""
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    class _MissingLocationThenStopOkClient(_BaseMockClient):
        def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
            if payload.get("orderType") == "LIMIT":
                # Broker filled the BUY but returned 201 with missing Location header!
                self.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 40, "averagePrice": 6.80}]
                raise RuntimeError("Schwab place_order response missing orderId / Location header")
            return super().place_order(payload)

    client = _MissingLocationThenStopOkClient()
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="r2_core_loc", managed_by_core=True)

    with pytest.raises(RuntimeError, match="missing orderId"):
        adapter.submit_limit_order(
            OrderIntent(
                order_id="b-loc-1",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=40,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=now,
            )
        )
    # Must reconcile position to exact 40 (no double-count) AND attach protective STOP_LIMIT!
    assert adapter._positions["XYZ"] == 40
    assert "XYZ" in adapter._active_disaster_stops
    assert any(p.get("orderType") == "STOP_LIMIT" and p.get("quantity") == 40 for p in client.placed)
    ledger.close()


def test_round2_cancel_race_pending_cancel_view_stop_confirm_and_fifo_queue(tmp_path: Path) -> None:
    """Gap 2: is_pending_cancel view, deferred reservation release, stop-cancel HTTP-200 fill confirm, FIFO queue."""
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    # 1. SchwabExecutionPort.cancel_order keeps _reserved_orders intact while PENDING_CANCEL & get_open_orders reports is_pending_cancel=True
    client = _BaseMockClient()
    adapter, ledger, _ = _make_live_adapter(tmp_path, client, name="r2_pc", managed_by_core=False)
    port = SchwabExecutionPort(adapter)
    core = _RecordingCore("XYZ", "vwap_pullback")
    port.register_core(core)

    port.submit_limit_order(
        order_id="b-pc",
        side="BUY",
        shares=50,
        limit_price_ticks=68_000,
        reduce_only=False,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    brk_oid = port._client_to_broker["b-pc"]
    assert brk_oid in adapter._reserved_orders
    client.order_states[brk_oid] = {"order_id": brk_oid, "status": "PENDING_CANCEL", "filled_qty": 0}

    port.cancel_order("b-pc")
    # Reservation MUST still be held (not prematurely released!) and get_open_orders reports is_pending_cancel=True
    assert brk_oid in adapter._reserved_orders
    assert ledger.available_settled_cash(now.date()) == pytest.approx(2000.0 - 50 * 6.80)
    views = port.get_open_orders("XYZ", "vwap_pullback")
    assert len(views) == 1 and views[0].is_pending_cancel is True

    # Once terminal CANCELED arrives, reservation IS released cleanly
    client.order_states[brk_oid] = {"order_id": brk_oid, "status": "CANCELED", "filled_qty": 0}
    port.cancel_order("b-pc")
    assert brk_oid not in adapter._reserved_orders
    assert ledger.available_settled_cash(now.date()) == pytest.approx(2000.0)
    ledger.close()

    # 2. _cancel_active_disaster_stop catches stop filled during PENDING_CANCEL even after HTTP 200 cancel!
    class _StopPendingThenFilledClient(_BaseMockClient):
        def __init__(self) -> None:
            super().__init__()
            self._stop_polls = 0

        def get_order(self, order_id: str) -> dict[str, Any]:
            self._stop_polls += 1
            if self._stop_polls == 1:
                return {"order_id": order_id, "status": "PENDING_CANCEL", "filled_qty": 0}
            return {"order_id": order_id, "status": "FILLED", "filled_qty": 40, "avg_fill_price": 6.45}

    c_stop = _StopPendingThenFilledClient()
    a_stop, l_stop, _ = _make_live_adapter(tmp_path, c_stop, name="r2_stop200", managed_by_core=True)
    port_stop = SchwabExecutionPort(a_stop)
    core_stop = _RecordingCore("XYZ", "vwap_pullback")
    port_stop.register_core(core_stop)
    a_stop._symbol_strategies["XYZ"] = "vwap_pullback"
    stop_oid = a_stop.on_entry_partial_or_full_fill("b-s1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop_oid is not None
    c_stop.positions = []  # Already closed by stop fill!
    placed_before = len(c_stop.placed)

    # Attempting to SELL via port must reconcile the HTTP-200 stop cancel fill and submit ZERO duplicate SELL!
    ack = port_stop.submit_limit_order(
        order_id="s-dup-check",
        side="SELL",
        shares=40,
        limit_price_ticks=64_500,
        reduce_only=True,
        intent_meta={
            "symbol": "XYZ",
            "strategy": "vwap_pullback",
            "venue": "NASDAQ",
            "target_move_per_share": 0.25,
            "quote": q,
            "now_utc": now,
        },
    )
    assert ack.accepted is True
    assert len(c_stop.placed) == placed_before  # ZERO duplicate SELL submitted!
    assert any(k == "FILLED" and ev.side == "SELL" and ev.fill_qty == 40 for k, ev in core_stop.events)
    l_stop.close()

    # 3. FIFO _reconciled_stop_fills queue is NOT wiped by an unrelated submit_limit_order!
    c_q = _BaseMockClient()
    a_q, l_q, _ = _make_live_adapter(tmp_path, c_q, name="r2_fifo", managed_by_core=True)
    a_q._enqueue_reconciled_stop_fill({"stop_id": "st-1", "symbol": "AAA", "sold_qty": 20, "fill_price": 5.0, "open_qty": 0})
    a_q._enqueue_reconciled_stop_fill({"stop_id": "st-2", "symbol": "BBB", "sold_qty": 15, "fill_price": 6.0, "open_qty": 0})
    # Submit an unrelated BUY on CCC -> must NOT wipe queued stop fills for AAA / BBB!
    a_q.submit_limit_order(
        OrderIntent(
            order_id="b-ccc", symbol="CCC", strategy="vwap_pullback", side="BUY",
            shares=10, limit_price=6.80, target_move_per_share=0.20, quote=q.model_copy(update={"symbol": "CCC"}), now_utc=now,
        )
    )
    assert [x["stop_id"] for x in a_q.pop_reconciled_stop_fills("AAA")] == ["st-1"]
    assert [x["stop_id"] for x in a_q.pop_reconciled_stop_fills("BBB")] == ["st-2"]
    assert a_q.pop_reconciled_stop_fills() == []
    l_q.close()


def test_round2_bridge_preserves_explicit_zero_bid_ask_size() -> None:
    """Gap 3: explicit bidSize=0 / askSize=0 MUST stay 0 (never fabricated to 100!)."""
    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    raw = SimpleNamespace(
        get_quote=lambda sym: _Resp(
            {
                sym: {
                    "quote": {
                        "bidPrice": 6.80,
                        "askPrice": 6.82,
                        "bidSize": 0,
                        "askSize": 0,
                        "quoteTimeInLong": 1762786800000,
                    },
                    "reference": {"exchange": "Q"},
                }
            }
        )
    )
    q = SchwabPyClientBridge(raw_client=raw, account_hash="H").get_quote("EMPTY")
    assert q.bid_size == 0
    assert q.ask_size == 0


def test_round2_kalshi_3xx_404_ttl_paper_sim_ws_strict_and_cash_ratio_calibrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gaps 4 & 5: 3xx reject, 404 cancel recovery + TTL, exact-fee paper sim, ws strict_seq, CashRatioCalibrator guards."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    # 1. demo_client explicitly rejects 3xx redirect responses with HTTPStatusError
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    key_file = tmp_path / "k3xx.pem"
    key_file.write_bytes(pem)
    demo_client = KalshiDemoRestClient("k-3xx", key_file, use_demo=True)

    class _RedirectHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["follow_redirects"] is False

        def __enter__(self) -> _RedirectHttpxClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            req = httpx.Request(method, url)
            return httpx.Response(302, headers={"Location": "https://evil.example/steal"}, request=req)

    monkeypatch.setattr(httpx, "Client", _RedirectHttpxClient)
    with pytest.raises(httpx.HTTPStatusError, match="HTTP 302"):
        demo_client.get_balance()

    # 2. demo_paper: passes expiration_ts TTL (~30s) AND recovers cleanly from HTTP 404 on cancel
    class _TtlAnd404Client:
        def __init__(self) -> None:
            self.placed: list[dict[str, Any]] = []

        def place_passive_limit_order(
            self, ticker, side, count, price_cents, *, post_only=True, client_order_id=None, expiration_ts=None
        ):
            oid = f"ttl-{len(self.placed) + 1}"
            self.placed.append({"order_id": oid, "side": side, "price_cents": price_cents, "expiration_ts": expiration_ts})
            return {"order": {"order_id": oid, "status": "resting", "remaining_count": str(count)}}

        def cancel_order(self, order_id, *, market_ticker=None):
            req = httpx.Request("DELETE", f"https://demo-api.kalshi.co/trade-api/v2/portfolio/events/orders/{order_id}")
            resp = httpx.Response(404, text="not found", request=req)
            raise httpx.HTTPStatusError("404 Not Found", request=req, response=resp)

    c_ttl = _TtlAnd404Client()
    ctrl = _TickerQuoteController("KXINX-TTL", c_ttl, KalshiDemoPaperConfig(quote_size=2, order_ttl_sec=30))
    ctrl.apply_action(MmQuoteAction(action="QUOTE", yes_bid_ticks=4_000, yes_qty=2, no_bid_ticks=5_500, no_qty=2))
    assert len(c_ttl.placed) == 2
    assert all(p["expiration_ts"] is not None and p["expiration_ts"] > 0 for p in c_ttl.placed)

    # Reprice triggers 404 on old order -> clears resting & places replacement cleanly (NOT stuck forever!)
    ctrl.apply_action(MmQuoteAction(action="QUOTE", yes_bid_ticks=4_100, yes_qty=2, no_bid_ticks=5_500, no_qty=2))
    assert len(c_ttl.placed) == 3
    assert ctrl.resting["yes"] is not None and ctrl.resting["yes"].price_cents == 41

    # 3. engine.py: run_kalshi_paper_sim() uses exact parabolic taker fees by default
    sim_summary = run_kalshi_paper_sim(steps=120)
    assert sim_summary.arb_opportunities_detected == 4
    assert sim_summary.arb_locked_profit_usd > 0.0

    # 4. ws_client.py: strict_seq=True rejects sequence gaps & missing seq while default remains backward-compatible
    bk_ws = KalshiL2Book("KXWS-1")
    assert apply_kalshi_ws_message(
        bk_ws,
        {"type": "orderbook_snapshot", "seq": 10, "msg": {"market_ticker": "KXWS-1", "yes": [[48, 20]], "no": [[50, 20]]}},
        strict_seq=True,
    )
    assert apply_kalshi_ws_message(
        bk_ws,
        {"type": "orderbook_delta", "seq": 11, "msg": {"market_ticker": "KXWS-1", "side": "yes", "price": 48, "delta": 5}},
        strict_seq=True,
    )
    with pytest.raises(ValueError, match="kalshi_seq_gap"):
        apply_kalshi_ws_message(
            bk_ws,
            {"type": "orderbook_delta", "seq": 13, "msg": {"market_ticker": "KXWS-1", "side": "yes", "price": 48, "delta": -25}},
            strict_seq=True,
        )
    assert bk_ws.best_yes_bid() == (4_800, 25)

    # 5. fair_value.py: CashRatioCalibrator rejects frozen weekend timestamps, clamps [0.97, 1.03], retains last valid ratio
    cal = CashRatioCalibrator(recalibrate_interval_sec=60.0)
    # First live RTH calibration
    r1 = cal.update(
        "ES=F",
        fut_px=6060.0,
        fut_prev=6030.0,
        fut_ts=1_700_053_600,
        cash_px=6040.0,
        cash_prev=6000.0,
        cash_ts=1_700_053_590,
        now_monotonic=100.0,
        now_epoch=1_700_053_610.0,
    )
    assert r1 == pytest.approx(6040.0 / 6060.0)
    assert cal.last_is_live["ES=F"] is True

    # Weekend/closed: BOTH fut_ts and cash_ts are identical (Friday close) but 24h behind now_epoch -> NOT live, retains r1!
    r2 = cal.update(
        "ES=F",
        fut_px=6200.0,
        fut_prev=6030.0,
        fut_ts=1_700_053_600,
        cash_px=5900.0,
        cash_prev=5800.0,
        cash_ts=1_700_053_600,
        now_monotonic=200.0,
        now_epoch=1_700_140_000.0,
    )
    assert cal.last_is_live["ES=F"] is False
    assert r2 == pytest.approx(r1)  # Retained last valid ratio cleanly!

    # Outlier ratio (> 1.03) clamped conservatively to 1.03
    r_clamped = cal.update(
        "ES=F",
        fut_px=5000.0,
        fut_prev=5000.0,
        fut_ts=1_700_200_000,
        cash_px=6000.0,
        cash_prev=6000.0,
        cash_ts=1_700_200_000,
        now_monotonic=300.0,
        now_epoch=1_700_200_005.0,
    )
    assert r_clamped == pytest.approx(1.03)
