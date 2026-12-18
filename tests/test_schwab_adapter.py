"""Tests for Stage 3 SchwabLiveAdapter, rate limiter, disaster stops, repricing, and kill switch."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from schwab_bot.adapters.dma_contract import DmaAdapterProtocol
from schwab_bot.adapters.schwab_adapter import (
    SchwabLiveAdapter,
    SchwabPyClientBridge,
    SchwabRateLimitError,
    SchwabTokenStatus,
    TokenBucketLimiter,
    create_schwab_client_from_env,
    inspect_schwab_token,
)
from schwab_bot.config import BotConfig, TradingStage
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import LiveStageLockedError, OrderIntent, RiskGuard


class FakeSchwabClient:
    def __init__(self, fill_on_attempt: int = 3, fail_place: bool = False):
        self.placed: list[dict] = []
        self.canceled: list[str] = []
        self._attempt = 0
        self._fill_on = fill_on_attempt
        self._fail_place = fail_place
        self.open_orders = [{"order_id": "open-1", "symbol": "XYZ"}]
        self.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 40}]
        self.balances = {"settled_cash": 1800.0, "equity": 2050.0}

    def place_order(self, payload: dict) -> dict:
        if self._fail_place:
            raise RuntimeError("Schwab gateway timeout")
        self._attempt += 1
        oid = f"ord-{len(self.placed) + 1}"
        self.placed.append({"order_id": oid, **payload})
        filled = self._attempt >= self._fill_on
        return {"order_id": oid, "status": "FILLED" if filled else "WORKING"}

    def cancel_order(self, order_id: str) -> None:
        self.canceled.append(order_id)

    def get_open_orders(self) -> list[dict]:
        return list(self.open_orders)

    def get_positions(self) -> list[dict]:
        return list(self.positions)

    def get_account_balances(self) -> dict:
        return dict(self.balances)


def test_partial_fill_disaster_stop_sized_strictly_to_filled_qty(tmp_path: Path):  # Review Focus #4
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "s.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    assert isinstance(adapter, DmaAdapterProtocol)
    stop_id = adapter.on_entry_partial_or_full_fill(
        "b1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80, disaster_stop_pct=0.05
    )
    assert stop_id is not None
    assert fake.placed[-1]["orderType"] == "STOP_LIMIT"
    assert fake.placed[-1]["quantity"] == 40  # Never original 100


def test_exit_repricing_on_fast_drop_never_uses_market_order_on_otc(tmp_path: Path):  # Review Focus #5
    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    ledger = SettledCashLedger(tmp_path / "s2.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=3)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    bids = iter([2.00, 1.96, 1.92])
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    res = adapter.execute_exit_with_repricing(
        "ABC",
        "OTC",
        qty=100,
        quote_fn=lambda: QuoteSnapshot(
            symbol="ABC", venue="OTC", bid=next(bids), ask=2.05, bid_size=500, ask_size=500, ts_utc=now
        ),
        max_retries=3,
    )
    assert res["status"] == "FILLED"
    assert len(fake.canceled) == 2
    assert all(p["orderType"] == "LIMIT" for p in fake.placed)  # Zero MARKET orders on OTC


def test_rate_limiter_enforces_100_req_per_min_and_kill_switch_cancels_and_flattens(tmp_path: Path):
    limiter = TokenBucketLimiter(max_per_minute=3)
    assert [limiter.acquire(now_monotonic=10.0) for _ in range(4)] == [True, True, True, False]
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "s3.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    now = datetime(2026, 11, 10, 15, 45, tzinfo=timezone.utc)
    out = adapter.cancel_all_and_flatten(
        lambda s: QuoteSnapshot(
            symbol=s, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=500, ask_size=500, ts_utc=now
        )
    )
    assert "open-1" in fake.canceled and out["flattened_symbols"] == ["XYZ"]


def test_live_stage_double_opt_in_blocks_accidental_instantiation(tmp_path: Path):
    ledger = SettledCashLedger(tmp_path / "lock.db", 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)

    paper_cfg = BotConfig(stage=TradingStage.PAPER)
    paper_guard = RiskGuard(paper_cfg, ledger, 2000.0)
    with pytest.raises(LiveStageLockedError):
        SchwabLiveAdapter(
            paper_cfg,
            ledger,
            paper_guard,
            client=fake,
            env={"LIVE_TRADING_CONFIRMED": "true"},
            paper_graduated=True,
        )

    live_cfg = BotConfig(stage=TradingStage.LIVE)
    live_guard = RiskGuard(live_cfg, ledger, 2000.0)
    with pytest.raises(LiveStageLockedError):
        SchwabLiveAdapter(
            live_cfg,
            ledger,
            live_guard,
            client=fake,
            env={"LIVE_TRADING_CONFIRMED": "false"},
            paper_graduated=True,
        )
    with pytest.raises(LiveStageLockedError):
        SchwabLiveAdapter(
            live_cfg,
            ledger,
            live_guard,
            client=fake,
            env={"LIVE_TRADING_CONFIRMED": "true"},
            paper_graduated=False,
        )


def test_disaster_stop_replacement_and_otc_or_unknown_venue_skip(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    ledger = SettledCashLedger(tmp_path / "stops.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=99)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    stop1 = adapter.on_entry_partial_or_full_fill(
        "buy-1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80, disaster_stop_pct=0.05
    )
    assert stop1 == "ord-1"
    assert fake.placed[-1]["stopPrice"] == pytest.approx(6.46)
    assert fake.placed[-1]["price"] <= fake.placed[-1]["stopPrice"]

    # Subsequent fill brings cumulative filled_qty to 100 -> cancels stop1 and replaces with qty=100
    stop2 = adapter.on_entry_partial_or_full_fill(
        "buy-1", "XYZ", "NASDAQ", filled_qty=100, avg_price=6.80, disaster_stop_pct=0.05
    )
    assert stop2 == "ord-2"
    assert fake.canceled == [stop1]
    assert fake.placed[-1]["quantity"] == 100
    assert fake.placed[-1]["orderType"] == "STOP_LIMIT"

    # OTC and UNKNOWN venues do not support native STOP_LIMIT -> return None without placing order
    placed_before = len(fake.placed)
    assert adapter.on_entry_partial_or_full_fill("buy-2", "OTCX", "OTC", filled_qty=50, avg_price=4.00) is None
    assert adapter.on_entry_partial_or_full_fill("buy-3", "UNKX", "UNKNOWN", filled_qty=50, avg_price=4.00) is None
    assert len(fake.placed) == placed_before


def test_exit_repricing_cancels_disaster_stop_steps_down_and_cancels_unfilled_final(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.01)
    ledger = SettledCashLedger(tmp_path / "reprice.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=99)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    stop_id = adapter.on_entry_partial_or_full_fill(
        "buy-1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80, disaster_stop_pct=0.05
    )
    assert stop_id is not None

    bids = iter([6.70, 6.65, 6.60])
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    res = adapter.execute_exit_with_repricing(
        "XYZ",
        "NASDAQ",
        qty=40,
        quote_fn=lambda: QuoteSnapshot(
            symbol="XYZ", venue="NASDAQ", bid=next(bids), ask=6.72, bid_size=300, ask_size=300, ts_utc=now
        ),
        max_retries=3,
    )
    assert res["status"] == "UNFILLED"
    # Canceled prior disaster stop + all 3 unfilled limit exit retries
    assert fake.canceled == [stop_id, "ord-2", "ord-3", "ord-4"]
    exit_orders = fake.placed[1:]
    assert [o["orderType"] for o in exit_orders] == ["LIMIT", "LIMIT", "LIMIT"]
    assert exit_orders[0]["price"] == pytest.approx(6.63)  # 6.70 * 0.99 = 6.633 -> 6.63
    assert exit_orders[1]["price"] == pytest.approx(6.52)  # 6.65 * 0.98 = 6.517 -> 6.52
    assert exit_orders[2]["price"] == pytest.approx(6.40)  # 6.60 * 0.97 = 6.402 -> 6.40


def test_rate_limiter_refill_and_adapter_rate_limit_exception(tmp_path: Path):
    with pytest.raises(ValueError):
        TokenBucketLimiter(max_per_minute=0)

    limiter = TokenBucketLimiter(max_per_minute=60)  # 1 token/sec
    assert limiter.capacity == 60
    for _ in range(60):
        assert limiter.acquire(now_monotonic=100.0) is True
    assert limiter.acquire(now_monotonic=100.0) is False
    # 1.5 seconds later -> 1 token refilled
    assert limiter.acquire(now_monotonic=101.5) is True
    assert limiter.acquire(now_monotonic=101.5) is False

    # Adapter uses config.schwab_max_req_per_min and blocks over-limit calls
    cfg = BotConfig(stage=TradingStage.LIVE, schwab_max_req_per_min=3)
    ledger = SettledCashLedger(tmp_path / "rl.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    adapter.reconcile_account(date(2026, 11, 10))  # 1 client call
    snap = adapter.get_account_snapshot()  # +2 client calls (balances + positions) -> 3/3 used
    assert snap["settled_cash"] == pytest.approx(1800.0)
    with pytest.raises(SchwabRateLimitError):
        adapter.reconcile_account(date(2026, 11, 10))


def test_submit_limit_order_reconcile_and_kill_switch_cancels_disaster_stops(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "live.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=99)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    rec = adapter.reconcile_account(date(2026, 11, 10))
    assert rec["settled_cash"] == pytest.approx(1800.0)
    assert rec["equity"] == pytest.approx(2050.0)
    assert rec["cash_drift"] == pytest.approx(-200.0)
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(1800.0)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
    )
    order = adapter.submit_limit_order(
        OrderIntent(
            order_id="b-live-1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=50,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert order["status"] == "WORKING"
    assert order["orderType"] == "LIMIT"
    assert len(adapter.latency_records) == 1
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(1800.0 - 340.0)

    # Duplicate active order_id rejected cleanly
    with pytest.raises(ValueError):
        adapter.submit_limit_order(
            OrderIntent(
                order_id="b-live-1",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=50,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=t0,
            )
        )

    # Cancel restores T+1 cash reservation, then re-enter so kill switch cancels open orders + stop
    adapter.cancel_order(order["order_id"])
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(1800.0)
    order2 = adapter.submit_limit_order(
        OrderIntent(
            order_id="b-live-2",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=50,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert order2["status"] == "WORKING"

    # Disaster stop placed on partial fill, then kill switch cancels open-1, b-live-2, AND disaster stop
    stop_id = adapter.on_entry_partial_or_full_fill("b-live-2", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop_id is not None

    fake._fill_on = 1  # Allow kill-switch flatten sells to fill immediately
    out = adapter.cancel_all_and_flatten(
        lambda s: QuoteSnapshot(
            symbol=s, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=500, ask_size=500, ts_utc=t0
        )
    )
    assert "open-1" in out["canceled_orders"]
    assert stop_id in out["canceled_orders"]
    assert order2["order_id"] in out["canceled_orders"]
    assert out["flattened_symbols"] == ["XYZ"]
    # 40 shares filled @ 6.80 ($272.00 debited); remaining $68 reservation released; exit proceeds settle next Fedwire day (skipping Nov 11 Veterans Day)
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(1800.0 - 272.0)
    assert ledger.available_settled_cash(date(2026, 11, 12)) == pytest.approx(1800.0 - 272.0 + 40 * 6.72)

    # Failed place_order rolls back T+1 cash reservation and symbol lock cleanly
    failing_fake = FakeSchwabClient(fail_place=True)
    failing_adapter = SchwabLiveAdapter(
        cfg,
        SettledCashLedger(tmp_path / "fail.db", 2000.0),
        RiskGuard(cfg, SettledCashLedger(tmp_path / "fail.db", 2000.0), 2000.0),
        client=failing_fake,
        env={"LIVE_TRADING_CONFIRMED": "true"},
        paper_graduated=True,
    )
    with pytest.raises(RuntimeError):
        failing_adapter.submit_limit_order(
            OrderIntent(
                order_id="b-fail",
                symbol="AAA",
                strategy="vwap_pullback",
                side="BUY",
                shares=20,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q.model_copy(update={"symbol": "AAA"}),
                now_utc=t0,
            )
        )
    assert failing_adapter.ledger.available_settled_cash(t0.date()) == pytest.approx(2000.0)
    assert failing_adapter.risk_guard.acquire_symbol_lock("AAA", "orb_breakout") is True


def test_schwab_token_status_and_client_bridge_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    now_epoch = 1_700_000_000.0
    token_path = tmp_path / "schwab_token.json"
    # 6.5 days old (12 hours remaining on 7-day refresh token -> refresh_warning=True)
    creation_ts = int(now_epoch - (6.5 * 24 * 3600))
    token_payload = {
        "creation_timestamp": creation_ts,
        "token": {
            "expires_in": 1800,
            "expires_at": now_epoch + 1500.0,
            "access_token": "acc",
            "refresh_token": "ref",
        },
    }
    token_path.write_text(json.dumps(token_payload), encoding="utf-8")

    warn_status = inspect_schwab_token(token_path, now_epoch=now_epoch)
    assert isinstance(warn_status, SchwabTokenStatus)
    assert warn_status.access_expires_in_sec == pytest.approx(1500.0)
    assert warn_status.refresh_expires_in_hours == pytest.approx(12.0)
    assert warn_status.refresh_warning is True

    # Fresh token (1 hour old -> 167 hours remaining -> refresh_warning=False)
    fresh_status = inspect_schwab_token(
        {
            "creation_timestamp": int(now_epoch - 3600),
            "token": {"expires_at": now_epoch + 1800.0},
        },
        now_epoch=now_epoch,
    )
    assert fresh_status.refresh_expires_in_hours == pytest.approx(167.0)
    assert fresh_status.refresh_warning is False

    # Bridge around raw schwab-py Client interface
    class MockResponse:
        def __init__(self, json_data=None, headers=None, status_code=200):
            self._json = json_data
            self.headers = headers or {}
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._json

    class MockRawSchwabClient:
        class Account:
            class Fields:
                POSITIONS = "positions"

        def __init__(self):
            self.placed_specs = []
            self.canceled_calls = []
            self.token_metadata = SimpleNamespace(
                creation_timestamp=int(now_epoch - 3600),
                token={"expires_at": now_epoch + 1200.0},
            )

        def get_account_numbers(self):
            return MockResponse([{"accountNumber": "12345678", "hashValue": "HASH_ABC"}])

        def get_account(self, account_hash, *, fields=None):
            assert account_hash == "HASH_ABC"
            return MockResponse(
                {
                    "securitiesAccount": {
                        "type": "CASH",
                        "currentBalances": {
                            "cashAvailableForTrading": 1900.0,
                            "liquidationValue": 2170.0,
                        },
                        "positions": [
                            {
                                "longQuantity": 40.0,
                                "shortQuantity": 0.0,
                                "averagePrice": 6.75,
                                "marketValue": 270.0,
                                "instrument": {"symbol": "XYZ", "exchange": "NASDAQ"},
                            }
                        ],
                    }
                }
            )

        def get_orders_for_account(self, account_hash, **kwargs):
            return MockResponse(
                [
                    {
                        "orderId": 9901,
                        "status": "WORKING",
                        "orderType": "LIMIT",
                        "orderLegCollection": [{"instrument": {"symbol": "XYZ"}, "quantity": 40}],
                    },
                    {
                        "orderId": 9900,
                        "status": "FILLED",
                        "orderType": "LIMIT",
                        "orderLegCollection": [{"instrument": {"symbol": "XYZ"}, "quantity": 40}],
                    },
                ]
            )

        def place_order(self, account_hash, order_spec):
            self.placed_specs.append((account_hash, order_spec))
            return MockResponse(
                headers={"Location": "https://api.schwabapi.com/trader/v1/accounts/HASH_ABC/orders/777123"}
            )

        def cancel_order(self, order_id, account_hash):
            self.canceled_calls.append((order_id, account_hash))
            return MockResponse()

    raw = MockRawSchwabClient()
    bridge = SchwabPyClientBridge(raw_client=raw)
    assert bridge.account_hash == "HASH_ABC"
    assert bridge.get_account_balances() == {"settled_cash": 1900.0, "equity": 2170.0}
    positions = bridge.get_positions()
    assert positions == [
        {"symbol": "XYZ", "venue": "NASDAQ", "qty": 40, "market_value": 270.0, "averagePrice": 6.75}
    ]
    open_orders = bridge.get_open_orders()
    assert len(open_orders) == 1 and open_orders[0]["order_id"] == "9901"

    placed = bridge.place_order(
        {
            "session": "NORMAL",
            "duration": "DAY",
            "orderType": "LIMIT",
            "orderStrategyType": "SINGLE",
            "quantity": 40,
            "price": 6.80,
            "orderLegCollection": [
                {"instruction": "BUY", "quantity": 40, "instrument": {"symbol": "XYZ", "assetType": "EQUITY"}}
            ],
        }
    )
    assert placed == {"order_id": "777123", "status": "WORKING"}
    assert "quantity" not in raw.placed_specs[0][1]  # Stripped top-level convenience field before REST call
    bridge.cancel_order("777123")
    assert raw.canceled_calls == [(777123, "HASH_ABC")]

    bridge_token = inspect_schwab_token(bridge, now_epoch=now_epoch)
    assert bridge_token.access_expires_in_sec == pytest.approx(1200.0)
    assert bridge_token.refresh_warning is False

    # Factory validates credentials and invokes schwab.auth.easy_client lazily
    with pytest.raises(ValueError):
        create_schwab_client_from_env({}, token_path)

    captured_kwargs: dict = {}
    fake_auth_mod = ModuleType("schwab.auth")

    def _fake_easy_client(**kwargs):
        captured_kwargs.update(kwargs)
        return raw

    fake_auth_mod.easy_client = _fake_easy_client  # type: ignore[attr-defined]
    fake_schwab_pkg = ModuleType("schwab")
    fake_schwab_pkg.auth = fake_auth_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "schwab", fake_schwab_pkg)
    monkeypatch.setitem(sys.modules, "schwab.auth", fake_auth_mod)

    created = create_schwab_client_from_env(
        {
            "SCHWAB_APP_KEY": "key",
            "SCHWAB_APP_SECRET": "secret",
            "SCHWAB_CALLBACK_URL": "https://127.0.0.1:8182",
        },
        token_path,
    )
    assert isinstance(created, SchwabPyClientBridge)
    assert created.account_hash == "HASH_ABC"
    assert captured_kwargs["api_key"] == "key"
    assert captured_kwargs["app_secret"] == "secret"
    assert captured_kwargs["callback_url"] == "https://127.0.0.1:8182"
    assert captured_kwargs["token_path"] == str(token_path)

    # Margin account balance extraction never counts margin buyingPower/cashAvailableForTrading as cash
    margin_raw = SimpleNamespace(
        get_account=lambda h: MockResponse(
            {
                "securitiesAccount": {
                    "type": "MARGIN",
                    "currentBalances": {
                        "cashAvailableForTrading": 80000.0,
                        "cashBalance": 26000.0,
                        "liquidationValue": 26500.0,
                    },
                }
            }
        )
    )
    margin_bridge = SchwabPyClientBridge(raw_client=margin_raw, account_hash="HASH_MARGIN")
    assert margin_bridge.get_account_balances() == {"settled_cash": 26000.0, "equity": 26500.0}


def test_working_buy_fills_clear_reservations_on_entry_fill_and_reconcile(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
    )

    # Path A: Working BUY order transitions via partial then full on_entry_partial_or_full_fill
    ledger_a = SettledCashLedger(tmp_path / "f1a.db", 1800.0)
    guard_a = RiskGuard(cfg, ledger_a, 1800.0)
    fake_a = FakeSchwabClient(fill_on_attempt=99)
    fake_a.open_orders = []
    fake_a.positions = []
    fake_a.balances = {"settled_cash": 1800.0, "equity": 1800.0}
    adapter_a = SchwabLiveAdapter(
        cfg, ledger_a, guard_a, client=fake_a, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    order_a = adapter_a.submit_limit_order(
        OrderIntent(
            order_id="buy-a",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=50,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert order_a["status"] == "WORKING"
    assert ledger_a.available_settled_cash(t0.date()) == pytest.approx(1460.0)

    # Partial fill of 20 shares (is_final=False): $136 debited, $204 still reserved
    adapter_a.on_entry_partial_or_full_fill(
        "buy-a", "XYZ", "NASDAQ", filled_qty=20, avg_price=6.80, is_final=False
    )
    assert ledger_a.available_settled_cash(t0.date()) == pytest.approx(1460.0)

    # Final fill brings cumulative to 50 shares: reservation fully cleared, broker settled cash is $1460
    adapter_a.on_entry_partial_or_full_fill("buy-a", "XYZ", "NASDAQ", filled_qty=50, avg_price=6.80)
    fake_a.balances = {"settled_cash": 1460.0, "equity": 1800.0}
    fake_a.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 50, "market_value": 340.0}]
    adapter_a.reconcile_account(t0.date())
    assert ledger_a.available_settled_cash(t0.date()) == pytest.approx(1460.0)

    # Path B: Working BUY fills asynchronously on broker without on_entry_partial_or_full_fill -> reconcile_account clears stale reservation
    ledger_b = SettledCashLedger(tmp_path / "f1b.db", 1800.0)
    guard_b = RiskGuard(cfg, ledger_b, 1800.0)
    fake_b = FakeSchwabClient(fill_on_attempt=99)
    fake_b.open_orders = []
    fake_b.positions = []
    fake_b.balances = {"settled_cash": 1800.0, "equity": 1800.0}
    adapter_b = SchwabLiveAdapter(
        cfg, ledger_b, guard_b, client=fake_b, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    adapter_b.submit_limit_order(
        OrderIntent(
            order_id="buy-b",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=50,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert ledger_b.available_settled_cash(t0.date()) == pytest.approx(1460.0)

    # Simulate broker fill before reconcile_account
    fake_b.balances = {"settled_cash": 1460.0, "equity": 1800.0}
    fake_b.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 50, "market_value": 340.0}]
    adapter_b.reconcile_account(t0.date())
    assert ledger_b.available_settled_cash(t0.date()) == pytest.approx(1460.0)
    assert guard_b.acquire_symbol_lock("XYZ", "orb_breakout") is False


def test_schwab_bridge_get_order_prevents_repricing_oversell_loop(tmp_path: Path):
    class MockResponse:
        def __init__(self, json_data=None, headers=None, status_code=201):
            self._json = json_data
            self.headers = headers or {}
            self.status_code = status_code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            if self._json is None:
                raise ValueError("empty body")
            return self._json

    class RawClientWithGetOrder:
        def __init__(self, order_statuses: list[str], fail_cancel: bool = False):
            self.placed_specs = []
            self.canceled_calls = []
            self._statuses = iter(order_statuses)
            self._fail_cancel = fail_cancel

        def place_order(self, account_hash, order_spec):
            self.placed_specs.append((account_hash, order_spec))
            return MockResponse(
                headers={"Location": "https://api.schwabapi.com/trader/v1/accounts/H1/orders/777001"},
                status_code=201,
            )

        def get_order(self, order_id, account_hash):
            status = next(self._statuses)
            return MockResponse(
                {
                    "orderId": order_id,
                    "status": status,
                    "filledQuantity": 40.0 if status == "FILLED" else 0.0,
                    "remainingQuantity": 0.0 if status == "FILLED" else 40.0,
                    "quantity": 40.0,
                    "orderActivityCollection": [
                        {"executionLegs": [{"quantity": 40.0, "price": 6.75}]}
                    ]
                    if status == "FILLED"
                    else [],
                },
                status_code=200,
            )

        def cancel_order(self, order_id, account_hash):
            self.canceled_calls.append((order_id, account_hash))
            if self._fail_cancel:
                raise RuntimeError("Order already filled; cannot cancel")
            return MockResponse({}, status_code=200)

    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    quote = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.78, ask=6.80, bid_size=500, ask_size=500, ts_utc=now)

    # Case 1: 201 Created returns "WORKING", get_order confirms "FILLED" on attempt 1 -> zero cancels, zero extra sells
    raw1 = RawClientWithGetOrder(order_statuses=["FILLED"])
    bridge1 = SchwabPyClientBridge(raw_client=raw1, account_hash="H1")
    ledger1 = SettledCashLedger(tmp_path / "f2a.db", 2000.0)
    adapter1 = SchwabLiveAdapter(
        cfg, ledger1, RiskGuard(cfg, ledger1, 2000.0), client=bridge1, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    res1 = adapter1.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=3)
    assert res1["status"] == "FILLED"
    assert res1["attempts"] == 1
    assert res1["limit_price"] == pytest.approx(6.75)
    assert len(raw1.placed_specs) == 1
    assert len(raw1.canceled_calls) == 0

    # Case 2: Race where get_order initially says WORKING, cancel fails because order just filled, re-check sees FILLED
    raw2 = RawClientWithGetOrder(order_statuses=["WORKING", "FILLED"], fail_cancel=True)
    bridge2 = SchwabPyClientBridge(raw_client=raw2, account_hash="H1")
    ledger2 = SettledCashLedger(tmp_path / "f2b.db", 2000.0)
    adapter2 = SchwabLiveAdapter(
        cfg, ledger2, RiskGuard(cfg, ledger2, 2000.0), client=bridge2, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    res2 = adapter2.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=3)
    assert res2["status"] == "FILLED"
    assert res2["attempts"] == 1
    assert len(raw2.placed_specs) == 1


def test_kill_switch_continues_canceling_and_flattening_when_cancel_fails(tmp_path: Path):
    class PartialFailCancelClient(FakeSchwabClient):
        def cancel_order(self, order_id: str) -> None:
            if order_id == "open-bad":
                raise RuntimeError("404 order already closed")
            super().cancel_order(order_id)

    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "f3.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = PartialFailCancelClient(fill_on_attempt=1)
    fake.open_orders = [
        {"order_id": "open-bad", "symbol": "XYZ"},
        {"order_id": "open-good", "symbol": "XYZ"},
    ]
    fake.positions = [
        {"symbol": "XYZ", "venue": "NASDAQ", "qty": 40},
        {"symbol": "AAA", "venue": "NASDAQ", "qty": 25},
    ]
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    now = datetime(2026, 11, 10, 15, 45, tzinfo=timezone.utc)
    out = adapter.cancel_all_and_flatten(
        lambda s: QuoteSnapshot(symbol=s, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=500, ask_size=500, ts_utc=now)
    )
    assert out["canceled_orders"] == ["open-good"]
    assert len(out["cancel_errors"]) == 1 and out["cancel_errors"][0]["order_id"] == "open-bad"
    assert out["flattened_symbols"] == ["XYZ", "AAA"]


def test_schwab_bridge_balances_cash_unsettled_priority_and_margin_isolation():
    class Resp:
        def __init__(self, payload, headers=None):
            self._payload = payload
            self.headers = headers or {}

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    # CASH account with settledFunds explicitly set < cashAvailableForTrading
    cash_settled_client = SimpleNamespace(
        get_account=lambda h: Resp(
            {
                "securitiesAccount": {
                    "type": "CASH",
                    "currentBalances": {
                        "settledFunds": 1200.0,
                        "cashAvailableForTrading": 1800.0,
                        "cashBalance": 1800.0,
                        "liquidationValue": 2050.0,
                    },
                }
            }
        )
    )
    assert SchwabPyClientBridge(cash_settled_client, account_hash="H").get_account_balances() == {
        "settled_cash": 1200.0,
        "equity": 2050.0,
    }

    # CASH account without settledFunds uses cashBalance - unsettledCash before cashAvailableForTrading
    cash_unsettled_client = SimpleNamespace(
        get_account=lambda h: Resp(
            {
                "securitiesAccount": {
                    "type": "CASH",
                    "currentBalances": {
                        "cashBalance": 1800.0,
                        "unsettledCash": 600.0,
                        "cashAvailableForTrading": 1800.0,
                        "liquidationValue": 2050.0,
                    },
                }
            }
        )
    )
    assert SchwabPyClientBridge(cash_unsettled_client, account_hash="H").get_account_balances() == {
        "settled_cash": 1200.0,
        "equity": 2050.0,
    }

    # MARGIN account never falls back to availableFunds when cashBalance is absent
    margin_no_cash_client = SimpleNamespace(
        get_account=lambda h: Resp(
            {
                "securitiesAccount": {
                    "type": "MARGIN",
                    "currentBalances": {
                        "availableFunds": 50000.0,
                        "liquidationValue": 26500.0,
                    },
                }
            }
        )
    )
    assert SchwabPyClientBridge(margin_no_cash_client, account_hash="H").get_account_balances() == {
        "settled_cash": 0.0,
        "equity": 26500.0,
    }


def test_submit_limit_order_sell_cancels_stop_tracks_t1_proceeds_and_releases_lock(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "f5.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
    )
    adapter.submit_limit_order(
        OrderIntent(
            order_id="buy-1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=40,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    stop_id = adapter.on_entry_partial_or_full_fill("buy-1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop_id is not None

    # Partial SELL of 20 shares via submit_limit_order: cancels disaster stop first, keeps lock while 20 remain
    q_exit = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=7.00, ask=7.02, bid_size=500, ask_size=500, ts_utc=t0
    )
    sell1 = adapter.submit_limit_order(
        OrderIntent(
            order_id="sell-1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=20,
            limit_price=7.00,
            target_move_per_share=0.0,
            quote=q_exit,
            now_utc=t0,
        )
    )
    assert sell1["status"] == "FILLED"
    assert stop_id in fake.canceled
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is False  # Still holds 20 shares
    assert adapter._last_open_long_mv == pytest.approx(20 * 6.80)

    # Final SELL of remaining 20 shares releases lock, zeros exposure, and settles proceeds at T+1
    sell2 = adapter.submit_limit_order(
        OrderIntent(
            order_id="sell-2",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=20,
            limit_price=7.00,
            target_move_per_share=0.0,
            quote=q_exit,
            now_utc=t0,
        )
    )
    assert sell2["status"] == "FILLED"
    assert adapter._last_open_long_mv == pytest.approx(0.0)
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is True
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(2000.0 - 40 * 6.80)
    assert ledger.available_settled_cash(date(2026, 11, 12)) == pytest.approx(2000.0 - 40 * 6.80 + 40 * 7.00)


def test_cancel_working_buy_preserves_symbol_lock_while_position_or_stop_open(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "f6.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
    )
    # Initial filled BUY of 40 shares + active disaster stop
    adapter.submit_limit_order(
        OrderIntent(
            order_id="buy-1",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=40,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    adapter.on_entry_partial_or_full_fill("buy-1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)

    # Submit a second WORKING BUY and then cancel it -> lock MUST stay held because 40 sh position + stop exist
    fake._fill_on = 99
    scale_in = adapter.submit_limit_order(
        OrderIntent(
            order_id="buy-2",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=20,
            limit_price=6.75,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert scale_in["status"] == "WORKING"
    adapter.cancel_order(scale_in["order_id"])
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is False

    # Exiting the 40 shares clears both stop & position -> lock released
    fake._fill_on = 1
    res = adapter.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: q)
    assert res["status"] == "FILLED"
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is True


def test_disaster_stop_preserves_state_on_cancel_failure_and_ignores_rejected_stop(tmp_path: Path):
    class StopFailCancelAndRejectClient(FakeSchwabClient):
        def __init__(self):
            super().__init__(fill_on_attempt=1)
            self.reject_stop = False
            self.fail_cancel = False

        def place_order(self, payload: dict) -> dict:
            if self.reject_stop and payload.get("orderType") == "STOP_LIMIT":
                oid = f"ord-{len(self.placed) + 1}"
                self.placed.append({"order_id": oid, **payload})
                return {"order_id": oid, "status": "REJECTED"}
            return super().place_order(payload)

        def cancel_order(self, order_id: str) -> None:
            if self.fail_cancel:
                raise RuntimeError("Cancel rejected by broker")
            super().cancel_order(order_id)

    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "f7.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = StopFailCancelAndRejectClient()
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    stop1 = adapter.on_entry_partial_or_full_fill("b1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop1 is not None
    assert adapter._active_disaster_stops["XYZ"] == stop1

    # If cancel_order raises when replacing prior stop, _active_disaster_stops["XYZ"] stays intact
    fake.fail_cancel = True
    with pytest.raises(RuntimeError):
        adapter.on_entry_partial_or_full_fill("b1", "XYZ", "NASDAQ", filled_qty=60, avg_price=6.80)
    assert adapter._active_disaster_stops["XYZ"] == stop1

    # If cancel succeeds but new STOP_LIMIT returns REJECTED, return None and do NOT record stop
    fake.fail_cancel = False
    fake.reject_stop = True
    stop_rej = adapter.on_entry_partial_or_full_fill("b1", "XYZ", "NASDAQ", filled_qty=60, avg_price=6.80)
    assert stop_rej is None
    assert "XYZ" not in adapter._active_disaster_stops
    assert all(o.get("status") != "WORKING" for o in adapter._working_orders.values())


def test_for_kill_switch_bypasses_paper_graduation_but_blocks_buy_orders(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "ks_live.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)

    # Still requires LIVE_TRADING_CONFIRMED=true and TradingStage.LIVE
    with pytest.raises(LiveStageLockedError):
        SchwabLiveAdapter(
            cfg,
            ledger,
            guard,
            client=fake,
            env={"LIVE_TRADING_CONFIRMED": "false"},
            paper_graduated=False,
            for_kill_switch=True,
        )
    with pytest.raises(LiveStageLockedError):
        SchwabLiveAdapter(
            BotConfig(stage=TradingStage.PAPER),
            ledger,
            RiskGuard(BotConfig(stage=TradingStage.PAPER), ledger, 2000.0),
            client=fake,
            env={"LIVE_TRADING_CONFIRMED": "true"},
            paper_graduated=False,
            for_kill_switch=True,
        )

    # Succeeds without paper_graduated=True, flattens open positions, and blocks BUY orders
    adapter = SchwabLiveAdapter(
        cfg,
        ledger,
        guard,
        client=fake,
        env={"LIVE_TRADING_CONFIRMED": "true"},
        paper_graduated=False,
        for_kill_switch=True,
    )
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=200, ask_size=200, ts_utc=now)
    with pytest.raises(LiveStageLockedError):
        adapter.submit_limit_order(
            OrderIntent(
                order_id="ks-buy",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=10,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=now,
            )
        )
    assert fake.placed == []

    res = adapter.cancel_all_and_flatten(lambda s: q.model_copy(update={"symbol": s}))
    assert "open-1" in res["canceled_orders"]
    assert res["flattened_symbols"] == ["XYZ"]


def test_exit_reconciles_already_filled_and_partially_filled_disaster_stop(tmp_path: Path):
    class StopRaceClient(FakeSchwabClient):
        def __init__(self):
            super().__init__(fill_on_attempt=1)
            self.order_states: dict[str, dict] = {}
            self.fail_cancel_ids: set[str] = set()

        def cancel_order(self, order_id: str) -> None:
            if order_id in self.fail_cancel_ids:
                raise RuntimeError(f"Cannot cancel {order_id}: already filled/closed")
            super().cancel_order(order_id)

        def get_order(self, order_id: str) -> dict:
            return dict(self.order_states[order_id])

    cfg = BotConfig(stage=TradingStage.LIVE)
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    quote = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.70, ask=6.72, bid_size=500, ask_size=500, ts_utc=now
    )

    # Case 1: Disaster stop already FILLED all 40 shares before execute_exit_with_repricing
    ledger1 = SettledCashLedger(tmp_path / "ds_full.db", 2000.0)
    guard1 = RiskGuard(cfg, ledger1, 2000.0)
    c1 = StopRaceClient()
    a1 = SchwabLiveAdapter(
        cfg, ledger1, guard1, client=c1, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    a1.risk_guard.acquire_symbol_lock("XYZ", "vwap_pullback")
    a1._symbol_strategies["XYZ"] = "vwap_pullback"
    stop1 = a1.on_entry_partial_or_full_fill("b1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop1 is not None
    c1.fail_cancel_ids.add(stop1)
    c1.order_states[stop1] = {
        "order_id": stop1,
        "status": "FILLED",
        "filled_qty": 40,
        "remaining_qty": 0,
        "quantity": 40,
        "avg_fill_price": 6.46,
    }
    c1.positions = []
    placed_before = len(c1.placed)

    res1 = a1.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote)
    assert res1["status"] == "FILLED"
    assert res1["orders"] == []
    assert len(c1.placed) == placed_before  # No duplicate SELL submitted!
    assert "XYZ" not in a1._active_disaster_stops
    assert a1._positions == {}
    assert guard1.acquire_symbol_lock("XYZ", "orb_breakout") is True

    # Case 2: Disaster stop partially filled 25 of 40 shares -> exit only sells remaining 15 shares
    ledger2 = SettledCashLedger(tmp_path / "ds_part.db", 2000.0)
    guard2 = RiskGuard(cfg, ledger2, 2000.0)
    c2 = StopRaceClient()
    a2 = SchwabLiveAdapter(
        cfg, ledger2, guard2, client=c2, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    a2.risk_guard.acquire_symbol_lock("XYZ", "vwap_pullback")
    a2._symbol_strategies["XYZ"] = "vwap_pullback"
    stop2 = a2.on_entry_partial_or_full_fill("b2", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop2 is not None
    c2.fail_cancel_ids.add(stop2)
    c2.order_states[stop2] = {
        "order_id": stop2,
        "status": "CANCELED",
        "filled_qty": 25,
        "remaining_qty": 15,
        "quantity": 40,
        "avg_fill_price": 6.46,
    }
    c2.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 15}]
    placed_before2 = len(c2.placed)

    res2 = a2.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote)
    assert res2["status"] == "FILLED"
    assert len(c2.placed) == placed_before2 + 1
    assert c2.placed[-1]["orderLegCollection"][0]["instruction"] == "SELL"
    assert c2.placed[-1]["quantity"] == 15  # Never oversold 40!
    assert "XYZ" not in a2._active_disaster_stops
    assert a2._positions == {}

    # Case 3: submit_limit_order(side="SELL") when disaster stop already FILLED -> no duplicate SELL placed
    ledger3 = SettledCashLedger(tmp_path / "ds_sell_intent.db", 2000.0)
    guard3 = RiskGuard(cfg, ledger3, 2000.0)
    c3 = StopRaceClient()
    a3 = SchwabLiveAdapter(
        cfg, ledger3, guard3, client=c3, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    a3.risk_guard.acquire_symbol_lock("XYZ", "vwap_pullback")
    a3._symbol_strategies["XYZ"] = "vwap_pullback"
    stop3 = a3.on_entry_partial_or_full_fill("b3", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop3 is not None
    c3.fail_cancel_ids.add(stop3)
    c3.order_states[stop3] = {
        "order_id": stop3,
        "status": "FILLED",
        "filled_qty": 40,
        "remaining_qty": 0,
        "quantity": 40,
        "avg_fill_price": 6.46,
    }
    c3.positions = []
    placed_before3 = len(c3.placed)

    res3 = a3.submit_limit_order(
        OrderIntent(
            order_id="s-dup-guard",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="SELL",
            shares=40,
            limit_price=6.70,
            target_move_per_share=0.0,
            quote=quote,
            now_utc=now,
        )
    )
    assert res3["status"] == "FILLED"
    assert res3["quantity"] == 0
    assert len(c3.placed) == placed_before3
    assert "XYZ" not in a3._active_disaster_stops
    assert guard3.acquire_symbol_lock("XYZ", "orb_breakout") is True


def test_execute_exit_repricing_captures_cancel_race_partial_fill(tmp_path: Path):
    class CancelRaceClient(FakeSchwabClient):
        def __init__(self, post_cancel_filled: int):
            super().__init__(fill_on_attempt=2)
            self._post_cancel_filled = post_cancel_filled
            self._polls: dict[str, int] = {}

        def get_order(self, order_id: str) -> dict:
            n = self._polls.get(order_id, 0) + 1
            self._polls[order_id] = n
            if n == 1:
                return {
                    "order_id": order_id,
                    "status": "WORKING",
                    "filled_qty": 0,
                    "remaining_qty": 40,
                    "quantity": 40,
                    "avg_fill_price": None,
                }
            # Executed between first status check and cancel confirmation
            status = "FILLED" if self._post_cancel_filled >= 40 else "CANCELED"
            return {
                "order_id": order_id,
                "status": status,
                "filled_qty": self._post_cancel_filled,
                "remaining_qty": max(0, 40 - self._post_cancel_filled),
                "quantity": 40,
                "avg_fill_price": 6.74,
            }

    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    quote = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.78, ask=6.80, bid_size=500, ask_size=500, ts_utc=now
    )

    # Case 1: 25 of 40 fill before cancel confirms -> retry 2 only sells remaining 15
    ledger1 = SettledCashLedger(tmp_path / "cr1.db", 2000.0)
    guard1 = RiskGuard(cfg, ledger1, 2000.0)
    c1 = CancelRaceClient(post_cancel_filled=25)
    a1 = SchwabLiveAdapter(
        cfg, ledger1, guard1, client=c1, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    a1._positions["XYZ"] = 40
    res1 = a1.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=3)
    assert res1["status"] == "FILLED"
    assert [p["quantity"] for p in c1.placed] == [40, 15]
    assert a1._positions == {}
    assert ledger1.available_settled_cash(date(2026, 11, 12)) == pytest.approx(
        2000.0 + 25 * 6.74 + 15 * res1["limit_price"]
    )

    # Case 2: All 40 fill before cancel confirms -> immediately returns FILLED on attempt 1 with 0 retries
    ledger2 = SettledCashLedger(tmp_path / "cr2.db", 2000.0)
    guard2 = RiskGuard(cfg, ledger2, 2000.0)
    c2 = CancelRaceClient(post_cancel_filled=40)
    a2 = SchwabLiveAdapter(
        cfg, ledger2, guard2, client=c2, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    a2._positions["XYZ"] = 40
    res2 = a2.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=3)
    assert res2["status"] == "FILLED"
    assert res2["attempts"] == 1
    assert len(c2.placed) == 1
    assert a2._positions == {}


def test_schwab_bridge_guards_explicit_json_null_fields():
    class Resp:
        def __init__(self, payload, headers=None):
            self._payload = payload
            self.headers = headers or {}

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    raw = SimpleNamespace(
        Account=SimpleNamespace(Fields=SimpleNamespace(POSITIONS="positions")),
        get_order=lambda oid, h: Resp(
            {
                "orderId": None,
                "status": None,
                "filledQuantity": None,
                "remainingQuantity": None,
                "quantity": None,
                "orderLegCollection": [{"quantity": None, "instrument": None}],
                "orderActivityCollection": [
                    None,
                    {"executionLegs": [None, {"quantity": None, "price": None}]},
                ],
            }
        ),
        get_orders_for_account=lambda h: Resp(
            [
                {
                    "orderId": None,
                    "status": "WORKING",
                    "orderType": None,
                    "quantity": None,
                    "orderLegCollection": [{"instrument": None, "quantity": None}],
                }
            ]
        ),
        get_account=lambda h, fields=None: Resp(
            {
                "securitiesAccount": {
                    "type": None,
                    "currentBalances": None,
                    "initialBalances": {
                        "settledFunds": None,
                        "cashBalance": None,
                        "unsettledCash": None,
                        "cashAvailableForTrading": None,
                        "liquidationValue": None,
                        "equity": None,
                    },
                    "positions": [
                        {
                            "instrument": None,
                            "symbol": "XYZ",
                            "longQuantity": 10.0,
                            "shortQuantity": None,
                            "marketValue": None,
                            "averagePrice": None,
                        }
                    ],
                }
            }
        ),
    )
    bridge = SchwabPyClientBridge(raw_client=raw, account_hash="H_NULL")
    ord_info = bridge.get_order("123")
    assert ord_info == {
        "order_id": "123",
        "status": "UNKNOWN",
        "filled_qty": 0,
        "remaining_qty": 0,
        "quantity": 0,
        "avg_fill_price": None,
    }
    open_orders = bridge.get_open_orders()
    assert open_orders == [
        {"order_id": "", "symbol": "", "status": "WORKING", "orderType": None, "quantity": 0}
    ]
    positions = bridge.get_positions()
    assert positions == [
        {"symbol": "XYZ", "venue": "UNKNOWN", "qty": 10, "market_value": 0.0, "averagePrice": 0.0}
    ]
    assert bridge.get_account_balances() == {"settled_cash": 0.0, "equity": 0.0}


def test_scale_in_insufficient_cash_and_place_error_preserve_symbol_lock(tmp_path: Path):
    from unittest.mock import patch
    from schwab_bot.engine.risk_guard import RiskDecision

    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "scale_lock.db", 500.0)
    guard = RiskGuard(cfg, ledger, 500.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=300, ask_size=300, ts_utc=t0)

    # Open an initial 40-share position ($272, leaving $228 settled cash)
    first = adapter.submit_limit_order(
        OrderIntent(
            order_id="b-init",
            symbol="XYZ",
            strategy="vwap_pullback",
            side="BUY",
            shares=40,
            limit_price=6.80,
            target_move_per_share=0.20,
            quote=q,
            now_utc=t0,
        )
    )
    assert first["status"] == "FILLED"

    # Scale-in BUY for 50 shares ($340 > $228) hits InsufficientSettledCashError -> MUST NOT release lock
    with patch.object(
        guard,
        "evaluate_entry",
        return_value=RiskDecision(allowed=True, event_type=None, reason="ok"),
    ):
        rej = adapter.submit_limit_order(
            OrderIntent(
                order_id="b-scale-cash",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=50,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=t0,
            )
        )
    assert rej["status"] == "REJECTED"
    assert guard.acquire_symbol_lock("XYZ", "orb_breakout") is False

    # Initial BUY on another symbol AAA hitting InsufficientSettledCashError STILL releases lock cleanly
    with patch.object(
        guard,
        "evaluate_entry",
        return_value=RiskDecision(allowed=True, event_type=None, reason="ok"),
    ):
        rej_aaa = adapter.submit_limit_order(
            OrderIntent(
                order_id="b-aaa-cash",
                symbol="AAA",
                strategy="vwap_pullback",
                side="BUY",
                shares=50,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q.model_copy(update={"symbol": "AAA"}),
                now_utc=t0,
            )
        )
    assert rej_aaa["status"] == "REJECTED"
    assert guard.acquire_symbol_lock("AAA", "orb_breakout") is True


def test_submit_rounds_before_risk_gate_scale_in_stops_and_partial_reserves(tmp_path: Path):
    from schwab_bot.config import AccountMode

    cfg = BotConfig(stage=TradingStage.LIVE)
    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)

    # (a) $7.996 rounds up to $8.00 (>= max_price 8.00) -> MUST be rejected BEFORE place_order
    ledger_a = SettledCashLedger(tmp_path / "round.db", 2000.0)
    guard_a = RiskGuard(cfg, ledger_a, 2000.0)
    fake_a = FakeSchwabClient(fill_on_attempt=1)
    adapter_a = SchwabLiveAdapter(
        cfg, ledger_a, guard_a, client=fake_a, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    q_edge = QuoteSnapshot(
        symbol="EDGE", venue="NASDAQ", bid=7.990, ask=7.996, bid_size=300, ask_size=300, ts_utc=t0
    )
    res_round = adapter_a.submit_limit_order(
        OrderIntent(
            order_id="b-7996",
            symbol="EDGE",
            strategy="vwap_pullback",
            side="BUY",
            shares=20,
            limit_price=7.996,
            target_move_per_share=0.20,
            quote=q_edge,
            now_utc=t0,
        )
    )
    assert res_round["status"] == "REJECTED"
    assert fake_a.placed == []

    # (b) Scale-in BUY when canceling prior stop succeeds MUST size new stop to cumulative position (40 + 25 = 65)
    ledger_b = SettledCashLedger(tmp_path / "scale_stop.db", 2000.0)
    guard_b = RiskGuard(cfg, ledger_b, 2000.0)
    fake_b = FakeSchwabClient(fill_on_attempt=1)
    fake_b.positions = []
    adapter_b = SchwabLiveAdapter(
        cfg, ledger_b, guard_b, client=fake_b, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    q_xyz = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
    )
    adapter_b.submit_limit_order(
        OrderIntent(
            order_id="buy-1", symbol="XYZ", strategy="vwap_pullback", side="BUY",
            shares=40, limit_price=6.80, target_move_per_share=0.20, quote=q_xyz, now_utc=t0,
        )
    )
    stop1 = adapter_b.on_entry_partial_or_full_fill("buy-1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80)
    assert stop1 is not None and fake_b.placed[-1]["quantity"] == 40

    adapter_b.submit_limit_order(
        OrderIntent(
            order_id="buy-2", symbol="XYZ", strategy="vwap_pullback", side="BUY",
            shares=25, limit_price=6.90, target_move_per_share=0.20,
            quote=q_xyz.model_copy(update={"bid": 6.89, "ask": 6.90}), now_utc=t0,
        )
    )
    stop2 = adapter_b.on_entry_partial_or_full_fill("buy-2", "XYZ", "NASDAQ", filled_qty=25, avg_price=6.90)
    assert stop2 is not None
    assert stop1 in fake_b.canceled
    assert fake_b.placed[-1]["orderType"] == "STOP_LIMIT"
    assert fake_b.placed[-1]["quantity"] == 65  # Cumulative 40 + 25, NOT incremental 25

    # (c) Option B partial BUY fill reserves only remaining unfilled shares (2000 - 1500 = 500)
    ledger_c = SettledCashLedger(tmp_path / "optb_part.db", 26000.0)
    guard_c = RiskGuard(cfg, ledger_c, 26000.0)
    guard_c.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=26000.0, is_margin_approved=True)
    fake_c = FakeSchwabClient(fill_on_attempt=99)
    fake_c.positions = []
    fake_c.balances = {"settled_cash": 26000.0, "equity": 26000.0}
    adapter_c = SchwabLiveAdapter(
        cfg, ledger_c, guard_c, client=fake_c, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )
    adapter_c.reconcile_account(t0.date())

    adapter_c.submit_limit_order(
        OrderIntent(
            order_id="optb-b1", symbol="XYZ", strategy="vwap_pullback", side="BUY",
            shares=2000, limit_price=6.80, target_move_per_share=0.20, quote=q_xyz, now_utc=t0,
        )
    )
    adapter_c.on_entry_partial_or_full_fill(
        "optb-b1", "XYZ", "NASDAQ", filled_qty=1500, avg_price=6.80, is_final=False
    )
    fake_c.positions = [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 1500, "market_value": 1500 * 6.80}]
    snap_c = adapter_c.get_account_snapshot()
    assert snap_c["open_buy_reserves"] == pytest.approx(500 * 6.80)

    # New BUY for 1800 sh ($12,240): $10,200 open + $3,400 rem reserve + $12,240 = $25,840 <= $26,000 -> MUST allow!
    b2_res = adapter_c.submit_limit_order(
        OrderIntent(
            order_id="optb-b2", symbol="LMN", strategy="orb_breakout", side="BUY",
            shares=1800, limit_price=6.80, target_move_per_share=0.20,
            quote=q_xyz.model_copy(update={"symbol": "LMN"}), now_utc=t0,
        )
    )
    assert b2_res["status"] == "WORKING"


def test_execute_exit_repricing_continues_on_expired_cancel_race_and_reports_partial_qty(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    quote = QuoteSnapshot(
        symbol="XYZ", venue="NASDAQ", bid=6.80, ask=6.82, bid_size=500, ask_size=500, ts_utc=now
    )

    # (d1) cancel_order raises when order already EXPIRED (0 filled) -> MUST continue to attempt 2 & fill!
    class ExpiredRaceClient(FakeSchwabClient):
        def __init__(self) -> None:
            super().__init__(fill_on_attempt=2)
            self._polls = 0

        def cancel_order(self, order_id: str) -> None:
            raise RuntimeError("Order already expired")

        def get_order(self, order_id: str) -> dict:
            self._polls += 1
            if self._polls == 1:
                return {"order_id": order_id, "status": "WORKING", "filled_qty": 0, "remaining_qty": 40, "quantity": 40, "avg_fill_price": None}
            if self._polls == 2:
                return {"order_id": order_id, "status": "EXPIRED", "filled_qty": 0, "remaining_qty": 40, "quantity": 40, "avg_fill_price": None}
            return {"order_id": order_id, "status": "FILLED", "filled_qty": 40, "remaining_qty": 0, "quantity": 40, "avg_fill_price": 6.73}

    ledger1 = SettledCashLedger(tmp_path / "exp_race.db", 2000.0)
    adapter1 = SchwabLiveAdapter(
        cfg, ledger1, RiskGuard(cfg, ledger1, 2000.0), client=ExpiredRaceClient(),
        env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True,
    )
    adapter1._positions["XYZ"] = 40
    res1 = adapter1.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=3)
    assert res1["status"] == "FILLED"
    assert res1["attempts"] == 2
    assert res1["sold_qty"] == 40
    assert res1["remaining_qty"] == 0

    # (d2) Partial fill 15/40 on attempt 1, then attempt 2 fills 0 -> exhausted dict reports sold_qty=15, remaining_qty=25
    class PartialExhaustClient(FakeSchwabClient):
        def __init__(self) -> None:
            super().__init__(fill_on_attempt=99)
            self._calls: dict[str, int] = {}

        def get_order(self, order_id: str) -> dict:
            n = self._calls.get(order_id, 0) + 1
            self._calls[order_id] = n
            if order_id == "ord-1" and n == 2:
                return {"order_id": order_id, "status": "CANCELED", "filled_qty": 15, "remaining_qty": 25, "quantity": 40, "avg_fill_price": 6.77}
            return {"order_id": order_id, "status": "WORKING", "filled_qty": 0, "remaining_qty": 25, "quantity": 40, "avg_fill_price": None}

    ledger2 = SettledCashLedger(tmp_path / "part_exh.db", 2000.0)
    adapter2 = SchwabLiveAdapter(
        cfg, ledger2, RiskGuard(cfg, ledger2, 2000.0), client=PartialExhaustClient(),
        env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True,
    )
    adapter2._positions["XYZ"] = 40
    res2 = adapter2.execute_exit_with_repricing("XYZ", "NASDAQ", qty=40, quote_fn=lambda: quote, max_retries=2)
    assert res2["status"] == "UNFILLED"
    assert res2["qty"] == 40
    assert res2["sold_qty"] == 15
    assert res2["remaining_qty"] == 25


def test_schwab_protocol_includes_get_quote_and_margin_and_bridge_handles_quote_time_in_long(tmp_path: Path):
    from schwab_bot.adapters.schwab_adapter import SchwabClientProtocol

    assert hasattr(SchwabClientProtocol, "get_quote")
    assert hasattr(SchwabClientProtocol, "is_margin_approved")

    class Resp:
        def __init__(self, payload, headers=None):
            self._payload = payload
            self.headers = headers or {}

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class RawQuoteClient:
        class Account:
            class Fields:
                POSITIONS = "positions"

        def get_quote(self, symbol: str):
            if symbol == "ZERO":
                return Resp(
                    {
                        "ZERO": {
                            "quote": {"bidPrice": 6.80, "askPrice": 6.82, "quoteTimeInLong": 0, "quoteTime": 0},
                            "reference": {"exchange": "Q"},
                        }
                    }
                )
            if symbol == "LONGTS":
                return Resp(
                    {
                        "LONGTS": {
                            "quote": {"bidPrice": 6.80, "askPrice": 6.82, "quoteTimeInLong": 1762786800000},
                            "reference": {"exchange": "Q"},
                        }
                    }
                )
            return Resp(
                {
                    symbol: {
                        "quote": {"bidPrice": 6.80, "askPrice": 6.82, "quoteTimeInLong": 0, "quoteTime": 1762786805000},
                        "reference": {"exchange": "Q"},
                    }
                }
            )

        def get_account(self, account_hash, fields=None):
            return Resp({"securitiesAccount": {"type": "MARGIN", "currentBalances": {"cashBalance": 26000.0, "liquidationValue": 26000.0}, "positions": [{"symbol": "ZERO", "longQuantity": 10.0, "shortQuantity": 0.0, "instrument": {"symbol": "ZERO", "exchange": "NASDAQ"}}]}})

        def get_orders_for_account(self, account_hash, **kwargs):
            return Resp([])

        def place_order(self, account_hash, order_spec):
            return Resp({"orderId": "999", "status": "FILLED"})

        def get_order(self, order_id, account_hash):
            return Resp(
                {
                    "orderId": order_id,
                    "status": "FILLED",
                    "filledQuantity": 10.0,
                    "remainingQuantity": 0.0,
                    "quantity": 10.0,
                    "orderActivityCollection": [
                        {"executionLegs": [{"quantity": 10.0, "price": 6.76}]}
                    ],
                }
            )

        def cancel_order(self, order_id, account_hash):
            return Resp({})

    bridge = SchwabPyClientBridge(raw_client=RawQuoteClient(), account_hash="H1")
    assert isinstance(bridge, SchwabClientProtocol)

    q_long = bridge.get_quote("LONGTS")
    assert q_long.ts_utc == datetime(2025, 11, 10, 15, 0, tzinfo=timezone.utc)

    q_fallback = bridge.get_quote("FALL")
    assert q_fallback.ts_utc == datetime(2025, 11, 10, 15, 0, 5, tzinfo=timezone.utc)

    q_zero = bridge.get_quote("ZERO")
    assert q_zero.ts_utc.year >= 2026  # NEVER 1970-01-01!

    # End-to-end: flatten using quoteTimeInLong=0 MUST settle T+1 from today, not 1970-01-02
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "t1_ts.db", 2000.0)
    adapter = SchwabLiveAdapter(
        cfg, ledger, RiskGuard(cfg, ledger, 2000.0), client=bridge,
        env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True,
    )
    res = adapter.cancel_all_and_flatten(bridge.get_quote)
    assert res["flattened_symbols"] == ["ZERO"]
    # Proceeds must NOT be settled in 1970 (or before today)
    assert ledger.available_settled_cash(date(2020, 1, 1)) == pytest.approx(2000.0)


def test_schwab_execution_port_zero_rest_hot_path_disaster_stop_and_reconciled_fill(tmp_path: Path):
    from datetime import timedelta
    from schwab_bot.adapters.schwab_adapter import SchwabExecutionPort
    from schwab_bot.engine.strategy_core import StrategyCore
    from schwab_bot.explainability.models import DecisionEventType, ExplanationStore
    from schwab_bot.strategies.incremental import BarEvent, create_signal_engine

    cfg = BotConfig(stage=TradingStage.LIVE, disaster_stop_pct=0.05)
    ledger = SettledCashLedger(tmp_path / "schwab_port.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    store = ExplanationStore(tmp_path / "schwab_exp.db", tmp_path / "schwab_exp.jsonl")
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(
        cfg,
        ledger,
        guard,
        client=fake,
        env={"LIVE_TRADING_CONFIRMED": "true"},
        paper_graduated=True,
        explanation_store=store,
        managed_by_core=True,
    )
    port = SchwabExecutionPort(adapter)
    params = {"min_imbalance": 0.25, "min_vol_burst": 1.6, "vol_window": 10.0, "target_pct": 0.02, "stop_pct": 0.01, "max_hold_bars": 8.0}
    core = StrategyCore(
        symbol="XYZ",
        venue="NASDAQ",
        strategy_name="micro_momentum",
        display_name="Micro-Momentum",
        params=params,
        bot_config=cfg,
        signal_engine=create_signal_engine("micro_momentum", params, cfg.to_session_policy()),
        execution_port=port,
        risk_guard=guard,
        explanation_store=store,
    )
    port.register_core(core)

    # Hot-path reads must make ZERO REST calls
    tokens_before = adapter.rate_limiter._tokens
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    assert port.get_open_orders("XYZ", "micro_momentum") == []
    base_ts = datetime(2026, 1, 5, 14, 35, tzinfo=timezone.utc)
    q0 = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=5.00, ask=5.01, bid_size=100, ask_size=100, ts_utc=base_ts)
    _ = port.get_account_metrics("XYZ", q0)
    assert adapter.rate_limiter._tokens == pytest.approx(tokens_before)

    # Trigger entry via StrategyCore -> BUY fills immediately -> disaster STOP_LIMIT placed automatically
    for i in range(4):
        ts = base_ts + timedelta(minutes=i)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=ts, open=5.00, high=5.02, low=4.99, close=5.01,
                volume=1000.0 if i < 3 else 5000.0, bid=5.00, ask=5.01,
                bid_size=800 if i == 3 else 100, ask_size=100, venue="NASDAQ",
            )
        )

    assert port.get_open_position_qty("XYZ", "micro_momentum") > 0
    assert "XYZ" in adapter._active_disaster_stops
    # Disaster STOP_LIMIT must be excluded from get_open_orders so normal exits still run!
    assert port.get_open_orders("XYZ", "micro_momentum") == []
    assert any(p.get("orderType") == "STOP_LIMIT" for p in fake.placed)
    assert all(p.get("orderType") != "MARKET" for p in fake.placed)
    assert len([e for e in store.query(symbol="XYZ") if e.event_type == DecisionEventType.ENTRY_FILLED]) == 1

    # EOD bar triggers normal SELL -> cancels disaster stop first, places LIMIT SELL, fills & releases lock
    eod_ts = datetime(2026, 1, 5, 20, 55, tzinfo=timezone.utc)
    core.on_bar(
        BarEvent.from_utc(
            ts_utc=eod_ts, open=5.05, high=5.06, low=5.04, close=5.05,
            volume=1000.0, bid=5.04, ask=5.05, bid_size=100, ask_size=100, venue="NASDAQ",
        )
    )
    assert port.get_open_position_qty("XYZ", "micro_momentum") == 0
    assert guard.symbol_lock_owner("XYZ") is None
    assert "XYZ" not in adapter._active_disaster_stops
    assert any(e.event_type == DecisionEventType.EXIT_EOD for e in store.query(symbol="XYZ"))
    ledger.close()
    store.close()


def test_schwab_order_session_propagation_and_reconcile_filled_reserved_buy(tmp_path: Path):
    """LIMIT orders honor config.order_session (STOP_LIMIT stays NORMAL); reconcile checks get_order before canceling."""
    cfg = BotConfig(stage=TradingStage.LIVE, order_session="SEAMLESS")
    with SettledCashLedger(tmp_path / "sess.db", 2000.0) as ledger:
        guard = RiskGuard(cfg, ledger, 2000.0)
        fake = FakeSchwabClient(fill_on_attempt=99)  # Keep initial buy WORKING
        adapter = SchwabLiveAdapter(
            cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
        )
        t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
        q = QuoteSnapshot(
            symbol="XYZ", venue="NASDAQ", bid=6.79, ask=6.80, bid_size=500, ask_size=500, ts_utc=t0
        )
        res = adapter.submit_limit_order(
            OrderIntent(
                order_id="buy-sess",
                symbol="XYZ",
                strategy="vwap_pullback",
                side="BUY",
                shares=25,
                limit_price=6.80,
                target_move_per_share=0.20,
                quote=q,
                now_utc=t0,
            )
        )
        oid = res["order_id"]
        assert fake.placed[-1]["session"] == "SEAMLESS"

        # Now simulate that the BUY filled at the broker and disappeared from open orders before reconcile
        fake.open_orders = []
        fake.get_order = lambda _id: {
            "order_id": oid,
            "status": "FILLED",
            "filled_quantity": 25,
            "avg_fill_price": 6.80,
        }
        fake.balances = {"settled_cash": 2000.0 - 25 * 6.80, "equity": 2000.0}
        rec = adapter.reconcile_account(as_of=date(2026, 11, 10))
        assert rec["settled_cash"] == pytest.approx(2000.0 - 25 * 6.80)
        assert rec["cash_drift"] == pytest.approx(0.0)

        # Disaster STOP_LIMIT must always stay NORMAL even when config.order_session == "SEAMLESS"
        adapter.on_entry_partial_or_full_fill(oid, "XYZ", "NASDAQ", filled_qty=25, avg_price=6.80)
        stop_payloads = [p for p in fake.placed if p.get("orderType") == "STOP_LIMIT"]
        assert stop_payloads and stop_payloads[-1]["session"] == "NORMAL"


def test_authorize_schwab_manual_and_verify_readonly(tmp_path: Path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from schwab_bot.adapters.schwab_adapter import (
        authorize_schwab_manual_from_env,
        verify_schwab_readonly,
    )
    from schwab_bot.cli import main

    token_path = tmp_path / "schwab_token.json"
    with pytest.raises(ValueError, match="Missing Schwab credentials"):
        authorize_schwab_manual_from_env({}, token_path)

    class _Resp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    raw = SimpleNamespace(
        Account=SimpleNamespace(Fields=SimpleNamespace(POSITIONS="positions")),
        get_account_numbers=lambda: _Resp([{"accountNumber": "12345678", "hashValue": "HASH987654321"}]),
        get_account=lambda h, **kw: _Resp(
            {
                "securitiesAccount": {
                    "type": "CASH",
                    "currentBalances": {"settledFunds": 1950.0, "liquidationValue": 2000.0},
                    "positions": [],
                }
            }
        ),
        get_quote=lambda sym: _Resp(
            {sym: {"quote": {"bidPrice": 580.10, "askPrice": 580.15, "bidSize": 200, "askSize": 200}}}
        ),
    )

    captured: dict = {}

    def _fake_manual(**kwargs):
        captured.update(kwargs)
        Path(kwargs["token_path"]).write_text(
            json.dumps({"creation_timestamp": 1_800_000_000.0, "token": {"expires_at": 1_800_001_800.0}}),
            encoding="utf-8",
        )
        return raw

    fake_auth = ModuleType("schwab.auth")
    fake_auth.client_from_manual_flow = _fake_manual  # type: ignore[attr-defined]
    fake_auth.easy_client = lambda **kw: raw  # type: ignore[attr-defined]
    fake_pkg = ModuleType("schwab")
    fake_pkg.auth = fake_auth  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "schwab", fake_pkg)
    monkeypatch.setitem(sys.modules, "schwab.auth", fake_auth)

    # --verify-only fails cleanly when token file does not exist yet
    rc_missing = main(["schwab-auth", "--verify-only", "--data-dir", str(tmp_path)])
    assert rc_missing == 1

    env = {
        "SCHWAB_APP_KEY": "test-key",
        "SCHWAB_APP_SECRET": "test-secret",
        "SCHWAB_CALLBACK_URL": "https://127.0.0.1:8182",
    }
    bridge = authorize_schwab_manual_from_env(env, token_path)
    assert captured["callback_url"] == "https://127.0.0.1:8182"
    assert token_path.exists()

    summary = verify_schwab_readonly(bridge, token_path, quote_symbol="SPY")
    assert summary["connected"] is True
    assert summary["account_hash_prefix"] == "HASH9876"
    assert summary["equity"] == pytest.approx(2000.0)
    assert summary["settled_cash"] == pytest.approx(1950.0)
    assert summary["quote_symbol"] == "SPY"
    assert summary["quote_bid"] == pytest.approx(580.10)
    assert summary["quote_ask"] == pytest.approx(580.15)


def test_reconcile_uses_filled_qty_key_and_retries_idempotent_reads_only(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "rec_qty.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)

    class _PartialAndFlakyClient(FakeSchwabClient):
        def __init__(self) -> None:
            super().__init__(fill_on_attempt=99)
            self.order_responses: dict[str, dict] = {}
            self.balance_calls = 0
            self.place_calls = 0

        def get_open_orders(self) -> list[dict]:
            return []

        def get_order(self, order_id: str) -> dict:
            return self.order_responses[order_id]

        def get_account_balances(self) -> dict[str, float]:
            self.balance_calls += 1
            if self.balance_calls == 1:
                raise ConnectionError("transient broker reset")
            return {"settled_cash": 1870.0, "equity": 2000.0}

        def place_order(self, payload: dict) -> dict:
            self.place_calls += 1
            raise ConnectionError("do not retry non-idempotent place_order")

    fake = _PartialAndFlakyClient()
    adapter = SchwabLiveAdapter(
        cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True
    )

    # 1. Partial fill: filled_qty=20 (quantity=50) must book ONLY 20*$6.50=$130, NOT 50*$6.50=$325!
    today = date(2026, 12, 16)
    ledger.reserve_buy("cid-partial", notional=325.0, commission=0.0, as_of=today)
    adapter._reserved_orders["oid-partial"] = "cid-partial"
    adapter.orders["oid-partial"] = {"venue": "NASDAQ"}
    fake.order_responses["oid-partial"] = {
        "status": "CANCELED",
        "filled_qty": 20,
        "quantity": 50,
        "avg_fill_price": 6.50,
    }

    # Also test a 0-fill canceled order (must release full reservation, NEVER book quantity=50!)
    ledger.reserve_buy("cid-zero", notional=325.0, commission=0.0, as_of=today)
    adapter._reserved_orders["oid-zero"] = "cid-zero"
    adapter.orders["oid-zero"] = {"venue": "NASDAQ"}
    fake.order_responses["oid-zero"] = {
        "status": "CANCELED",
        "filled_qty": 0,
        "quantity": 50,
        "price": 6.50,
    }

    # Transient ConnectionError on first get_account_balances retries automatically & succeeds on attempt 2
    rec = adapter.reconcile_account(today)
    assert fake.balance_calls == 2
    assert rec["cash_drift"] == pytest.approx(0.0)
    assert ledger.available_settled_cash(today) == pytest.approx(1870.0)

    # 2. Non-idempotent place_order MUST NOT retry on ConnectionError
    with pytest.raises(ConnectionError, match="do not retry"):
        adapter._call_client("place_order", {"orderType": "LIMIT"})
    assert fake.place_calls == 1





