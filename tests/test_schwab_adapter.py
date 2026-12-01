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
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(1800.0)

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
