"""Stage 3 Charles Schwab live adapter, OAuth token diagnostics, rate pacer, and kill switch."""

from __future__ import annotations

import json
import re
import time as py_time
from collections.abc import Callable, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from schwab_bot.adapters.dma_contract import LatencyRecord
from schwab_bot.config import (
    AccountMode,
    BotConfig,
    TradingStage,
    VenueClass,
    classify_venue,
    commission_for_venue,
)
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import InsufficientSettledCashError, SettledCashLedger
from schwab_bot.engine.risk_guard import LiveStageLockedError, OrderIntent, RiskGuard
from schwab_bot.explainability.models import (
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
)

_ET_TZ = ZoneInfo("America/New_York")
_ACCESS_TOKEN_LIFETIME_SEC = 1800.0
_REFRESH_TOKEN_LIFETIME_SEC = 7.0 * 24.0 * 3600.0
_REFRESH_WARNING_HOURS = 24.0
_TERMINAL_ORDER_STATUSES = frozenset({"FILLED", "REJECTED", "CANCELED", "EXPIRED"})
_OPEN_ORDER_STATUSES = frozenset(
    {
        "AWAITING_PARENT_ORDER",
        "AWAITING_CONDITION",
        "AWAITING_STOP_CONDITION",
        "AWAITING_MANUAL_REVIEW",
        "ACCEPTED",
        "AWAITING_UR_OUT",
        "PENDING_ACTIVATION",
        "QUEUED",
        "WORKING",
        "PENDING_REPLACE",
        "NEW",
        "PENDING_ACKNOWLEDGEMENT",
    }
)
_ORDER_LOCATION_RE = re.compile(r"/orders/([^/?#]+)")


class SchwabRateLimitError(RuntimeError):
    """Raised when a Schwab API request exceeds the configured per-minute rate limit."""


class TokenBucketLimiter:
    """Monotonic token-bucket rate limiter enforcing Schwab's per-minute request cap."""

    def __init__(self, max_per_minute: int = 100) -> None:
        if max_per_minute < 1:
            raise ValueError("max_per_minute must be at least 1")
        self.capacity = int(max_per_minute)
        self._tokens = float(max_per_minute)
        self._refill_per_sec = float(max_per_minute) / 60.0
        self._last_monotonic: float | None = None

    def acquire(self, now_monotonic: float | None = None) -> bool:
        """Consume one request token if available, refilling smoothly from elapsed monotonic time."""
        now = py_time.monotonic() if now_monotonic is None else float(now_monotonic)
        if self._last_monotonic is None:
            self._last_monotonic = now
        elif now > self._last_monotonic:
            elapsed = now - self._last_monotonic
            self._tokens = min(float(self.capacity), self._tokens + elapsed * self._refill_per_sec)
            self._last_monotonic = now

        if self._tokens >= 1.0 - 1e-12:
            self._tokens = max(0.0, self._tokens - 1.0)
            return True
        return False


class SchwabTokenStatus(BaseModel):
    """Health snapshot for Schwab 30-minute access token and 7-day OAuth refresh token."""

    access_expires_in_sec: float
    refresh_expires_in_hours: float
    refresh_warning: bool


@runtime_checkable
class SchwabClientProtocol(Protocol):
    """Minimal synchronous broker interface consumed by SchwabLiveAdapter."""

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit an order payload and return broker acknowledgement containing order_id & status."""
        ...

    def cancel_order(self, order_id: str) -> Any:
        """Cancel an existing working order by order_id."""
        ...

    def get_open_orders(self) -> list[dict[str, Any]]:
        """Return currently working/open broker orders."""
        ...

    def get_positions(self) -> list[dict[str, Any]]:
        """Return current broker positions with symbol, venue, and qty."""
        ...

    def get_account_balances(self) -> dict[str, float]:
        """Return broker settled_cash and equity balances."""
        ...


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _round_equity_price(price: float) -> float:
    if price <= 0.0:
        raise ValueError(f"price must be positive (got {price})")
    if price >= 1.0:
        return round(price, 2)
    return round(max(1e-4, price), 4)


def _format_schwab_price(price: float) -> str:
    rounded = _round_equity_price(price)
    if rounded >= 1.0:
        return f"{rounded:.2f}"
    return f"{rounded:.4f}"


def _build_equity_order_payload(
    symbol: str,
    instruction: Literal["BUY", "SELL"],
    quantity: int,
    order_type: Literal["LIMIT", "STOP_LIMIT"],
    limit_price: float,
    stop_price: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "session": "NORMAL",
        "duration": "DAY",
        "orderType": order_type,
        "orderStrategyType": "SINGLE",
        "quantity": int(quantity),
        "price": _round_equity_price(limit_price),
        "orderLegCollection": [
            {
                "instruction": instruction,
                "quantity": int(quantity),
                "instrument": {
                    "symbol": symbol,
                    "assetType": "EQUITY",
                },
            }
        ],
    }
    if stop_price is not None:
        payload["stopPrice"] = _round_equity_price(stop_price)
    return payload


def _extract_token_payload(token_source: Path | str | Mapping[str, Any] | Any) -> tuple[float | None, Mapping[str, Any], float | None]:
    if isinstance(token_source, (Path, str)):
        raw_data = json.loads(Path(token_source).read_text(encoding="utf-8"))
        return _extract_token_payload(raw_data)

    if isinstance(token_source, Mapping):
        inner = token_source.get("token")
        token_dict = inner if isinstance(inner, Mapping) else token_source
        creation_ts = token_source.get("creation_timestamp")
        return (float(creation_ts) if creation_ts is not None else None, token_dict, None)

    meta = getattr(token_source, "token_metadata", None)
    if meta is not None:
        creation_ts = getattr(meta, "creation_timestamp", None)
        token_dict = getattr(meta, "token", None)
        return (
            float(creation_ts) if creation_ts is not None else None,
            token_dict if isinstance(token_dict, Mapping) else {},
            None,
        )

    raw_client = getattr(token_source, "raw_client", None)
    if raw_client is not None:
        return _extract_token_payload(raw_client)

    token_age_fn = getattr(token_source, "token_age", None)
    if callable(token_age_fn):
        return (None, {}, float(token_age_fn()))

    raise TypeError(f"Unsupported Schwab token source: {type(token_source).__name__}")


def inspect_schwab_token(
    token_source: Path | str | Mapping[str, Any] | Any,
    now_epoch: float | None = None,
) -> SchwabTokenStatus:
    """Inspect Schwab OAuth2 access (30m) and refresh (7d) lifetimes and flag < 24h expiry."""
    now = py_time.time() if now_epoch is None else float(now_epoch)
    creation_ts, token_dict, direct_age_sec = _extract_token_payload(token_source)

    if creation_ts is not None:
        refresh_age_sec = max(0.0, now - creation_ts)
    elif direct_age_sec is not None:
        refresh_age_sec = max(0.0, direct_age_sec)
    else:
        raise ValueError("Schwab token metadata missing creation_timestamp")

    refresh_expires_in_hours = max(0.0, (_REFRESH_TOKEN_LIFETIME_SEC - refresh_age_sec) / 3600.0)

    if "expires_at" in token_dict and token_dict["expires_at"] is not None:
        access_expires_in_sec = max(0.0, float(token_dict["expires_at"]) - now)
    elif "expires_in" in token_dict and token_dict["expires_in"] is not None:
        issued_at = token_dict.get("issued_at", creation_ts)
        expires_in = min(_ACCESS_TOKEN_LIFETIME_SEC, float(token_dict["expires_in"]))
        if issued_at is not None:
            access_expires_in_sec = max(0.0, float(issued_at) + expires_in - now)
        else:
            access_expires_in_sec = max(0.0, expires_in)
    else:
        access_expires_in_sec = 0.0

    return SchwabTokenStatus(
        access_expires_in_sec=access_expires_in_sec,
        refresh_expires_in_hours=refresh_expires_in_hours,
        refresh_warning=refresh_expires_in_hours < _REFRESH_WARNING_HOURS,
    )


class SchwabPyClientBridge:
    """Adapts a live schwab-py Client (httpx responses & account hashes) to SchwabClientProtocol."""

    def __init__(
        self,
        raw_client: Any,
        account_hash: str | None = None,
        account_number: str | None = None,
    ) -> None:
        self.raw_client = raw_client
        self.account_hash = account_hash or self._resolve_account_hash(account_number)

    @property
    def token_metadata(self) -> Any:
        """Expose underlying schwab-py TokenMetadata for OAuth token status inspection."""
        return getattr(self.raw_client, "token_metadata", None)

    def token_age(self) -> float:
        """Return token age in seconds from the underlying schwab-py client."""
        return float(self.raw_client.token_age())

    def _resolve_account_hash(self, account_number: str | None) -> str:
        resp = self.raw_client.get_account_numbers()
        resp.raise_for_status()
        accounts = resp.json() or []
        if account_number is not None:
            for item in accounts:
                if str(item.get("accountNumber")) == str(account_number):
                    return str(item["hashValue"])
            raise ValueError(f"Schwab account number {account_number!r} not found")
        if len(accounts) != 1:
            raise ValueError(
                f"Expected 1 Schwab linked account when account_hash is omitted, found {len(accounts)}"
            )
        return str(accounts[0]["hashValue"])

    def place_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Translate internal order payload to Schwab REST JSON and extract broker order_id."""
        spec = dict(payload)
        if "orderLegCollection" in spec:
            spec.pop("quantity", None)
        if "price" in spec and spec["price"] is not None:
            spec["price"] = _format_schwab_price(float(spec["price"]))
        if "stopPrice" in spec and spec["stopPrice"] is not None:
            spec["stopPrice"] = _format_schwab_price(float(spec["stopPrice"]))

        resp = self.raw_client.place_order(self.account_hash, spec)
        resp.raise_for_status()

        order_id: str | None = None
        location = resp.headers.get("Location") or resp.headers.get("location")
        if location:
            match = _ORDER_LOCATION_RE.search(str(location))
            if match is not None:
                order_id = match.group(1)

        body: Any = None
        if order_id is None:
            try:
                body = resp.json()
            except Exception:
                body = None
            if isinstance(body, Mapping) and body.get("orderId") is not None:
                order_id = str(body["orderId"])

        if not order_id:
            raise RuntimeError("Schwab place_order response missing orderId / Location header")

        status = str(body.get("status", "WORKING")).upper() if isinstance(body, Mapping) else "WORKING"
        return {"order_id": order_id, "status": status}

    def cancel_order(self, order_id: str) -> None:
        """Cancel an order on Schwab by numeric or string order_id."""
        oid: int | str = int(order_id) if str(order_id).isdigit() else order_id
        resp = self.raw_client.cancel_order(oid, self.account_hash)
        resp.raise_for_status()

    def get_open_orders(self) -> list[dict[str, Any]]:
        """Fetch account orders from Schwab and return normalized open/working orders."""
        resp = self.raw_client.get_orders_for_account(self.account_hash)
        resp.raise_for_status()
        orders = resp.json() or []
        results: list[dict[str, Any]] = []
        for order in orders:
            status = str(order.get("status", "")).upper()
            if status not in _OPEN_ORDER_STATUSES:
                continue
            legs = order.get("orderLegCollection") or [{}]
            first_leg = legs[0] if legs else {}
            symbol = str(first_leg.get("instrument", {}).get("symbol", "")).strip().upper()
            results.append(
                {
                    "order_id": str(order.get("orderId", order.get("order_id", ""))),
                    "symbol": symbol,
                    "status": status,
                    "orderType": order.get("orderType"),
                    "quantity": int(round(float(first_leg.get("quantity", order.get("quantity", 0))))),
                }
            )
        return results

    def get_positions(self) -> list[dict[str, Any]]:
        """Fetch current positions from Schwab account endpoint."""
        fields = [self.raw_client.Account.Fields.POSITIONS]
        resp = self.raw_client.get_account(self.account_hash, fields=fields)
        resp.raise_for_status()
        data = resp.json() or {}
        sa = data.get("securitiesAccount", data)
        results: list[dict[str, Any]] = []
        for pos in sa.get("positions", []) or []:
            inst = pos.get("instrument", {}) or {}
            symbol = str(inst.get("symbol") or pos.get("symbol", "")).strip().upper()
            qty = int(round(float(pos.get("longQuantity", 0.0)) - float(pos.get("shortQuantity", 0.0))))
            if not symbol or qty == 0:
                continue
            results.append(
                {
                    "symbol": symbol,
                    "venue": str(inst.get("exchange") or pos.get("venue") or "UNKNOWN"),
                    "qty": qty,
                    "market_value": float(pos.get("marketValue", 0.0)),
                    "averagePrice": float(pos.get("averagePrice", 0.0)),
                }
            )
        return results

    def get_account_balances(self) -> dict[str, float]:
        """Fetch settled cash and equity from Schwab without counting margin buying power as cash."""
        resp = self.raw_client.get_account(self.account_hash)
        resp.raise_for_status()
        data = resp.json() or {}
        sa = data.get("securitiesAccount", data)
        balances = sa.get("currentBalances", sa.get("initialBalances", {})) or {}
        account_type = str(sa.get("type", "CASH")).upper()

        if account_type == "CASH":
            settled_raw = (
                balances.get("cashAvailableForTrading")
                if balances.get("cashAvailableForTrading") is not None
                else balances.get("settledFunds", balances.get("cashBalance", 0.0))
            )
        else:
            settled_raw = (
                balances.get("cashBalance")
                if balances.get("cashBalance") is not None
                else balances.get("availableFunds", 0.0)
            )

        equity_raw = (
            balances.get("liquidationValue")
            if balances.get("liquidationValue") is not None
            else balances.get("equity", settled_raw)
        )
        return {
            "settled_cash": float(settled_raw or 0.0),
            "equity": float(equity_raw or 0.0),
        }


def create_schwab_client_from_env(
    env: Mapping[str, str],
    token_path: Path | str,
    account_hash: str | None = None,
    account_number: str | None = None,
) -> SchwabPyClientBridge:
    """Create a SchwabPyClientBridge from SCHWAB_* env vars via schwab.auth.easy_client."""
    app_key = env.get("SCHWAB_APP_KEY", "").strip()
    app_secret = env.get("SCHWAB_APP_SECRET", "").strip()
    callback_url = env.get("SCHWAB_CALLBACK_URL", "").strip()
    if not app_key or not app_secret or not callback_url:
        raise ValueError(
            "Missing Schwab credentials: SCHWAB_APP_KEY, SCHWAB_APP_SECRET, and SCHWAB_CALLBACK_URL are required"
        )

    from schwab.auth import easy_client  # Lazy import prevents third-party import warnings offline

    raw_client = easy_client(
        api_key=app_key,
        app_secret=app_secret,
        callback_url=callback_url,
        token_path=str(token_path),
        enforce_enums=False,
    )
    return SchwabPyClientBridge(
        raw_client=raw_client,
        account_hash=account_hash,
        account_number=account_number,
    )


class SchwabLiveAdapter:
    """Stage 3 guarded Schwab REST execution adapter implementing DmaAdapterProtocol."""

    def __init__(
        self,
        config: BotConfig,
        ledger: SettledCashLedger,
        risk_guard: RiskGuard,
        client: Any,
        env: Mapping[str, str],
        paper_graduated: bool,
        explanation_store: ExplanationStore | None = None,
        token_path: Path | str | None = None,
    ) -> None:
        if config.stage != TradingStage.LIVE:
            raise LiveStageLockedError(
                f"Live stage requires TradingStage.LIVE (got {config.stage.value})"
            )
        risk_guard.assert_live_stage_allowed(env, paper_graduated)

        self.config = config
        self.ledger = ledger
        self.risk_guard = risk_guard
        self.client = client
        self.explanation_store = explanation_store
        self.token_path = Path(token_path) if token_path is not None else None
        self.rate_limiter = TokenBucketLimiter(config.schwab_max_req_per_min)

        self.orders: dict[str, dict[str, Any]] = {}
        self.latency_records: list[LatencyRecord] = []
        self._working_orders: dict[str, dict[str, Any]] = {}
        self._active_disaster_stops: dict[str, str] = {}
        self._reserved_orders: dict[str, str] = {}
        self._symbol_strategies: dict[str, str] = {}
        self._last_balances: dict[str, float] | None = None
        self._last_equity: float | None = None
        self._last_open_long_mv: float = 0.0

    def _call_client(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        if not self.rate_limiter.acquire():
            raise SchwabRateLimitError(
                f"Schwab API rate limit exceeded ({self.config.schwab_max_req_per_min} req/min)"
            )
        return getattr(self.client, method_name)(*args, **kwargs)

    def get_token_status(self, now_epoch: float | None = None) -> SchwabTokenStatus | None:
        """Inspect OAuth token health from token_path or underlying client when available."""
        if self.token_path is not None:
            return inspect_schwab_token(self.token_path, now_epoch=now_epoch)
        if hasattr(self.client, "token_metadata") or hasattr(self.client, "token_age"):
            return inspect_schwab_token(self.client, now_epoch=now_epoch)
        return None

    def reconcile_account(self, as_of: date) -> dict[str, float]:
        """Sync dedicated account settled cash and equity from Schwab into SettledCashLedger."""
        balances = self._call_client("get_account_balances")
        settled_cash = float(balances["settled_cash"])
        equity = float(balances["equity"])
        drift = self.ledger.reconcile_broker_settled_cash(settled_cash, as_of)
        self._last_balances = {"settled_cash": settled_cash, "equity": equity}
        self._last_equity = equity
        return {
            "settled_cash": settled_cash,
            "equity": equity,
            "cash_drift": float(drift),
        }

    def get_account_snapshot(self) -> dict[str, float]:
        """Return live broker settled cash, equity, long market value, and working buy reserves."""
        balances = self._call_client("get_account_balances")
        positions = self._call_client("get_positions")
        settled_cash = float(balances.get("settled_cash", 0.0))
        equity = float(balances.get("equity", settled_cash))
        open_long_mv = sum(
            float(
                pos.get(
                    "market_value",
                    int(pos.get("qty", 0)) * float(pos.get("price", pos.get("averagePrice", 0.0))),
                )
            )
            for pos in positions
        )
        open_buy_reserves = sum(
            float(order["quantity"]) * float(order["limit_price"])
            for order in self._working_orders.values()
            if order.get("side") == "BUY"
        )
        self._last_balances = {"settled_cash": settled_cash, "equity": equity}
        self._last_equity = equity
        self._last_open_long_mv = open_long_mv
        return {
            "settled_cash": settled_cash,
            "equity": equity,
            "open_long_market_value": float(open_long_mv),
            "open_buy_reserves": float(open_buy_reserves),
        }

    def submit_limit_order(self, intent: OrderIntent) -> dict[str, Any]:
        """Risk-gate, cash-reserve, rate-limit, and submit a live equity LIMIT order."""
        ts_quote_recv_ns = py_time.monotonic_ns()
        if any(
            o.get("client_order_id") == intent.order_id and o.get("status") != "REJECTED"
            for o in self.orders.values()
        ):
            raise ValueError(f"Duplicate order_id={intent.order_id!r}")
        symbol = intent.symbol.strip().upper()
        now_utc = _ensure_utc(intent.now_utc)
        et_date = now_utc.astimezone(_ET_TZ).date()

        if intent.shares <= 0 or intent.limit_price <= 0.0:
            return {
                "order_id": intent.order_id,
                "symbol": symbol,
                "side": intent.side,
                "status": "REJECTED",
                "reason": "shares and limit_price must be positive",
                "orderType": "LIMIT",
            }

        reserved_buy = False
        locked_buy = False
        limit_price = _round_equity_price(intent.limit_price)
        commission = commission_for_venue(intent.quote.venue)

        if intent.side == "BUY":
            current_equity = (
                self._last_equity if self._last_equity is not None else self.risk_guard.start_of_day_equity
            )
            open_buy_reserves = sum(
                float(o["quantity"]) * float(o["limit_price"])
                for o in self._working_orders.values()
                if o.get("side") == "BUY"
            )
            risk_decision = self.risk_guard.evaluate_entry(
                intent=intent,
                current_equity=current_equity,
                open_long_market_value=self._last_open_long_mv,
                open_buy_reserves=open_buy_reserves,
            )
            if not risk_decision.allowed:
                return self._reject_buy(
                    intent,
                    symbol,
                    now_utc,
                    risk_decision.event_type or DecisionEventType.SKIPPED_RISK_LIMIT,
                    risk_decision.reason,
                    limit_price,
                    et_date,
                )

            if not self.risk_guard.acquire_symbol_lock(symbol, intent.strategy):
                return self._reject_buy(
                    intent,
                    symbol,
                    now_utc,
                    DecisionEventType.SKIPPED_SYMBOL_LOCK,
                    f"symbol {symbol} locked by another strategy",
                    limit_price,
                    et_date,
                )
            locked_buy = True

            if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
                try:
                    self.ledger.reserve_buy(
                        order_id=intent.order_id,
                        notional=intent.shares * limit_price,
                        commission=commission,
                        as_of=et_date,
                    )
                    reserved_buy = True
                except InsufficientSettledCashError as exc:
                    self.risk_guard.release_symbol_lock(symbol, intent.strategy)
                    return self._reject_buy(
                        intent,
                        symbol,
                        now_utc,
                        DecisionEventType.SKIPPED_T1_CASH,
                        str(exc),
                        limit_price,
                        et_date,
                    )

        ts_signal_ns = py_time.monotonic_ns()
        payload = _build_equity_order_payload(
            symbol=symbol,
            instruction=intent.side,
            quantity=intent.shares,
            order_type="LIMIT",
            limit_price=limit_price,
        )
        ts_order_emit_ns = py_time.monotonic_ns()

        try:
            resp = self._call_client("place_order", payload)
        except Exception:
            if reserved_buy:
                self.ledger.on_buy_cancel(intent.order_id)
            if locked_buy:
                self.risk_guard.release_symbol_lock(symbol, intent.strategy)
            raise

        ts_broker_ack_ns = py_time.monotonic_ns()
        broker_order_id = str(resp.get("order_id") or intent.order_id)
        status = str(resp.get("status", "WORKING")).upper()

        if status == "REJECTED":
            if reserved_buy:
                self.ledger.on_buy_cancel(intent.order_id)
            if locked_buy:
                self.risk_guard.release_symbol_lock(symbol, intent.strategy)
        elif intent.side == "BUY":
            self._symbol_strategies[symbol] = intent.strategy
            if status == "FILLED":
                self._last_open_long_mv += intent.shares * limit_price
            if reserved_buy:
                if status == "FILLED":
                    self.ledger.on_buy_fill(
                        order_id=intent.order_id,
                        filled_notional=intent.shares * limit_price,
                        commission=commission,
                        is_final=True,
                    )
                else:
                    self._reserved_orders[broker_order_id] = intent.order_id

        self.latency_records.append(
            LatencyRecord(
                order_id=broker_order_id,
                ts_quote_recv_ns=ts_quote_recv_ns,
                ts_signal_ns=ts_signal_ns,
                ts_order_emit_ns=ts_order_emit_ns,
                ts_broker_ack_ns=ts_broker_ack_ns,
            )
        )

        record: dict[str, Any] = {
            "order_id": broker_order_id,
            "client_order_id": intent.order_id,
            "symbol": symbol,
            "venue": intent.quote.venue,
            "strategy": intent.strategy,
            "side": intent.side,
            "quantity": intent.shares,
            "limit_price": limit_price,
            "status": status,
            "orderType": "LIMIT",
        }
        self.orders[broker_order_id] = record
        if status not in _TERMINAL_ORDER_STATUSES:
            self._working_orders[broker_order_id] = record
        return record

    def cancel_order(self, order_id: str) -> None:
        """Cancel a live order on Schwab and release any local reservation/stop tracking."""
        self._call_client("cancel_order", order_id)
        order = self._working_orders.pop(order_id, None)
        if order_id in self.orders:
            self.orders[order_id]["status"] = "CANCELED"

        for sym, stop_oid in list(self._active_disaster_stops.items()):
            if stop_oid == order_id:
                del self._active_disaster_stops[sym]

        client_order_id = self._reserved_orders.pop(order_id, None)
        if client_order_id is not None:
            self.ledger.on_buy_cancel(client_order_id)

        if order is not None and order.get("side") == "BUY":
            self._maybe_release_symbol_lock(str(order["symbol"]))

    def on_entry_partial_or_full_fill(
        self,
        order_id: str,
        symbol: str,
        venue: str,
        filled_qty: int,
        avg_price: float,
        disaster_stop_pct: float = 0.05,
    ) -> str | None:
        """Cancel any prior disaster stop for symbol and place STOP_LIMIT sized strictly to filled_qty."""
        if filled_qty <= 0:
            raise ValueError(f"filled_qty must be positive (got {filled_qty})")
        if avg_price <= 0.0:
            raise ValueError(f"avg_price must be positive (got {avg_price})")
        if not (0.0 < disaster_stop_pct < 1.0):
            raise ValueError(f"disaster_stop_pct must be in (0, 1) (got {disaster_stop_pct})")

        sym = symbol.strip().upper()
        prior_stop_id = self._active_disaster_stops.pop(sym, None)
        if prior_stop_id is not None:
            self.cancel_order(prior_stop_id)

        if classify_venue(venue) != VenueClass.NATIONAL_EXCHANGE:
            return None

        stop_price = _round_equity_price(max(1e-4, avg_price * (1.0 - disaster_stop_pct)))
        limit_price = _round_equity_price(
            max(1e-4, stop_price * (1.0 - self.config.max_exit_slippage_pct))
        )
        limit_price = min(limit_price, stop_price)

        payload = _build_equity_order_payload(
            symbol=sym,
            instruction="SELL",
            quantity=filled_qty,
            order_type="STOP_LIMIT",
            limit_price=limit_price,
            stop_price=stop_price,
        )
        resp = self._call_client("place_order", payload)
        stop_order_id = str(resp.get("order_id") or f"stop-{sym}-{order_id}")
        status = str(resp.get("status", "WORKING")).upper()

        self._active_disaster_stops[sym] = stop_order_id
        record: dict[str, Any] = {
            "order_id": stop_order_id,
            "parent_order_id": order_id,
            "symbol": sym,
            "venue": venue,
            "side": "SELL",
            "quantity": int(filled_qty),
            "stop_price": stop_price,
            "limit_price": limit_price,
            "status": status,
            "orderType": "STOP_LIMIT",
        }
        self.orders[stop_order_id] = record
        if status not in _TERMINAL_ORDER_STATUSES:
            self._working_orders[stop_order_id] = record
        return stop_order_id

    def execute_exit_with_repricing(
        self,
        symbol: str,
        venue: str,
        qty: int,
        quote_fn: Callable[[], QuoteSnapshot],
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Cancel and reprice marketable-limit sells downward per retry; never emit MARKET orders."""
        if qty <= 0:
            raise ValueError(f"qty must be positive (got {qty})")
        if max_retries < 1:
            raise ValueError(f"max_retries must be at least 1 (got {max_retries})")

        sym = symbol.strip().upper()
        prior_stop_id = self._active_disaster_stops.pop(sym, None)
        if prior_stop_id is not None:
            self.cancel_order(prior_stop_id)

        canceled_orders: list[str] = []
        placed_orders: list[str] = []
        last_limit_price = 0.0
        last_order_id: str | None = None
        last_status = "UNFILLED"

        for attempt in range(max_retries):
            quote = quote_fn()
            if quote.bid <= 0.0:
                raise ValueError(f"Cannot exit {sym} with non-positive bid quote {quote.bid}")

            slip_factor = max(1e-4, 1.0 - self.config.max_exit_slippage_pct * (attempt + 1))
            limit_price = _round_equity_price(max(1e-4, quote.bid * slip_factor))
            last_limit_price = limit_price

            payload = _build_equity_order_payload(
                symbol=sym,
                instruction="SELL",
                quantity=qty,
                order_type="LIMIT",
                limit_price=limit_price,
            )
            resp = self._call_client("place_order", payload)
            oid = str(resp.get("order_id") or f"exit-{sym}-{len(self.orders) + 1}")
            status = str(resp.get("status", "WORKING")).upper()
            placed_orders.append(oid)
            last_order_id = oid

            self.orders[oid] = {
                "order_id": oid,
                "symbol": sym,
                "venue": venue,
                "side": "SELL",
                "quantity": int(qty),
                "limit_price": limit_price,
                "status": status,
                "orderType": "LIMIT",
            }

            if status == "FILLED":
                self._maybe_release_symbol_lock(sym, force=True)
                return {
                    "order_id": oid,
                    "symbol": sym,
                    "venue": venue,
                    "qty": int(qty),
                    "limit_price": limit_price,
                    "attempts": attempt + 1,
                    "status": "FILLED",
                    "canceled_orders": canceled_orders,
                    "orders": placed_orders,
                }

            if status == "REJECTED":
                last_status = "REJECTED"
                break

            if status not in _TERMINAL_ORDER_STATUSES:
                self._working_orders[oid] = self.orders[oid]
                self.cancel_order(oid)
                canceled_orders.append(oid)

        return {
            "order_id": last_order_id,
            "symbol": sym,
            "venue": venue,
            "qty": int(qty),
            "limit_price": last_limit_price,
            "attempts": len(placed_orders),
            "status": last_status,
            "canceled_orders": canceled_orders,
            "orders": placed_orders,
        }

    def cancel_all_and_flatten(self, quote_map: Callable[[str], QuoteSnapshot]) -> dict[str, Any]:
        """Emergency Kill Switch: cancel all open orders/stops and flatten all open positions."""
        open_orders = self._call_client("get_open_orders")
        to_cancel: list[str] = []
        seen: set[str] = set()

        for order in open_orders:
            oid = str(order.get("order_id", "")).strip()
            if oid and oid not in seen:
                seen.add(oid)
                to_cancel.append(oid)
        for oid in list(self._active_disaster_stops.values()) + list(self._working_orders.keys()):
            if oid and oid not in seen:
                seen.add(oid)
                to_cancel.append(oid)

        canceled_orders: list[str] = []
        for oid in to_cancel:
            self.cancel_order(oid)
            canceled_orders.append(oid)

        positions = self._call_client("get_positions")
        flattened_symbols: list[str] = []
        failed_symbols: list[str] = []
        exits: list[dict[str, Any]] = []

        for pos in positions:
            sym = str(pos.get("symbol", "")).strip().upper()
            qty = int(pos.get("qty", pos.get("longQuantity", 0)))
            if not sym or qty <= 0:
                continue

            raw_venue = pos.get("venue")
            if raw_venue and str(raw_venue).strip().upper() != "UNKNOWN":
                venue = str(raw_venue)
                quote_fn: Callable[[], QuoteSnapshot] = lambda s=sym: quote_map(s)
            else:
                first_quote = quote_map(sym)
                venue = first_quote.venue or "UNKNOWN"
                used_first = False

                def _quote_with_first(s: str = sym, fq: QuoteSnapshot = first_quote) -> QuoteSnapshot:
                    nonlocal used_first
                    if not used_first:
                        used_first = True
                        return fq
                    return quote_map(s)

                quote_fn = _quote_with_first

            res = self.execute_exit_with_repricing(
                symbol=sym,
                venue=venue,
                qty=qty,
                quote_fn=quote_fn,
            )
            exits.append(res)
            if res.get("status") == "FILLED":
                flattened_symbols.append(sym)
                self._maybe_release_symbol_lock(sym, force=True)
            else:
                failed_symbols.append(sym)

        return {
            "canceled_orders": canceled_orders,
            "flattened_symbols": flattened_symbols,
            "failed_symbols": failed_symbols,
            "exits": exits,
        }

    def _reject_buy(
        self,
        intent: OrderIntent,
        symbol: str,
        now_utc: datetime,
        event_type: DecisionEventType,
        reason: str,
        limit_price: float,
        et_date: date,
    ) -> dict[str, Any]:
        self._record_explanation(
            ts_utc=now_utc,
            symbol=symbol,
            venue=intent.quote.venue or "UNKNOWN",
            strategy=intent.strategy,
            event_type=event_type,
            shares=intent.shares,
            limit_price=limit_price,
            reason_summary=reason,
            quote=intent.quote,
            target_move=intent.target_move_per_share,
            settled_cash=self.ledger.available_settled_cash(et_date),
        )
        return {
            "order_id": intent.order_id,
            "symbol": symbol,
            "side": "BUY",
            "status": "REJECTED",
            "reason": reason,
            "orderType": "LIMIT",
        }

    def _maybe_release_symbol_lock(self, symbol: str, force: bool = False) -> None:
        strategy = self._symbol_strategies.get(symbol)
        if strategy is None:
            return
        if not force and any(
            o.get("symbol") == symbol and o.get("side") == "BUY"
            for o in self._working_orders.values()
        ):
            return
        self.risk_guard.release_symbol_lock(symbol, strategy)
        if force:
            self._symbol_strategies.pop(symbol, None)

    def _record_explanation(
        self,
        ts_utc: datetime,
        symbol: str,
        venue: str,
        strategy: str,
        event_type: DecisionEventType,
        shares: int,
        limit_price: float,
        reason_summary: str,
        quote: QuoteSnapshot,
        target_move: float,
        settled_cash: float,
    ) -> None:
        if self.explanation_store is None:
            return
        cost_decision = evaluate_cost_gate(
            quote=quote,
            shares=max(1, shares),
            target_move_per_share=max(0.01, target_move),
            now_utc=ts_utc,
            config=self.config,
        )
        self.explanation_store.record(
            TradeExplanation(
                ts_utc=ts_utc,
                symbol=symbol,
                venue=venue,
                strategy=strategy,
                params_hash="live",
                event_type=event_type,
                shares=shares,
                limit_price=limit_price,
                reason_summary=reason_summary,
                cost_check=cost_decision.snapshot,
                mode=self.risk_guard.mode,
                settled_cash=settled_cash,
                slot_label=f"1/{self.config.target_slots}",
                weekly_net_pnl=0.0,
            )
        )
