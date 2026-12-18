"""Stage 3 Charles Schwab live adapter, OAuth token diagnostics, rate pacer, and kill switch."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time as py_time
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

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
from schwab_bot.engine.execution_port import (
    AccountMetrics,
    FillEvent,
    OpenOrderView,
    OrderSubmissionAck,
)
from schwab_bot.engine.ledger import InsufficientSettledCashError, SettledCashLedger
from schwab_bot.engine.risk_guard import LiveStageLockedError, OrderIntent, RiskGuard
from schwab_bot.engine.ticks import price_to_ticks, ticks_to_price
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
_IDEMPOTENT_READ_METHODS = frozenset(
    {
        "get_quote",
        "get_account_balances",
        "get_positions",
        "get_open_orders",
        "get_order",
        "is_margin_approved",
    }
)
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def _is_retryable_broker_error(exc: Exception) -> bool:
    """Return True only for transient HTTP 429/5xx or transport errors safe to retry on reads."""
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int) and status_code in _RETRYABLE_HTTP_CODES:
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


def _is_uncertain_place_error(exc: Exception) -> bool:
    """Return True when place_order failed with an ambiguous outcome (order may have landed)."""
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int):
        if status_code in _RETRYABLE_HTTP_CODES or status_code == 408:
            return True
        if 400 <= status_code < 500:
            return False
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "timeout",
            "timed out",
            "gateway",
            "connection",
            "reset",
            "broken pipe",
            "missing orderid",
            "location header",
            "500",
            "502",
            "503",
            "504",
            "429",
        )
    )


_HALTED_SECURITY_STATUSES = frozenset(
    {"HALTED", "HALT", "H", "SUSPENDED", "LUDP", "T1", "T2", "M", "MWCB"}
)


def _is_halted_security_status(raw_status: Any) -> bool:
    if raw_status is None:
        return False
    cleaned = str(raw_status).strip().upper()
    if not cleaned or cleaned in ("NORMAL", "CLOSED", "UNKNOWN", "ACTIVE"):
        return False
    return (
        cleaned in _HALTED_SECURITY_STATUSES
        or cleaned.startswith("HALT")
        or cleaned.startswith("SUSPEND")
        or "HALT" in cleaned
    )


class UnexpectedShortPositionError(RuntimeError):
    """Raised when a negative (short) position is detected in a long-only account."""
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
    """Thread-safe monotonic token-bucket rate limiter enforcing Schwab's per-minute request cap.

    Supports an optional reserved priority lane (`priority=True`) so protective calls
    (`CANCEL`, `SELL`, and `cancel_all_and_flatten`) cannot be starved by normal traffic.
    """

    def __init__(
        self,
        max_per_minute: int = 100,
        *,
        priority_reserve_ratio: float = 0.0,
    ) -> None:
        if max_per_minute < 1:
            raise ValueError("max_per_minute must be at least 1")
        if not (0.0 <= priority_reserve_ratio < 1.0):
            raise ValueError("priority_reserve_ratio must be in [0.0, 1.0)")
        self.capacity = int(max_per_minute)
        self.priority_reserve_ratio = float(priority_reserve_ratio)
        self.priority_reserve = int(self.capacity * self.priority_reserve_ratio)
        self._tokens = float(max_per_minute)
        self._refill_per_sec = float(max_per_minute) / 60.0
        self._last_monotonic: float | None = None
        self._lock = threading.Lock()

    def acquire(
        self,
        now_monotonic: float | None = None,
        *,
        priority: bool = False,
    ) -> bool:
        """Consume one request token if available, refilling smoothly from elapsed monotonic time."""
        with self._lock:
            now = py_time.monotonic() if now_monotonic is None else float(now_monotonic)
            if self._last_monotonic is None:
                self._last_monotonic = now
            elif now > self._last_monotonic:
                elapsed = now - self._last_monotonic
                self._tokens = min(
                    float(self.capacity),
                    self._tokens + elapsed * self._refill_per_sec,
                )
                self._last_monotonic = now

            min_required = 1.0 if priority else float(self.priority_reserve) + 1.0
            if self._tokens >= min_required - 1e-12:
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

    def get_quote(self, symbol: str) -> QuoteSnapshot | dict[str, Any]:
        """Fetch live L1 NBBO quote for ``symbol``."""
        ...

    def is_margin_approved(self) -> bool:
        """Return True when the linked broker account is verified as MARGIN."""
        ...


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _round_equity_price(price: float) -> float:
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"price must be finite and positive (got {price})")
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
    session: Literal["NORMAL", "AM", "PM", "SEAMLESS"] = "NORMAL",
) -> dict[str, Any]:
    # Schwab API requires session="NORMAL" on STOP_LIMIT orders; LIMIT supports extended sessions.
    resolved_session = "NORMAL" if order_type == "STOP_LIMIT" else session
    payload: dict[str, Any] = {
        "session": resolved_session,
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


_EXCHANGE_CODE_MAP: dict[str, str] = {
    "Q": "NASDAQ",
    "NASD": "NASDAQ",
    "NASDAQ": "NASDAQ",
    "XNAS": "NASDAQ",
    "B": "NASDAQ",  # Nasdaq BX
    "XBOS": "NASDAQ",
    "X": "NASDAQ",  # Nasdaq PSX
    "XPSX": "NASDAQ",
    "N": "NYSE",
    "NYSE": "NYSE",
    "XNYS": "NYSE",
    "C": "NYSE",  # NYSE National
    "XCIS": "NYSE",
    "M": "NYSE",  # NYSE Chicago
    "XCHI": "NYSE",
    "P": "ARCA",
    "ARCX": "ARCA",
    "ARCA": "ARCA",
    "A": "AMEX",
    "ASE": "AMEX",
    "XASE": "AMEX",
    "AMEX": "AMEX",
    "Z": "BATS",  # Cboe BZX
    "BATS": "BATS",
    "BZX": "BATS",
    "W": "BATS",  # Cboe Stock Exchange
    "Y": "BYX",  # Cboe BYX
    "BATY": "BYX",
    "BYX": "BYX",
    "J": "EDGA",  # Cboe EDGA
    "EDGA": "EDGA",
    "K": "EDGX",  # Cboe EDGX
    "EDGX": "EDGX",
    "H": "BATS",  # MIAX Pearl Equities (US national securities exchange)
    "EPRL": "BATS",
    "MIAX": "BATS",
    "V": "IEX",  # Investors Exchange
    "IEX": "IEX",
    "IEXG": "IEX",
    "L": "IEX",  # Long-Term Stock Exchange (US national securities exchange)
    "LTSE": "IEX",
    "MEMX": "MEMX",
    "TXSE": "TXSE",  # Texas Stock Exchange
    "U": "OTC",
    "OTCM": "OTC",
    "OTC": "OTC",
    "PINX": "OTC",
}


def _normalize_schwab_venue(raw_venue: Any) -> str:
    cleaned = str(raw_venue or "").strip().upper()
    if not cleaned:
        return "UNKNOWN"
    return _EXCHANGE_CODE_MAP.get(cleaned, cleaned)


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
        self._last_account_type: str | None = None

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

    def get_order(self, order_id: str) -> dict[str, Any]:
        """Fetch current broker order state and execution fill details for order_id."""
        oid: int | str = int(order_id) if str(order_id).isdigit() else order_id
        resp = self.raw_client.get_order(oid, self.account_hash)
        resp.raise_for_status()
        data = resp.json() or {}
        legs = data.get("orderLegCollection") or [{}]
        first_leg = (legs[0] if legs else None) or {}
        if not isinstance(first_leg, Mapping):
            first_leg = {}
        filled_qty = int(round(float(data.get("filledQuantity") or 0.0)))
        remaining_qty = int(round(float(data.get("remainingQuantity") or 0.0)))
        raw_qty = data.get("quantity")
        if raw_qty is None:
            raw_qty = first_leg.get("quantity")
        quantity = int(round(float(raw_qty or 0.0)))

        total_exec_qty = 0.0
        total_exec_notional = 0.0
        for activity in data.get("orderActivityCollection") or []:
            if not isinstance(activity, Mapping):
                continue
            for leg in activity.get("executionLegs") or []:
                if not isinstance(leg, Mapping):
                    continue
                leg_qty = float(leg.get("quantity") or 0.0)
                leg_px = float(leg.get("price") or 0.0)
                if leg_qty > 0.0 and leg_px > 0.0:
                    total_exec_qty += leg_qty
                    total_exec_notional += leg_qty * leg_px
        avg_fill_price = (
            total_exec_notional / total_exec_qty if total_exec_qty > 0.0 else None
        )

        raw_oid = data.get("orderId")
        if raw_oid is None:
            raw_oid = data.get("order_id")
        return {
            "order_id": str(raw_oid if raw_oid is not None else order_id),
            "status": str(data.get("status") or "UNKNOWN").upper(),
            "filled_qty": filled_qty,
            "remaining_qty": remaining_qty,
            "quantity": quantity,
            "avg_fill_price": avg_fill_price,
        }

    def get_open_orders(self) -> list[dict[str, Any]]:
        """Fetch account orders from Schwab and return normalized open/working orders."""
        resp = self.raw_client.get_orders_for_account(self.account_hash)
        resp.raise_for_status()
        orders = resp.json() or []
        results: list[dict[str, Any]] = []
        for order in orders:
            if not isinstance(order, Mapping):
                continue
            status = str(order.get("status") or "").upper()
            if status not in _OPEN_ORDER_STATUSES:
                continue
            legs = order.get("orderLegCollection") or [{}]
            first_leg = (legs[0] if legs else None) or {}
            if not isinstance(first_leg, Mapping):
                first_leg = {}
            instrument = first_leg.get("instrument") or {}
            if not isinstance(instrument, Mapping):
                instrument = {}
            symbol = str(instrument.get("symbol") or "").strip().upper()
            raw_oid = order.get("orderId")
            if raw_oid is None:
                raw_oid = order.get("order_id")
            raw_qty = first_leg.get("quantity")
            if raw_qty is None:
                raw_qty = order.get("quantity")
            results.append(
                {
                    "order_id": str(raw_oid or ""),
                    "symbol": symbol,
                    "status": status,
                    "orderType": order.get("orderType"),
                    "quantity": int(round(float(raw_qty or 0.0))),
                }
            )
        return results

    def get_positions(self) -> list[dict[str, Any]]:
        """Fetch current positions from Schwab account endpoint."""
        fields = [self.raw_client.Account.Fields.POSITIONS]
        resp = self.raw_client.get_account(self.account_hash, fields=fields)
        resp.raise_for_status()
        data = resp.json() or {}
        sa = data.get("securitiesAccount") or data
        results: list[dict[str, Any]] = []
        for pos in sa.get("positions") or []:
            if not isinstance(pos, Mapping):
                continue
            inst = pos.get("instrument") or {}
            if not isinstance(inst, Mapping):
                inst = {}
            symbol = str(inst.get("symbol") or pos.get("symbol") or "").strip().upper()
            long_q = float(pos.get("longQuantity") or 0.0)
            short_q = float(pos.get("shortQuantity") or 0.0)
            qty = int(round(long_q - short_q))
            if not symbol or qty == 0:
                continue
            results.append(
                {
                    "symbol": symbol,
                    "venue": str(inst.get("exchange") or pos.get("venue") or "UNKNOWN"),
                    "qty": qty,
                    "market_value": float(pos.get("marketValue") or 0.0),
                    "averagePrice": float(pos.get("averagePrice") or 0.0),
                }
            )
        return results

    def get_account_balances(self) -> dict[str, float]:
        """Fetch settled cash and equity from Schwab without counting margin buying power as cash."""
        resp = self.raw_client.get_account(self.account_hash)
        resp.raise_for_status()
        data = resp.json() or {}
        sa = data.get("securitiesAccount") or data
        balances = sa.get("currentBalances") or sa.get("initialBalances") or {}
        account_type = str(sa.get("type") or "CASH").upper()
        self._last_account_type = account_type

        if account_type == "CASH":
            if balances.get("settledFunds") is not None:
                settled_raw = balances["settledFunds"]
            elif (
                balances.get("cashBalance") is not None
                and balances.get("unsettledCash") is not None
            ):
                settled_raw = max(
                    0.0, float(balances["cashBalance"]) - float(balances["unsettledCash"])
                )
            elif balances.get("cashAvailableForTrading") is not None:
                settled_raw = balances["cashAvailableForTrading"]
            else:
                settled_raw = balances.get("cashBalance") or 0.0
        else:
            settled_raw = (
                balances.get("cashBalance")
                if balances.get("cashBalance") is not None
                else 0.0
            )

        equity_raw = (
            balances.get("liquidationValue")
            if balances.get("liquidationValue") is not None
            else balances.get("equity")
        )
        if equity_raw is None:
            equity_raw = settled_raw
        return {
            "settled_cash": float(settled_raw or 0.0),
            "equity": float(equity_raw or 0.0),
        }

    def is_margin_approved(self) -> bool:
        """Return True when the linked Schwab account is verified as MARGIN."""
        if self._last_account_type is None:
            self.get_account_balances()
        return self._last_account_type == "MARGIN"

    def get_quote(self, symbol: str) -> QuoteSnapshot:
        """Fetch live L1 NBBO quote for ``symbol`` from Schwab market data endpoint."""
        sym = symbol.strip().upper()
        if not sym:
            raise ValueError("symbol cannot be empty")
        resp = self.raw_client.get_quote(sym)
        resp.raise_for_status()
        data = resp.json() or {}
        entry = data.get(sym, data) if isinstance(data, Mapping) else {}
        if not isinstance(entry, Mapping):
            raise ValueError(f"Malformed Schwab quote response for {sym}")
        quote_block = entry.get("quote", entry)
        ref_block = entry.get("reference", {})
        if not isinstance(quote_block, Mapping):
            raise ValueError(f"Malformed quote payload for {sym}")

        sec_status = (
            quote_block.get("securityStatus")
            if quote_block.get("securityStatus") is not None
            else (
                entry.get("securityStatus")
                if entry.get("securityStatus") is not None
                else (ref_block.get("securityStatus") if isinstance(ref_block, Mapping) else None)
            )
        )
        is_halted_flag = bool(
            quote_block.get("isHalted")
            or entry.get("isHalted")
            or (ref_block.get("isHalted") if isinstance(ref_block, Mapping) else False)
        )
        if is_halted_flag or _is_halted_security_status(sec_status):
            raise ValueError(
                f"Security {sym} is halted (securityStatus={sec_status!r})"
            )

        raw_bid = quote_block.get("bidPrice") if quote_block.get("bidPrice") is not None else quote_block.get("bid")
        raw_ask = quote_block.get("askPrice") if quote_block.get("askPrice") is not None else quote_block.get("ask")
        bid = float(raw_bid or 0.0)
        ask = float(raw_ask or 0.0)
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask > 0.0 and ask >= bid):
            raise ValueError(
                f"Invalid or missing live L1 quote for {sym}: bid={bid}, ask={ask}"
            )
        raw_bsz = (
            quote_block.get("bidSize")
            if quote_block.get("bidSize") is not None
            else quote_block.get("bid_size")
        )
        raw_asz = (
            quote_block.get("askSize")
            if quote_block.get("askSize") is not None
            else quote_block.get("ask_size")
        )
        bid_size = max(0, int(raw_bsz)) if raw_bsz is not None else 100
        ask_size = max(0, int(raw_asz)) if raw_asz is not None else 100

        raw_venue = None
        if isinstance(ref_block, Mapping):
            raw_venue = ref_block.get("exchangeName") or ref_block.get("exchange")
        if not raw_venue:
            raw_venue = quote_block.get("exchange") or entry.get("exchange")
        venue = _normalize_schwab_venue(raw_venue)

        raw_ts = quote_block.get("quoteTimeInLong")
        if raw_ts is None or not math.isfinite(float(raw_ts)) or float(raw_ts) <= 0.0:
            raw_ts = quote_block.get("quoteTime")
        ts_val: float | None = None
        if raw_ts is not None:
            parsed = float(raw_ts)
            if math.isfinite(parsed) and parsed > 0.0:
                ts_val = parsed / 1000.0 if parsed > 1e12 else parsed
        timestamp_missing = False
        if ts_val is not None:
            ts_utc = datetime.fromtimestamp(ts_val, tz=timezone.utc)
        else:
            # Never forge a fresh "now" timestamp when broker omits/zeros quoteTime:
            # mark stale (-60s) and timestamp_missing=True so new BUY entries fail closed
            # while emergency kill-switch flattens still settle T+1 from today (not 1970).
            ts_utc = datetime.now(timezone.utc) - timedelta(seconds=60)
            timestamp_missing = True

        return QuoteSnapshot(
            symbol=sym,
            venue=venue,
            bid=bid,
            ask=ask,
            bid_size=bid_size,
            ask_size=ask_size,
            ts_utc=ts_utc,
            timestamp_missing=timestamp_missing,
        )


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


def authorize_schwab_manual_from_env(
    env: Mapping[str, str],
    token_path: Path | str,
    account_hash: str | None = None,
    account_number: str | None = None,
) -> SchwabPyClientBridge:
    """Run headless-safe Schwab manual OAuth2 flow (copy URL -> login -> paste callback URL)."""
    app_key = env.get("SCHWAB_APP_KEY", "").strip()
    app_secret = env.get("SCHWAB_APP_SECRET", "").strip()
    callback_url = env.get("SCHWAB_CALLBACK_URL", "").strip()
    if not app_key or not app_secret or not callback_url:
        raise ValueError(
            "Missing Schwab credentials: SCHWAB_APP_KEY, SCHWAB_APP_SECRET, and SCHWAB_CALLBACK_URL are required"
        )
    resolved_token = Path(token_path)
    resolved_token.parent.mkdir(parents=True, exist_ok=True)

    from schwab.auth import client_from_manual_flow

    raw_client = client_from_manual_flow(
        api_key=app_key,
        app_secret=app_secret,
        callback_url=callback_url,
        token_path=str(resolved_token),
        enforce_enums=False,
    )
    if resolved_token.exists():
        try:
            resolved_token.chmod(0o600)
        except OSError:
            pass
    return SchwabPyClientBridge(
        raw_client=raw_client,
        account_hash=account_hash,
        account_number=account_number,
    )


def verify_schwab_readonly(
    client: SchwabClientProtocol,
    token_path: Path | str | None = None,
    *,
    quote_symbol: str = "SPY",
) -> dict[str, Any]:
    """Run a pure read-only Schwab connectivity check (token, balances, positions, 1 L1 quote)."""
    token_status: SchwabTokenStatus | None = None
    if token_path is not None and Path(token_path).exists():
        token_status = inspect_schwab_token(token_path)
    else:
        try:
            token_status = inspect_schwab_token(client)
        except Exception:
            token_status = None

    balances = client.get_account_balances() or {}
    positions = client.get_positions() or []
    quote = client.get_quote(quote_symbol.strip().upper())
    margin_approved = bool(client.is_margin_approved())

    if isinstance(quote, QuoteSnapshot):
        bid, ask = float(quote.bid), float(quote.ask)
    else:
        bid = float(quote.get("bid", quote.get("bidPrice", 0.0)) or 0.0)
        ask = float(quote.get("ask", quote.get("askPrice", 0.0)) or 0.0)

    return {
        "connected": True,
        "account_hash_prefix": str(getattr(client, "account_hash", ""))[:8],
        "equity": round(float(balances.get("equity", 0.0) or 0.0), 2),
        "settled_cash": round(float(balances.get("settled_cash", 0.0) or 0.0), 2),
        "margin_approved": margin_approved,
        "position_count": len(positions),
        "positions": [
            {
                "symbol": str(p.get("symbol", "")),
                "qty": int(float(p.get("qty", p.get("quantity", 0)) or 0)),
            }
            for p in positions
        ],
        "quote_symbol": quote_symbol.strip().upper(),
        "quote_bid": bid,
        "quote_ask": ask,
        "token_refresh_hours_remaining": (
            round(token_status.refresh_expires_in_hours, 2) if token_status else None
        ),
        "token_refresh_warning": token_status.refresh_warning if token_status else None,
    }


class SchwabLiveAdapter:
    """Stage 3 guarded Schwab REST execution adapter implementing DmaAdapterProtocol."""

    def __init__(
        self,
        config: BotConfig,
        ledger: SettledCashLedger,
        risk_guard: RiskGuard,
        client: Any,
        env: Mapping[str, str],
        paper_graduated: bool = False,
        explanation_store: ExplanationStore | None = None,
        token_path: Path | str | None = None,
        for_kill_switch: bool = False,
        managed_by_core: bool = False,
        exit_poll_dwell_sec: float | None = None,
    ) -> None:
        if config.stage != TradingStage.LIVE:
            raise LiveStageLockedError(
                f"Live stage requires TradingStage.LIVE (got {config.stage.value})"
            )
        risk_guard.assert_live_stage_allowed(
            env,
            paper_graduated=paper_graduated,
            require_paper_graduated=not for_kill_switch,
        )

        self.config = config
        self.ledger = ledger
        self.risk_guard = risk_guard
        self.client = client
        self.for_kill_switch = bool(for_kill_switch)
        self.managed_by_core = bool(managed_by_core)
        self._emergency_flattening: bool = False
        self._last_reconciled_stop_fill: dict[str, Any] | None = None
        self._reconciled_stop_fills: list[dict[str, Any]] = []
        self.explanation_store = explanation_store
        self.token_path = Path(token_path) if token_path is not None else None
        self.rate_limiter = TokenBucketLimiter(
            config.schwab_max_req_per_min,
            priority_reserve_ratio=0.25,
        )
        if exit_poll_dwell_sec is not None:
            self.exit_poll_dwell_sec = max(0.0, float(exit_poll_dwell_sec))
        else:
            self.exit_poll_dwell_sec = 0.25 if isinstance(client, SchwabPyClientBridge) else 0.0

        self.orders: dict[str, dict[str, Any]] = {}
        self.latency_records: list[LatencyRecord] = []
        self._working_orders: dict[str, dict[str, Any]] = {}
        self._active_disaster_stops: dict[str, str] = {}
        self._reserved_orders: dict[str, str] = {}
        self._uncertain_orders: dict[str, dict[str, Any]] = {}
        self._client_to_broker_id: dict[str, str] = {}
        self._order_filled_qty: dict[str, int] = {}
        self._positions: dict[str, int] = {}
        self._position_venues: dict[str, str] = {}
        self._position_avg_prices: dict[str, float] = {}
        self._symbol_strategies: dict[str, str] = {}
        self._last_balances: dict[str, float] | None = None
        self._last_equity: float | None = None
        self._last_open_long_mv: float = 0.0
        self.unexpected_short_position_detected: bool = False
        self.unexpected_short_positions: dict[str, int] = {}

    def _call_client(
        self,
        method_name: str,
        *args: Any,
        _priority: bool = False,
        **kwargs: Any,
    ) -> Any:
        is_priority = bool(_priority or self._emergency_flattening or method_name == "cancel_order")
        max_attempts = 3 if method_name in _IDEMPOTENT_READ_METHODS else 1
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            if not self.rate_limiter.acquire(priority=is_priority):
                raise SchwabRateLimitError(
                    f"Schwab API rate limit exceeded ({self.config.schwab_max_req_per_min} req/min)"
                )
            try:
                return getattr(self.client, method_name)(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_attempts and _is_retryable_broker_error(exc):
                    py_time.sleep(0.2 * (2**attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _sync_positions_from_broker(self, positions: list[dict[str, Any]]) -> float:
        new_positions: dict[str, int] = {}
        detected_shorts: dict[str, int] = {}
        total_mv = 0.0
        for pos in positions:
            sym = str(pos.get("symbol") or "").strip().upper()
            if not sym:
                continue
            short_q = int(round(float(pos.get("shortQuantity") or 0)))
            if pos.get("qty") is not None:
                qty = int(round(float(pos.get("qty") or 0)))
            else:
                long_q = int(round(float(pos.get("longQuantity") or 0)))
                qty = long_q - short_q

            if qty < 0 or short_q > 0:
                short_val = qty if qty < 0 else -short_q
                detected_shorts[sym] = short_val
                logger.critical(
                    "UNEXPECTED SHORT POSITION DETECTED in long-only account: %s qty=%d (raw=%r)",
                    sym,
                    short_val,
                    pos,
                )
                continue

            if qty == 0:
                continue
            new_positions[sym] = new_positions.get(sym, 0) + qty
            raw_venue = pos.get("venue")
            if raw_venue:
                self._position_venues[sym] = str(raw_venue)
            avg_px = pos.get("averagePrice") if pos.get("averagePrice") is not None else pos.get("price")
            if avg_px is not None and float(avg_px) > 0.0:
                self._position_avg_prices[sym] = float(avg_px)
            if pos.get("market_value") is not None:
                total_mv += float(pos["market_value"])
            else:
                raw_ref_px = pos.get("price") if pos.get("price") is not None else pos.get("averagePrice")
                ref_px = float(raw_ref_px if raw_ref_px is not None else (self._position_avg_prices.get(sym) or 0.0))
                total_mv += qty * ref_px

        self._positions = new_positions
        for stale_sym in list(self._position_avg_prices):
            if stale_sym not in new_positions:
                self._position_avg_prices.pop(stale_sym, None)
                self._position_venues.pop(stale_sym, None)
        self._last_open_long_mv = float(total_mv)

        if detected_shorts:
            self.unexpected_short_position_detected = True
            self.unexpected_short_positions.update(detected_shorts)
            if not self._emergency_flattening:
                raise UnexpectedShortPositionError(
                    f"Unexpected short position(s) detected in long-only account: {detected_shorts}"
                )
        return float(total_mv)

    def _enqueue_reconciled_stop_fill(self, stop_fill: dict[str, Any]) -> None:
        rec_copy = dict(stop_fill)
        key = (str(rec_copy.get("stop_id") or ""), int(rec_copy.get("sold_qty") or 0))
        if not any(
            (str(x.get("stop_id") or ""), int(x.get("sold_qty") or 0)) == key
            for x in self._reconciled_stop_fills
        ):
            self._reconciled_stop_fills.append(rec_copy)
        self._last_reconciled_stop_fill = rec_copy

    def pop_reconciled_stop_fills(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if symbol is None:
            out = list(self._reconciled_stop_fills)
            self._reconciled_stop_fills.clear()
            self._last_reconciled_stop_fill = None
            return out
        sym = symbol.strip().upper()
        matched: list[dict[str, Any]] = []
        remaining: list[dict[str, Any]] = []
        for item in self._reconciled_stop_fills:
            item_sym = str(item.get("symbol") or "").strip().upper()
            if not item_sym or item_sym == sym:
                matched.append(item)
            else:
                remaining.append(item)
        self._reconciled_stop_fills = remaining
        self._last_reconciled_stop_fill = remaining[-1] if remaining else None
        return matched

    def _cancel_active_disaster_stop(
        self,
        symbol: str,
        allow_position_fallback: bool = False,
    ) -> dict[str, Any] | None:
        prior_stop_id = self._active_disaster_stops.get(symbol)
        if prior_stop_id is None:
            return None
        has_get_order = callable(getattr(self.client, "get_order", None))
        stop_rec = self.orders.get(prior_stop_id)
        prev_local_qty = self._positions.get(symbol, 0)
        prev_filled = self._order_filled_qty.get(prior_stop_id, 0)
        fallback_px = float(
            (stop_rec or {}).get("limit_price")
            or (stop_rec or {}).get("stop_price")
            or self._position_avg_prices.get(symbol)
            or 0.0
        )

        def _reconcile_stop_fill_result(
            *,
            stop_status: str,
            delta_sold: int,
            stop_px: float,
            positions: list[dict[str, Any]] | None,
        ) -> dict[str, Any]:
            self._active_disaster_stops.pop(symbol, None)
            self._working_orders.pop(prior_stop_id, None)
            if stop_rec is not None:
                stop_rec["status"] = stop_status

            if delta_sold > 0:
                self._order_filled_qty[prior_stop_id] = prev_filled + delta_sold
                stop_venue = str(
                    (stop_rec or {}).get("venue")
                    or self._position_venues.get(symbol)
                    or "UNKNOWN"
                )
                self._apply_sell_fill_tracking(
                    order_id=prior_stop_id,
                    symbol=symbol,
                    venue=stop_venue,
                    sold_qty=delta_sold,
                    fill_price=stop_px,
                    trade_date=datetime.now(timezone.utc).astimezone(_ET_TZ).date(),
                )
            if positions is not None:
                self._sync_positions_from_broker(positions)
            self._maybe_release_symbol_lock(symbol)
            result = {
                "stop_id": prior_stop_id,
                "symbol": symbol,
                "canceled": False,
                "reconciled": True,
                "sold_qty": delta_sold,
                "fill_price": stop_px,
                "open_qty": self._positions.get(symbol, 0),
            }
            if delta_sold > 0:
                self._enqueue_reconciled_stop_fill(result)
            return result

        try:
            self.cancel_order(prior_stop_id)
            if has_get_order:
                post_status = ""
                post_filled = prev_filled
                stop_px = fallback_px
                is_live_bridge = isinstance(self.client, SchwabPyClientBridge)
                for poll_idx in range(3):
                    stop_info = self._call_client("get_order", prior_stop_id, _priority=True)
                    post_status = str(stop_info.get("status") or "").upper()
                    raw_sf = (
                        stop_info.get("filled_qty")
                        if stop_info.get("filled_qty") is not None
                        else stop_info.get("filled_quantity")
                    )
                    if raw_sf is not None:
                        post_filled = max(post_filled, int(float(raw_sf)))
                    elif post_status == "FILLED":
                        post_filled = max(
                            post_filled,
                            int((stop_rec or {}).get("quantity") or prev_local_qty),
                        )
                    if stop_info.get("avg_fill_price") is not None:
                        stop_px = float(stop_info["avg_fill_price"])

                    if post_status == "FILLED" or post_filled > prev_filled:
                        break
                    if post_status in ("CANCELED", "EXPIRED", "REJECTED"):
                        break
                    # Keep polling while PENDING_CANCEL (or still open on live SchwabPyClientBridge)
                    if post_status == "PENDING_CANCEL" or (
                        is_live_bridge and post_status in _OPEN_ORDER_STATUSES
                    ):
                        if poll_idx < 2:
                            py_time.sleep(0.05)
                        continue
                    break

                delta_sold = max(0, post_filled - prev_filled)
                if post_status == "FILLED" or delta_sold > 0:
                    positions_now = (
                        self._call_client("get_positions", _priority=True)
                        if callable(getattr(self.client, "get_positions", None))
                        else None
                    )
                    return _reconcile_stop_fill_result(
                        stop_status=post_status or "FILLED",
                        delta_sold=delta_sold,
                        stop_px=stop_px,
                        positions=positions_now,
                    )
                if post_status == "PENDING_CANCEL" or (
                    is_live_bridge and post_status in _OPEN_ORDER_STATUSES
                ):
                    self._active_disaster_stops[symbol] = prior_stop_id
                    if stop_rec is not None:
                        stop_rec["status"] = post_status
                        self._working_orders[prior_stop_id] = stop_rec
                    raise RuntimeError(
                        f"Disaster stop {prior_stop_id} cancel for {symbol} not confirmed "
                        f"(status={post_status}); refusing to proceed with duplicate sell."
                    )

            self._active_disaster_stops.pop(symbol, None)
            return {
                "stop_id": prior_stop_id,
                "symbol": symbol,
                "canceled": True,
                "reconciled": False,
                "sold_qty": 0,
                "fill_price": 0.0,
                "open_qty": self._positions.get(symbol, 0),
            }
        except Exception:
            if has_get_order:
                stop_info = self._call_client("get_order", prior_stop_id, _priority=True)
                raw_status = str(stop_info.get("status") or "").upper()
                raw_sf = (
                    stop_info.get("filled_qty")
                    if stop_info.get("filled_qty") is not None
                    else stop_info.get("filled_quantity")
                )
                stop_filled = int(float(raw_sf or 0))
                if (raw_status in _OPEN_ORDER_STATUSES or raw_status == "PENDING_CANCEL") and stop_filled == 0:
                    raise
                stop_status = raw_status or "FILLED"
                if stop_filled > 0:
                    sold_total = stop_filled
                elif raw_status == "FILLED":
                    sold_total = int((stop_rec or {}).get("quantity") or prev_local_qty)
                else:
                    sold_total = 0
                delta_sold = max(0, sold_total - prev_filled)
                raw_px = stop_info.get("avg_fill_price")
                stop_px = float(raw_px if raw_px is not None else fallback_px)
                positions = self._call_client("get_positions", _priority=True)
            else:
                if not allow_position_fallback:
                    raise
                positions = self._call_client("get_positions", _priority=True)
                broker_qty = sum(
                    int(
                        round(
                            float(
                                (p.get("qty") if p.get("qty") is not None else p.get("longQuantity"))
                                or 0
                            )
                        )
                    )
                    for p in positions
                    if str(p.get("symbol") or "").strip().upper() == symbol
                )
                if (prev_local_qty > 0 and broker_qty >= prev_local_qty) or (
                    prev_local_qty == 0 and broker_qty > 0
                ):
                    raise
                stop_status = "FILLED" if broker_qty == 0 else "CANCELED"
                delta_sold = max(0, prev_local_qty - broker_qty)
                stop_px = fallback_px

            return _reconcile_stop_fill_result(
                stop_status=stop_status,
                delta_sold=delta_sold,
                stop_px=stop_px,
                positions=positions,
            )

    def _apply_sell_fill_tracking(
        self,
        order_id: str,
        symbol: str,
        venue: str,
        sold_qty: int,
        fill_price: float,
        trade_date: date,
    ) -> None:
        if sold_qty <= 0:
            return
        prev_qty = self._positions.get(symbol, 0)
        new_qty = max(0, prev_qty - sold_qty)
        if new_qty == 0:
            self._positions.pop(symbol, None)
            ref_px = self._position_avg_prices.pop(symbol, fill_price)
            self._position_venues.pop(symbol, None)
        else:
            self._positions[symbol] = new_qty
            ref_px = self._position_avg_prices.get(symbol, fill_price)

        if not self._positions:
            self._last_open_long_mv = 0.0
        else:
            self._last_open_long_mv = max(0.0, self._last_open_long_mv - sold_qty * ref_px)

        core_owned = self.managed_by_core and not self._emergency_flattening
        if not core_owned:
            if self.risk_guard.mode == AccountMode.OPTION_A_CASH_T1:
                self.ledger.on_sell_fill(
                    order_id=order_id,
                    gross_proceeds=sold_qty * fill_price,
                    commission=commission_for_venue(venue),
                    trade_date=trade_date,
                )

            self._maybe_release_symbol_lock(symbol)

    def get_token_status(self, now_epoch: float | None = None) -> SchwabTokenStatus | None:
        """Inspect OAuth token health from token_path or underlying client when available."""
        if self.token_path is not None:
            return inspect_schwab_token(self.token_path, now_epoch=now_epoch)
        if hasattr(self.client, "token_metadata") or hasattr(self.client, "token_age"):
            return inspect_schwab_token(self.client, now_epoch=now_epoch)
        return None

    def get_quote(self, symbol: str) -> QuoteSnapshot:
        """Fetch and validate a live L1 QuoteSnapshot via the rate-paced Schwab client."""
        sym = symbol.strip().upper()
        raw = self._call_client("get_quote", sym)
        if isinstance(raw, QuoteSnapshot):
            quote = raw
        elif isinstance(raw, Mapping):
            quote = QuoteSnapshot.model_validate(raw)
        else:
            raise ValueError(f"Unsupported quote payload for {sym}: {type(raw).__name__}")
        if (
            not math.isfinite(quote.bid)
            or not math.isfinite(quote.ask)
            or quote.bid <= 0.0
            or quote.ask <= 0.0
            or quote.ask < quote.bid
        ):
            raise ValueError(
                f"Invalid live L1 quote for {sym}: bid={quote.bid}, ask={quote.ask}"
            )
        return quote

    def _open_buy_reserves(self) -> float:
        return sum(
            max(0, int(order["quantity"]) - self._order_filled_qty.get(oid, 0))
            * float(order["limit_price"])
            for oid, order in self._working_orders.items()
            if order.get("side") == "BUY"
        )

    def reconcile_account(self, as_of: date) -> dict[str, float]:
        """Sync settled cash, open orders, positions, and equity from Schwab."""
        balances = self._call_client("get_account_balances")
        settled_cash = float(balances["settled_cash"])
        equity = float(balances["equity"])

        if self._working_orders or self._reserved_orders or self._active_disaster_stops:
            open_orders = self._call_client("get_open_orders")
            open_ids = {
                str(o.get("order_id", "")).strip()
                for o in open_orders
                if str(o.get("order_id", "")).strip()
            }
            for oid in list(self._working_orders):
                if oid not in open_ids:
                    order = self._working_orders.pop(oid)
                    if order.get("status") not in _TERMINAL_ORDER_STATUSES:
                        order["status"] = "RECONCILED_CLOSED"
            has_get_order = callable(getattr(self.client, "get_order", None))
            for oid in list(self._reserved_orders):
                if oid not in open_ids:
                    client_order_id = self._reserved_orders.pop(oid)
                    handled_fill = False
                    if has_get_order:
                        try:
                            info = self._call_client("get_order", oid)
                            st = str(info.get("status", "")).upper()
                            raw_filled = (
                                info.get("filled_qty")
                                if info.get("filled_qty") is not None
                                else info.get("filled_quantity")
                            )
                            if raw_filled is not None:
                                filled_qty = int(float(raw_filled))
                            elif st == "FILLED":
                                filled_qty = int(float(info.get("quantity") or 0))
                            else:
                                filled_qty = 0
                            avg_px = float(info.get("avg_fill_price") or info.get("price") or 0.0)
                            if filled_qty > 0 and avg_px > 0.0:
                                rec = self.orders.get(oid, {})
                                venue = str(rec.get("venue") or "NASDAQ")
                                self.ledger.on_buy_fill(
                                    order_id=client_order_id,
                                    filled_notional=filled_qty * avg_px,
                                    commission=commission_for_venue(venue),
                                    is_final=True,
                                )
                                handled_fill = True
                        except Exception:
                            handled_fill = False
                    if not handled_fill:
                        self.ledger.on_buy_cancel(client_order_id)
            for sym, stop_oid in list(self._active_disaster_stops.items()):
                if stop_oid not in open_ids:
                    still_open = False
                    if has_get_order:
                        try:
                            stop_info = self._call_client("get_order", stop_oid, _priority=True)
                            stop_st = str(stop_info.get("status") or "").upper()
                            raw_sf = (
                                stop_info.get("filled_qty")
                                if stop_info.get("filled_qty") is not None
                                else stop_info.get("filled_quantity")
                            )
                            stop_rec = self.orders.get(stop_oid) or {}
                            if raw_sf is not None:
                                stop_filled = int(float(raw_sf))
                            elif stop_st == "FILLED":
                                stop_filled = int(
                                    stop_rec.get("quantity") or self._positions.get(sym, 0)
                                )
                            else:
                                stop_filled = 0
                            prev_sf = self._order_filled_qty.get(stop_oid, 0)
                            delta_sold = max(0, stop_filled - prev_sf)
                            if delta_sold > 0:
                                stop_px = float(
                                    stop_info.get("avg_fill_price")
                                    or stop_rec.get("limit_price")
                                    or stop_rec.get("stop_price")
                                    or self._position_avg_prices.get(sym)
                                    or 0.0
                                )
                                stop_venue = str(
                                    stop_rec.get("venue")
                                    or self._position_venues.get(sym)
                                    or "UNKNOWN"
                                )
                                self._order_filled_qty[stop_oid] = prev_sf + delta_sold
                                self._apply_sell_fill_tracking(
                                    order_id=stop_oid,
                                    symbol=sym,
                                    venue=stop_venue,
                                    sold_qty=delta_sold,
                                    fill_price=stop_px,
                                    trade_date=as_of,
                                )
                                self._enqueue_reconciled_stop_fill(
                                    {
                                        "stop_id": stop_oid,
                                        "symbol": sym,
                                        "canceled": False,
                                        "reconciled": True,
                                        "sold_qty": delta_sold,
                                        "fill_price": stop_px,
                                        "open_qty": self._positions.get(sym, 0),
                                    }
                                )
                            if stop_oid in self.orders and stop_st:
                                self.orders[stop_oid]["status"] = stop_st
                            if stop_st in _OPEN_ORDER_STATUSES:
                                still_open = True
                        except Exception as exc:
                            logger.warning(
                                "Failed to verify vanished disaster stop %s for %s during reconcile: %s",
                                stop_oid,
                                sym,
                                exc,
                            )
                    if not still_open:
                        del self._active_disaster_stops[sym]
                        self._working_orders.pop(stop_oid, None)

        if self._positions or self._symbol_strategies or self._working_orders:
            positions = self._call_client("get_positions")
            self._sync_positions_from_broker(positions)
            for sym in list(self._symbol_strategies):
                self._maybe_release_symbol_lock(sym)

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
        open_long_mv = self._sync_positions_from_broker(positions)
        open_buy_reserves = self._open_buy_reserves()
        self._last_balances = {"settled_cash": settled_cash, "equity": equity}
        self._last_equity = equity
        return {
            "settled_cash": settled_cash,
            "equity": equity,
            "open_long_market_value": float(open_long_mv),
            "open_buy_reserves": float(open_buy_reserves),
        }

    def submit_limit_order(self, intent: OrderIntent) -> dict[str, Any]:
        """Risk-gate, cash-reserve, rate-limit, and submit a live equity LIMIT order."""
        ts_quote_recv_ns = py_time.monotonic_ns()
        if self.for_kill_switch and intent.side == "BUY":
            raise LiveStageLockedError(
                "Live BUY orders are blocked when SchwabLiveAdapter is initialized with for_kill_switch=True"
            )
        if self.unexpected_short_position_detected and intent.side == "BUY":
            raise UnexpectedShortPositionError(
                f"Live BUY orders halted due to unexpected short position(s): {self.unexpected_short_positions}"
            )
        if any(
            o.get("client_order_id") == intent.order_id and o.get("status") != "REJECTED"
            for o in self.orders.values()
        ):
            raise ValueError(f"Duplicate order_id={intent.order_id!r}")
        symbol = intent.symbol.strip().upper()
        now_utc = _ensure_utc(intent.now_utc)
        et_date = now_utc.astimezone(_ET_TZ).date()

        if intent.shares <= 0 or not math.isfinite(intent.limit_price) or intent.limit_price <= 0.0:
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
        core_owned = self.managed_by_core and not self._emergency_flattening

        if intent.side == "BUY" and not core_owned:
            current_equity = (
                self._last_equity if self._last_equity is not None else self.risk_guard.start_of_day_equity
            )
            open_buy_reserves = self._open_buy_reserves()
            gated_intent = intent.model_copy(update={"limit_price": limit_price})
            risk_decision = self.risk_guard.evaluate_entry(
                intent=gated_intent,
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
                    self._maybe_release_symbol_lock(symbol, strategy=intent.strategy)
                    return self._reject_buy(
                        intent,
                        symbol,
                        now_utc,
                        DecisionEventType.SKIPPED_T1_CASH,
                        str(exc),
                        limit_price,
                        et_date,
                    )

        order_qty = int(intent.shares)
        if intent.side == "SELL":
            stop_res = self._cancel_active_disaster_stop(symbol, allow_position_fallback=True)
            if stop_res is not None and stop_res["reconciled"]:
                if int(stop_res["sold_qty"]) > 0:
                    self._enqueue_reconciled_stop_fill(stop_res)
                order_qty = min(
                    order_qty,
                    max(0, order_qty - int(stop_res["sold_qty"])),
                    int(stop_res["open_qty"]),
                )
                if order_qty <= 0:
                    return {
                        "order_id": str(stop_res["stop_id"] or intent.order_id),
                        "client_order_id": intent.order_id,
                        "symbol": symbol,
                        "side": "SELL",
                        "quantity": 0,
                        "limit_price": float(stop_res["fill_price"] or limit_price),
                        "status": "FILLED",
                        "reason": "position already closed by disaster stop",
                        "orderType": "LIMIT",
                        "reconciled_stop_fill": dict(stop_res),
                    }

        ts_signal_ns = py_time.monotonic_ns()
        payload = _build_equity_order_payload(
            symbol=symbol,
            instruction=intent.side,
            quantity=order_qty,
            order_type="LIMIT",
            limit_price=limit_price,
            session=self.config.order_session,
        )
        ts_order_emit_ns = py_time.monotonic_ns()
        prev_sym_qty = self._positions.get(symbol, 0)

        try:
            resp = self._call_client(
                "place_order",
                payload,
                _priority=(intent.side == "SELL"),
            )
        except Exception as place_exc:
            if intent.side == "BUY" and _is_uncertain_place_error(place_exc):
                # Reconcile against broker open orders & positions (both standalone and managed_by_core=True)
                # BEFORE releasing T+1 cash reserve & lock or allowing duplicate BUY submission.
                confirmed_absent = False
                reconciled_open_oid: str | None = None
                reconciled_filled_delta = 0
                has_open_orders = callable(getattr(self.client, "get_open_orders", None))
                has_positions = callable(getattr(self.client, "get_positions", None))
                if has_open_orders or has_positions:
                    try:
                        open_orders_after = (
                            self._call_client("get_open_orders", _priority=True)
                            if has_open_orders
                            else []
                        )
                        for o in open_orders_after or []:
                            o_sym = str(o.get("symbol") or "").strip().upper()
                            o_id = str(o.get("order_id") or "").strip()
                            if (
                                o_sym == symbol
                                and o_id
                                and o_id not in self._working_orders
                                and o_id not in self.orders
                            ):
                                reconciled_open_oid = o_id
                                break
                        if reconciled_open_oid is None and has_positions:
                            positions_after = self._call_client("get_positions", _priority=True) or []
                            broker_sym_qty = sum(
                                int(
                                    round(
                                        float(
                                            (p.get("qty") if p.get("qty") is not None else p.get("longQuantity"))
                                            or 0
                                        )
                                    )
                                )
                                for p in positions_after
                                if str(p.get("symbol") or "").strip().upper() == symbol
                            )
                            if broker_sym_qty > prev_sym_qty:
                                reconciled_filled_delta = broker_sym_qty - prev_sym_qty
                                self._sync_positions_from_broker(positions_after)
                            else:
                                confirmed_absent = True
                        elif reconciled_open_oid is None:
                            confirmed_absent = True
                    except Exception as recon_exc:
                        logger.error(
                            "Uncertain place_order reconciliation failed for %s (%s); keeping reserve & lock fail-closed: %s",
                            symbol,
                            intent.order_id,
                            recon_exc,
                        )
                        confirmed_absent = False

                if reconciled_open_oid is not None:
                    self._symbol_strategies[symbol] = intent.strategy
                    self._client_to_broker_id[intent.order_id] = reconciled_open_oid
                    rec_open: dict[str, Any] = {
                        "order_id": reconciled_open_oid,
                        "client_order_id": intent.order_id,
                        "symbol": symbol,
                        "venue": intent.quote.venue,
                        "strategy": intent.strategy,
                        "side": "BUY",
                        "quantity": order_qty,
                        "limit_price": limit_price,
                        "status": "WORKING",
                        "orderType": "LIMIT",
                    }
                    self.orders[reconciled_open_oid] = rec_open
                    self._working_orders[reconciled_open_oid] = rec_open
                    if reserved_buy:
                        self._reserved_orders[reconciled_open_oid] = intent.order_id
                    logger.warning(
                        "Uncertain BUY place_order for %s actually landed as open order %s; keeping reserve & lock.",
                        symbol,
                        reconciled_open_oid,
                    )
                elif reconciled_filled_delta > 0:
                    self._symbol_strategies[symbol] = intent.strategy
                    self._order_filled_qty[intent.order_id] = reconciled_filled_delta
                    if reserved_buy:
                        self.ledger.on_buy_fill(
                            order_id=intent.order_id,
                            filled_notional=reconciled_filled_delta * limit_price,
                            commission=commission,
                            is_final=True,
                        )
                    fill_px = float(self._position_avg_prices.get(symbol) or limit_price)
                    fill_venue = str(intent.quote.venue or self._position_venues.get(symbol) or "UNKNOWN")
                    try:
                        self.on_entry_partial_or_full_fill(
                            order_id=intent.order_id,
                            symbol=symbol,
                            venue=fill_venue,
                            filled_qty=reconciled_filled_delta,
                            avg_price=fill_px,
                            disaster_stop_pct=self.config.disaster_stop_pct,
                            is_final=True,
                        )
                    except Exception as stop_exc:
                        logger.error(
                            "Failed to attach disaster STOP_LIMIT after reconciled uncertain BUY fill on %s: %s",
                            symbol,
                            stop_exc,
                        )
                    logger.warning(
                        "Uncertain BUY place_order for %s actually filled (+%d sh); booked fill, attached stop & kept lock.",
                        symbol,
                        reconciled_filled_delta,
                    )
                elif confirmed_absent:
                    if reserved_buy:
                        self.ledger.on_buy_cancel(intent.order_id)
                    if locked_buy:
                        self._maybe_release_symbol_lock(symbol, strategy=intent.strategy)
                else:
                    # Fail closed: could not prove order didn't execute -> keep cash reserve & symbol lock!
                    self._symbol_strategies[symbol] = intent.strategy
                    self._uncertain_orders[intent.order_id] = {
                        "symbol": symbol,
                        "strategy": intent.strategy,
                        "shares": order_qty,
                        "limit_price": limit_price,
                    }
                raise

            if reserved_buy:
                self.ledger.on_buy_cancel(intent.order_id)
            if locked_buy:
                self._maybe_release_symbol_lock(symbol, strategy=intent.strategy)
            raise

        ts_broker_ack_ns = py_time.monotonic_ns()
        broker_order_id = str(resp.get("order_id") or intent.order_id)
        status = str(resp.get("status", "WORKING")).upper()

        if status == "REJECTED":
            if reserved_buy:
                self.ledger.on_buy_cancel(intent.order_id)
            if locked_buy:
                self._maybe_release_symbol_lock(symbol, strategy=intent.strategy)
        elif intent.side == "BUY":
            self._symbol_strategies[symbol] = intent.strategy
            self._client_to_broker_id[intent.order_id] = broker_order_id
            if status == "FILLED":
                self._positions[symbol] = self._positions.get(symbol, 0) + order_qty
                self._position_venues[symbol] = intent.quote.venue or "UNKNOWN"
                self._position_avg_prices[symbol] = limit_price
                self._last_open_long_mv += order_qty * limit_price
                self._order_filled_qty[broker_order_id] = order_qty
            if reserved_buy:
                if status == "FILLED":
                    self.ledger.on_buy_fill(
                        order_id=intent.order_id,
                        filled_notional=order_qty * limit_price,
                        commission=commission,
                        is_final=True,
                    )
                else:
                    self._reserved_orders[broker_order_id] = intent.order_id
        elif status == "FILLED":
            self._apply_sell_fill_tracking(
                order_id=broker_order_id,
                symbol=symbol,
                venue=intent.quote.venue or "UNKNOWN",
                sold_qty=order_qty,
                fill_price=limit_price,
                trade_date=et_date,
            )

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
            "quantity": order_qty,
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

        core_owned = self.managed_by_core and not self._emergency_flattening
        client_order_id = self._reserved_orders.pop(order_id, None)
        if not core_owned:
            if client_order_id is not None:
                self.ledger.on_buy_cancel(client_order_id)
            elif self._emergency_flattening and order is not None and order.get("client_order_id"):
                self.ledger.on_buy_cancel(str(order["client_order_id"]))

            if order is not None:
                self._maybe_release_symbol_lock(str(order["symbol"]))

    def on_entry_partial_or_full_fill(
        self,
        order_id: str,
        symbol: str,
        venue: str,
        filled_qty: int,
        avg_price: float,
        disaster_stop_pct: float = 0.05,
        is_final: bool | None = None,
    ) -> str | None:
        """Transition filled BUY reservation, cancel prior stop, and place STOP_LIMIT for filled_qty."""
        if filled_qty <= 0:
            raise ValueError(f"filled_qty must be positive (got {filled_qty})")
        if avg_price <= 0.0:
            raise ValueError(f"avg_price must be positive (got {avg_price})")
        if not (0.0 < disaster_stop_pct < 1.0):
            raise ValueError(f"disaster_stop_pct must be in (0, 1) (got {disaster_stop_pct})")

        sym = symbol.strip().upper()
        resolved_oid = self._client_to_broker_id.get(order_id, order_id)
        order_rec = self.orders.get(resolved_oid)
        prev_filled = self._order_filled_qty.get(resolved_oid, 0)
        delta_qty = max(0, int(filled_qty) - prev_filled)
        if delta_qty > 0:
            self._order_filled_qty[resolved_oid] = int(filled_qty)
            self._positions[sym] = self._positions.get(sym, 0) + delta_qty
            self._position_venues[sym] = venue
            self._position_avg_prices[sym] = float(avg_price)
            self._last_open_long_mv += delta_qty * float(avg_price)

        if is_final is None:
            if order_rec is not None and order_rec.get("quantity"):
                resolved_is_final = int(filled_qty) >= int(order_rec["quantity"])
            else:
                resolved_is_final = True
        else:
            resolved_is_final = bool(is_final)

        core_owned = self.managed_by_core and not self._emergency_flattening
        if not core_owned and resolved_oid in self._reserved_orders:
            client_order_id = self._reserved_orders[resolved_oid]
            comm_delta = commission_for_venue(venue) if prev_filled == 0 else 0.0
            self.ledger.on_buy_fill(
                order_id=client_order_id,
                filled_notional=delta_qty * float(avg_price),
                commission=comm_delta,
                is_final=resolved_is_final,
            )
            if resolved_is_final:
                self._reserved_orders.pop(resolved_oid, None)

        if resolved_is_final:
            self._working_orders.pop(resolved_oid, None)
            if order_rec is not None:
                order_rec["status"] = "FILLED"

        self._cancel_active_disaster_stop(sym)
        stop_qty = self._positions.get(sym, 0)
        if stop_qty <= 0:
            return None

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
            quantity=stop_qty,
            order_type="STOP_LIMIT",
            limit_price=limit_price,
            stop_price=stop_price,
        )
        resp = self._call_client("place_order", payload, _priority=True)
        stop_order_id = str(resp.get("order_id") or f"stop-{sym}-{order_id}")
        status = str(resp.get("status", "WORKING")).upper()

        record: dict[str, Any] = {
            "order_id": stop_order_id,
            "parent_order_id": order_id,
            "symbol": sym,
            "venue": venue,
            "side": "SELL",
            "quantity": int(stop_qty),
            "stop_price": stop_price,
            "limit_price": limit_price,
            "status": status,
            "orderType": "STOP_LIMIT",
        }
        self.orders[stop_order_id] = record
        if status == "REJECTED":
            return None

        self._active_disaster_stops[sym] = stop_order_id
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
        poll_dwell_sec: float | None = None,
    ) -> dict[str, Any]:
        """Cancel and reprice marketable-limit sells downward per retry; never emit MARKET orders."""
        if qty <= 0:
            raise ValueError(f"qty must be positive (got {qty})")
        if max_retries < 1:
            raise ValueError(f"max_retries must be at least 1 (got {max_retries})")
        dwell_sec = (
            self.exit_poll_dwell_sec
            if poll_dwell_sec is None
            else max(0.0, float(poll_dwell_sec))
        )

        sym = symbol.strip().upper()
        stop_res = self._cancel_active_disaster_stop(sym, allow_position_fallback=True)

        has_get_order = callable(getattr(self.client, "get_order", None))
        canceled_orders: list[str] = []
        placed_orders: list[str] = []
        last_limit_price = 0.0
        last_order_id: str | None = None
        last_status = "UNFILLED"
        remaining_qty = int(qty)

        if stop_res is not None and stop_res["reconciled"]:
            remaining_qty = min(
                remaining_qty,
                max(0, remaining_qty - int(stop_res["sold_qty"])),
                int(stop_res["open_qty"]),
            )
            if remaining_qty <= 0:
                return {
                    "order_id": stop_res["stop_id"],
                    "symbol": sym,
                    "venue": venue,
                    "qty": int(qty),
                    "sold_qty": int(qty),
                    "remaining_qty": 0,
                    "limit_price": float(stop_res["fill_price"]),
                    "attempts": 0,
                    "status": "FILLED",
                    "canceled_orders": [],
                    "orders": [],
                }

        def _finalize_filled_exit(
            order_id: str,
            sold_qty: int,
            fill_px: float,
            attempt_idx: int,
            trade_dt: date,
        ) -> dict[str, Any]:
            self._apply_sell_fill_tracking(
                order_id=order_id,
                symbol=sym,
                venue=venue,
                sold_qty=sold_qty,
                fill_price=fill_px,
                trade_date=trade_dt,
            )
            return {
                "order_id": order_id,
                "symbol": sym,
                "venue": venue,
                "qty": int(qty),
                "sold_qty": int(qty),
                "remaining_qty": 0,
                "limit_price": fill_px,
                "attempts": attempt_idx + 1,
                "status": "FILLED",
                "canceled_orders": canceled_orders,
                "orders": placed_orders,
            }

        for attempt in range(max_retries):
            quote = quote_fn()
            if not math.isfinite(quote.bid) or quote.bid <= 0.0:
                raise ValueError(f"Cannot exit {sym} with non-positive bid quote {quote.bid}")
            if quote.bid_size <= 0:
                raise ValueError(
                    f"Cannot exit {sym}: halted or empty bid depth (bid={quote.bid}, bid_size={quote.bid_size})"
                )

            slip_factor = max(1e-4, 1.0 - self.config.max_exit_slippage_pct * (attempt + 1))
            limit_price = _round_equity_price(max(1e-4, quote.bid * slip_factor))
            last_limit_price = limit_price
            if quote.timestamp_missing:
                trade_dt = datetime.now(timezone.utc).astimezone(_ET_TZ).date()
            else:
                trade_dt = _ensure_utc(quote.ts_utc).astimezone(_ET_TZ).date()

            payload = _build_equity_order_payload(
                symbol=sym,
                instruction="SELL",
                quantity=remaining_qty,
                order_type="LIMIT",
                limit_price=limit_price,
                session=self.config.order_session,
            )
            resp = self._call_client("place_order", payload, _priority=True)
            oid = str(resp.get("order_id") or f"exit-{sym}-{len(self.orders) + 1}")
            status = str(resp.get("status", "WORKING")).upper()
            avg_fill_price = float(resp.get("avg_fill_price") or limit_price)
            filled_so_far = 0

            if status in _OPEN_ORDER_STATUSES and dwell_sec > 0.0:
                py_time.sleep(dwell_sec)

            if status in _OPEN_ORDER_STATUSES and has_get_order:
                order_info = self._call_client("get_order", oid, _priority=True)
                status = str(order_info.get("status", status)).upper()
                if order_info.get("avg_fill_price") is not None:
                    avg_fill_price = float(order_info["avg_fill_price"])
                filled_so_far = int(order_info.get("filled_qty") or 0)

            placed_orders.append(oid)
            last_order_id = oid

            self.orders[oid] = {
                "order_id": oid,
                "symbol": sym,
                "venue": venue,
                "side": "SELL",
                "quantity": remaining_qty,
                "limit_price": limit_price,
                "status": status,
                "orderType": "LIMIT",
            }

            if status == "FILLED" or filled_so_far >= remaining_qty:
                self.orders[oid]["status"] = "FILLED"
                return _finalize_filled_exit(oid, remaining_qty, avg_fill_price, attempt, trade_dt)

            if status == "REJECTED":
                last_status = "REJECTED"
                break

            if status not in _TERMINAL_ORDER_STATUSES:
                self._working_orders[oid] = self.orders[oid]
                try:
                    self.cancel_order(oid)
                except Exception:
                    if has_get_order:
                        recheck = self._call_client("get_order", oid, _priority=True)
                        recheck_status = str(recheck.get("status") or "").upper()
                        recheck_filled = max(filled_so_far, int(recheck.get("filled_qty") or 0))
                        recheck_px = (
                            float(recheck["avg_fill_price"])
                            if recheck.get("avg_fill_price") is not None
                            else avg_fill_price
                        )
                        if recheck_status == "FILLED" or recheck_filled >= remaining_qty:
                            self._working_orders.pop(oid, None)
                            self.orders[oid]["status"] = "FILLED"
                            return _finalize_filled_exit(
                                oid, remaining_qty, recheck_px, attempt, trade_dt
                            )
                        if recheck_status in {"CANCELED", "EXPIRED"} or (
                            recheck_status in _TERMINAL_ORDER_STATUSES and recheck_filled > 0
                        ):
                            self._working_orders.pop(oid, None)
                            self.orders[oid]["status"] = recheck_status
                            filled_so_far = recheck_filled
                            avg_fill_price = recheck_px
                        else:
                            raise
                    else:
                        raise
                else:
                    canceled_orders.append(oid)
                    if has_get_order:
                        post_status = ""
                        for poll_idx in range(3):
                            post_cancel = self._call_client("get_order", oid, _priority=True)
                            if post_cancel.get("avg_fill_price") is not None:
                                avg_fill_price = float(post_cancel["avg_fill_price"])
                            raw_pf = (
                                post_cancel.get("filled_qty")
                                if post_cancel.get("filled_qty") is not None
                                else post_cancel.get("filled_quantity")
                            )
                            post_filled = int(float(raw_pf or 0))
                            if post_filled > filled_so_far:
                                filled_so_far = post_filled
                            post_status = str(post_cancel.get("status") or "").upper()
                            if post_status == "FILLED" and filled_so_far == 0:
                                filled_so_far = remaining_qty
                            if post_status not in _OPEN_ORDER_STATUSES and post_status != "PENDING_CANCEL":
                                break
                            if poll_idx < 2:
                                py_time.sleep(0.1)
                        if post_status in _OPEN_ORDER_STATUSES or post_status == "PENDING_CANCEL":
                            if attempt + 1 < max_retries:
                                raise RuntimeError(
                                    f"Exit cancel for {sym} order {oid} not confirmed (status={post_status}); "
                                    "refusing to place duplicate replacement sell."
                                )
                            self._working_orders[oid] = self.orders[oid]

            if filled_so_far > 0:
                partial_sold = min(remaining_qty, filled_so_far)
                if remaining_qty - partial_sold <= 0:
                    self.orders[oid]["status"] = "FILLED"
                    return _finalize_filled_exit(
                        oid, partial_sold, avg_fill_price, attempt, trade_dt
                    )
                self._apply_sell_fill_tracking(
                    order_id=oid,
                    symbol=sym,
                    venue=venue,
                    sold_qty=partial_sold,
                    fill_price=avg_fill_price,
                    trade_date=trade_dt,
                )
                remaining_qty -= partial_sold

        return {
            "order_id": last_order_id,
            "symbol": sym,
            "venue": venue,
            "qty": int(qty),
            "sold_qty": int(qty) - remaining_qty,
            "remaining_qty": remaining_qty,
            "limit_price": last_limit_price,
            "attempts": len(placed_orders),
            "status": last_status,
            "canceled_orders": canceled_orders,
            "orders": placed_orders,
        }

    def cancel_all_and_flatten(self, quote_map: Callable[[str], QuoteSnapshot]) -> dict[str, Any]:
        """Emergency Kill Switch: cancel all open orders/stops and flatten all open positions."""
        prev_emergency = self._emergency_flattening
        self._emergency_flattening = True
        try:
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
            cancel_errors: list[dict[str, str]] = []
            for oid in to_cancel:
                try:
                    self.cancel_order(oid)
                    canceled_orders.append(oid)
                except Exception as exc:
                    cancel_errors.append({"order_id": oid, "error": str(exc)})
                    self._working_orders.pop(oid, None)
                    for stop_sym, stop_oid in list(self._active_disaster_stops.items()):
                        if stop_oid == oid:
                            del self._active_disaster_stops[stop_sym]

            positions = self._call_client("get_positions", _priority=True)
            self._sync_positions_from_broker(positions)
            flattened_symbols: list[str] = []
            failed_symbols: list[str] = []
            flatten_errors: list[dict[str, str]] = []
            exits: list[dict[str, Any]] = []

            for pos in positions:
                sym = str(pos.get("symbol", "")).strip().upper()
                qty = int(pos.get("qty", pos.get("longQuantity", 0)))
                if not sym or qty <= 0:
                    continue

                try:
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
                except Exception as exc:
                    logger.error("Kill-switch flatten failed for %s: %s", sym, exc)
                    failed_symbols.append(sym)
                    flatten_errors.append({"symbol": sym, "error": str(exc)})
                    continue

                exits.append(res)
                if res.get("status") == "FILLED":
                    flattened_symbols.append(sym)
                    self._maybe_release_symbol_lock(sym, force=True)
                    if self.explanation_store is not None:
                        now_utc = datetime.now(timezone.utc)
                        fill_px = float(res.get("limit_price") or 0.0)
                        q_snap = QuoteSnapshot(
                            symbol=sym,
                            venue=venue,
                            bid=max(1e-4, fill_px),
                            ask=max(1e-4, fill_px),
                            bid_size=qty,
                            ask_size=qty,
                            ts_utc=now_utc,
                        )
                        cost_dec = evaluate_cost_gate(q_snap, max(1, qty), 0.01, now_utc, self.config)
                        self.explanation_store.record(
                            TradeExplanation(
                                ts_utc=now_utc,
                                symbol=sym,
                                venue=venue,
                                strategy=self._symbol_strategies.get(sym, "kill_switch"),
                                params_hash="kill_switch",
                                event_type=DecisionEventType.EXIT_EOD,
                                shares=qty,
                                limit_price=fill_px,
                                reason_summary="Emergency kill switch flatten",
                                cost_check=cost_dec.snapshot,
                                mode=self.risk_guard.mode,
                                settled_cash=self.ledger.available_settled_cash(
                                    now_utc.astimezone(_ET_TZ).date()
                                ),
                                slot_label=f"0/{self.config.target_slots}",
                                weekly_net_pnl=0.0,
                            )
                        )
                else:
                    failed_symbols.append(sym)

            return {
                "canceled_orders": canceled_orders,
                "cancel_errors": cancel_errors,
                "flattened_symbols": flattened_symbols,
                "failed_symbols": failed_symbols,
                "flatten_errors": flatten_errors,
                "unexpected_short_positions": dict(self.unexpected_short_positions),
                "exits": exits,
            }
        finally:
            self._emergency_flattening = prev_emergency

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

    def _maybe_release_symbol_lock(
        self,
        symbol: str,
        strategy: str | None = None,
        force: bool = False,
    ) -> None:
        owner = self._symbol_strategies.get(symbol) or strategy
        if owner is None:
            return
        if not force:
            if self._positions.get(symbol, 0) > 0:
                return
            if symbol in self._active_disaster_stops:
                return
            if any(o.get("symbol") == symbol for o in self._working_orders.values()):
                return
        self.risk_guard.release_symbol_lock(symbol, owner)
        if self._symbol_strategies.get(symbol) == owner:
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


class SchwabExecutionPort:
    """Thin ExecutionPort connecting StrategyCore to SchwabLiveAdapter (Stage 3).

    Guarantees zero REST calls on hot-path state queries (`get_open_position_qty`,
    `get_open_orders`, `get_account_metrics`), excludes adapter-internal `STOP_LIMIT`
    disaster stops from `get_open_orders()`, attaches disaster stops via
    `config.disaster_stop_pct`, and synchronously routes immediate and reconciled
    disaster-stop fills back into `StrategyCore.on_order_filled()`.
    """

    def __init__(
        self,
        adapter: SchwabLiveAdapter,
        min_increment_ticks: int | None = None,
    ) -> None:
        self.adapter = adapter
        self._min_increment_ticks = min_increment_ticks
        self._seq: int = 0
        self._cores: dict[tuple[str, str], Any] = {}
        self._client_to_broker: dict[str, str] = {}
        self._broker_to_client: dict[str, str] = {}
        self._order_owners: dict[str, tuple[str, str]] = {}

    def register_core(self, core: Any) -> None:
        """Register a StrategyCore instance to receive fill/cancel/reject callbacks."""
        self._cores[(core.symbol.strip().upper(), core.strategy_name)] = core

    def next_order_id(self, side: Literal["BUY", "SELL"]) -> str:
        self._seq += 1
        return f"schwab-{side.lower()}-{self._seq:06d}"

    def min_price_increment_ticks(self, symbol: str) -> int | None:
        return self._min_increment_ticks

    def submit_limit_order(
        self,
        order_id: str,
        side: Literal["BUY", "SELL"],
        shares: int,
        limit_price_ticks: int,
        reduce_only: bool,
        intent_meta: dict[str, Any],
    ) -> OrderSubmissionAck:
        sym = str(intent_meta["symbol"]).strip().upper()
        strat = str(intent_meta["strategy"])
        venue = str(intent_meta.get("venue") or "UNKNOWN")
        now_utc = intent_meta.get("now_utc") or datetime.now(timezone.utc)
        self._order_owners[order_id] = (sym, strat)

        intent = OrderIntent(
            order_id=order_id,
            symbol=sym,
            strategy=strat,
            side=side,
            shares=shares,
            limit_price=ticks_to_price(limit_price_ticks),
            target_move_per_share=float(intent_meta.get("target_move_per_share", 0.0)),
            quote=intent_meta["quote"],
            now_utc=now_utc,
        )
        rec = self.adapter.submit_limit_order(intent)
        broker_oid = str(rec.get("order_id") or order_id)
        status = str(rec.get("status", "WORKING")).upper()
        self._client_to_broker[order_id] = broker_oid
        self._broker_to_client[broker_oid] = order_id

        core = self._cores.get((sym, strat))

        # Route all queued reconciled disaster-stop fills cleanly in FIFO order.
        queued_stop_fills = self.adapter.pop_reconciled_stop_fills(sym)
        rec_stop_fill = rec.get("reconciled_stop_fill")
        if rec_stop_fill is not None:
            rec_key = (str(rec_stop_fill.get("stop_id") or ""), int(rec_stop_fill.get("sold_qty") or 0))
            if not any(
                (str(x.get("stop_id") or ""), int(x.get("sold_qty") or 0)) == rec_key
                for x in queued_stop_fills
            ):
                queued_stop_fills.append(dict(rec_stop_fill))

        last_stop_px = ticks_to_price(limit_price_ticks)
        if queued_stop_fills and core is not None:
            for stop_fill in queued_stop_fills:
                stop_qty = int(stop_fill.get("sold_qty") or 0)
                if stop_qty <= 0:
                    continue
                stop_px = float(stop_fill.get("fill_price") or ticks_to_price(limit_price_ticks))
                last_stop_px = stop_px
                stop_is_final = int(stop_fill.get("open_qty") or 0) == 0
                core.on_order_filled(
                    FillEvent(
                        order_id=order_id,
                        side="SELL",
                        fill_price_ticks=price_to_ticks(max(1e-4, stop_px)),
                        fill_qty=stop_qty,
                        ts_utc=now_utc,
                        is_final=stop_is_final,
                    )
                )
            if int(rec.get("quantity") or 0) <= 0:
                return OrderSubmissionAck(
                    order_id=order_id,
                    accepted=True,
                    exec_limit_price_ticks=price_to_ticks(max(1e-4, last_stop_px)),
                )

        if status == "REJECTED":
            return OrderSubmissionAck(
                order_id=order_id,
                accepted=False,
                exec_limit_price_ticks=limit_price_ticks,
                reject_reason=str(rec.get("reason") or "broker rejected"),
            )

        exec_px = float(rec.get("limit_price") or ticks_to_price(limit_price_ticks))
        exec_ticks = price_to_ticks(exec_px)
        if core is not None:
            core.on_order_accepted(order_id)
            if status == "FILLED" and int(rec.get("quantity") or 0) > 0:
                filled_qty = int(rec["quantity"])
                if side == "BUY":
                    self.adapter.on_entry_partial_or_full_fill(
                        order_id=broker_oid,
                        symbol=sym,
                        venue=venue,
                        filled_qty=filled_qty,
                        avg_price=exec_px,
                        disaster_stop_pct=self.adapter.config.disaster_stop_pct,
                        is_final=True,
                    )
                core.on_order_filled(
                    FillEvent(
                        order_id=order_id,
                        side=side,
                        fill_price_ticks=exec_ticks,
                        fill_qty=filled_qty,
                        ts_utc=now_utc,
                        is_final=True,
                    )
                )

        return OrderSubmissionAck(
            order_id=order_id,
            accepted=True,
            exec_limit_price_ticks=exec_ticks,
        )

    def _resolve_core_for_stop(self, rec: Mapping[str, Any], sym: str) -> Any | None:
        parent_oid = rec.get("parent_order_id")
        if parent_oid is not None:
            parent_str = str(parent_oid)
            parent_client = self._broker_to_client.get(parent_str, parent_str)
            owner = self._order_owners.get(parent_client)
            if owner is not None and owner in self._cores:
                return self._cores[owner]
        strat = self.adapter._symbol_strategies.get(sym)
        if strat is not None and (sym, strat) in self._cores:
            return self._cores[(sym, strat)]
        for (core_sym, _), core in self._cores.items():
            if core_sym == sym:
                return core
        return None

    def cancel_order(self, order_id: str) -> None:
        broker_oid = self._client_to_broker.get(order_id, order_id)
        rec = self.adapter.orders.get(broker_oid)
        has_get_order = callable(getattr(self.adapter.client, "get_order", None))

        if not has_get_order:
            self.adapter.cancel_order(broker_oid)
            owner = self._order_owners.get(order_id)
            if owner is not None:
                core = self._cores.get(owner)
                if core is not None:
                    core.on_order_canceled(order_id)
            return

        # Call raw cancel_order directly WITHOUT prematurely releasing _reserved_orders/ledger
        # until get_order() confirms terminal CANCELED/EXPIRED/REJECTED!
        cancel_exc: Exception | None = None
        try:
            self.adapter._call_client("cancel_order", broker_oid, _priority=True)
        except Exception as exc:
            cancel_exc = exc

        info = self.adapter._call_client("get_order", broker_oid, _priority=True)
        status = str(info.get("status") or "").upper()
        raw_filled = (
            info.get("filled_qty")
            if info.get("filled_qty") is not None
            else info.get("filled_quantity")
        )
        filled_total = int(float(raw_filled or 0))
        if status == "FILLED" and filled_total == 0 and rec is not None:
            filled_total = int(rec.get("quantity") or 0)

        prev_filled = self.adapter._order_filled_qty.get(broker_oid, 0)
        delta = max(0, filled_total - prev_filled)
        rec_qty = int(rec.get("quantity") or 0) if rec is not None else 0
        fully_filled = status == "FILLED" or (rec_qty > 0 and filled_total >= rec_qty)

        if delta > 0 and rec is not None:
            avg_px = float(info.get("avg_fill_price") or rec.get("limit_price") or 0.0)
            self.ingest_broker_fill(
                order_id=broker_oid,
                side=rec["side"],
                symbol=rec["symbol"],
                venue=str(rec.get("venue") or "UNKNOWN"),
                fill_qty=delta,
                fill_price=avg_px,
                ts_utc=datetime.now(timezone.utc),
                is_final=fully_filled,
            )

        if fully_filled:
            self.adapter._working_orders.pop(broker_oid, None)
            self.adapter._reserved_orders.pop(broker_oid, None)
            if rec is not None:
                rec["status"] = "FILLED"
            return

        if status in ("CANCELED", "EXPIRED", "REJECTED"):
            self.adapter._working_orders.pop(broker_oid, None)
            if rec is not None:
                rec["status"] = status
            for sym, stop_oid in list(self.adapter._active_disaster_stops.items()):
                if stop_oid == broker_oid:
                    del self.adapter._active_disaster_stops[sym]

            core_owned = self.adapter.managed_by_core and not self.adapter._emergency_flattening
            client_res_id = self.adapter._reserved_orders.pop(broker_oid, None)
            if not core_owned:
                if client_res_id is not None:
                    self.adapter.ledger.on_buy_cancel(client_res_id)
                if rec is not None and rec.get("symbol"):
                    self.adapter._maybe_release_symbol_lock(str(rec["symbol"]))

            owner = self._order_owners.get(order_id)
            if owner is not None:
                core = self._cores.get(owner)
                if core is not None:
                    if status == "REJECTED":
                        core.on_order_rejected(order_id, "broker rejected")
                    elif status == "EXPIRED":
                        core.on_order_expired(order_id)
                    else:
                        core.on_order_canceled(order_id)
            return

        # Cancel not yet confirmed terminal (e.g., WORKING / PENDING_CANCEL):
        # keep _working_orders & _reserved_orders intact, mark PENDING_CANCEL when cancel HTTP succeeded,
        # and do NOT prematurely fire core.on_order_canceled()!
        if rec is not None:
            rec["status"] = "PENDING_CANCEL" if cancel_exc is None else (status or "PENDING_CANCEL")
            self.adapter._working_orders[broker_oid] = rec
        if cancel_exc is not None:
            raise cancel_exc

    def ingest_broker_fill(
        self,
        *,
        order_id: str,
        side: Literal["BUY", "SELL"],
        symbol: str,
        venue: str,
        fill_qty: int,
        fill_price: float,
        ts_utc: datetime,
        is_final: bool = True,
    ) -> None:
        """Process an asynchronous/polled broker fill, update disaster stop, and notify core."""
        sym = symbol.strip().upper()
        client_oid = self._broker_to_client.get(order_id, order_id)
        broker_oid = self._client_to_broker.get(client_oid, order_id)
        if side == "BUY":
            prev_filled = self.adapter._order_filled_qty.get(broker_oid, 0)
            self.adapter.on_entry_partial_or_full_fill(
                order_id=broker_oid,
                symbol=sym,
                venue=venue,
                filled_qty=prev_filled + fill_qty,
                avg_price=fill_price,
                disaster_stop_pct=self.adapter.config.disaster_stop_pct,
                is_final=is_final,
            )
        else:
            self.adapter._apply_sell_fill_tracking(
                order_id=broker_oid,
                symbol=sym,
                venue=venue,
                sold_qty=fill_qty,
                fill_price=fill_price,
                trade_date=_ensure_utc(ts_utc).astimezone(_ET_TZ).date(),
            )
            if is_final:
                self.adapter._working_orders.pop(broker_oid, None)
                if broker_oid in self.adapter.orders:
                    self.adapter.orders[broker_oid]["status"] = "FILLED"

        owner = self._order_owners.get(client_oid)
        if owner is not None:
            core = self._cores.get(owner)
            if core is not None:
                core.on_order_filled(
                    FillEvent(
                        order_id=client_oid,
                        side=side,
                        fill_price_ticks=price_to_ticks(fill_price),
                        fill_qty=fill_qty,
                        ts_utc=ts_utc,
                        is_final=is_final,
                    )
                )

    def poll_open_orders(self, now_utc: datetime | None = None) -> int:
        """Poll broker for working order updates (including disaster STOP_LIMITs) and dispatch fills/cancels."""
        if not callable(getattr(self.adapter.client, "get_order", None)):
            return 0
        ts = now_utc or datetime.now(timezone.utc)
        dispatched = 0
        # First drain any disaster-stop fills queued by reconcile_account() / _cancel_active_disaster_stop()
        for stop_fill in self.adapter.pop_reconciled_stop_fills():
            stop_qty = int(stop_fill.get("sold_qty") or 0)
            if stop_qty <= 0:
                continue
            stop_oid = str(stop_fill.get("stop_id") or "")
            stop_sym = str(stop_fill.get("symbol") or "").strip().upper()
            stop_rec = self.adapter.orders.get(stop_oid) or {}
            core = self._resolve_core_for_stop(stop_rec, stop_sym)
            if core is not None:
                stop_px = float(stop_fill.get("fill_price") or stop_rec.get("limit_price") or 0.0)
                core.on_order_filled(
                    FillEvent(
                        order_id=stop_oid,
                        side="SELL",
                        fill_price_ticks=price_to_ticks(max(1e-4, stop_px)),
                        fill_qty=stop_qty,
                        ts_utc=ts,
                        is_final=int(stop_fill.get("open_qty") or 0) == 0,
                    )
                )
                dispatched += 1

        for broker_oid, rec in list(self.adapter._working_orders.items()):
            if broker_oid not in self.adapter._working_orders:
                continue
            info = self.adapter._call_client("get_order", broker_oid)
            status = str(info.get("status", "")).upper()
            raw_filled = (
                info.get("filled_qty")
                if info.get("filled_qty") is not None
                else info.get("filled_quantity")
            )
            filled_total = int(float(raw_filled or 0))
            if status == "FILLED" and filled_total == 0:
                filled_total = int(rec.get("quantity") or 0)
            prev_filled = self.adapter._order_filled_qty.get(broker_oid, 0)
            delta = max(0, filled_total - prev_filled)

            if rec.get("orderType") == "STOP_LIMIT":
                sym = str(rec.get("symbol") or "").strip().upper()
                if delta > 0:
                    avg_px = float(
                        info.get("avg_fill_price")
                        or rec.get("limit_price")
                        or rec.get("stop_price")
                        or 0.0
                    )
                    is_final = status in _TERMINAL_ORDER_STATUSES or filled_total >= int(
                        rec.get("quantity") or filled_total
                    )
                    self.adapter._order_filled_qty[broker_oid] = prev_filled + delta
                    self.adapter._apply_sell_fill_tracking(
                        order_id=broker_oid,
                        symbol=sym,
                        venue=str(rec.get("venue") or "UNKNOWN"),
                        sold_qty=delta,
                        fill_price=avg_px,
                        trade_date=_ensure_utc(ts).astimezone(_ET_TZ).date(),
                    )
                    if is_final:
                        self.adapter._working_orders.pop(broker_oid, None)
                        rec["status"] = "FILLED"
                        if self.adapter._active_disaster_stops.get(sym) == broker_oid:
                            del self.adapter._active_disaster_stops[sym]
                    core = self._resolve_core_for_stop(rec, sym)
                    if core is not None:
                        core.on_order_filled(
                            FillEvent(
                                order_id=broker_oid,
                                side="SELL",
                                fill_price_ticks=price_to_ticks(max(1e-4, avg_px)),
                                fill_qty=delta,
                                ts_utc=ts,
                                is_final=is_final,
                            )
                        )
                    dispatched += 1
                elif status in ("CANCELED", "EXPIRED", "REJECTED"):
                    self.adapter._working_orders.pop(broker_oid, None)
                    rec["status"] = status
                    if self.adapter._active_disaster_stops.get(sym) == broker_oid:
                        del self.adapter._active_disaster_stops[sym]
                continue

            client_oid = self._broker_to_client.get(broker_oid, broker_oid)
            if delta > 0:
                avg_px = float(info.get("avg_fill_price") or rec.get("limit_price") or 0.0)
                is_final = status in _TERMINAL_ORDER_STATUSES or filled_total >= int(
                    rec.get("quantity") or filled_total
                )
                self.ingest_broker_fill(
                    order_id=broker_oid,
                    side=rec["side"],
                    symbol=rec["symbol"],
                    venue=str(rec.get("venue") or "UNKNOWN"),
                    fill_qty=delta,
                    fill_price=avg_px,
                    ts_utc=ts,
                    is_final=is_final,
                )
                dispatched += 1
            elif status in ("CANCELED", "EXPIRED", "REJECTED"):
                self.adapter._working_orders.pop(broker_oid, None)
                rec["status"] = status
                owner = self._order_owners.get(client_oid)
                if owner is not None:
                    core = self._cores.get(owner)
                    if core is not None:
                        if status == "REJECTED":
                            core.on_order_rejected(client_oid, "broker rejected")
                        elif status == "EXPIRED":
                            core.on_order_expired(client_oid)
                        else:
                            core.on_order_canceled(client_oid)
                        dispatched += 1
        return dispatched

    def get_open_position_qty(self, symbol: str, strategy: str) -> int:
        sym = symbol.strip().upper()
        owner = self.adapter._symbol_strategies.get(sym)
        if owner is not None and owner != strategy:
            return 0
        return int(self.adapter._positions.get(sym, 0))

    def get_open_orders(self, symbol: str, strategy: str) -> list[OpenOrderView]:
        sym = symbol.strip().upper()
        out: list[OpenOrderView] = []
        for broker_oid, rec in self.adapter._working_orders.items():
            # Exclude adapter-internal STOP_LIMIT disaster stops so StrategyCore runs normal exits
            if rec.get("orderType") == "STOP_LIMIT":
                continue
            if str(rec.get("symbol", "")).upper() != sym:
                continue
            if rec.get("strategy") and rec.get("strategy") != strategy:
                continue
            client_oid = self._broker_to_client.get(broker_oid, broker_oid)
            filled = self.adapter._order_filled_qty.get(broker_oid, 0)
            leaves = max(0, int(rec.get("quantity") or 0) - filled)
            out.append(
                OpenOrderView(
                    order_id=client_oid,
                    side=rec["side"],
                    leaves_qty=leaves,
                    limit_price_ticks=price_to_ticks(float(rec["limit_price"])),
                    is_pending_cancel=(str(rec.get("status", "")).upper() == "PENDING_CANCEL"),
                    is_inflight=False,
                )
            )
        return out

    def get_account_metrics(self, symbol: str, quote: QuoteSnapshot) -> AccountMetrics:
        # Cached local state only — zero REST calls on hot path
        equity = (
            float(self.adapter._last_equity)
            if self.adapter._last_equity is not None
            else float(self.adapter.risk_guard.start_of_day_equity)
        )
        open_reserves = sum(
            max(0, int(rec.get("quantity") or 0) - self.adapter._order_filled_qty.get(oid, 0))
            * float(rec.get("limit_price") or 0.0)
            for oid, rec in self.adapter._working_orders.items()
            if rec.get("side") == "BUY"
        )
        return AccountMetrics(
            current_equity=equity,
            open_long_market_value=float(self.adapter._last_open_long_mv),
            open_buy_reserves=float(open_reserves),
        )
