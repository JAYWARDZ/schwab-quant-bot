"""Dual-mode risk guard, per-symbol exclusivity lock, RTH gate, and circuit breakers."""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, time, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from schwab_bot.config import AccountMode, BotConfig, TradingStage, commission_for_venue
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import InsufficientSettledCashError, SettledCashLedger
from schwab_bot.engine.ticks import dollars_to_ticks
from schwab_bot.explainability.models import DecisionEventType
from schwab_bot.session import SessionMode, SessionPolicy

_ET_TZ = ZoneInfo("America/New_York")
_RTH_OPEN_ET = time(9, 30)
_EXTENDED_EARLY_CLOSE_CUTOFF_SEC = 16 * 3600 + 55 * 60  # 16:55 ET (5m before 17:00 ET half-day close)
_RATE_WINDOW = timedelta(seconds=60)


class ModeSwitchDeniedError(Exception):
    """Raised when switching account mode violates equity or margin prerequisites."""


class LiveStageLockedError(Exception):
    """Raised when live trading is attempted without double opt-in and paper graduation."""


class OrderIntent(BaseModel):
    """Pre-trade candidate order submitted to RiskGuard for entry approval."""

    order_id: str
    symbol: str
    strategy: str
    side: Literal["BUY", "SELL"]
    shares: int
    limit_price: float
    target_move_per_share: float
    quote: QuoteSnapshot
    now_utc: datetime


class RiskDecision(BaseModel):
    """Outcome of RiskGuard pre-trade evaluation."""

    allowed: bool
    event_type: DecisionEventType | None
    reason: str


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_et_time(hh_mm: str) -> time:
    hour_str, minute_str = hh_mm.strip().split(":", maxsplit=1)
    return time(int(hour_str), int(minute_str))


def _count_recent(history: list[datetime], now_utc: datetime) -> int:
    return sum(1 for ts in history if 0.0 <= (now_utc - ts).total_seconds() < 60.0)


def _record_timestamp(history: list[datetime], now_utc: datetime) -> None:
    history.append(now_utc)
    newest = max(history)
    cutoff = newest - _RATE_WINDOW
    history[:] = [ts for ts in history if ts > cutoff]


def _reject(event_type: DecisionEventType, reason: str) -> RiskDecision:
    return RiskDecision(allowed=False, event_type=event_type, reason=reason)


class RiskGuard:
    """Enforces session, price, loss, lock, rate, cost, PDT, and funding gates."""

    def __init__(
        self,
        config: BotConfig,
        ledger: SettledCashLedger,
        start_of_day_equity: float,
        max_orders_per_symbol_per_min: int = 5,
    ) -> None:
        if not math.isfinite(start_of_day_equity) or start_of_day_equity <= 0.0:
            raise ValueError("start_of_day_equity must be finite and positive")
        if max_orders_per_symbol_per_min < 1:
            raise ValueError("max_orders_per_symbol_per_min must be at least 1")
        self.config = config
        self.ledger = ledger
        self.start_of_day_equity = float(start_of_day_equity)
        self.max_orders_per_symbol_per_min = max_orders_per_symbol_per_min
        self._mode: AccountMode = config.mode
        self._eod_flat_time: time = _parse_et_time(config.eod_flat_et)
        self._session_policy: SessionPolicy = config.to_session_policy()
        self._lock = threading.RLock()
        self._symbol_locks: dict[str, str] = {}
        self._symbol_order_times: dict[str, list[datetime]] = defaultdict(list)
        self._global_order_times: list[datetime] = []

    @property
    def mode(self) -> AccountMode:
        """Return the currently active account settlement/turnover mode."""
        return self._mode

    def symbol_lock_owner(self, symbol: str) -> str | None:
        """Return the strategy currently holding the exclusive lock on ``symbol``, or None."""
        sym = symbol.strip().upper()
        with self._lock:
            return self._symbol_locks.get(sym)

    def acquire_symbol_lock(self, symbol: str, strategy: str) -> bool:
        """Acquire exclusive symbol ownership for ``strategy`` if unlocked or already owned."""
        sym = symbol.strip().upper()
        with self._lock:
            owner = self._symbol_locks.get(sym)
            if owner is not None and owner != strategy:
                return False
            self._symbol_locks[sym] = strategy
            return True

    def release_symbol_lock(self, symbol: str, strategy: str) -> None:
        """Release exclusive symbol ownership when held by ``strategy``."""
        sym = symbol.strip().upper()
        with self._lock:
            if self._symbol_locks.get(sym) == strategy:
                del self._symbol_locks[sym]

    def reset_daily_equity(self, equity: float) -> None:
        """Update start-of-day equity baseline when finite and strictly positive."""
        val = float(equity)
        if math.isfinite(val) and val > 0.0:
            with self._lock:
                self.start_of_day_equity = val

    def set_mode(
        self,
        new_mode: AccountMode,
        verified_equity: float,
        is_margin_approved: bool,
    ) -> None:
        """Switch active account mode after validating Option B PDT and margin prerequisites."""
        with self._lock:
            if new_mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
                if not is_margin_approved:
                    raise ModeSwitchDeniedError(
                        "Option B requires an approved Schwab Margin Account"
                    )
                if not math.isfinite(verified_equity) or verified_equity < self.config.pdt_unlock_floor:
                    raise ModeSwitchDeniedError(
                        f"Option B requires verified equity >= ${self.config.pdt_unlock_floor:,.2f} "
                        f"(got ${verified_equity:,.2f})"
                    )
            self._mode = new_mode
            self.config = self.config.model_copy(update={"mode": new_mode})

    def assert_live_stage_allowed(
        self,
        env: Mapping[str, str],
        paper_graduated: bool,
        require_paper_graduated: bool = True,
    ) -> None:
        """Verify Stage 3 live execution double opt-in and paper-trading graduation."""
        if self.config.stage != TradingStage.LIVE:
            raise LiveStageLockedError(
                f"Live stage requires TradingStage.LIVE (got {self.config.stage.value})"
            )
        if env.get("LIVE_TRADING_CONFIRMED", "").strip().lower() != "true":
            raise LiveStageLockedError(
                "Live stage locked: LIVE_TRADING_CONFIRMED must be set to 'true'"
            )
        if require_paper_graduated and not paper_graduated:
            raise LiveStageLockedError(
                "Live stage locked: 1-week paper trading graduation gate not passed"
            )

    def try_acquire_and_reserve_entry(
        self,
        intent: OrderIntent,
        current_equity: float,
        open_long_market_value: float,
        open_buy_reserves: float,
        reserve_cash: bool = True,
    ) -> RiskDecision:
        """Atomically evaluate entry, acquire symbol lock, and reserve T+1 cash under lock."""
        with self._lock:
            decision = self.evaluate_entry(
                intent=intent,
                current_equity=current_equity,
                open_long_market_value=open_long_market_value,
                open_buy_reserves=open_buy_reserves,
            )
            if not decision.allowed:
                return decision

            sym = intent.symbol.strip().upper()
            had_lock_before = self._symbol_locks.get(sym) == intent.strategy
            if not self.acquire_symbol_lock(sym, intent.strategy):
                return _reject(
                    DecisionEventType.SKIPPED_SYMBOL_LOCK,
                    f"symbol {sym} locked by strategy {self._symbol_locks.get(sym)!r}",
                )

            if reserve_cash and self._mode == AccountMode.OPTION_A_CASH_T1:
                now_utc = _ensure_utc(intent.now_utc)
                et_date = now_utc.astimezone(_ET_TZ).date()
                commission = commission_for_venue(intent.quote.venue)
                try:
                    self.ledger.reserve_buy(
                        order_id=intent.order_id,
                        notional=intent.shares * intent.limit_price,
                        commission=commission,
                        as_of=et_date,
                    )
                except InsufficientSettledCashError as exc:
                    if not had_lock_before:
                        self.release_symbol_lock(sym, intent.strategy)
                    return _reject(DecisionEventType.SKIPPED_T1_CASH, str(exc))
                except Exception:
                    if not had_lock_before:
                        self.release_symbol_lock(sym, intent.strategy)
                    raise
            return decision

    def evaluate_entry(
        self,
        intent: OrderIntent,
        current_equity: float,
        open_long_market_value: float,
        open_buy_reserves: float,
    ) -> RiskDecision:
        """Evaluate a candidate BUY entry through all ordered risk and funding gates."""
        with self._lock:
            if intent.side != "BUY":
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"evaluate_entry only gates BUY intents (got {intent.side})",
                )

            if not all(
                math.isfinite(val)
                for val in (
                    intent.limit_price,
                    current_equity,
                    open_long_market_value,
                    open_buy_reserves,
                )
            ):
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    "non-finite numeric input in order intent or account metrics",
                )

            now_utc = _ensure_utc(intent.now_utc)
            et_dt = now_utc.astimezone(_ET_TZ)
            is_trading_day = self.ledger.calendar.is_trading_day(et_dt.date())
            et_time = et_dt.time()
            et_sec = et_dt.hour * 3600 + et_dt.minute * 60 + et_dt.second
            if self._session_policy.mode == SessionMode.REGULAR_ONLY:
                if not is_trading_day:
                    return _reject(
                        DecisionEventType.SKIPPED_RISK_LIMIT,
                        f"outside RTH trading day ({et_dt.date().isoformat()})",
                    )
                rth_open_sec = _RTH_OPEN_ET.hour * 3600 + _RTH_OPEN_ET.minute * 60
                eod_flat_sec = (
                    self._eod_flat_time.hour * 3600
                    + self._eod_flat_time.minute * 60
                    + self._eod_flat_time.second
                )
                cal_cutoff_sec = self.ledger.calendar.market_close_seconds_et(et_dt.date()) - 300
                effective_cutoff_sec = min(eod_flat_sec, cal_cutoff_sec)
                if not (rth_open_sec <= et_sec < effective_cutoff_sec):
                    cutoff_h, rem = divmod(effective_cutoff_sec, 3600)
                    cutoff_m = rem // 60
                    return _reject(
                        DecisionEventType.SKIPPED_RISK_LIMIT,
                        f"outside RTH entry window ({et_time.strftime('%H:%M')} ET; "
                        f"allowed 09:30-{cutoff_h:02d}:{cutoff_m:02d} ET)",
                    )
            else:
                if (
                    self._session_policy.mode == SessionMode.EXTENDED_HOURS
                    and self.ledger.calendar.is_early_close(et_dt.date())
                    and et_sec >= _EXTENDED_EARLY_CLOSE_CUTOFF_SEC
                ):
                    return _reject(
                        DecisionEventType.SKIPPED_RISK_LIMIT,
                        f"outside EXTENDED_HOURS early-close entry window ({et_time.strftime('%H:%M')} ET; "
                        "half-day cutoff 16:55 ET)",
                    )
                if not self._session_policy.is_entry_allowed(
                    et_sec=et_sec,
                    et_weekday=et_dt.weekday(),
                    is_trading_day=is_trading_day,
                ):
                    return _reject(
                        DecisionEventType.SKIPPED_RISK_LIMIT,
                        f"outside {self._session_policy.mode.value} entry window "
                        f"({et_time.strftime('%H:%M')} ET)",
                    )

            if intent.limit_price <= 0.0 or intent.limit_price >= self.config.max_price:
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"limit price ${intent.limit_price:.2f} violates "
                    f"(0, ${self.config.max_price:.2f}) ceiling",
                )

            if (
                self._mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X
                and current_equity < self.config.pdt_hard_floor
            ):
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"Option B PDT protection block: equity ${current_equity:,.2f} "
                    f"dropped below ${self.config.pdt_hard_floor:,.2f} hard floor",
                )

            drawdown_pct = (self.start_of_day_equity - current_equity) / self.start_of_day_equity
            if drawdown_pct >= self.config.daily_max_loss_pct:
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"daily loss breaker tripped (-{drawdown_pct * 100:.2f}% >= "
                    f"-{self.config.daily_max_loss_pct * 100:.2f}%)",
                )

            sym = intent.symbol.strip().upper()
            owner = self._symbol_locks.get(sym)
            if owner is not None and owner != intent.strategy:
                return _reject(
                    DecisionEventType.SKIPPED_SYMBOL_LOCK,
                    f"symbol {sym} locked by strategy {owner!r}",
                )

            sym_history = self._symbol_order_times[sym]
            if _count_recent(sym_history, now_utc) >= self.max_orders_per_symbol_per_min:
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"runaway order cap reached for {sym} "
                    f"({self.max_orders_per_symbol_per_min}/min)",
                )
            if _count_recent(self._global_order_times, now_utc) >= self.config.schwab_max_req_per_min:
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"global order rate cap reached ({self.config.schwab_max_req_per_min}/min)",
                )

            cost_decision = evaluate_cost_gate(
                quote=intent.quote,
                shares=intent.shares,
                target_move_per_share=intent.target_move_per_share,
                now_utc=now_utc,
                config=self.config,
            )
            if not cost_decision.passed:
                return _reject(DecisionEventType.SKIPPED_COST_GATE, cost_decision.reason)

            notional = intent.shares * intent.limit_price
            if self._mode == AccountMode.OPTION_A_CASH_T1:
                commission = commission_for_venue(intent.quote.venue)
                required = notional + commission
                available = self.ledger.available_settled_cash(et_dt.date())
                if dollars_to_ticks(available) < dollars_to_ticks(required):
                    return _reject(
                        DecisionEventType.SKIPPED_T1_CASH,
                        f"insufficient T+1 settled cash: need ${required:.2f}, "
                        f"available ${available:.2f}",
                    )
            else:
                max_exposure = current_equity * self.config.max_leverage
                projected_exposure = open_long_market_value + open_buy_reserves + notional
                if dollars_to_ticks(projected_exposure) > dollars_to_ticks(max_exposure):
                    return _reject(
                        DecisionEventType.SKIPPED_RISK_LIMIT,
                        f"Option B 1.0x equity cap exceeded: projected ${projected_exposure:,.2f} "
                        f"> cap ${max_exposure:,.2f}",
                    )

            _record_timestamp(sym_history, now_utc)
            _record_timestamp(self._global_order_times, now_utc)
            return RiskDecision(allowed=True, event_type=None, reason="ok")
