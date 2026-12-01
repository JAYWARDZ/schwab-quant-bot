"""Dual-mode risk guard, per-symbol exclusivity lock, RTH gate, and circuit breakers."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, time, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from schwab_bot.config import AccountMode, BotConfig, TradingStage, commission_for_venue
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.explainability.models import DecisionEventType

_ET_TZ = ZoneInfo("America/New_York")
_RTH_OPEN_ET = time(9, 30)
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
        self._symbol_locks: dict[str, str] = {}
        self._symbol_order_times: dict[str, list[datetime]] = defaultdict(list)
        self._global_order_times: list[datetime] = []

    @property
    def mode(self) -> AccountMode:
        """Return the currently active account settlement/turnover mode."""
        return self._mode

    def acquire_symbol_lock(self, symbol: str, strategy: str) -> bool:
        """Acquire exclusive symbol ownership for ``strategy`` if unlocked or already owned."""
        sym = symbol.strip().upper()
        owner = self._symbol_locks.get(sym)
        if owner is not None and owner != strategy:
            return False
        self._symbol_locks[sym] = strategy
        return True

    def release_symbol_lock(self, symbol: str, strategy: str) -> None:
        """Release exclusive symbol ownership when held by ``strategy``."""
        sym = symbol.strip().upper()
        if self._symbol_locks.get(sym) == strategy:
            del self._symbol_locks[sym]

    def reset_daily_equity(self, equity: float) -> None:
        """Update start-of-day equity baseline when finite and strictly positive."""
        val = float(equity)
        if math.isfinite(val) and val > 0.0:
            self.start_of_day_equity = val

    def set_mode(
        self,
        new_mode: AccountMode,
        verified_equity: float,
        is_margin_approved: bool,
    ) -> None:
        """Switch active account mode after validating Option B PDT and margin prerequisites."""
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

    def evaluate_entry(
        self,
        intent: OrderIntent,
        current_equity: float,
        open_long_market_value: float,
        open_buy_reserves: float,
    ) -> RiskDecision:
        """Evaluate a candidate BUY entry through all ordered risk and funding gates."""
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
        if not self.ledger.calendar.is_trading_day(et_dt.date()):
            return _reject(
                DecisionEventType.SKIPPED_RISK_LIMIT,
                f"outside RTH trading day ({et_dt.date().isoformat()})",
            )
        et_time = et_dt.time()
        if not (_RTH_OPEN_ET <= et_time < self._eod_flat_time):
            return _reject(
                DecisionEventType.SKIPPED_RISK_LIMIT,
                f"outside RTH entry window ({et_time.strftime('%H:%M')} ET; "
                f"allowed 09:30-{self.config.eod_flat_et} ET)",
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
            if available + 1e-9 < required:
                return _reject(
                    DecisionEventType.SKIPPED_T1_CASH,
                    f"insufficient T+1 settled cash: need ${required:.2f}, "
                    f"available ${available:.2f}",
                )
        else:
            max_exposure = current_equity * self.config.max_leverage
            projected_exposure = open_long_market_value + open_buy_reserves + notional
            if projected_exposure > max_exposure + 1e-9:
                return _reject(
                    DecisionEventType.SKIPPED_RISK_LIMIT,
                    f"Option B 1.0x equity cap exceeded: projected ${projected_exposure:,.2f} "
                    f"> cap ${max_exposure:,.2f}",
                )

        _record_timestamp(sym_history, now_utc)
        _record_timestamp(self._global_order_times, now_utc)
        return RiskDecision(allowed=True, event_type=None, reason="ok")
