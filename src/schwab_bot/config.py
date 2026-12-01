"""Typed configuration and Schwab venue commission schedule."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class TradingStage(StrEnum):
    """Execution lifecycle stage."""

    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    LIVE = "LIVE"


class AccountMode(StrEnum):
    """Account settlement and turnover mode."""

    OPTION_A_CASH_T1 = "OPTION_A_CASH_T1"
    OPTION_B_HIGH_TURNOVER_1X = "OPTION_B_HIGH_TURNOVER_1X"


class VenueClass(StrEnum):
    """Execution venue classification for Schwab commission schedule."""

    NATIONAL_EXCHANGE = "NATIONAL_EXCHANGE"
    OTC = "OTC"
    UNKNOWN = "UNKNOWN"


_NATIONAL_EXCHANGES = frozenset(
    {
        "NASDAQ",
        "NYSE",
        "ARCA",
        "AMEX",
        "IEX",
        "BATS",
        "TXSE",
        "BZX",
        "BYX",
        "EDGX",
        "EDGA",
        "MEMX",
        "NYSE ARCA",
        "NYSE AMERICAN",
    }
)

_OTC_VENUES = frozenset({"OTC", "OTCQX", "OTCQB", "PINK", "OTCMKTS", "GREY"})

NATIONAL_EXCHANGE_COMMISSION = 0.0
OTC_COMMISSION = 6.95


def classify_venue(exchange: str | None) -> VenueClass:
    """Classify an exchange code into a Schwab fee-schedule venue class."""
    if not exchange or not exchange.strip():
        return VenueClass.UNKNOWN
    normalized = exchange.strip().upper()
    if normalized in _NATIONAL_EXCHANGES:
        return VenueClass.NATIONAL_EXCHANGE
    if normalized in _OTC_VENUES or normalized.startswith("OTC"):
        return VenueClass.OTC
    return VenueClass.UNKNOWN


def commission_for_venue(exchange: str | None) -> float:
    """Return Schwab per-trade equity commission in USD for the given venue."""
    if classify_venue(exchange) == VenueClass.NATIONAL_EXCHANGE:
        return NATIONAL_EXCHANGE_COMMISSION
    return OTC_COMMISSION


class BotConfig(BaseModel):
    """Validated runtime and risk configuration for the Schwab quant bot."""

    stage: TradingStage = TradingStage.BACKTEST
    mode: AccountMode = AccountMode.OPTION_A_CASH_T1
    max_price: float = Field(default=8.00, gt=0.0)
    primary_min_price: float = Field(default=6.00, ge=0.0)
    target_slots: int = Field(default=10, ge=1)
    min_slot_notional: float = Field(default=200.0, gt=0.0)
    pdt_unlock_floor: float = Field(default=25500.0, ge=25000.0)
    pdt_hard_floor: float = Field(default=25000.0, ge=25000.0)
    max_leverage: float = Field(default=1.0, gt=0.0, le=1.0)
    daily_max_loss_pct: float = Field(default=0.02, gt=0.0, le=1.0)
    max_spread_pct: float = Field(default=0.015, gt=0.0, le=1.0)
    min_reward_to_cost_ratio: float = Field(default=2.5, gt=0.0)
    max_quote_age_ms: int = Field(default=5000, ge=1)
    max_active_symbols: int = Field(default=50, ge=1)
    eod_flat_et: str = "15:55"
    max_exit_slippage_pct: float = Field(default=0.005, ge=0.0, le=1.0)
    schwab_max_req_per_min: int = Field(default=100, ge=1, le=120)

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> BotConfig:
        if self.primary_min_price > self.max_price:
            raise ValueError("primary_min_price cannot exceed max_price")
        if self.pdt_unlock_floor < self.pdt_hard_floor:
            raise ValueError("pdt_unlock_floor cannot be below pdt_hard_floor")
        return self
