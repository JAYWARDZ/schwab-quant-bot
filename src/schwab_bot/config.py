"""Typed configuration and Schwab venue commission schedule."""

from __future__ import annotations

from enum import StrEnum
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from schwab_bot.session import SessionMode, SessionPolicy, parse_hhmm_to_sec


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
    daily_max_loss_pct: float = Field(default=0.02, gt=0.0, le=0.05)
    max_spread_pct: float = Field(default=0.015, gt=0.0, le=0.05)
    scanner_max_spread_pct: float = Field(default=0.005, gt=0.0, le=0.05)
    scanner_min_volume: int = Field(default=500_000, ge=0)
    scanner_min_prev_volume: int = Field(default=250_000, ge=0)
    scanner_min_daily_range_pct: float = Field(default=0.06, ge=0.0, le=5.0)
    min_reward_to_cost_ratio: float = Field(default=2.5, ge=1.0)
    max_quote_age_ms: int = Field(default=5000, ge=1, le=30_000)
    max_active_symbols: int = Field(default=50, ge=1)
    eod_flat_et: str = "15:55"
    max_exit_slippage_pct: float = Field(default=0.005, ge=0.0, le=0.05)
    disaster_stop_pct: float = Field(default=0.05, gt=0.0, le=0.15)
    schwab_max_req_per_min: int = Field(default=100, ge=1, le=120)
    session_mode: SessionMode = SessionMode.REGULAR_ONLY
    entry_start_et: str = "09:30"
    entry_end_et: str | None = None
    flatten_et: str | None = None
    weekend_flatten_et: str | None = None
    vwap_reset_et: str = "09:30"
    order_session: Literal["NORMAL", "AM", "PM", "SEAMLESS"] = "NORMAL"

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> BotConfig:
        if self.primary_min_price > self.max_price:
            raise ValueError("primary_min_price cannot exceed max_price")
        if self.pdt_unlock_floor < self.pdt_hard_floor:
            raise ValueError("pdt_unlock_floor cannot be below pdt_hard_floor")
        # Validate clock strings eagerly
        parse_hhmm_to_sec(self.eod_flat_et)
        parse_hhmm_to_sec(self.entry_start_et)
        if self.entry_end_et is not None:
            parse_hhmm_to_sec(self.entry_end_et)
        if self.flatten_et is not None:
            parse_hhmm_to_sec(self.flatten_et)
        if self.weekend_flatten_et is not None:
            parse_hhmm_to_sec(self.weekend_flatten_et)
        parse_hhmm_to_sec(self.vwap_reset_et)
        return self

    def to_session_policy(self) -> SessionPolicy:
        """Build a 1:1 Rust-portable integer-clock SessionPolicy from this BotConfig."""
        entry_start = parse_hhmm_to_sec(self.entry_start_et)
        if self.entry_end_et is not None:
            entry_end = parse_hhmm_to_sec(self.entry_end_et)
        elif self.session_mode == SessionMode.REGULAR_ONLY:
            entry_end = parse_hhmm_to_sec(self.eod_flat_et)
        elif self.session_mode == SessionMode.EXTENDED_HOURS:
            entry_end = parse_hhmm_to_sec("19:55")
        else:
            entry_end = entry_start  # full 24h cycle

        flatten_sec: int | None
        if self.flatten_et is not None:
            flatten_sec = parse_hhmm_to_sec(self.flatten_et)
        elif self.session_mode in (SessionMode.REGULAR_ONLY, SessionMode.EXTENDED_HOURS):
            flatten_sec = parse_hhmm_to_sec(self.eod_flat_et)
        else:
            flatten_sec = None

        weekend_day: int | None = None
        weekend_sec: int | None = None
        if self.weekend_flatten_et is not None:
            weekend_day = 4  # Friday
            weekend_sec = parse_hhmm_to_sec(self.weekend_flatten_et)

        return SessionPolicy(
            mode=self.session_mode,
            entry_start_sec=entry_start,
            entry_end_sec=entry_end,
            flatten_sec=flatten_sec,
            weekend_flatten_weekday=weekend_day,
            weekend_flatten_sec=weekend_sec,
            vwap_reset_sec=parse_hhmm_to_sec(self.vwap_reset_et),
            order_session=self.order_session,
        )


def load_dotenv_file(
    env_path: Path | str = ".env",
    *,
    override: bool = False,
) -> dict[str, str]:
    """Load KEY=VALUE pairs from a local .env file into os.environ (pure stdlib).

    Existing environment variables are preserved unless ``override=True``.
    Returns a mapping of keys actually applied to ``os.environ``.
    """
    path = Path(env_path)
    if not path.is_file():
        return {}

    applied: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if not override and key in os.environ and os.environ[key] != "":
            continue
        os.environ[key] = val
        applied[key] = val
    return applied

