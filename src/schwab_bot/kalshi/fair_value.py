"""Black-Scholes digital-option fair-value quoter & live Traditional Financials shadow simulator.

1:1 Python twin of `rust/schwab_core/src/kalshi.rs` (`black_scholes_digital_prob`,
`black_scholes_digital_fair_ticks`, `implied_vol_digital`, `EwmaBasisAnchor`, and
`FairValueMarketMaker`).

Targets regulated traditional financial brackets on Kalshi by default:
- Equity Indices: S&P 500 (`KXINXU`, `KXINX`, `KXINXY`) via E-mini S&P Futures (`ES=F`) + `^GSPC`
- Tech Indices: Nasdaq-100 (`KXNASDAQ100U`, `KXNASDAQ100`) via E-mini Nasdaq Futures (`NQ=F`) + `^NDX`
- Commodities: WTI Crude (`KXWTI`) via `CL=F`
- G10 FX: EUR/USD (`KXEURUSD`), USD/JPY (`KXUSDJPY`) via `EURUSD=X`, `USDJPY=X`

Calibrates implied volatility (`EwmaImpliedVolAnchor`) AND futures-to-settlement-index basis
(`EwmaBasisAnchor`) so live underlying spot deltas move passive quotes immediately without
fighting static settlement-index basis. Zero sports betting, zero crypto by default.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS
from schwab_bot.kalshi.engine import (
    MAX_CONTRACT_TICKS,
    MIN_CONTRACT_TICKS,
    KalshiL2Book,
    MmQuoteAction,
)
from schwab_bot.kalshi.scanner import (
    DEFAULT_KALSHI_PUBLIC_BASE_URL,
    parse_rest_orderbook,
)
from schwab_bot.kalshi.shadow_sim import (
    KalshiShadowSimConfig,
    ShadowMmSimulator,
    extract_market_expiry_ms,
    fetch_public_trades_paginated,
    parse_public_trade,
    select_uncorrelated_tickers,
)
from schwab_bot.kalshi.tape_store import (
    KalshiTrainingCatalog,
    KalshiTrainingTapeWriter,
    TrainingSessionSummary,
)

SECONDS_PER_YEAR: float = 31_557_600.0
DEFAULT_YAHOO_CHART_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
DEFAULT_COINBASE_BASE_URL = "https://api.exchange.coinbase.com"

# Default Kalshi traditional financial series with numeric Black-Scholes strikes
DEFAULT_FV_FINANCIAL_SERIES: tuple[str, ...] = (
    "KXINXU",
    "KXINX",
    "KXNASDAQ100U",
    "KXNASDAQ100",
    "KXWTI",
    "KXEURUSD",
    "KXUSDJPY",
)


@dataclass(frozen=True)
class UnderlyingFeedSpec:
    """Maps a Kalshi financial series to its live traditional underlying feed and prior IV."""

    spot_symbol: str
    cash_reference_symbol: str | None
    initial_sigma: float
    spot_source: Literal["yahoo", "coinbase"] = "yahoo"


# Live 23h/day traditional futures & FX underlying mappings (zero API key required via Yahoo v8)
TRADITIONAL_SERIES_UNDERLYINGS: dict[str, UnderlyingFeedSpec] = {
    "KXINXU": UnderlyingFeedSpec("ES=F", "^GSPC", 0.16, "yahoo"),
    "KXINX": UnderlyingFeedSpec("ES=F", "^GSPC", 0.16, "yahoo"),
    "KXINXY": UnderlyingFeedSpec("ES=F", "^GSPC", 0.16, "yahoo"),
    "KXNASDAQ100U": UnderlyingFeedSpec("NQ=F", "^NDX", 0.22, "yahoo"),
    "KXNASDAQ100": UnderlyingFeedSpec("NQ=F", "^NDX", 0.22, "yahoo"),
    "KXWTI": UnderlyingFeedSpec("CL=F", None, 0.35, "yahoo"),
    "KXGOLD": UnderlyingFeedSpec("GC=F", None, 0.16, "yahoo"),
    "KXEURUSD": UnderlyingFeedSpec("EURUSD=X", None, 0.08, "yahoo"),
    "KXEURUSDW": UnderlyingFeedSpec("EURUSD=X", None, 0.08, "yahoo"),
    "KXUSDJPY": UnderlyingFeedSpec("USDJPY=X", None, 0.10, "yahoo"),
    "KXGBPUSD": UnderlyingFeedSpec("GBPUSD=X", None, 0.09, "yahoo"),
    "KXGBPUSD15M": UnderlyingFeedSpec("GBPUSD=X", None, 0.09, "yahoo"),
}


def resolve_underlying_spec(
    series_ticker: str,
    *,
    override_spot_product: str | None = None,
    override_initial_sigma: float | None = None,
) -> UnderlyingFeedSpec:
    """Resolve the underlying spot feed spec for a Kalshi series (traditional financials first)."""
    ser = series_ticker.strip().upper()
    base = TRADITIONAL_SERIES_UNDERLYINGS.get(ser)
    if base is not None:
        sym = override_spot_product.strip().upper() if override_spot_product else base.spot_symbol
        sigma = float(override_initial_sigma) if override_initial_sigma is not None else base.initial_sigma
        src: Literal["yahoo", "coinbase"] = "coinbase" if sym.endswith("-USD") else base.spot_source
        cash_ref = base.cash_reference_symbol if sym == base.spot_symbol else None
        return UnderlyingFeedSpec(sym, cash_ref, sigma, src)

    # Fallback only if caller explicitly passes a custom series + spot product
    sym = (override_spot_product or "ES=F").strip().upper()
    src = "coinbase" if sym.endswith("-USD") else "yahoo"
    sigma = float(override_initial_sigma) if override_initial_sigma is not None else 0.20
    return UnderlyingFeedSpec(sym, None, sigma, src)


@dataclass(frozen=True)
class StrikeSpec:
    """Kalshi digital-option strike definition parsed from `/markets` metadata."""

    kind: Literal["greater", "less", "between"]
    floor_strike: float | None = None
    cap_strike: float | None = None

    @classmethod
    def from_kalshi_market(cls, market: Mapping[str, Any]) -> StrikeSpec | None:
        st = str(market.get("strike_type") or "").strip().lower()
        raw_lo = market.get("floor_strike")
        raw_hi = market.get("cap_strike")
        lo = float(raw_lo) if raw_lo is not None else None
        hi = float(raw_hi) if raw_hi is not None else None

        if st in ("greater", "greater_or_equal") and lo is not None and lo > 0:
            return cls(kind="greater", floor_strike=lo)
        if st in ("less", "less_or_equal") and hi is not None and hi > 0:
            return cls(kind="less", cap_strike=hi)
        if st == "between" and lo is not None and hi is not None and 0 < lo < hi:
            return cls(kind="between", floor_strike=lo, cap_strike=hi)
        return None


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) matching Rust `norm_cdf` to < 1.5e-7."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _digital_above_prob(spot: float, strike: float, sigma: float, t_years: float, rate: float) -> float:
    if spot <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 0.0:
        return 1.0 if spot >= strike else 0.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    if vol_sqrt_t <= 1e-12:
        return 1.0 if spot >= strike else 0.0
    d2 = (math.log(spot / strike) + (rate - 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    return max(0.0, min(1.0, norm_cdf(d2)))


def black_scholes_digital_prob(
    spot: float,
    strike: StrikeSpec,
    sigma: float,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> float:
    """Black-Scholes cash-or-nothing digital option probability N(d2) (1:1 with Rust)."""
    t_years = max(0.0, float(seconds_to_expiry) / SECONDS_PER_YEAR)
    if strike.kind == "greater" and strike.floor_strike is not None:
        return _digital_above_prob(spot, strike.floor_strike, sigma, t_years, rate)
    if strike.kind == "less" and strike.cap_strike is not None:
        return max(0.0, min(1.0, 1.0 - _digital_above_prob(spot, strike.cap_strike, sigma, t_years, rate)))
    if strike.kind == "between" and strike.floor_strike is not None and strike.cap_strike is not None:
        if strike.cap_strike <= strike.floor_strike:
            return 0.0
        p_lo = _digital_above_prob(spot, strike.floor_strike, sigma, t_years, rate)
        p_hi = _digital_above_prob(spot, strike.cap_strike, sigma, t_years, rate)
        return max(0.0, min(1.0, p_lo - p_hi))
    return 0.0


def black_scholes_digital_fair_ticks(
    spot: float,
    strike: StrikeSpec,
    sigma: float,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> int:
    """Black-Scholes digital fair value snapped to 10,000-tick grid (1:1 with Rust)."""
    prob = black_scholes_digital_prob(spot, strike, sigma, seconds_to_expiry, rate)
    raw = int(round(prob * DOLLAR_TICKS))
    return max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, raw))


def implied_vol_digital(
    market_prob: float,
    spot: float,
    strike: StrikeSpec,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> float | None:
    """Invert single-strike digital market probability to annualized implied vol via bisection."""
    if not (0.02 <= market_prob <= 0.98) or spot <= 0.0 or seconds_to_expiry <= 1.0:
        return None
    if strike.kind == "greater" and strike.floor_strike is not None:
        k = strike.floor_strike
    elif strike.kind == "less" and strike.cap_strike is not None:
        k = strike.cap_strike
    else:
        return None
    if abs(math.log(spot / k)) < 1e-4:
        return None

    lo, hi = 0.03, 3.00
    f_lo = black_scholes_digital_prob(spot, strike, lo, seconds_to_expiry, rate) - market_prob
    f_hi = black_scholes_digital_prob(spot, strike, hi, seconds_to_expiry, rate) - market_prob
    if f_lo * f_hi > 0.0:
        return None
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        f_mid = black_scholes_digital_prob(spot, strike, mid, seconds_to_expiry, rate) - market_prob
        if abs(f_mid) < 1e-6:
            return mid
        if f_lo * f_mid <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


class EwmaImpliedVolAnchor:
    """Slowly adapts annualized sigma to live Kalshi market mid while tracking fast spot moves."""

    def __init__(
        self,
        initial_sigma: float = 0.20,
        *,
        alpha: float = 0.08,
        min_sigma: float = 0.04,
        max_sigma: float = 2.25,
    ) -> None:
        self.sigma = float(initial_sigma)
        self.alpha = float(alpha)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.updates = 0

    def update(
        self,
        *,
        market_mid_ticks: int,
        spot: float,
        strike: StrikeSpec,
        seconds_to_expiry: float,
        rate: float = 0.0,
    ) -> float:
        iv = implied_vol_digital(
            market_prob=market_mid_ticks / DOLLAR_TICKS,
            spot=spot,
            strike=strike,
            seconds_to_expiry=seconds_to_expiry,
            rate=rate,
        )
        if iv is not None:
            clamped = max(self.min_sigma, min(self.max_sigma, iv))
            if self.updates == 0:
                self.sigma = clamped
            else:
                self.sigma = (1.0 - self.alpha) * self.sigma + self.alpha * clamped
            self.updates += 1
        return self.sigma


class EwmaBasisAnchor:
    """1:1 Python twin of Rust `EwmaBasisAnchor`.

    Tracks the slow EWMA tick offset between Kalshi's settlement-index mid and raw
    Black-Scholes `N(d2)` (e.g., E-mini futures carry or reference-index basis).
    Applying `adjusted_fv = raw_fv + bias_ticks` eliminates systematic directional
    quoting bias while passing 100% of instant spot moves straight through to quotes.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.15,
        max_abs_bias_ticks: int = 600,
    ) -> None:
        self.alpha = max(0.0, min(1.0, float(alpha)))
        self.max_abs_bias_ticks = max(0, int(max_abs_bias_ticks))
        self.bias_ticks: float = 0.0
        self.updates: int = 0

    def update(self, raw_fv_ticks: int, market_mid_ticks: int) -> float:
        """Update basis offset using a fresh Kalshi book mid and return current bias_ticks."""
        err = float(
            max(
                -self.max_abs_bias_ticks,
                min(self.max_abs_bias_ticks, int(market_mid_ticks) - int(raw_fv_ticks)),
            )
        )
        if self.updates == 0:
            self.bias_ticks = err
        else:
            self.bias_ticks = (1.0 - self.alpha) * self.bias_ticks + self.alpha * err
        self.updates += 1
        return self.bias_ticks

    def adjusted_fair_ticks(self, raw_fv_ticks: int) -> int:
        """Return basis-adjusted fair value clamped to Kalshi's valid contract tick grid."""
        adj = int(raw_fv_ticks) + int(round(self.bias_ticks))
        return max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, adj))


class CashRatioCalibrator:
    """Periodically re-calibrates futures-to-cash ratio (e.g., every 60s during RTH).

    Requires BOTH futures and cash timestamps to be fresh relative to wall-clock `now_epoch`
    before accepting a live ratio, avoids cross-day `cash_px / fut_prev` mismatches, clamps
    index ratios conservatively within `[0.97, 1.03]`, and retains the last valid ratio when
    markets are closed or unsynchronized.
    """

    def __init__(
        self,
        recalibrate_interval_sec: float = 60.0,
        live_skew_max_sec: int = 300,
        min_ratio: float = 0.97,
        max_ratio: float = 1.03,
    ) -> None:
        self.recalibrate_interval_sec = max(1.0, float(recalibrate_interval_sec))
        self.live_skew_max_sec = max(1, int(live_skew_max_sec))
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.ratio_by_sym: dict[str, float] = {}
        self.last_calibrated_monotonic: dict[str, float] = {}
        self.last_is_live: dict[str, bool] = {}

    def needs_recalibration(self, sym: str, now_monotonic: float) -> bool:
        """Return True on first run or once `recalibrate_interval_sec` has elapsed."""
        last = self.last_calibrated_monotonic.get(sym)
        if last is None:
            return True
        return (float(now_monotonic) - last) >= self.recalibrate_interval_sec

    def update(
        self,
        sym: str,
        *,
        fut_px: float | None,
        fut_prev: float | None,
        fut_ts: int | None,
        cash_px: float | None,
        cash_prev: float | None,
        cash_ts: int | None,
        now_monotonic: float,
        now_epoch: float | None = None,
    ) -> float:
        """Compute and store timestamp-aligned cash/futures ratio for `sym`."""
        now_ts = time.time() if now_epoch is None else float(now_epoch)
        cash_is_live = (
            cash_ts is not None
            and fut_ts is not None
            and abs(now_ts - float(fut_ts)) <= self.live_skew_max_sec
            and abs(now_ts - float(cash_ts)) <= self.live_skew_max_sec
            and abs(int(fut_ts) - int(cash_ts)) <= self.live_skew_max_sec
        )
        ratio: float | None = None
        if (
            cash_is_live
            and cash_px is not None
            and cash_px > 0.0
            and fut_px is not None
            and fut_px > 0.0
        ):
            ratio = cash_px / fut_px
        elif (
            sym not in self.ratio_by_sym
            and cash_prev is not None
            and cash_prev > 0.0
            and fut_prev is not None
            and fut_prev > 0.0
        ):
            # Initial closed-market seed from aligned prior closes only (never cross-day cash_px/fut_prev).
            # Once calibrated, retain the last valid ratio unchanged while markets are closed/unsynchronized.
            ratio = cash_prev / fut_prev

        if ratio is not None and math.isfinite(ratio) and ratio > 0.0:
            clamped = max(self.min_ratio, min(self.max_ratio, float(ratio)))
            self.ratio_by_sym[sym] = clamped
        self.last_calibrated_monotonic[sym] = float(now_monotonic)
        self.last_is_live[sym] = cash_is_live
        return self.ratio_by_sym.get(sym, 1.0)


@dataclass(frozen=True)
class FairValueMmConfig:
    """1:1 Python twin of Rust `FairValueMmConfig` with gamma-aware widening & quadratic skew."""

    half_edge_ticks: int = 150
    tick_step: int = 100
    quote_size: int = 2
    max_abs_inventory: int = 6
    skew_ticks_per_contract: int = 50
    max_fv_divergence_ticks: int = 1500
    gamma_widen_horizon_sec: float = 1800.0
    max_gamma_extra_edge_ticks: int = 150
    quadratic_skew_ticks: int = 15


class FairValueMarketMaker:
    """1:1 Python twin of Rust `FairValueMarketMaker` centered on Black-Scholes fair value."""

    def __init__(self, config: FairValueMmConfig | None = None) -> None:
        self.config = config or FairValueMmConfig()

    def effective_half_edge_ticks(self, seconds_to_expiry: float | None = None) -> int:
        """Widen passive half-edge linearly inside `gamma_widen_horizon_sec` of settlement."""
        base = max(0, int(self.config.half_edge_ticks))
        if (
            seconds_to_expiry is None
            or self.config.gamma_widen_horizon_sec <= 0.0
            or self.config.max_gamma_extra_edge_ticks <= 0
        ):
            return base
        sec = max(0.0, float(seconds_to_expiry))
        if sec >= self.config.gamma_widen_horizon_sec:
            return base
        frac = 1.0 - (sec / self.config.gamma_widen_horizon_sec)
        extra = int(round(frac * self.config.max_gamma_extra_edge_ticks))
        return base + max(0, extra)

    def effective_skew_ticks(self, net_yes_inventory: int) -> int:
        """Linear + quadratic inventory skew so quotes flatten aggressively near inventory caps."""
        inv = int(net_yes_inventory)
        linear = inv * int(self.config.skew_ticks_per_contract)
        quad_mag = abs(inv) * abs(inv) * max(0, int(self.config.quadratic_skew_ticks))
        quad = quad_mag if inv > 0 else (-quad_mag if inv < 0 else 0)
        return linear + quad

    def quote_around_fair_value(
        self,
        book: KalshiL2Book,
        fair_value_ticks: int,
        net_yes_inventory: int,
        seconds_to_expiry: float | None = None,
    ) -> MmQuoteAction:
        best_bid_pair = book.best_yes_bid()
        best_ask_pair = book.best_yes_ask()
        if best_bid_pair is None or best_ask_pair is None:
            return MmQuoteAction(action="CANCEL_ALL", reason="incomplete_two_sided_book")
        best_bid, _ = best_bid_pair
        best_ask, _ = best_ask_pair
        if best_ask <= best_bid:
            return MmQuoteAction(action="CANCEL_ALL", reason="crossed_or_locked_book")

        book_mid = (best_bid + best_ask) // 2
        if abs(fair_value_ticks - book_mid) > self.config.max_fv_divergence_ticks:
            return MmQuoteAction(
                action="CANCEL_ALL",
                reason=f"fv_divergence_guard (fv={fair_value_ticks} vs mid={book_mid})",
            )

        step = max(1, self.config.tick_step)
        half_edge = self.effective_half_edge_ticks(seconds_to_expiry)
        skew = self.effective_skew_ticks(net_yes_inventory)
        reservation = fair_value_ticks - skew

        target_yes_bid = min(best_ask - step, reservation - half_edge)
        snapped_yes_bid = max(
            MIN_CONTRACT_TICKS,
            min(max(MIN_CONTRACT_TICKS, best_ask - step), (target_yes_bid // step) * step),
        )

        target_yes_ask = max(best_bid + step, reservation + half_edge)
        snapped_yes_ask = min(
            MAX_CONTRACT_TICKS,
            max(
                min(MAX_CONTRACT_TICKS, best_bid + step),
                ((target_yes_ask + step - 1) // step) * step,
            ),
        )

        no_bid_ticks = max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, DOLLAR_TICKS - snapped_yes_ask))

        # Allow strictly passive inventory-flattening quotes up to reservation when holding opposite inventory
        can_buy_yes = (
            net_yes_inventory < self.config.max_abs_inventory
            and snapped_yes_bid < best_ask
            and (
                snapped_yes_bid < fair_value_ticks
                or (net_yes_inventory < 0 and snapped_yes_bid <= reservation)
            )
        )
        yes_ask_from_no = DOLLAR_TICKS - no_bid_ticks
        can_buy_no = (
            net_yes_inventory > -self.config.max_abs_inventory
            and yes_ask_from_no > best_bid
            and (
                yes_ask_from_no > fair_value_ticks
                or (net_yes_inventory > 0 and yes_ask_from_no >= reservation)
            )
            and (not can_buy_yes or (snapped_yes_bid + no_bid_ticks) < DOLLAR_TICKS)
        )
        if not can_buy_yes and not can_buy_no:
            return MmQuoteAction(action="CANCEL_ALL", reason="fv_edge_or_inventory_guard")

        return MmQuoteAction(
            action="QUOTE",
            yes_bid_ticks=snapped_yes_bid if can_buy_yes else None,
            yes_qty=self.config.quote_size if can_buy_yes else 0,
            no_bid_ticks=no_bid_ticks if can_buy_no else None,
            no_qty=self.config.quote_size if can_buy_no else 0,
        )


@dataclass(frozen=True)
class KalshiFairValueBracket:
    """Resolved Kalshi traditional financial bracket ready for Black-Scholes quoting."""

    ticker: str
    series_ticker: str
    spot_product: str
    strike: StrikeSpec
    expiry_ms: int
    tick_step: int = 100
    cash_reference_symbol: str | None = None
    initial_sigma: float = 0.16
    spot_source: Literal["yahoo", "coinbase"] = "yahoo"


@dataclass(frozen=True)
class KalshiFvShadowConfig:
    """Configuration for live Traditional Financials Black-Scholes shadow simulation."""

    series: tuple[str, ...] = DEFAULT_FV_FINANCIAL_SERIES
    spot_product: str | None = None  # Auto-resolved per series (ES=F, NQ=F, CL=F, EURUSD=X, USDJPY=X)
    initial_sigma: float | None = None  # Auto-resolved per series when None
    half_edge_ticks: int = 150
    quote_size: int = 2
    max_abs_inventory: int = 6
    skew_ticks_per_contract: int = 50
    quadratic_skew_ticks: int = 15
    gamma_widen_horizon_sec: float = 1800.0
    max_gamma_extra_edge_ticks: int = 150
    basis_ewma_alpha: float = 0.15
    max_abs_basis_ticks: int = 600
    quote_latency_ms: int = 100
    min_seconds_to_expiry: int = 300
    max_tickers_per_event: int = 1
    max_tickers: int = 3
    duration_sec: float = 120.0
    poll_interval_sec: float = 1.0
    spot_poll_interval_sec: float = 0.5
    cash_ratio_recalibrate_interval_sec: float = 60.0
    record_tape: bool = True
    session_window: str = "ad_hoc"


@dataclass
class KalshiFvShadowReport:
    """Persisted summary of a live Black-Scholes Fair-Value shadow quoting run."""

    started_at_utc: str
    finished_at_utc: str
    spot_product: str
    spot_start_usd: float
    spot_end_usd: float
    tickers: list[str]
    calibrated_sigma_by_ticker: dict[str, float]
    last_fv_vs_mid_cents: dict[str, dict[str, float]]
    book_snapshots_processed: int
    public_trades_processed: int
    quote_decisions: int
    cancel_decisions: int
    expiry_cutoffs_triggered: int
    fills_count: int
    volume_contracts: int
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    net_pnl_0c_maker_usd: float
    fees_parabolic_maker_usd: float
    net_pnl_parabolic_maker_usd: float
    avg_markout_cents: float | None
    avg_decision_latency_us: float
    spot_by_symbol: dict[str, dict[str, float]] = field(default_factory=dict)
    basis_offset_cents_by_ticker: dict[str, float] = field(default_factory=dict)
    avg_markout_5s_cents: float | None = None
    avg_markout_15s_cents: float | None = None
    avg_markout_30s_cents: float | None = None
    session_window: str = "ad_hoc"
    tape_path: str | None = None
    tape_size_bytes: int = 0
    net_yes_inventory: dict[str, int] = field(default_factory=dict)
    fills: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


async def fetch_live_spot_quote(
    client: httpx.AsyncClient,
    symbol: str,
    *,
    source: Literal["yahoo", "coinbase"] = "yahoo",
    yahoo_base_url: str = DEFAULT_YAHOO_CHART_BASE_URL,
    coinbase_base_url: str = DEFAULT_COINBASE_BASE_URL,
) -> tuple[float | None, float | None, int | None]:
    """Return `(live_price, prev_close, market_time_sec)` from Yahoo Finance or Coinbase."""
    if source == "coinbase":
        resp = await client.get(f"{coinbase_base_url.rstrip('/')}/products/{symbol}/ticker")
        resp.raise_for_status()
        data = resp.json() or {}
        s_bid = float(data.get("bid") or data.get("price") or 0.0)
        s_ask = float(data.get("ask") or data.get("price") or 0.0)
        px = 0.5 * (s_bid + s_ask) if (s_bid > 0 and s_ask > 0) else float(data.get("price") or 0.0)
        return (px if px > 0.0 else None), None, int(time.time())

    resp = await client.get(
        f"{yahoo_base_url.rstrip('/')}/{symbol}",
        params={"interval": "1m", "range": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
    )
    resp.raise_for_status()
    chart = (resp.json() or {}).get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return None, None, None
    meta = results[0].get("meta") or {}
    raw_px = meta.get("regularMarketPrice") or meta.get("previousClose")
    raw_prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    raw_ts = meta.get("regularMarketTime")
    try:
        px = float(raw_px) if raw_px is not None else 0.0
    except (TypeError, ValueError):
        px = 0.0
    try:
        prev = float(raw_prev) if raw_prev is not None else None
    except (TypeError, ValueError):
        prev = None
    try:
        mkt_ts = int(raw_ts) if raw_ts is not None else None
    except (TypeError, ValueError):
        mkt_ts = None
    return (px if px > 0.0 else None), (prev if prev and prev > 0.0 else None), mkt_ts


async def fetch_live_spot_price(
    client: httpx.AsyncClient,
    symbol: str,
    *,
    source: Literal["yahoo", "coinbase"] = "yahoo",
    yahoo_base_url: str = DEFAULT_YAHOO_CHART_BASE_URL,
    coinbase_base_url: str = DEFAULT_COINBASE_BASE_URL,
) -> float | None:
    """Fetch latest live underlying spot/futures price from Yahoo Finance (traditional) or Coinbase."""
    px, _, _ = await fetch_live_spot_quote(
        client,
        symbol,
        source=source,
        yahoo_base_url=yahoo_base_url,
        coinbase_base_url=coinbase_base_url,
    )
    return px


def discover_live_financial_brackets(
    *,
    series: tuple[str, ...] = DEFAULT_FV_FINANCIAL_SERIES,
    spot_product: str | None = None,
    initial_sigma: float | None = None,
    max_tickers: int = 3,
    max_tickers_per_event: int = 1,
    min_seconds_to_expiry: int = 300,
    kalshi_base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    timeout_sec: float = 10.0,
) -> list[KalshiFairValueBracket]:
    """Discover liquid, near-ATM, uncorrelated Kalshi traditional financial brackets with numeric strikes."""
    now_ms = int(time.time() * 1000)
    min_exp_ms = max(60, int(min_seconds_to_expiry)) * 1000
    scored_items: list[tuple[float, str, str]] = []
    bracket_by_ticker: dict[str, KalshiFairValueBracket] = {}

    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for ser in series:
            ser_up = ser.strip().upper()
            spec = resolve_underlying_spec(
                ser_up,
                override_spot_product=spot_product,
                override_initial_sigma=initial_sigma,
            )
            try:
                resp = client.get(
                    f"{kalshi_base_url.rstrip('/')}/markets",
                    params={"series_ticker": ser_up, "status": "open", "limit": 200},
                )
                resp.raise_for_status()
                markets = list((resp.json() or {}).get("markets") or [])
            except Exception:
                continue

            for m in markets:
                strike = StrikeSpec.from_kalshi_market(m)
                exp_ms = extract_market_expiry_ms(m)
                if strike is None or exp_ms is None:
                    continue
                if (exp_ms - now_ms) < min_exp_ms:
                    continue
                try:
                    yb = float(m.get("yes_bid_dollars") or 0.0)
                    ya = float(m.get("yes_ask_dollars") or 0.0)
                    vol = float(m.get("volume_24h_fp") or m.get("volume_24h") or 0.0)
                except (TypeError, ValueError):
                    continue
                if not (0.08 <= yb < ya <= 0.92):
                    continue
                mid = 0.5 * (yb + ya)
                spread_c = (ya - yb) * 100.0
                if spread_c > 25.0:
                    continue
                tick_step = 100
                ranges = m.get("price_ranges")
                if isinstance(ranges, list) and ranges and isinstance(ranges[0], Mapping):
                    try:
                        step_d = float(ranges[0].get("step") or 0.01)
                        tick_step = max(1, int(round(step_d * DOLLAR_TICKS)))
                    except (TypeError, ValueError):
                        tick_step = 100

                ticker = str(m["ticker"]).strip()
                event_key = str(m.get("event_ticker") or ticker.rsplit("-", 1)[0])
                # Prefer high-volume near-ATM contracts with tight spreads
                score = math.log1p(max(0.0, vol)) * 12.0 - abs(mid - 0.50) * 60.0 - spread_c * 1.5
                scored_items.append((score, ticker, event_key))
                bracket_by_ticker[ticker] = KalshiFairValueBracket(
                    ticker=ticker,
                    series_ticker=ser_up,
                    spot_product=spec.spot_symbol,
                    strike=strike,
                    expiry_ms=exp_ms,
                    tick_step=tick_step,
                    cash_reference_symbol=spec.cash_reference_symbol,
                    initial_sigma=spec.initial_sigma,
                    spot_source=spec.spot_source,
                )

    chosen = select_uncorrelated_tickers(
        scored_items,
        max_tickers=max_tickers,
        max_tickers_per_event=max_tickers_per_event,
    )
    return [bracket_by_ticker[tk] for tk in chosen if tk in bracket_by_ticker]


# Backwards-compatible alias
discover_live_crypto_brackets = discover_live_financial_brackets


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_kalshi_fair_value_shadow_sim(
    *,
    data_dir: Path,
    config: KalshiFvShadowConfig | None = None,
    kalshi_base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    yahoo_base_url: str = DEFAULT_YAHOO_CHART_BASE_URL,
    coinbase_base_url: str = DEFAULT_COINBASE_BASE_URL,
) -> KalshiFvShadowReport:
    """Run live Traditional Financials Black-Scholes N(d2) + Basis-EWMA shadow quoting at $0 risk."""
    from schwab_bot.kalshi.paper_ledger import assert_kalshi_not_killed, sync_kalshi_paper_portfolio

    assert_kalshi_not_killed(Path(data_dir))
    cfg = config or KalshiFvShadowConfig()
    started_at = datetime.now(timezone.utc)

    brackets = discover_live_financial_brackets(
        series=cfg.series,
        spot_product=cfg.spot_product,
        initial_sigma=cfg.initial_sigma,
        max_tickers=cfg.max_tickers,
        max_tickers_per_event=cfg.max_tickers_per_event,
        min_seconds_to_expiry=cfg.min_seconds_to_expiry,
        kalshi_base_url=kalshi_base_url,
    )
    if not brackets:
        raise RuntimeError(
            f"No liquid near-ATM Kalshi financial brackets found for series={cfg.series} "
            f"with >={cfg.min_seconds_to_expiry}s to expiry."
        )

    tickers = [b.ticker for b in brackets]
    by_ticker = {b.ticker: b for b in brackets}
    fv_makers = {
        b.ticker: FairValueMarketMaker(
            FairValueMmConfig(
                half_edge_ticks=cfg.half_edge_ticks,
                tick_step=b.tick_step,
                quote_size=cfg.quote_size,
                max_abs_inventory=cfg.max_abs_inventory,
                skew_ticks_per_contract=cfg.skew_ticks_per_contract,
                gamma_widen_horizon_sec=cfg.gamma_widen_horizon_sec,
                max_gamma_extra_edge_ticks=cfg.max_gamma_extra_edge_ticks,
                quadratic_skew_ticks=cfg.quadratic_skew_ticks,
            )
        )
        for b in brackets
    }
    iv_anchors = {b.ticker: EwmaImpliedVolAnchor(initial_sigma=b.initial_sigma) for b in brackets}
    basis_anchors = {
        b.ticker: EwmaBasisAnchor(
            alpha=cfg.basis_ewma_alpha,
            max_abs_bias_ticks=cfg.max_abs_basis_ticks,
        )
        for b in brackets
    }

    sim = ShadowMmSimulator(
        tickers,
        KalshiShadowSimConfig(
            quote_size=cfg.quote_size,
            max_abs_inventory=cfg.max_abs_inventory,
            quote_latency_ms=cfg.quote_latency_ms,
            min_seconds_to_expiry=cfg.min_seconds_to_expiry,
            penny_improve_min_spread_ticks=0,
        ),
        expiry_ms_by_ticker={b.ticker: b.expiry_ms for b in brackets},
    )

    k_base = kalshi_base_url.rstrip("/")
    errors: list[str] = []
    spot_start_by_sym: dict[str, float] = {}
    spot_last_by_sym: dict[str, float] = {}
    cash_calibrator = CashRatioCalibrator(
        recalibrate_interval_sec=cfg.cash_ratio_recalibrate_interval_sec,
    )
    cash_ratio_by_sym: dict[str, float] = cash_calibrator.ratio_by_sym
    last_fv_vs_mid: dict[str, dict[str, float]] = {}

    unique_spot_specs: dict[str, tuple[Literal["yahoo", "coinbase"], str | None]] = {}
    for b in brackets:
        unique_spot_specs[b.spot_product] = (b.spot_source, b.cash_reference_symbol)

    def _effective_spot(b: KalshiFairValueBracket) -> float | None:
        raw = spot_last_by_sym.get(b.spot_product)
        if raw is None or raw <= 0.0:
            return None
        return raw * cash_ratio_by_sym.get(b.spot_product, 1.0)

    def _quote_ticker(
        t: str,
        now_ms: int,
        *,
        update_anchors: bool,
    ) -> None:
        bk = sim.books[t]
        br = by_ticker[t]
        spot = _effective_spot(br)
        if spot is None:
            return
        sec_left = (br.expiry_ms - now_ms) / 1000.0
        if sec_left <= cfg.min_seconds_to_expiry:
            sim.cancel_decisions += 1
            sim.expiry_cutoffs_triggered += 1
            sim._cancel_side(t, "yes")
            sim._cancel_side(t, "no")
            return

        bid = bk.best_yes_bid()
        ask = bk.best_yes_ask()
        if bid is None or ask is None:
            return
        mid_ticks = (bid[0] + ask[0]) // 2

        if update_anchors:
            sigma = iv_anchors[t].update(
                market_mid_ticks=mid_ticks,
                spot=spot,
                strike=br.strike,
                seconds_to_expiry=sec_left,
            )
            raw_fv_for_bias = black_scholes_digital_fair_ticks(spot, br.strike, sigma, sec_left, rate=0.0)
            basis_anchors[t].update(raw_fv_for_bias, mid_ticks)
        else:
            sigma = iv_anchors[t].sigma

        t0 = time.perf_counter_ns()
        raw_fv_ticks = black_scholes_digital_fair_ticks(spot, br.strike, sigma, sec_left, rate=0.0)
        fv_ticks = basis_anchors[t].adjusted_fair_ticks(raw_fv_ticks)
        act = fv_makers[t].quote_around_fair_value(
            bk,
            fair_value_ticks=fv_ticks,
            net_yes_inventory=sim.tracker.net_yes_inventory(t),
            seconds_to_expiry=sec_left,
        )
        sim.total_decision_ns += time.perf_counter_ns() - t0
        sim.decision_count += 1
        last_fv_vs_mid[t] = {
            "raw_fv_cents": round(raw_fv_ticks / PENNY_TICKS, 2),
            "fv_cents": round(fv_ticks / PENNY_TICKS, 2),
            "basis_cents": round(basis_anchors[t].bias_ticks / PENNY_TICKS, 2),
            "mid_cents": round(mid_ticks / PENNY_TICKS, 2),
            "edge_cents": round((fv_ticks - mid_ticks) / PENNY_TICKS, 2),
            "sigma": round(sigma, 4),
        }
        if act.action == "CANCEL_ALL":
            sim.cancel_decisions += 1
            sim._cancel_side(t, "yes")
            sim._cancel_side(t, "no")
        else:
            sim.quote_decisions += 1
            sim._reconcile_side(t, "yes", act.yes_bid_ticks, act.yes_qty, now_ms)
            sim._reconcile_side(t, "no", act.no_bid_ticks, act.no_qty, now_ms)

    min_ts_sec = int(time.time())
    deadline = time.monotonic() + max(5.0, float(cfg.duration_sec))
    stop_event = asyncio.Event()
    tape_writer: KalshiTrainingTapeWriter | None = (
        KalshiTrainingTapeWriter(
            data_dir=Path(data_dir),
            session_window=cfg.session_window,
            started_at=started_at,
        )
        if cfg.record_tape
        else None
    )
    if tape_writer is not None:
        tape_writer.write_event(
            "meta",
            {
                "started_at_utc": started_at.isoformat(),
                "session_window": cfg.session_window,
                "brackets": [
                    {
                        "ticker": b.ticker,
                        "series_ticker": b.series_ticker,
                        "spot_product": b.spot_product,
                        "cash_reference_symbol": b.cash_reference_symbol,
                        "expiry_ms": b.expiry_ms,
                        "tick_step": b.tick_step,
                        "strike": asdict(b.strike),
                    }
                    for b in brackets
                ],
            },
        )

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        # Initial spot + timestamp-aligned futures-to-cash ratio calibration
        async def _refresh_spots(*, calibrate_cash_ratio: bool = False) -> None:
            for sym, (src, cash_sym) in unique_spot_specs.items():
                try:
                    px, fut_prev, fut_ts = await fetch_live_spot_quote(
                        client,
                        sym,
                        source=src,
                        yahoo_base_url=yahoo_base_url,
                        coinbase_base_url=coinbase_base_url,
                    )
                    if px is not None and px > 0.0:
                        prev = spot_last_by_sym.get(sym)
                        if sym not in spot_start_by_sym:
                            spot_start_by_sym[sym] = px
                        spot_last_by_sym[sym] = px
                        now_mono = time.monotonic()
                        should_recal = bool(
                            cash_sym
                            and (
                                calibrate_cash_ratio
                                or cash_calibrator.needs_recalibration(sym, now_mono)
                            )
                        )
                        if should_recal and cash_sym:
                            cash_px, cash_prev, cash_ts = await fetch_live_spot_quote(
                                client,
                                cash_sym,
                                source="yahoo",
                                yahoo_base_url=yahoo_base_url,
                            )
                            # Periodically recalibrate (every cash_ratio_recalibrate_interval_sec, default 60s):
                            # uses live cash/futures ratio during RTH and prior-close ratio overnight.
                            cash_calibrator.update(
                                sym,
                                fut_px=px,
                                fut_prev=fut_prev,
                                fut_ts=fut_ts,
                                cash_px=cash_px,
                                cash_prev=cash_prev,
                                cash_ts=cash_ts,
                                now_monotonic=now_mono,
                                now_epoch=time.time(),
                            )
                        if tape_writer is not None:
                            tape_writer.write_event(
                                "spot",
                                {
                                    "ts_ms": int(time.time() * 1000),
                                    "symbol": sym,
                                    "price": px,
                                    "futures_to_index_factor": round(cash_ratio_by_sym.get(sym, 1.0), 6),
                                },
                            )
                        # Immediately re-quote resting books when spot ticks without mutating slow basis anchor
                        if prev is not None and abs(px - prev) > 0.0:
                            now_ms = int(time.time() * 1000)
                            for b in brackets:
                                if b.spot_product == sym and sim.book_snapshots_processed > 0:
                                    _quote_ticker(b.ticker, now_ms, update_anchors=False)
                except Exception as exc:
                    errors.append(f"spot({sym}): {exc}")

        await _refresh_spots(calibrate_cash_ratio=True)

        async def _spot_bg_loop() -> None:
            interval = max(0.2, float(cfg.spot_poll_interval_sec))
            while not stop_event.is_set() and time.monotonic() < deadline:
                t_s = time.monotonic()
                await _refresh_spots(calibrate_cash_ratio=False)
                wait_s = max(0.05, interval - (time.monotonic() - t_s))
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    pass

        spot_task = asyncio.create_task(_spot_bg_loop())
        try:
            while time.monotonic() < deadline:
                loop_start = time.monotonic()
                now_ms = int(time.time() * 1000)

                async def _fetch_one(t: str) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], str | None]:
                    try:
                        ob_r, raw_trades = await asyncio.gather(
                            client.get(f"{k_base}/markets/{t}/orderbook"),
                            fetch_public_trades_paginated(
                                client,
                                k_base,
                                t,
                                min_ts_sec=max(0, min_ts_sec - 2),
                                page_limit=200,
                                max_pages=5,
                            ),
                        )
                        ob_r.raise_for_status()
                        return t, ob_r.json() or {}, raw_trades, None
                    except Exception as exc:
                        return t, None, [], f"{t}: {exc}"

                results = await asyncio.gather(*(_fetch_one(t) for t in tickers))
                hit_429 = False
                for t, ob_json, raw_trades, err in results:
                    if err:
                        if "429" in err:
                            hit_429 = True
                        errors.append(err)
                        continue

                    # 1. Zero-lookahead: process trades chronologically; re-quote immediately on fill to avoid steamrolling
                    parsed_trades = [pt for pt in (parse_public_trade(r) for r in raw_trades) if pt is not None]
                    parsed_trades.sort(key=lambda x: x.ts_ms)
                    for pt in parsed_trades:
                        is_new_trade = pt.trade_id not in sim.seen_trade_ids
                        filled = sim.on_public_trade(pt, re_evaluate_on_fill=False)
                        if is_new_trade and tape_writer is not None:
                            tape_writer.write_event(
                                "trade",
                                {
                                    "ts_ms": pt.ts_ms,
                                    "ticker": pt.ticker,
                                    "trade_id": pt.trade_id,
                                    "yes_price_ticks": pt.yes_price_ticks,
                                    "count": pt.count,
                                    "taker_book_side": pt.taker_book_side,
                                },
                            )
                        if filled > 0:
                            _quote_ticker(t, pt.ts_ms, update_anchors=False)

                    # 2. Update L2 book, record mid snapshot for fixed-horizon markouts, update IV + basis anchors, and quote
                    if ob_json is None:
                        continue
                    bk = parse_rest_orderbook(t, ob_json)
                    sim.books[t] = bk
                    sim.book_snapshots_processed += 1
                    bid = bk.best_yes_bid()
                    ask = bk.best_yes_ask()
                    if bid is not None and ask is not None:
                        sim.tracker.record_mid_snapshot(t, now_ms, (bid[0] + ask[0]) // 2)
                    _quote_ticker(t, now_ms, update_anchors=True)
                    if tape_writer is not None:
                        snap_info = last_fv_vs_mid.get(t, {})
                        tape_writer.write_event(
                            "book",
                            {
                                "ts_ms": now_ms,
                                "ticker": t,
                                "best_yes_bid": list(bid) if bid is not None else None,
                                "best_yes_ask": list(ask) if ask is not None else None,
                                "yes_levels": sorted(bk.yes_bids.items(), reverse=True)[:5],
                                "no_levels": sorted(bk.no_bids.items(), reverse=True)[:5],
                                "fv": snap_info,
                            },
                        )

                if tape_writer is not None:
                    tape_writer.flush()

                min_ts_sec = int(time.time())
                elapsed = time.monotonic() - loop_start
                wait_s = max(float(cfg.poll_interval_sec), 1.5) if hit_429 else float(cfg.poll_interval_sec)
                sleep_for = max(0.05, wait_s - elapsed)
                if time.monotonic() + sleep_for < deadline:
                    await asyncio.sleep(sleep_for)
                else:
                    break
        finally:
            stop_event.set()
            spot_task.cancel()
            try:
                await spot_task
            except asyncio.CancelledError:
                pass
            tape_size_bytes = tape_writer.close() if tape_writer is not None else 0

    finished_at = datetime.now(timezone.utc)
    base_rep = sim.build_report(
        started_at=started_at,
        finished_at=finished_at,
        base_url=kalshi_base_url,
        mode="LIVE_PUBLIC_TAPE",
        tape_path=Path(data_dir) / "kalshi_fv_shadow_state.json",
        errors=errors,
    )
    primary_sym = brackets[0].spot_product
    spot_summary = {
        sym: {
            "start": round(spot_start_by_sym.get(sym, 0.0), 4),
            "end": round(spot_last_by_sym.get(sym, 0.0), 4),
            "futures_to_index_factor": round(cash_ratio_by_sym.get(sym, 1.0), 6),
        }
        for sym in unique_spot_specs
    }
    report = KalshiFvShadowReport(
        started_at_utc=started_at.isoformat(),
        finished_at_utc=finished_at.isoformat(),
        spot_product=primary_sym,
        spot_start_usd=round(spot_start_by_sym.get(primary_sym, 0.0), 4),
        spot_end_usd=round(spot_last_by_sym.get(primary_sym, 0.0), 4),
        tickers=tickers,
        calibrated_sigma_by_ticker={t: round(a.sigma, 4) for t, a in iv_anchors.items()},
        last_fv_vs_mid_cents=last_fv_vs_mid,
        book_snapshots_processed=base_rep.book_snapshots_processed,
        public_trades_processed=base_rep.public_trades_processed,
        quote_decisions=base_rep.quote_decisions,
        cancel_decisions=base_rep.cancel_decisions,
        expiry_cutoffs_triggered=base_rep.expiry_cutoffs_triggered,
        fills_count=base_rep.fills_count,
        volume_contracts=base_rep.volume_contracts,
        realized_pnl_usd=base_rep.realized_pnl_usd,
        unrealized_pnl_usd=base_rep.unrealized_pnl_usd,
        net_pnl_0c_maker_usd=base_rep.net_pnl_0c_maker_usd,
        fees_parabolic_maker_usd=base_rep.fees_parabolic_maker_usd,
        net_pnl_parabolic_maker_usd=base_rep.net_pnl_parabolic_maker_usd,
        avg_markout_cents=base_rep.avg_markout_cents,
        avg_markout_5s_cents=base_rep.avg_markout_5s_cents,
        avg_markout_15s_cents=base_rep.avg_markout_15s_cents,
        avg_markout_30s_cents=base_rep.avg_markout_30s_cents,
        avg_decision_latency_us=base_rep.avg_decision_latency_us,
        session_window=cfg.session_window,
        tape_path=str(tape_writer.path) if tape_writer is not None else None,
        tape_size_bytes=tape_size_bytes,
        spot_by_symbol=spot_summary,
        basis_offset_cents_by_ticker={t: round(a.bias_ticks / PENNY_TICKS, 2) for t, a in basis_anchors.items()},
        net_yes_inventory=base_rep.net_yes_inventory,
        fills=base_rep.fills,
        errors=errors[-20:],
    )
    _write_json(Path(data_dir) / "kalshi_fv_shadow_state.json", report.to_dict())
    if tape_writer is not None:
        catalog = KalshiTrainingCatalog(Path(data_dir) / "training_catalog.db")
        catalog.record_session(
            TrainingSessionSummary(
                session_id=tape_writer.session_id,
                trade_date=tape_writer.trade_date,
                session_window=tape_writer.session_window,
                strategy="kalshi_fv_shadow",
                started_at_utc=report.started_at_utc,
                finished_at_utc=report.finished_at_utc,
                tickers=list(report.tickers),
                spot_symbols=sorted(unique_spot_specs.keys()),
                book_snapshots=tape_writer.book_snapshots_written,
                spot_ticks=tape_writer.spot_ticks_written,
                public_trades=tape_writer.trades_written,
                fills_count=report.fills_count,
                volume_contracts=report.volume_contracts,
                net_pnl_0c_usd=report.net_pnl_0c_maker_usd,
                net_pnl_parabolic_usd=report.net_pnl_parabolic_maker_usd,
                avg_markout_5s_cents=report.avg_markout_5s_cents,
                avg_markout_15s_cents=report.avg_markout_15s_cents,
                avg_markout_30s_cents=report.avg_markout_30s_cents,
                file_path=str(tape_writer.path),
                file_size_bytes=tape_size_bytes,
            )
        )
        sync_kalshi_paper_portfolio(Path(data_dir))
    return report
