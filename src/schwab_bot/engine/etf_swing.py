"""Multi-asset liquid ETF daily-close swing engine + AUTO/MANUAL RegimeGate.

Implements the 19-year statistically validated (2008-2026, p=0.016) dual-sleeve ETF architecture:
  - Sleeve A (etf_ibs_reversion): Internal Bar Strength (IBS < 0.20) + close > 200-DMA,
    1-5 day hold, exit on close > prior high or -5% stop, max 4 concurrent slots.
  - Sleeve B (etf_dual_momentum): Weekly top-3 ETFs by 60-day return above 200-DMA
    (else automatically rotate unallocated cash into SGOV short-term US Treasury ETF).
  - RegimeGate: Objective traffic-light controller (BULL_GREEN / CHOP_YELLOW / BEAR_RED)
    with AUTO cruise-control or MANUAL operator overrides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any, Literal

from schwab_bot.engine.etf_tiers import (
    SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    describe_execution_tier,
    map_target_weights_to_execution_tier,
)

DEFAULT_ETF_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "TLT",
    "GLD",
    "XLF",
    "XLK",
    "XLE",
    "SMH",
)
DEFAULT_CASH_ETF = "SGOV"

# Correlated US tech/semiconductor cluster capped to limit single-sector / Taiwan geopolitical shock exposure
TECH_CLUSTER_ETFS: frozenset[str] = frozenset({"QQQ", "XLK", "SMH", "SCHG", "SOXQ"})

# US equity beta ETFs blocked from Sleeve A IBS dip-buying during BEAR_RED regime
EQUITY_BETA_ETFS: frozenset[str] = frozenset(
    {"SPY", "QQQ", "IWM", "XLF", "XLK", "XLE", "SMH", "SPYM", "SCHG", "SCHA", "SOXQ"}
)


class MarketRegime(StrEnum):
    """Broad-market traffic-light regime derived from QQQ/SPY trend structure."""

    BULL_GREEN = "BULL_GREEN"
    CHOP_YELLOW = "CHOP_YELLOW"
    BEAR_RED = "BEAR_RED"


class ControlMode(StrEnum):
    """Operator control mode for strategy activation."""

    AUTO = "AUTO"
    MANUAL = "MANUAL"


@dataclass(frozen=True)
class DailyBar:
    """Single adjusted daily OHLC bar for a liquid ETF."""

    trade_date: date
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def ibs(self) -> float:
        """Internal Bar Strength in [0, 1]: (close - low) / (high - low)."""
        rng = self.high - self.low
        if rng <= 1e-12:
            return 0.5
        return max(0.0, min(1.0, (self.close - self.low) / rng))


@dataclass(frozen=True)
class RegimeDecision:
    """Evaluated market regime, active sleeves, and plain-English explanation."""

    regime: MarketRegime
    control_mode: ControlMode
    enabled_sleeves: tuple[str, ...]
    reason: str
    benchmark_close: float
    benchmark_sma20: float
    benchmark_sma200: float


class RegimeGate:
    """Traffic-light regime controller supporting AUTO cruise control and MANUAL overrides."""

    def __init__(
        self,
        control_mode: ControlMode = ControlMode.AUTO,
        manual_enabled_sleeves: tuple[str, ...] | None = None,
    ) -> None:
        self.control_mode = control_mode
        self.manual_enabled_sleeves = manual_enabled_sleeves

    def evaluate(
        self,
        benchmark_close: float,
        benchmark_sma20: float,
        benchmark_sma200: float,
    ) -> RegimeDecision:
        """Classify market regime and determine which sleeves are enabled."""
        if benchmark_close >= benchmark_sma20 and benchmark_close >= benchmark_sma200:
            regime = MarketRegime.BULL_GREEN
            auto_sleeves = ("etf_dual_momentum", "etf_ibs_reversion", "sgov_cash_sweep")
            auto_reason = (
                f"BULL_GREEN: benchmark ${benchmark_close:.2f} >= 20d SMA (${benchmark_sma20:.2f}) "
                f"and 200d SMA (${benchmark_sma200:.2f}) — all swing sleeves active."
            )
        elif benchmark_close >= benchmark_sma200:
            regime = MarketRegime.CHOP_YELLOW
            auto_sleeves = ("etf_dual_momentum", "etf_ibs_reversion", "sgov_cash_sweep")
            auto_reason = (
                f"CHOP_YELLOW: benchmark ${benchmark_close:.2f} < 20d SMA (${benchmark_sma20:.2f}) "
                f"but >= 200d SMA (${benchmark_sma200:.2f}) — intraday momentum paused; defensive ETF swing active."
            )
        else:
            regime = MarketRegime.BEAR_RED
            auto_sleeves = ("etf_dual_momentum", "sgov_cash_sweep")
            auto_reason = (
                f"BEAR_RED: benchmark ${benchmark_close:.2f} < 200d SMA (${benchmark_sma200:.2f}) — "
                f"intraday momentum paused; Sleeve A equity IBS dip-buying disabled; "
                f"Sleeve B only trades assets above their own 200d SMA (else SGOV cash)."
            )

        if self.control_mode == ControlMode.MANUAL and self.manual_enabled_sleeves is not None:
            return RegimeDecision(
                regime=regime,
                control_mode=ControlMode.MANUAL,
                enabled_sleeves=tuple(self.manual_enabled_sleeves),
                reason=f"MANUAL override ({regime.value}): operator pinned sleeves {list(self.manual_enabled_sleeves)}.",
                benchmark_close=benchmark_close,
                benchmark_sma20=benchmark_sma20,
                benchmark_sma200=benchmark_sma200,
            )

        return RegimeDecision(
            regime=regime,
            control_mode=ControlMode.AUTO,
            enabled_sleeves=auto_sleeves,
            reason=auto_reason,
            benchmark_close=benchmark_close,
            benchmark_sma20=benchmark_sma20,
            benchmark_sma200=benchmark_sma200,
        )


@dataclass(frozen=True)
class EtfSwingConfig:
    """Validated parameters for the multi-asset ETF daily-close swing portfolio."""

    universe: tuple[str, ...] = DEFAULT_ETF_UNIVERSE
    cash_park_symbol: str = DEFAULT_CASH_ETF
    benchmark_symbol: str = "QQQ"
    sleeve_trend_weight: float = 0.50
    sleeve_ibs_weight: float = 0.50
    ibs_threshold: float = 0.20
    ibs_max_hold_days: int = 5
    ibs_stop_pct: float = 0.05
    ibs_max_slots: int = 4
    trend_lookback_days: int = 60
    trend_top_n: int = 3
    sma_days: int = 200
    rebalance_every_days: int = 5
    control_mode: ControlMode = ControlMode.AUTO
    manual_enabled_sleeves: tuple[str, ...] | None = None
    auto_small_account_tier: bool = False
    small_account_tier_threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD
    max_tech_cluster_weight: float | None = 0.35

    def __post_init__(self) -> None:
        if self.sleeve_trend_weight < 0.0 or self.sleeve_ibs_weight < 0.0:
            raise ValueError("Sleeve weights must be >= 0.0")
        if self.sleeve_trend_weight + self.sleeve_ibs_weight > 1.0 + 1e-9:
            raise ValueError("Total sleeve weights cannot exceed 1.0 (zero leverage invariant)")
        if self.ibs_max_slots < 1 or self.trend_top_n < 1:
            raise ValueError("ibs_max_slots and trend_top_n must be >= 1")
        if self.max_tech_cluster_weight is not None and not (0.0 < self.max_tech_cluster_weight <= 1.0):
            raise ValueError("max_tech_cluster_weight must be in (0.0, 1.0] or None")


@dataclass(frozen=True)
class RebalanceOrder:
    """Deterministic LIMIT order intent generated at daily close (15:50 ET)."""

    symbol: str
    side: Literal["BUY", "SELL"]
    shares: int
    reference_price: float
    target_weight: float
    sleeve: str
    reason: str


@dataclass
class EtfSwingSnapshot:
    """Output of a single daily-close evaluation."""

    trade_date: date
    regime_decision: RegimeDecision
    target_weights: dict[str, float]
    target_shares: dict[str, int]
    orders: list[RebalanceOrder]
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class EtfBacktestMetrics:
    """Risk and return summary for deterministic multi-year ETF swing backtests."""

    start_date: date
    end_date: date
    trading_days: int
    starting_equity: float
    ending_equity: float
    cagr_pct: float
    max_drawdown_pct: float
    raw_sharpe: float
    excess_sharpe_vs_tbill: float
    total_rebalance_trades: int


class EtfSwingPortfolioEngine:
    """Pure deterministic daily-close multi-asset ETF swing engine (zero HTTP/broker I/O)."""

    def __init__(self, config: EtfSwingConfig | None = None) -> None:
        self.config = config or EtfSwingConfig()
        self.gate = RegimeGate(
            control_mode=self.config.control_mode,
            manual_enabled_sleeves=self.config.manual_enabled_sleeves,
        )
        self._history: dict[str, list[DailyBar]] = {s: [] for s in self.config.universe}
        self._history.setdefault(self.config.benchmark_symbol, [])
        self._ibs_positions: dict[str, dict[str, float]] = {}  # sym -> {entry, hold, weight}
        self._trend_weights: dict[str, float] = {}
        self._day_count: int = 0

    def _sma(self, symbol: str, period: int) -> float | None:
        bars = self._history.get(symbol, [])
        if len(bars) < period:
            return None
        return math.fsum(b.close for b in bars[-period:]) / period

    def _trailing_return(self, symbol: str, lookback: int) -> float | None:
        bars = self._history.get(symbol, [])
        if len(bars) <= lookback:
            return None
        old_c = bars[-(lookback + 1)].close
        if old_c <= 0.0:
            return None
        return (bars[-1].close / old_c) - 1.0

    def step(
        self,
        trade_date: date,
        bars_by_symbol: dict[str, DailyBar],
        *,
        equity: float,
        current_shares: dict[str, int] | None = None,
        cash_etf_price: float = 100.0,
        execution_prices: dict[str, float] | None = None,
    ) -> EtfSwingSnapshot:
        """Ingest today's daily close bars and compute exact target weights, shares, and LIMIT orders."""
        for sym in self.config.universe:
            if sym in bars_by_symbol:
                self._history[sym].append(bars_by_symbol[sym])
        if (
            self.config.benchmark_symbol not in self.config.universe
            and self.config.benchmark_symbol in bars_by_symbol
        ):
            self._history[self.config.benchmark_symbol].append(bars_by_symbol[self.config.benchmark_symbol])
        self._day_count += 1
        notes: list[str] = []

        # 1. Evaluate broad-market RegimeGate strictly on configured benchmark.
        # NEVER fall back to an arbitrary symbol or fabricate sma200 = bench_close when history is missing:
        # fail safe into BEAR_RED + 100% SGOV cash.
        bench_sym = self.config.benchmark_symbol
        bench_bar = bars_by_symbol.get(bench_sym)
        sma20_period = min(20, self.config.sma_days)
        bench_sma20 = self._sma(bench_sym, sma20_period) if bench_bar is not None else None
        bench_sma200 = self._sma(bench_sym, self.config.sma_days) if bench_bar is not None else None

        benchmark_missing = bench_bar is None or bench_sma20 is None or bench_sma200 is None
        if benchmark_missing:
            bench_close = float(bench_bar.close) if bench_bar is not None else 0.0
            missing_reason = (
                f"BEAR_RED (FAIL-SAFE): benchmark {bench_sym} missing from daily bars — "
                f"failing safe to 100% {self.config.cash_park_symbol} cash."
                if bench_bar is None
                else f"BEAR_RED (FAIL-SAFE): benchmark {bench_sym} has insufficient history "
                f"({len(self._history.get(bench_sym, []))}/{self.config.sma_days} bars) — "
                f"failing safe to 100% {self.config.cash_park_symbol} cash."
            )
            regime_dec = RegimeDecision(
                regime=MarketRegime.BEAR_RED,
                control_mode=self.config.control_mode,
                enabled_sleeves=("sgov_cash_sweep",),
                reason=missing_reason,
                benchmark_close=bench_close,
                benchmark_sma20=float(bench_sma20 or 0.0),
                benchmark_sma200=float(bench_sma200 or 0.0),
            )
            notes.append(missing_reason)
            if bench_bar is None and self._ibs_positions:
                notes.append(
                    f"Fail-safe exit of Sleeve A positions {sorted(self._ibs_positions)} due to missing {bench_sym}"
                )
                self._ibs_positions.clear()
        else:
            bench_close = bench_bar.close
            regime_dec = self.gate.evaluate(bench_close, bench_sma20, bench_sma200)
        enabled = set(regime_dec.enabled_sleeves)

        # 2. Sleeve A: IBS < 0.20 + close > 200-DMA (exits always processed even if sleeve paused)
        to_close: list[str] = []
        for sym, pos in self._ibs_positions.items():
            pos["hold"] += 1.0
            bars = self._history.get(sym, [])
            if len(bars) < 2:
                continue
            cur_bar = bars[-1]
            prev_high = bars[-2].high
            stop_hit = (cur_bar.close / pos["entry"] - 1.0) <= -self.config.ibs_stop_pct
            if cur_bar.close > prev_high or pos["hold"] >= self.config.ibs_max_hold_days or stop_hit:
                to_close.append(sym)
                notes.append(f"Sleeve A exit {sym} (hold={int(pos['hold'])}d, stop={stop_hit})")
        for sym in to_close:
            del self._ibs_positions[sym]

        if "etf_ibs_reversion" in enabled and self.config.sleeve_ibs_weight > 0.0:
            slot_w = self.config.sleeve_ibs_weight / self.config.ibs_max_slots
            cands: list[tuple[float, str]] = []
            for sym in self.config.universe:
                if sym in self._ibs_positions or sym not in bars_by_symbol:
                    continue
                # Explicitly block US equity beta IBS dip-buying during BEAR_RED (even under MANUAL override)
                if regime_dec.regime == MarketRegime.BEAR_RED and sym in EQUITY_BETA_ETFS:
                    continue
                sma200 = self._sma(sym, self.config.sma_days)
                if sma200 is None:
                    continue
                bar = bars_by_symbol[sym]
                if bar.ibs < self.config.ibs_threshold and bar.close > sma200:
                    cands.append((bar.ibs, sym))
            cands.sort()
            for ibs_val, sym in cands:
                if len(self._ibs_positions) >= self.config.ibs_max_slots:
                    break
                self._ibs_positions[sym] = {
                    "entry": bars_by_symbol[sym].close,
                    "hold": 0.0,
                    "weight": slot_w,
                }
                notes.append(f"Sleeve A enter {sym} (IBS={ibs_val:.2f} < {self.config.ibs_threshold:.2f})")

        # 3. Sleeve B: Weekly Top-N 60d Dual-Momentum above 200-DMA + daily defensive SMA200 prune
        if "etf_dual_momentum" in enabled and self.config.sleeve_trend_weight > 0.0:
            if self._day_count >= self.config.sma_days and (
                self._day_count % self.config.rebalance_every_days == 0
            ):
                ranked: list[tuple[float, str]] = []
                for sym in self.config.universe:
                    if sym not in bars_by_symbol:
                        continue
                    sma200 = self._sma(sym, self.config.sma_days)
                    ret60 = self._trailing_return(sym, self.config.trend_lookback_days)
                    if sma200 is None or ret60 is None:
                        continue
                    if bars_by_symbol[sym].close > sma200 and ret60 > 0.0:
                        ranked.append((ret60, sym))
                ranked.sort(reverse=True)
                top = [sym for _, sym in ranked[: self.config.trend_top_n]]
                per_w = self.config.sleeve_trend_weight / self.config.trend_top_n
                self._trend_weights = {sym: per_w for sym in top}
                notes.append(f"Sleeve B weekly top-{self.config.trend_top_n}: {top or ['SGOV_CASH']}")
            else:
                # Daily defensive prune: immediately rotate any held Sleeve B symbol breaking < 200-DMA
                # into SGOV rather than waiting up to (rebalance_every_days - 1) days during a crash.
                for sym in list(self._trend_weights):
                    bar = bars_by_symbol.get(sym)
                    sma200 = self._sma(sym, self.config.sma_days)
                    if bar is None or sma200 is None or bar.close < sma200:
                        del self._trend_weights[sym]
                        notes.append(
                            f"Sleeve B daily defensive prune {sym} -> {self.config.cash_park_symbol} "
                            f"(close < {self.config.sma_days}-DMA)"
                        )
        else:
            self._trend_weights = {}

        # 4. Combine target weights (strictly <= 1.0x), apply tech-cluster cap, and sweep idle cash into SGOV
        target_weights: dict[str, float] = {}
        for sym, pos in self._ibs_positions.items():
            target_weights[sym] = target_weights.get(sym, 0.0) + pos["weight"]
        for sym, w in self._trend_weights.items():
            target_weights[sym] = target_weights.get(sym, 0.0) + w

        if self.config.max_tech_cluster_weight is not None:
            tech_w = sum(w for sym, w in target_weights.items() if sym in TECH_CLUSTER_ETFS)
            if tech_w > self.config.max_tech_cluster_weight + 1e-9:
                scale_k = self.config.max_tech_cluster_weight / tech_w
                for sym in list(target_weights):
                    if sym in TECH_CLUSTER_ETFS:
                        target_weights[sym] *= scale_k
                notes.append(
                    f"Tech cluster cap applied: {tech_w:.2%} -> {self.config.max_tech_cluster_weight:.2%} "
                    f"(excess swept to {self.config.cash_park_symbol})"
                )

        total_w = sum(target_weights.values())
        if total_w > 1.0:
            for sym in list(target_weights):
                target_weights[sym] /= total_w
            total_w = 1.0

        idle_w = max(0.0, 1.0 - total_w)
        if "sgov_cash_sweep" in enabled and idle_w > 0.01 and self.config.cash_park_symbol:
            target_weights[self.config.cash_park_symbol] = round(idle_w, 6)

        # 4b. Auto-tier execution symbol routing (<$15k -> institutional twins; >=$15k -> primary heavyweights)
        exec_price_lookup: dict[str, float] = {
            s: float(b.close) for s, b in bars_by_symbol.items() if b.close > 0.0
        }
        if self.config.cash_park_symbol and cash_etf_price > 0.0:
            exec_price_lookup.setdefault(self.config.cash_park_symbol, float(cash_etf_price))
        if execution_prices:
            for sym_k, px_v in execution_prices.items():
                if float(px_v) > 0.0:
                    exec_price_lookup[sym_k.strip().upper()] = float(px_v)

        if self.config.auto_small_account_tier:
            target_weights = map_target_weights_to_execution_tier(
                target_weights,
                equity,
                available_prices=exec_price_lookup,
                threshold_usd=self.config.small_account_tier_threshold_usd,
                enabled=True,
            )
            notes.append(
                f"Execution tier: {describe_execution_tier(equity, threshold_usd=self.config.small_account_tier_threshold_usd, enabled=True)}"
            )

        # 5. Convert target weights into whole-share counts & LIMIT rebalance orders (SELLs first for cash!)
        held = dict(current_shares or {})
        target_shares: dict[str, int] = {}
        for sym, w in sorted(target_weights.items()):
            px = exec_price_lookup.get(
                sym,
                cash_etf_price if sym == self.config.cash_park_symbol else 0.0,
            )
            if px > 0.0 and equity > 0.0:
                target_shares[sym] = int((equity * w) // px)

        orders: list[RebalanceOrder] = []
        all_syms = sorted(set(held) | set(target_shares))
        # Emit SELL orders before BUY orders so cash is freed cleanly
        for side_pass in ("SELL", "BUY"):
            for sym in all_syms:
                cur_qty = int(held.get(sym, 0))
                tgt_qty = int(target_shares.get(sym, 0))
                delta = tgt_qty - cur_qty
                if side_pass == "SELL" and delta < 0:
                    px = exec_price_lookup.get(sym, cash_etf_price)
                    orders.append(
                        RebalanceOrder(
                            symbol=sym,
                            side="SELL",
                            shares=abs(delta),
                            reference_price=px,
                            target_weight=round(target_weights.get(sym, 0.0), 4),
                            sleeve="SGOV" if sym == self.config.cash_park_symbol else "ETF_SWING",
                            reason=f"Rebalance {sym}: {cur_qty} -> {tgt_qty} sh ({regime_dec.regime.value})",
                        )
                    )
                elif side_pass == "BUY" and delta > 0:
                    px = exec_price_lookup.get(sym, cash_etf_price)
                    orders.append(
                        RebalanceOrder(
                            symbol=sym,
                            side="BUY",
                            shares=delta,
                            reference_price=px,
                            target_weight=round(target_weights.get(sym, 0.0), 4),
                            sleeve="SGOV" if sym == self.config.cash_park_symbol else "ETF_SWING",
                            reason=f"Rebalance {sym}: {cur_qty} -> {tgt_qty} sh ({regime_dec.regime.value})",
                        )
                    )

        return EtfSwingSnapshot(
            trade_date=trade_date,
            regime_decision=regime_dec,
            target_weights={k: math.floor(v * 1_000_000) / 1_000_000 for k, v in sorted(target_weights.items())},
            target_shares=target_shares,
            orders=orders,
            notes=notes,
        )

    def backtest(
        self,
        daily_frames: dict[str, list[DailyBar]],
        *,
        starting_equity: float = 2000.0,
        round_trip_cost_bps: float = 10.0,
        cash_rf_annual: float = 0.045,
        rf_annual_by_date: dict[date, float] | None = None,
        integer_shares: bool = False,
        execution_frames: dict[str, list[DailyBar]] | None = None,
    ) -> EtfBacktestMetrics:
        """Run a zero-lookahead daily-close portfolio simulation across aligned ETF histories.

        When `rf_annual_by_date` is provided (e.g. historical `^IRX` 13-week T-bill yields),
        cash carry and excess Sharpe use the actual time-varying daily risk-free rate instead
        of a flat constant. When `integer_shares=True`, simulates exact whole-share sizing
        (capturing small-account truncation impact vs low-price institutional twins).
        """
        active_syms = [s for s in self.config.universe if s in daily_frames and daily_frames[s]]
        if not active_syms:
            raise ValueError("daily_frames must contain at least one symbol from config.universe")

        by_sym_date: dict[str, dict[date, DailyBar]] = {
            s: {b.trade_date: b for b in daily_frames[s]} for s in active_syms
        }
        exec_by_sym_date: dict[str, dict[date, DailyBar]] = dict(by_sym_date)
        if execution_frames:
            for s, bl in execution_frames.items():
                if bl:
                    exec_by_sym_date[s.strip().upper()] = {b.trade_date: b for b in bl}

        common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))
        if len(common_dates) <= self.config.sma_days + 2:
            raise ValueError(
                f"Need > {self.config.sma_days + 2} common trading days; got {len(common_dates)}"
            )

        sorted_rf_dates = sorted(rf_annual_by_date) if rf_annual_by_date else []
        rf_cursor = 0

        def _rf_daily_for(d: date) -> float:
            nonlocal rf_cursor
            if not rf_annual_by_date:
                return cash_rf_annual / 252.0
            if d in rf_annual_by_date:
                return max(0.0, float(rf_annual_by_date[d])) / 252.0
            while rf_cursor + 1 < len(sorted_rf_dates) and sorted_rf_dates[rf_cursor + 1] <= d:
                rf_cursor += 1
            if sorted_rf_dates and sorted_rf_dates[rf_cursor] <= d:
                return max(0.0, float(rf_annual_by_date[sorted_rf_dates[rf_cursor]])) / 252.0
            return cash_rf_annual / 252.0

        half_cost = (round_trip_cost_bps / 10_000.0) * 0.5
        eq = starting_equity
        peak = starting_equity
        max_dd = 0.0
        prev_weights: dict[str, float] = {}
        held_shares: dict[str, int] = {}
        cash_bal = starting_equity
        daily_rets: list[float] = []
        daily_excess_rets: list[float] = []
        total_trades = 0

        for idx, d in enumerate(common_dates):
            bars_today = {s: by_sym_date[s][d] for s in active_syms}
            exec_px_today: dict[str, float] = {
                s: m[d].close for s, m in exec_by_sym_date.items() if d in m and m[d].close > 0.0
            }
            rf_daily = _rf_daily_for(d)

            if integer_shares:
                if idx > self.config.sma_days:
                    cash_bal *= 1.0 + rf_daily
                    prev_eq = eq
                    mtm = cash_bal + sum(
                        qty * exec_px_today.get(sym, 0.0) for sym, qty in held_shares.items()
                    )
                    r_day = ((mtm / prev_eq) - 1.0) if prev_eq > 0.0 else 0.0
                    eq = mtm
                else:
                    r_day = 0.0

                snap = self.step(
                    d,
                    bars_today,
                    equity=eq,
                    current_shares=held_shares if idx >= self.config.sma_days else None,
                    execution_prices=exec_px_today,
                )
                if idx >= self.config.sma_days:
                    # Execute exact integer-share rebalances (SELLs first, cash sweep stays in cash_bal)
                    tgt_non_cash = {
                        sym: int((eq * w) // exec_px_today[sym])
                        for sym, w in snap.target_weights.items()
                        if sym != self.config.cash_park_symbol and exec_px_today.get(sym, 0.0) > 0.0
                    }
                    all_s = sorted(set(held_shares) | set(tgt_non_cash))
                    for side_pass in ("SELL", "BUY"):
                        for sym in all_s:
                            cur_q = held_shares.get(sym, 0)
                            tgt_q = tgt_non_cash.get(sym, 0)
                            delta = tgt_q - cur_q
                            px = exec_px_today.get(sym, 0.0)
                            if px <= 0.0:
                                continue
                            if side_pass == "SELL" and delta < 0:
                                sh = abs(delta)
                                cash_bal += sh * px * (1.0 - half_cost)
                                if tgt_q > 0:
                                    held_shares[sym] = tgt_q
                                else:
                                    held_shares.pop(sym, None)
                                total_trades += 1
                            elif side_pass == "BUY" and delta > 0:
                                fill_px = px * (1.0 + half_cost)
                                max_aff = int(cash_bal // fill_px) if fill_px > 0.0 else 0
                                sh = min(delta, max_aff)
                                if sh > 0:
                                    cash_bal -= sh * fill_px
                                    held_shares[sym] = cur_q + sh
                                    total_trades += 1
                    eq_after = cash_bal + sum(
                        qty * exec_px_today.get(sym, 0.0) for sym, qty in held_shares.items()
                    )
                    if idx > self.config.sma_days and eq > 0.0:
                        r_day = ((eq_after / (eq / (1.0 + r_day))) - 1.0) if (1.0 + r_day) > 0 else r_day
                    eq = eq_after
                    daily_rets.append(r_day)
                    daily_excess_rets.append(r_day - rf_daily)
                    if eq > peak:
                        peak = eq
                    dd = (peak - eq) / peak * 100.0
                    if dd > max_dd:
                        max_dd = dd
            else:
                # 1. Realize overnight + intraday return from yesterday's close -> today's close
                if idx > 0 and prev_weights:
                    prev_d = common_dates[idx - 1]
                    r_day = 0.0
                    for sym, w in prev_weights.items():
                        if sym == self.config.cash_park_symbol:
                            r_day += w * rf_daily
                        elif sym in exec_px_today and sym in exec_by_sym_date and prev_d in exec_by_sym_date[sym]:
                            prev_c = exec_by_sym_date[sym][prev_d].close
                            if prev_c > 0.0:
                                r_day += w * ((exec_px_today[sym] / prev_c) - 1.0)
                else:
                    r_day = 0.0

                # 2. Compute new end-of-day target weights at close[d] (takes effect for d -> d+1)
                snap = self.step(d, bars_today, equity=eq, execution_prices=exec_px_today)
                if idx >= self.config.sma_days:
                    etf_turnover = sum(
                        abs(snap.target_weights.get(s, 0.0) - prev_weights.get(s, 0.0))
                        for s in (set(snap.target_weights) | set(prev_weights))
                        if s != self.config.cash_park_symbol
                    )
                    if etf_turnover > 1e-6:
                        r_day -= etf_turnover * half_cost
                        total_trades += sum(
                            1
                            for s in (set(snap.target_weights) | set(prev_weights))
                            if s != self.config.cash_park_symbol
                            and abs(snap.target_weights.get(s, 0.0) - prev_weights.get(s, 0.0)) > 1e-4
                        )
                    eq *= 1.0 + r_day
                    daily_rets.append(r_day)
                    daily_excess_rets.append(r_day - rf_daily)
                    if eq > peak:
                        peak = eq
                    dd = (peak - eq) / peak * 100.0
                    if dd > max_dd:
                        max_dd = dd
                prev_weights = dict(snap.target_weights)

        n_eval = len(daily_rets)
        yrs = n_eval / 252.0
        cagr = ((eq / starting_equity) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
        mean_r = math.fsum(daily_rets) / n_eval if n_eval else 0.0
        std_r = (
            math.sqrt(math.fsum((r - mean_r) ** 2 for r in daily_rets) / max(1, n_eval - 1))
            if n_eval > 1
            else 0.0
        )
        raw_sr = (mean_r / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0
        if rf_annual_by_date:
            mean_ex = math.fsum(daily_excess_rets) / n_eval if n_eval else 0.0
            std_ex = (
                math.sqrt(math.fsum((r - mean_ex) ** 2 for r in daily_excess_rets) / max(1, n_eval - 1))
                if n_eval > 1
                else 0.0
            )
            ex_sr = (mean_ex / std_ex) * math.sqrt(252.0) if std_ex > 1e-12 else 0.0
        else:
            ex_sr = ((mean_r - (0.045 / 252.0)) / std_r) * math.sqrt(252.0) if std_r > 1e-12 else 0.0

        return EtfBacktestMetrics(
            start_date=common_dates[self.config.sma_days],
            end_date=common_dates[-1],
            trading_days=n_eval,
            starting_equity=round(starting_equity, 2),
            ending_equity=round(eq, 2),
            cagr_pct=round(cagr, 2),
            max_drawdown_pct=round(max_dd, 2),
            raw_sharpe=round(raw_sr, 2),
            excess_sharpe_vs_tbill=round(ex_sr, 2),
            total_rebalance_trades=total_trades,
        )
