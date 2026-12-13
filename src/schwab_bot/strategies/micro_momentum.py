"""Micro-Momentum L1 quote imbalance + volume-burst scalping strategy."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.strategies.base import (
    BaseExplainableStrategy,
    SignalDecision,
    StrategyMeta,
    _is_valid_quote,
    build_signal_frame,
    compute_rvol,
    prepare_bar_frame,
)

from schwab_bot.engine.ticks import TICKS_PER_DOLLAR, price_to_ticks, ticks_to_price
from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import MicroMomentumSignalEngine, QuoteEvent

_ENTRY_START_ET = time(9, 35)
_EOD_FLAT_ET = time(15, 55)


def compute_l1_imbalance(bid_size: float, ask_size: float) -> float:
    """Compute top-of-book L1 size imbalance in [-1.0, 1.0]."""
    total = bid_size + ask_size
    if total <= 0.0:
        return 0.0
    return (bid_size - ask_size) / total


class MicroMomentumStrategy(BaseExplainableStrategy):
    """Fast-reaction long scalper triggered by L1 bid/ask size imbalance and volume bursts."""

    @classmethod
    def meta(cls) -> StrategyMeta:
        return StrategyMeta(
            name="micro_momentum",
            display_name="Micro-Momentum L1 Scalp",
            archetype="L1 Order-Flow Scalp",
            plain_english_guide=(
                "Detects sudden short-window volume bursts accompanied by heavy Level-1 bid-side "
                "quote imbalance ((bid_size - ask_size) / (bid_size + ask_size) >= min_imbalance) "
                "and positive bar momentum. Captures tight scalp targets with tight protective "
                "stops and exits immediately if quote imbalance flips bearish or at 15:55 ET."
            ),
            default_params={
                "min_imbalance": 0.25,
                "min_vol_burst": 1.6,
                "vol_window": 10.0,
                "target_pct": 0.008,
                "stop_pct": 0.005,
                "max_hold_bars": 8.0,
            },
            param_grid={
                "min_imbalance": [0.20, 0.25, 0.35],
                "min_vol_burst": [1.4, 1.6, 2.2],
                "target_pct": [0.006, 0.008, 0.012],
            },
        )

    @classmethod
    def create_signal_engine(
        cls,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> MicroMomentumSignalEngine:
        """Create the O(1) incremental signal engine for Micro-Momentum L1."""
        merged = {**cls.meta().default_params, **params}
        return MicroMomentumSignalEngine(merged, session_policy=session_policy)

    @classmethod
    def evaluate_signals_df(cls, df: pd.DataFrame, params: dict[str, float]) -> pd.DataFrame:
        defaults = cls.meta().default_params
        p = {**defaults, **params}
        frame = prepare_bar_frame(df)
        if frame.empty:
            return build_signal_frame(
                frame.index,
                enter_long=pd.Series(dtype=bool),
                exit_long=pd.Series(dtype=bool),
                reason=pd.Series(dtype=object),
                target_move_per_share=pd.Series(dtype="float64"),
                stop_pct=pd.Series(dtype="float64"),
                imbalance=pd.Series(dtype="float64"),
                vol_burst=pd.Series(dtype="float64"),
            )

        min_imbalance = float(p["min_imbalance"])
        min_vol_burst = float(p["min_vol_burst"])
        vol_window = max(3, int(p["vol_window"]))
        target_pct = float(p["target_pct"])
        stop_pct = float(p["stop_pct"])

        total_sz = (frame["bid_size"] + frame["ask_size"]).replace(0.0, np.nan)
        imbalance = ((frame["bid_size"] - frame["ask_size"]) / total_sz).fillna(0.0)
        vol_burst = compute_rvol(frame["volume"], window=vol_window, min_periods=3)

        close = frame["close"]
        et_time = frame["et_time"]
        in_window = (et_time >= _ENTRY_START_ET) & (et_time < _EOD_FLAT_ET)
        is_eod = et_time >= _EOD_FLAT_ET

        enter_long = (
            in_window
            & (imbalance >= min_imbalance)
            & (vol_burst >= min_vol_burst)
            & (close >= frame["open"])
        )
        imbalance_flip = imbalance <= -min_imbalance
        exit_long = is_eod | imbalance_flip

        target_move = np.where(
            close < 1.0,
            np.maximum(0.001, close * target_pct),
            np.maximum(0.04, close * target_pct),
        )
        reasons = np.where(
            is_eod,
            "EOD flat window (>= 15:55 ET)",
            np.where(
                imbalance_flip,
                "L1 order-book imbalance flipped bearish",
                "Hold / wait",
            ),
        ).astype(object)
        for idx in np.flatnonzero(enter_long.to_numpy(dtype=bool)):
            reasons[idx] = (
                f"Micro-momentum L1 burst: imbalance {imbalance.iloc[idx]:+.2f} >= {min_imbalance:.2f}, "
                f"vol_burst {vol_burst.iloc[idx]:.2f}x >= {min_vol_burst:.2f}x"
            )
        return build_signal_frame(
            frame.index,
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reasons,
            target_move_per_share=target_move,
            stop_pct=stop_pct,
            imbalance=imbalance,
            vol_burst=vol_burst,
        )

    @property
    def _recent_vol_burst(self) -> float:
        eng = self._core.signal_engine
        return float(getattr(eng, "_recent_vol_burst", 0.0))

    @_recent_vol_burst.setter
    def _recent_vol_burst(self, value: float) -> None:
        eng = self._core.signal_engine
        if hasattr(eng, "_recent_vol_burst"):
            eng._recent_vol_burst = float(value)

    @property
    def _recent_bar_ts_ns(self) -> int:
        eng = self._core.signal_engine
        return int(getattr(eng, "_recent_bar_ts_ns", 0))

    @_recent_bar_ts_ns.setter
    def _recent_bar_ts_ns(self, value: int) -> None:
        eng = self._core.signal_engine
        if hasattr(eng, "_recent_bar_ts_ns"):
            eng._recent_bar_ts_ns = int(value)

    def _evaluate_quote_entry(self, quote: QuoteSnapshot) -> SignalDecision | None:
        """Delegate live L1 quote-entry check to the O(1) MicroMomentumSignalEngine."""
        if not _is_valid_quote(quote):
            return None
        q_event = QuoteEvent(
            ts_utc_ns=int(round(quote.ts_utc.timestamp() * 1_000_000_000)),
            bid_ticks=price_to_ticks(quote.bid),
            ask_ticks=price_to_ticks(quote.ask),
            bid_size=int(quote.bid_size),
            ask_size=int(quote.ask_size),
            venue=quote.venue or self.venue_str,
        )
        sig = self._core.signal_engine.evaluate_quote_entry(
            q_event,
            min_increment_ticks=self._port.min_price_increment_ticks(self.symbol),
        )
        if sig is None:
            return None
        return SignalDecision(
            action="ENTER_LONG",
            limit_price=ticks_to_price(sig.limit_price_ticks),
            target_move_per_share=sig.target_move_ticks / TICKS_PER_DOLLAR,
            stop_price=ticks_to_price(sig.stop_price_ticks),
            reason_summary=sig.reason,
            indicators=dict(sig.indicators),
        )
