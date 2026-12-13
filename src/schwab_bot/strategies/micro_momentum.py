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

from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import MicroMomentumSignalEngine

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

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._recent_vol_burst: float = 0.0
        self._recent_bar_ts_ns: int = 0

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

    def on_bar(self, bar) -> None:
        """Evaluate bar signals and cache recent volume burst for L1 tick reaction."""
        super().on_bar(bar)
        self._recent_vol_burst = float(self._last_indicators.get("vol_burst", 0.0))
        self._recent_bar_ts_ns = int(bar.ts_event)

    def _evaluate_quote_entry(self, quote: QuoteSnapshot) -> SignalDecision | None:
        """React to live L1 quote imbalance surges between bars when volume burst is active."""
        if not _is_valid_quote(quote):
            return None
        if self._recent_vol_burst < float(self.params["min_vol_burst"]):
            return None
        quote_ts_ns = int(quote.ts_utc.timestamp() * 1_000_000_000)
        if quote_ts_ns - self._recent_bar_ts_ns > 60_000_000_000:
            return None
        imbalance = compute_l1_imbalance(float(quote.bid_size), float(quote.ask_size))
        min_imb = float(self.params["min_imbalance"])
        if imbalance < min_imb:
            return None
        min_target = 0.001 if quote.ask < 1.0 else 0.04
        target_move = max(min_target, quote.ask * float(self.params["target_pct"]))
        stop_pct = float(self.params["stop_pct"])
        return SignalDecision(
            action="ENTER_LONG",
            limit_price=self._marketable_entry_price(quote.ask),
            target_move_per_share=target_move,
            stop_price=round(quote.ask * (1.0 - stop_pct), 4),
            reason_summary=(
                f"Live L1 micro-momentum: imbalance {imbalance:+.2f} >= {min_imb:.2f}, "
                f"vol_burst {self._recent_vol_burst:.2f}x"
            ),
            indicators={
                "imbalance": imbalance,
                "vol_burst": self._recent_vol_burst,
            },
        )
