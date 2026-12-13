"""VWAP Pullback trend-continuation long-only strategy."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from schwab_bot.strategies.base import (
    BaseExplainableStrategy,
    StrategyMeta,
    build_signal_frame,
    compute_intraday_vwap,
    compute_rvol,
    prepare_bar_frame,
)

from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import VwapPullbackSignalEngine

_ENTRY_START_ET = time(9, 35)
_EOD_FLAT_ET = time(15, 55)


class VwapPullbackStrategy(BaseExplainableStrategy):
    """Enters long when an uptrending stock pulls back into intraday VWAP on elevated RVOL."""

    @classmethod
    def meta(cls) -> StrategyMeta:
        return StrategyMeta(
            name="vwap_pullback",
            display_name="VWAP Pullback",
            archetype="Trend Continuation",
            plain_english_guide=(
                "Buys controlled pullbacks into intraday Volume-Weighted Average Price (VWAP) "
                "when the short EMA is above the slow EMA (confirming an intraday uptrend) and "
                "relative volume (RVOL) shows real buyer participation. Targets a trend bounce "
                "away from VWAP while cutting losses below the VWAP support band or at 15:55 ET."
            ),
            default_params={
                "ema_fast": 9.0,
                "ema_slow": 21.0,
                "pullback_pct": 0.005,
                "min_rvol": 1.3,
                "target_pct": 0.015,
                "stop_pct": 0.008,
            },
            param_grid={
                "ema_fast": [7.0, 9.0, 12.0],
                "pullback_pct": [0.003, 0.005, 0.008],
                "min_rvol": [1.1, 1.3, 1.8],
            },
        )

    @classmethod
    def create_signal_engine(
        cls,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> VwapPullbackSignalEngine:
        """Create the O(1) incremental signal engine for VWAP Pullback."""
        merged = {**cls.meta().default_params, **params}
        return VwapPullbackSignalEngine(merged, session_policy=session_policy)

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
                vwap=pd.Series(dtype="float64"),
                ema_fast=pd.Series(dtype="float64"),
                ema_slow=pd.Series(dtype="float64"),
                rvol=pd.Series(dtype="float64"),
            )

        ema_fast_span = max(2, int(p["ema_fast"]))
        ema_slow_span = max(ema_fast_span + 1, int(p["ema_slow"]))
        pullback_pct = float(p["pullback_pct"])
        min_rvol = float(p["min_rvol"])
        target_pct = float(p["target_pct"])
        stop_pct = float(p["stop_pct"])

        close = frame["close"]
        low = frame["low"]
        vwap = compute_intraday_vwap(
            frame["high"], frame["low"], close, frame["volume"], frame["session_date"]
        )
        ema_fast = close.ewm(span=ema_fast_span, adjust=False).mean()
        ema_slow = close.ewm(span=ema_slow_span, adjust=False).mean()
        rvol = compute_rvol(frame["volume"], window=20, min_periods=5)

        et_time = frame["et_time"]
        in_window = (et_time >= _ENTRY_START_ET) & (et_time < _EOD_FLAT_ET)
        is_eod = et_time >= _EOD_FLAT_ET

        in_pullback_band = (low <= vwap * (1.0 + pullback_pct)) & (
            close >= vwap * (1.0 - pullback_pct)
        )
        trend_up = ema_fast > ema_slow
        vol_ok = rvol >= min_rvol
        enter_long = in_window & trend_up & in_pullback_band & vol_ok

        exit_stop_band = close < vwap * (1.0 - stop_pct)
        exit_trend_lost = ema_fast < ema_slow
        exit_long = is_eod | exit_stop_band | exit_trend_lost

        target_move = np.maximum(0.05, close * target_pct)
        reasons = np.where(
            is_eod,
            "EOD flat window (>= 15:55 ET)",
            np.where(
                exit_stop_band,
                "Close broke below VWAP stop band",
                np.where(exit_trend_lost, "Fast EMA crossed below slow EMA", "Hold / wait"),
            ),
        ).astype(object)
        for idx in np.flatnonzero(enter_long.to_numpy(dtype=bool)):
            reasons[idx] = (
                f"VWAP pullback: close ${close.iloc[idx]:.2f} near VWAP ${vwap.iloc[idx]:.2f}, "
                f"EMA{ema_fast_span} ${ema_fast.iloc[idx]:.2f} > EMA{ema_slow_span} ${ema_slow.iloc[idx]:.2f}, "
                f"RVOL {rvol.iloc[idx]:.2f}x"
            )
        return build_signal_frame(
            frame.index,
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reasons,
            target_move_per_share=target_move,
            stop_pct=stop_pct,
            vwap=vwap,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rvol=rvol,
        )
