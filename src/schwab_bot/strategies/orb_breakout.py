"""Opening Range Breakout (ORB) + RVOL momentum long-only strategy."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from schwab_bot.strategies.base import (
    BaseExplainableStrategy,
    StrategyMeta,
    build_signal_frame,
    compute_rvol,
    prepare_bar_frame,
)

from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import OrbBreakoutSignalEngine

_EOD_FLAT_ET = time(15, 55)


class OrbBreakoutStrategy(BaseExplainableStrategy):
    """Enters long when price breaks above the opening range high with strong RVOL."""

    trailing_stop: bool = True

    @classmethod
    def meta(cls) -> StrategyMeta:
        return StrategyMeta(
            name="orb_breakout",
            display_name="ORB + RVOL Breakout",
            archetype="Momentum Breakout",
            plain_english_guide=(
                "Measures the high of the opening range (first orb_minutes after 09:30 ET) "
                "and buys when price breaks cleanly above that ceiling backed by elevated relative "
                "volume (RVOL). Protects gains with a dynamic trailing stop percentage and always "
                "flattens before the 15:55 ET close."
            ),
            default_params={
                "orb_minutes": 15.0,
                "min_rvol": 1.4,
                "trailing_stop_pct": 0.01,
                "target_pct": 0.02,
            },
            param_grid={
                "orb_minutes": [15.0, 30.0],
                "min_rvol": [1.2, 1.4, 1.8],
                "trailing_stop_pct": [0.008, 0.01, 0.015],
            },
        )

    @classmethod
    def create_signal_engine(
        cls,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> OrbBreakoutSignalEngine:
        """Create the O(1) incremental signal engine for ORB Breakout."""
        merged = {**cls.meta().default_params, **params}
        return OrbBreakoutSignalEngine(merged, session_policy=session_policy)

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
                orb_high=pd.Series(dtype="float64"),
                rvol=pd.Series(dtype="float64"),
            )

        orb_minutes = max(1, int(p["orb_minutes"]))
        min_rvol = float(p["min_rvol"])
        trailing_stop_pct = float(p["trailing_stop_pct"])
        target_pct = float(p["target_pct"])

        close = frame["close"]
        high = frame["high"]
        mins = frame["mins_from_open"]
        session_date = frame["session_date"]

        in_orb = (mins >= 0) & (mins < orb_minutes)
        orb_cummax = high.where(in_orb).groupby(session_date, sort=False).cummax()
        orb_high = orb_cummax.groupby(session_date, sort=False).ffill()

        rvol = compute_rvol(frame["volume"], window=20, min_periods=5)
        et_time = frame["et_time"]
        after_orb = (mins >= orb_minutes) & (et_time < _EOD_FLAT_ET)
        is_eod = et_time >= _EOD_FLAT_ET

        prev_close = close.groupby(session_date, sort=False).shift(1)
        fresh_break = orb_high.notna() & (close > orb_high) & (prev_close <= orb_high)
        enter_long = after_orb & fresh_break & (rvol >= min_rvol)

        failed_retest = (
            after_orb & orb_high.notna() & (close < orb_high * (1.0 - trailing_stop_pct))
        )
        exit_long = is_eod | failed_retest

        target_move = np.maximum(0.06, close * target_pct)
        reasons = np.where(
            is_eod,
            "EOD flat window (>= 15:55 ET)",
            np.where(
                failed_retest,
                "Price fell below ORB trailing stop level",
                "Hold / wait",
            ),
        ).astype(object)
        for idx in np.flatnonzero(enter_long.to_numpy(dtype=bool)):
            reasons[idx] = (
                f"ORB({orb_minutes}m) breakout: close ${close.iloc[idx]:.2f} > "
                f"ORB high ${orb_high.iloc[idx]:.2f}, RVOL {rvol.iloc[idx]:.2f}x"
            )
        return build_signal_frame(
            frame.index,
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reasons,
            target_move_per_share=target_move,
            stop_pct=trailing_stop_pct,
            orb_high=orb_high,
            rvol=rvol,
        )
