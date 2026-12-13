"""RSI + Bollinger Band mean-reversion long-only strategy."""

from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from schwab_bot.strategies.base import (
    BaseExplainableStrategy,
    StrategyMeta,
    build_signal_frame,
    prepare_bar_frame,
)

from schwab_bot.session import SessionPolicy
from schwab_bot.strategies.incremental import RsiBbReversionSignalEngine

_ENTRY_START_ET = time(9, 45)
_EOD_FLAT_ET = time(15, 55)


def _compute_rsi(close: pd.Series, period: int) -> pd.Series:
    n = max(2, int(period))
    delta = close.diff()
    gain = delta.clip(lower=0.0).fillna(0.0)
    loss = (-delta).clip(lower=0.0).fillna(0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss > 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return rsi.fillna(50.0).astype("float64")


class RsiBbReversionStrategy(BaseExplainableStrategy):
    """Enters long on lower Bollinger Band tags confirmed by RSI oversold recovery."""

    @classmethod
    def meta(cls) -> StrategyMeta:
        return StrategyMeta(
            name="rsi_bb_reversion",
            display_name="RSI + Bollinger Reversion",
            archetype="Oversold Mean Reversion",
            plain_english_guide=(
                "Waits for an intraday dip that touches or pierces the lower Bollinger Band "
                "while RSI reaches oversold territory, then enters long once RSI turns back "
                "above the oversold threshold. Exits at the middle Bollinger Band (mean reversion "
                "target), hard stop loss, max-hold bar limit, or 15:55 ET."
            ),
            default_params={
                "bb_period": 20.0,
                "bb_std": 2.0,
                "rsi_period": 14.0,
                "rsi_oversold": 35.0,
                "stop_pct": 0.01,
                "max_hold_bars": 20.0,
            },
            param_grid={
                "bb_std": [1.8, 2.0, 2.2],
                "rsi_oversold": [30.0, 35.0, 40.0],
                "max_hold_bars": [15.0, 20.0, 30.0],
            },
        )

    @classmethod
    def create_signal_engine(
        cls,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> RsiBbReversionSignalEngine:
        """Create the O(1) incremental signal engine for RSI + Bollinger Reversion."""
        merged = {**cls.meta().default_params, **params}
        return RsiBbReversionSignalEngine(merged, session_policy=session_policy)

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
                bb_mid=pd.Series(dtype="float64"),
                bb_lower=pd.Series(dtype="float64"),
                rsi=pd.Series(dtype="float64"),
            )

        bb_period = max(5, int(p["bb_period"]))
        bb_std = float(p["bb_std"])
        rsi_period = max(2, int(p["rsi_period"]))
        rsi_oversold = float(p["rsi_oversold"])
        stop_pct = float(p["stop_pct"])
        max_hold_bars = max(1, int(p["max_hold_bars"]))

        close = frame["close"]
        low = frame["low"]
        bb_mid = close.rolling(window=bb_period, min_periods=bb_period).mean().round(12)
        bb_sigma = close.rolling(window=bb_period, min_periods=bb_period).std(ddof=0)
        bb_lower = bb_mid - bb_std * bb_sigma
        rsi = _compute_rsi(close, rsi_period)

        touched_lower = ((low <= bb_lower) | (close <= bb_lower)).rolling(
            window=4, min_periods=1
        ).max().fillna(0.0).astype(bool)
        rsi_recovering = (rsi > rsi_oversold) & (rsi.shift(1) <= rsi_oversold)

        et_time = frame["et_time"]
        in_window = (et_time >= _ENTRY_START_ET) & (et_time < _EOD_FLAT_ET)
        is_eod = et_time >= _EOD_FLAT_ET

        enter_long = (
            in_window
            & bb_lower.notna()
            & touched_lower
            & rsi_recovering
            & (close < bb_mid)
        )

        # Mark exits on EOD, mean reversion to bb_mid, or reaching max_hold_bars after an entry.
        base_exit = is_eod | (bb_mid.notna() & (close >= bb_mid))
        exit_arr = base_exit.to_numpy(dtype=bool, copy=True)
        enter_arr = enter_long.to_numpy(dtype=bool)
        hold_idx = -1
        for i in range(len(enter_arr)):
            if hold_idx >= 0:
                if exit_arr[i] or (i - hold_idx) >= max_hold_bars:
                    exit_arr[i] = True
                    hold_idx = -1
            elif enter_arr[i]:
                hold_idx = i
        exit_long = pd.Series(exit_arr, index=frame.index, dtype=bool)

        target_move = np.maximum(
            0.05,
            np.where(bb_mid.notna() & (bb_mid > close), bb_mid - close, close * 0.015),
        )
        bb_lower_filled = bb_lower.fillna(close)
        reasons = np.where(
            is_eod,
            "EOD flat window (>= 15:55 ET)",
            np.where(
                exit_long,
                "Mean reversion target (BB mid) or max-hold reached",
                "Hold / wait",
            ),
        ).astype(object)
        for idx in np.flatnonzero(enter_long.to_numpy(dtype=bool)):
            reasons[idx] = (
                f"RSI+BB reversion: close ${close.iloc[idx]:.2f} near lower BB "
                f"${bb_lower_filled.iloc[idx]:.2f}, RSI({rsi_period}) recovered to "
                f"{rsi.iloc[idx]:.1f} (> {rsi_oversold:.0f})"
            )
        return build_signal_frame(
            frame.index,
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reasons,
            target_move_per_share=target_move,
            stop_pct=stop_pct,
            bb_mid=bb_mid.fillna(close),
            bb_lower=bb_lower.fillna(close),
            rsi=rsi,
        )
