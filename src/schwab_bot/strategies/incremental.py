"""O(1) incremental signal engines for all 4 strategies (pure Python stdlib, 1:1 Rust-portable).

Contains zero Pandas, NumPy, Pydantic, NautilusTrader, database, or HTTP/broker imports.
All hot-path bar/quote updates operate strictly on typed scalar structs and fixed-size queues.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

from schwab_bot.engine.ticks import (
    DOLLAR_TICKS,
    dollars_to_ticks,
    marketable_buy_limit_ticks,
    stop_price_ticks,
)
from schwab_bot.session import SessionMode, SessionPolicy

_ET_TZ = ZoneInfo("America/New_York")
_SEC_0930 = 34_200
_SEC_0935 = 34_500
_SEC_0945 = 35_100
_SEC_1555 = 57_300
_SIXTY_SECONDS_NS = 60_000_000_000


@dataclass(frozen=True, slots=True)
class BarEvent:
    """Flat, Rust-portable 1-minute bar + top-of-book L1 snapshot."""

    ts_utc_ns: int
    session_date_int: int  # YYYYMMDD in America/New_York
    et_seconds_from_midnight: int  # 0..86399
    et_weekday: int  # 0=Mon .. 6=Sun
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    venue: str = "NASDAQ"

    @classmethod
    def from_utc(
        cls,
        *,
        ts_utc: datetime,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        bid: float,
        ask: float,
        bid_size: int = 100,
        ask_size: int = 100,
        venue: str = "NASDAQ",
    ) -> BarEvent:
        """Construct a BarEvent from a UTC datetime (computes ET integer clock fields once)."""
        utc_dt = ts_utc.replace(tzinfo=timezone.utc) if ts_utc.tzinfo is None else ts_utc.astimezone(timezone.utc)
        et_dt = utc_dt.astimezone(_ET_TZ)
        ts_ns = int(round(utc_dt.timestamp() * 1_000_000_000))
        date_int = et_dt.year * 10_000 + et_dt.month * 100 + et_dt.day
        et_sec = et_dt.hour * 3600 + et_dt.minute * 60 + et_dt.second
        return cls(
            ts_utc_ns=ts_ns,
            session_date_int=date_int,
            et_seconds_from_midnight=et_sec,
            et_weekday=et_dt.weekday(),
            open=float(open),
            high=float(high),
            low=float(low),
            close=float(close),
            volume=float(volume),
            bid=float(bid),
            ask=float(ask),
            bid_size=int(bid_size),
            ask_size=int(ask_size),
            venue=venue,
        )


@dataclass(frozen=True, slots=True)
class QuoteEvent:
    """Flat, Rust-portable L1 quote tick with integer sub-penny ticks."""

    ts_utc_ns: int
    bid_ticks: int
    ask_ticks: int
    bid_size: int
    ask_size: int
    venue: str = "NASDAQ"


@dataclass(frozen=True, slots=True)
class BarSignal:
    """Deterministic per-bar signal emitted by an O(1) SignalEngine."""

    enter_long: bool
    exit_long: bool
    reason: str
    target_move_per_share: float
    stop_pct: float
    indicators: dict[str, float]


@dataclass(frozen=True, slots=True)
class QuoteEntrySignal:
    """Deterministic mid-bar quote-tick entry signal (e.g. MicroMomentum L1)."""

    limit_price_ticks: int
    target_move_ticks: int
    stop_price_ticks: int
    reason: str
    indicators: dict[str, float]


class SignalEngine(Protocol):
    """Stateful O(1) incremental signal engine (1:1 mirror of Rust SignalEngine trait)."""

    def on_bar(self, bar: BarEvent) -> BarSignal:
        """Advance indicator state by one bar and return deterministic entry/exit signal."""
        ...

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        """Optional tick-level entry hook evaluated between bars."""
        ...


class RollingRvol:
    """O(1) rolling relative volume ratio matching `compute_rvol(window, min_periods)`."""

    __slots__ = ("_window", "_min_periods", "_buf", "_sum")

    def __init__(self, window: int = 20, min_periods: int = 5) -> None:
        self._window = max(1, int(window))
        self._min_periods = min(max(1, int(min_periods)), self._window)
        self._buf: deque[float] = deque()
        self._sum: float = 0.0

    def update(self, volume: float) -> float:
        vol = float(volume)
        if len(self._buf) == self._window:
            self._sum -= self._buf.popleft()
        self._buf.append(vol)
        self._sum += vol
        if len(self._buf) < self._min_periods:
            return 1.0
        baseline = max(1.0, self._sum / len(self._buf))
        return vol / baseline


class IntradayVwap:
    """O(1) cumulative intraday VWAP resetting on each effective trading session date."""

    __slots__ = ("_session_date", "_cum_pv", "_cum_vol")

    def __init__(self) -> None:
        self._session_date: int = -1
        self._cum_pv: float = 0.0
        self._cum_vol: float = 0.0

    @property
    def current_session_date(self) -> int:
        return self._session_date

    def update(
        self,
        high: float,
        low: float,
        close: float,
        volume: float,
        effective_session_date: int,
    ) -> float:
        if effective_session_date != self._session_date:
            self._session_date = effective_session_date
            self._cum_pv = 0.0
            self._cum_vol = 0.0
        typical = (high + low + close) / 3.0
        self._cum_pv += typical * volume
        self._cum_vol += volume
        return self._cum_pv / max(1.0, self._cum_vol)


class Ema:
    """O(1) Exponential Moving Average matching `pd.Series.ewm(span=span, adjust=False).mean()`."""

    __slots__ = ("_alpha", "_value", "_initialized")

    def __init__(self, span: int) -> None:
        s = max(1, int(span))
        self._alpha: float = 2.0 / (s + 1.0)
        self._value: float = 0.0
        self._initialized: bool = False

    def update(self, value: float) -> float:
        x = float(value)
        if not self._initialized:
            self._value = x
            self._initialized = True
        else:
            self._value = self._alpha * x + (1.0 - self._alpha) * self._value
        return self._value


class WilderRsi:
    """O(1) Wilder RSI matching `rsi_bb_reversion._compute_rsi` bar-for-bar."""

    __slots__ = ("_period", "_alpha", "_count", "_prev_close", "_avg_gain", "_avg_loss")

    def __init__(self, period: int = 14) -> None:
        self._period = max(2, int(period))
        self._alpha: float = 1.0 / self._period
        self._count: int = 0
        self._prev_close: float | None = None
        self._avg_gain: float = 0.0
        self._avg_loss: float = 0.0

    def update(self, close: float) -> float:
        x = float(close)
        if self._prev_close is None:
            gain = 0.0
            loss = 0.0
            self._avg_gain = 0.0
            self._avg_loss = 0.0
        else:
            delta = x - self._prev_close
            gain = delta if delta > 0.0 else 0.0
            loss = -delta if delta < 0.0 else 0.0
            self._avg_gain = self._alpha * gain + (1.0 - self._alpha) * self._avg_gain
            self._avg_loss = self._alpha * loss + (1.0 - self._alpha) * self._avg_loss
        self._prev_close = x
        self._count += 1
        if self._count < self._period:
            return 50.0
        if self._avg_loss > 0.0:
            rs = self._avg_gain / self._avg_loss
            return 100.0 - (100.0 / (1.0 + rs))
        return 100.0 if self._avg_gain > 0.0 else 50.0


class RollingBollinger:
    """Fixed-window population Bollinger Band (ddof=0) matching Pandas rolling mean/std."""

    __slots__ = ("_period", "_std_mult", "_buf")

    def __init__(self, period: int = 20, std_mult: float = 2.0) -> None:
        self._period = max(5, int(period))
        self._std_mult = float(std_mult)
        self._buf: deque[float] = deque(maxlen=self._period)

    def update(self, close: float) -> tuple[float | None, float | None]:
        self._buf.append(float(close))
        if len(self._buf) < self._period:
            return None, None
        n = float(self._period)
        mean = round(math.fsum(self._buf) / n, 12)
        var = math.fsum((x - mean) * (x - mean) for x in self._buf) / n
        sigma = math.sqrt(max(0.0, var))
        return mean, mean - self._std_mult * sigma


def _window_flags(
    bar: BarEvent,
    default_start_sec: int,
    policy: SessionPolicy | None,
) -> tuple[bool, bool]:
    """Return `(in_entry_window, is_eod_flatten)` honoring optional SessionPolicy."""
    et_sec = bar.et_seconds_from_midnight
    if policy is None or (
        policy.mode == SessionMode.REGULAR_ONLY
        and policy.entry_start_sec == _SEC_0930
        and policy.entry_end_sec == _SEC_1555
        and policy.flatten_sec == _SEC_1555
    ):
        return (default_start_sec <= et_sec < _SEC_1555), (et_sec >= _SEC_1555)
    is_eod = policy.should_flatten(et_sec, bar.et_weekday)
    if policy.mode == SessionMode.REGULAR_ONLY:
        start_sec = max(policy.entry_start_sec, default_start_sec)
        in_win = (not is_eod) and (start_sec <= et_sec < policy.entry_end_sec)
    else:
        in_win = policy.is_entry_allowed(et_sec, bar.et_weekday, is_trading_day=True)
    return in_win, is_eod


class VwapPullbackSignalEngine:
    """O(1) incremental engine for VwapPullbackStrategy."""

    def __init__(
        self,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> None:
        self._ema_fast_span = max(2, int(params.get("ema_fast", 9.0)))
        self._ema_slow_span = max(self._ema_fast_span + 1, int(params.get("ema_slow", 21.0)))
        self._pullback_pct = float(params.get("pullback_pct", 0.005))
        self._min_rvol = float(params.get("min_rvol", 1.3))
        self._target_pct = float(params.get("target_pct", 0.015))
        self._stop_pct = float(params.get("stop_pct", 0.008))
        self._policy = session_policy

        self._vwap = IntradayVwap()
        self._ema_fast = Ema(self._ema_fast_span)
        self._ema_slow = Ema(self._ema_slow_span)
        self._rvol = RollingRvol(window=20, min_periods=5)

    def on_bar(self, bar: BarEvent) -> BarSignal:
        eff_date = (
            self._policy.effective_session_date(
                bar.session_date_int,
                bar.et_seconds_from_midnight,
                self._vwap.current_session_date,
            )
            if self._policy is not None
            else bar.session_date_int
        )
        vwap = self._vwap.update(bar.high, bar.low, bar.close, bar.volume, eff_date)
        ema_fast = self._ema_fast.update(bar.close)
        ema_slow = self._ema_slow.update(bar.close)
        rvol = self._rvol.update(bar.volume)

        in_window, is_eod = _window_flags(bar, _SEC_0935, self._policy)
        in_pullback_band = (
            bar.low <= vwap * (1.0 + self._pullback_pct)
            and bar.close >= vwap * (1.0 - self._pullback_pct)
        )
        trend_up = ema_fast > ema_slow
        vol_ok = rvol >= self._min_rvol
        enter_long = in_window and trend_up and in_pullback_band and vol_ok

        exit_stop_band = bar.close < vwap * (1.0 - self._stop_pct)
        exit_trend_lost = ema_fast < ema_slow
        exit_long = is_eod or exit_stop_band or exit_trend_lost

        target_move = max(0.05, bar.close * self._target_pct)
        if enter_long:
            reason = (
                f"VWAP pullback: close ${bar.close:.2f} near VWAP ${vwap:.2f}, "
                f"EMA{self._ema_fast_span} ${ema_fast:.2f} > EMA{self._ema_slow_span} ${ema_slow:.2f}, "
                f"RVOL {rvol:.2f}x"
            )
        elif is_eod:
            reason = "EOD flat window (>= 15:55 ET)"
        elif exit_stop_band:
            reason = "Close broke below VWAP stop band"
        elif exit_trend_lost:
            reason = "Fast EMA crossed below slow EMA"
        else:
            reason = "Hold / wait"

        return BarSignal(
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reason,
            target_move_per_share=target_move,
            stop_pct=self._stop_pct,
            indicators={
                "vwap": vwap,
                "ema_fast": ema_fast,
                "ema_slow": ema_slow,
                "rvol": rvol,
            },
        )

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        return None


class OrbBreakoutSignalEngine:
    """O(1) incremental engine for OrbBreakoutStrategy."""

    def __init__(
        self,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> None:
        self._orb_minutes = max(1, int(params.get("orb_minutes", 15.0)))
        self._min_rvol = float(params.get("min_rvol", 1.4))
        self._trailing_stop_pct = float(params.get("trailing_stop_pct", 0.01))
        self._target_pct = float(params.get("target_pct", 0.02))
        self._policy = session_policy

        self._rvol = RollingRvol(window=20, min_periods=5)
        self._session_date: int = -1
        self._orb_high: float | None = None
        self._prev_close: float | None = None

    def on_bar(self, bar: BarEvent) -> BarSignal:
        eff_date = (
            self._policy.effective_session_date(
                bar.session_date_int,
                bar.et_seconds_from_midnight,
                self._session_date,
            )
            if self._policy is not None
            else bar.session_date_int
        )
        if eff_date != self._session_date:
            self._session_date = eff_date
            self._orb_high = None
            self._prev_close = None

        mins_from_open = (bar.et_seconds_from_midnight // 60) - 570
        if 0 <= mins_from_open < self._orb_minutes:
            self._orb_high = (
                bar.high if self._orb_high is None else max(self._orb_high, bar.high)
            )

        rvol = self._rvol.update(bar.volume)
        default_after_orb_sec = _SEC_0930 + self._orb_minutes * 60
        in_window, is_eod = _window_flags(bar, default_after_orb_sec, self._policy)
        after_orb = (
            (mins_from_open >= self._orb_minutes) and (not is_eod)
            if self._policy is None or self._policy.mode == SessionMode.REGULAR_ONLY
            else in_window
        )

        fresh_break = (
            self._orb_high is not None
            and self._prev_close is not None
            and bar.close > self._orb_high
            and self._prev_close <= self._orb_high
        )
        enter_long = after_orb and fresh_break and (rvol >= self._min_rvol)
        failed_retest = (
            after_orb
            and self._orb_high is not None
            and bar.close < self._orb_high * (1.0 - self._trailing_stop_pct)
        )
        exit_long = is_eod or failed_retest

        self._prev_close = bar.close
        target_move = max(0.06, bar.close * self._target_pct)
        if enter_long and self._orb_high is not None:
            reason = (
                f"ORB({self._orb_minutes}m) breakout: close ${bar.close:.2f} > "
                f"ORB high ${self._orb_high:.2f}, RVOL {rvol:.2f}x"
            )
        elif is_eod:
            reason = "EOD flat window (>= 15:55 ET)"
        elif failed_retest:
            reason = "Price fell below ORB trailing stop level"
        else:
            reason = "Hold / wait"

        indicators: dict[str, float] = {"rvol": rvol}
        if self._orb_high is not None:
            indicators["orb_high"] = self._orb_high
        return BarSignal(
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reason,
            target_move_per_share=target_move,
            stop_pct=self._trailing_stop_pct,
            indicators=indicators,
        )

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        return None


class RsiBbReversionSignalEngine:
    """O(1) incremental engine for RsiBbReversionStrategy."""

    def __init__(
        self,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> None:
        self._bb_period = max(5, int(params.get("bb_period", 20.0)))
        self._bb_std = float(params.get("bb_std", 2.0))
        self._rsi_period = max(2, int(params.get("rsi_period", 14.0)))
        self._rsi_oversold = float(params.get("rsi_oversold", 35.0))
        self._stop_pct = float(params.get("stop_pct", 0.01))
        self._policy = session_policy

        self._bb = RollingBollinger(period=self._bb_period, std_mult=self._bb_std)
        self._rsi = WilderRsi(period=self._rsi_period)
        self._touched_win: deque[bool] = deque(maxlen=4)
        self._prev_rsi: float | None = None

    def on_bar(self, bar: BarEvent) -> BarSignal:
        bb_mid, bb_lower = self._bb.update(bar.close)
        rsi = self._rsi.update(bar.close)

        touched_now = (bb_lower is not None) and (bar.low <= bb_lower or bar.close <= bb_lower)
        self._touched_win.append(touched_now)
        touched_lower = any(self._touched_win)
        rsi_recovering = (
            self._prev_rsi is not None
            and rsi > self._rsi_oversold
            and self._prev_rsi <= self._rsi_oversold
        )
        self._prev_rsi = rsi

        in_window, is_eod = _window_flags(bar, _SEC_0945, self._policy)
        enter_long = (
            in_window
            and bb_lower is not None
            and bb_mid is not None
            and touched_lower
            and rsi_recovering
            and bar.close < bb_mid
        )
        # Base exit only: StrategyCore enforces max_hold_bars on actual held bars.
        exit_long = is_eod or (bb_mid is not None and bar.close >= bb_mid)

        raw_target = (
            (bb_mid - bar.close)
            if (bb_mid is not None and bb_mid > bar.close)
            else (bar.close * 0.015)
        )
        target_move = max(0.05, raw_target)
        bb_mid_val = bb_mid if bb_mid is not None else bar.close
        bb_lower_val = bb_lower if bb_lower is not None else bar.close

        if enter_long:
            reason = (
                f"RSI+BB reversion: close ${bar.close:.2f} near lower BB "
                f"${bb_lower_val:.2f}, RSI({self._rsi_period}) recovered to "
                f"{rsi:.1f} (> {self._rsi_oversold:.0f})"
            )
        elif is_eod:
            reason = "EOD flat window (>= 15:55 ET)"
        elif exit_long:
            reason = "Mean reversion target (BB mid) or max-hold reached"
        else:
            reason = "Hold / wait"

        return BarSignal(
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reason,
            target_move_per_share=target_move,
            stop_pct=self._stop_pct,
            indicators={
                "bb_mid": bb_mid_val,
                "bb_lower": bb_lower_val,
                "rsi": rsi,
            },
        )

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        return None


class MicroMomentumSignalEngine:
    """O(1) incremental bar + live L1 quote-tick engine for MicroMomentumStrategy."""

    def __init__(
        self,
        params: dict[str, float],
        session_policy: SessionPolicy | None = None,
    ) -> None:
        self._min_imbalance = float(params.get("min_imbalance", 0.25))
        self._min_vol_burst = float(params.get("min_vol_burst", 1.6))
        self._vol_window = max(3, int(params.get("vol_window", 10.0)))
        self._target_pct = float(params.get("target_pct", 0.008))
        self._stop_pct = float(params.get("stop_pct", 0.005))
        self._policy = session_policy

        self._rvol = RollingRvol(window=self._vol_window, min_periods=3)
        self._recent_vol_burst: float = 0.0
        self._recent_bar_ts_ns: int = 0

    def on_bar(self, bar: BarEvent) -> BarSignal:
        total_sz = bar.bid_size + bar.ask_size
        imbalance = ((bar.bid_size - bar.ask_size) / total_sz) if total_sz > 0 else 0.0
        vol_burst = self._rvol.update(bar.volume)
        self._recent_vol_burst = vol_burst
        self._recent_bar_ts_ns = bar.ts_utc_ns

        in_window, is_eod = _window_flags(bar, _SEC_0935, self._policy)
        enter_long = (
            in_window
            and imbalance >= self._min_imbalance
            and vol_burst >= self._min_vol_burst
            and bar.close >= bar.open
        )
        imbalance_flip = imbalance <= -self._min_imbalance
        exit_long = is_eod or imbalance_flip

        min_target = 0.001 if bar.close < 1.0 else 0.04
        target_move = max(min_target, bar.close * self._target_pct)

        if enter_long:
            reason = (
                f"Micro-momentum L1 burst: imbalance {imbalance:+.2f} >= {self._min_imbalance:.2f}, "
                f"vol_burst {vol_burst:.2f}x >= {self._min_vol_burst:.2f}x"
            )
        elif is_eod:
            reason = "EOD flat window (>= 15:55 ET)"
        elif imbalance_flip:
            reason = "L1 order-book imbalance flipped bearish"
        else:
            reason = "Hold / wait"

        return BarSignal(
            enter_long=enter_long,
            exit_long=exit_long,
            reason=reason,
            target_move_per_share=target_move,
            stop_pct=self._stop_pct,
            indicators={
                "imbalance": imbalance,
                "vol_burst": vol_burst,
            },
        )

    def evaluate_quote_entry(
        self,
        quote: QuoteEvent,
        min_increment_ticks: int | None = None,
    ) -> QuoteEntrySignal | None:
        if quote.bid_ticks <= 0 or quote.ask_ticks <= 0 or quote.ask_ticks < quote.bid_ticks:
            return None
        if self._recent_vol_burst < self._min_vol_burst:
            return None
        if self._recent_bar_ts_ns <= 0:
            return None
        delta_ns = quote.ts_utc_ns - self._recent_bar_ts_ns
        if delta_ns > _SIXTY_SECONDS_NS:
            return None
        total_sz = quote.bid_size + quote.ask_size
        imbalance = ((quote.bid_size - quote.ask_size) / total_sz) if total_sz > 0 else 0.0
        if imbalance < self._min_imbalance:
            return None

        limit_ticks = marketable_buy_limit_ticks(quote.ask_ticks, min_increment_ticks)
        min_target_ticks = 10 if quote.ask_ticks < DOLLAR_TICKS else 400
        pct_target_ticks = dollars_to_ticks((quote.ask_ticks / 10_000.0) * self._target_pct)
        target_move_ticks = max(min_target_ticks, pct_target_ticks)
        stop_ticks = stop_price_ticks(quote.ask_ticks, self._stop_pct)
        return QuoteEntrySignal(
            limit_price_ticks=limit_ticks,
            target_move_ticks=target_move_ticks,
            stop_price_ticks=stop_ticks,
            reason=(
                f"Live L1 micro-momentum: imbalance {imbalance:+.2f} >= {self._min_imbalance:.2f}, "
                f"vol_burst {self._recent_vol_burst:.2f}x"
            ),
            indicators={
                "imbalance": imbalance,
                "vol_burst": self._recent_vol_burst,
            },
        )


def create_signal_engine(
    strategy_name: str,
    params: dict[str, float],
    session_policy: SessionPolicy | None = None,
) -> SignalEngine:
    """Factory creating the O(1) incremental SignalEngine for any registered strategy."""
    if strategy_name == "vwap_pullback":
        return VwapPullbackSignalEngine(params, session_policy=session_policy)
    if strategy_name == "orb_breakout":
        return OrbBreakoutSignalEngine(params, session_policy=session_policy)
    if strategy_name == "rsi_bb_reversion":
        return RsiBbReversionSignalEngine(params, session_policy=session_policy)
    if strategy_name == "micro_momentum":
        return MicroMomentumSignalEngine(params, session_policy=session_policy)
    raise ValueError(f"Unknown strategy_name: {strategy_name!r}")
