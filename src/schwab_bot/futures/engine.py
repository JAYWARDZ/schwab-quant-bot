"""CME Micro Futures (MES / MNQ) Stage 1 intraday backtest engine with strict safety guardrails.

Mission Gate Alignment:
- Regulated traditional CME Globex equity index micro futures (MES = Micro S&P 500, MNQ = Micro Nasdaq-100).
- Conservative execution modeling: exact point multipliers, tick snapping, all-in commissions,
  per-side slippage, worst-case intra-bar stop-before-target ordering, 1-contract default cap,
  daily max-loss kill-switch, and mandatory 15:55 ET RTH flat (zero overnight gap risk).
- Evaluates both In-Sample (first half) and Out-of-Sample (second half) windows before any
  broker adapter or paper deployment is considered.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from schwab_bot.engine.ledger import UsMarketCalendar

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"

StrategyName = Literal["orb", "vwap_pullback", "vwap_reversion"]


@dataclass(frozen=True)
class FuturesContractSpec:
    """Exact CME Micro Futures contract specification and conservative friction model."""

    symbol: str
    yahoo_symbol: str
    databento_symbol: str
    multiplier_usd: float
    tick_size: float
    commission_per_side_usd: float
    slippage_ticks_per_side: int

    @property
    def tick_value_usd(self) -> float:
        return self.multiplier_usd * self.tick_size

    @property
    def round_trip_commission_usd(self) -> float:
        return 2.0 * self.commission_per_side_usd

    def round_to_tick(self, price: float) -> float:
        return round(price / self.tick_size) * self.tick_size


CME_MICRO_SPECS: dict[str, FuturesContractSpec] = {
    "MES": FuturesContractSpec(
        symbol="MES",
        yahoo_symbol="MES=F",
        databento_symbol="MES.v.0",
        multiplier_usd=5.0,
        tick_size=0.25,
        commission_per_side_usd=1.25,  # Conservative all-in ($2.50 RT)
        slippage_ticks_per_side=1,     # $1.25/side ($2.50 RT) -> $5.00 total RT friction
    ),
    "MNQ": FuturesContractSpec(
        symbol="MNQ",
        yahoo_symbol="MNQ=F",
        databento_symbol="MNQ.v.0",
        multiplier_usd=2.0,
        tick_size=0.25,
        commission_per_side_usd=1.25,  # Conservative all-in ($2.50 RT)
        slippage_ticks_per_side=2,     # $1.00/side ($2.00 RT) -> $4.50 total RT friction
    ),
}


@dataclass(frozen=True)
class FuturesBar:
    """Single OHLCV intraday futures bar with UTC timestamp."""

    ts_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class FuturesRiskConfig:
    """Mandatory Stage 1-3 futures safety guardrails (zero overnight holds, hard stops, daily lock)."""

    starting_equity_usd: float = 2000.0
    max_contracts: int = 1
    max_daily_loss_usd: float = 100.0
    max_trades_per_day: int = 2
    rth_start: time = time(9, 30)
    last_entry_time: time = time(15, 0)
    hard_flat_time: time = time(15, 55)
    atr_period: int = 14
    orb_minutes: int = 15
    stop_atr_mult: float = 1.5
    reward_risk_ratio: float = 2.0
    vwap_reversion_z: float = 2.0
    max_stop_usd: float = 100.0  # Reject setup if 1-contract hard stop exceeds max risk cap


@dataclass(frozen=True)
class FuturesTradeRecord:
    """Completed intraday futures trade with exact gross, cost, and net P&L."""

    trade_date: str
    symbol: str
    strategy: str
    side: Literal["LONG", "SHORT"]
    contracts: int
    entry_time_et: str
    exit_time_et: str
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    exit_reason: str
    gross_pnl_usd: float
    commission_usd: float
    slippage_usd: float
    net_pnl_usd: float


@dataclass(frozen=True)
class WindowMetrics:
    """Summary metrics for Full, In-Sample, or Out-of-Sample evaluation slice."""

    label: str
    trading_days: int
    trades: int
    win_rate_pct: float
    gross_pnl_usd: float
    total_costs_usd: float
    net_pnl_usd: float
    expectancy_usd: float
    profit_factor: float
    max_drawdown_usd: float
    max_drawdown_pct: float
    daily_kill_hits: int
    passed_stage1: bool


@dataclass
class FuturesBacktestReport:
    """Full Stage 1 backtest report for one CME Micro Futures symbol & strategy."""

    symbol: str
    strategy: str
    source: str
    bar_interval: str
    start_date: str
    end_date: str
    bars_rth: int
    starting_equity_usd: float
    ending_equity_usd: float
    full: WindowMetrics
    in_sample: WindowMetrics
    out_of_sample: WindowMetrics
    sample_trades: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fetch_yahoo_futures_bars(
    symbol: str,
    *,
    interval: str = "5m",
    range_str: str = "60d",
    timeout_sec: float = 15.0,
) -> list[FuturesBar]:
    """Fetch free historical intraday bars from Yahoo Finance v8 chart API ($0 cost)."""
    spec = CME_MICRO_SPECS[symbol.strip().upper()]
    with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
        resp = client.get(
            f"{DEFAULT_YAHOO_CHART_URL}/{spec.yahoo_symbol}",
            params={"interval": interval, "range": range_str, "includePrePost": "true"},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        chart = (resp.json() or {}).get("chart") or {}
        results = chart.get("result") or []
        if not results:
            raise RuntimeError(f"Yahoo Finance returned empty chart for {spec.yahoo_symbol}")
        res = results[0]
        timestamps = res.get("timestamp") or []
        quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
        opens = quote.get("open") or []
        highs = quote.get("high") or []
        lows = quote.get("low") or []
        closes = quote.get("close") or []
        vols = quote.get("volume") or []

    bars: list[FuturesBar] = []
    for i, raw_ts in enumerate(timestamps):
        if i >= len(opens) or i >= len(highs) or i >= len(lows) or i >= len(closes):
            continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        v = vols[i] if i < len(vols) else 0.0
        if o is None or h is None or l is None or c is None:
            continue
        o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
        if min(o_f, h_f, l_f, c_f) <= 0.0 or h_f < l_f:
            continue
        bars.append(
            FuturesBar(
                ts_utc=datetime.fromtimestamp(int(raw_ts), tz=timezone.utc),
                open=o_f,
                high=h_f,
                low=l_f,
                close=c_f,
                volume=max(0.0, float(v or 0.0)),
            )
        )
    bars.sort(key=lambda b: b.ts_utc)
    return bars


def save_bars_parquet(bars: list[FuturesBar], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "ts_utc": [b.ts_utc for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
        }
    )
    df.to_parquet(path, index=False)


def load_bars_parquet(path: Path) -> list[FuturesBar]:
    df = pd.read_parquet(path)
    out: list[FuturesBar] = []
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.ts_utc)
        if ts.tzinfo is None:
            ts = ts.tz_localize(timezone.utc)
        else:
            ts = ts.tz_convert(timezone.utc)
        out.append(
            FuturesBar(
                ts_utc=ts.to_pydatetime(),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
            )
        )
    out.sort(key=lambda b: b.ts_utc)
    return out


def load_or_fetch_futures_bars(
    symbol: str,
    *,
    cache_dir: Path,
    interval: str = "5m",
    range_str: str = "60d",
    refresh: bool = False,
) -> tuple[list[FuturesBar], str]:
    """Load cached futures Parquet bars or fetch free Yahoo Finance bars and cache them."""
    sym = symbol.strip().upper()
    cache_path = Path(cache_dir) / f"{sym}_{interval}_{range_str}.parquet"
    if cache_path.exists() and not refresh:
        return load_bars_parquet(cache_path), f"cache:{cache_path.name}"
    bars = fetch_yahoo_futures_bars(sym, interval=interval, range_str=range_str)
    if bars:
        save_bars_parquet(bars, cache_path)
    return bars, f"yahoo:{CME_MICRO_SPECS[sym].yahoo_symbol}({interval},{range_str})"


def _compute_window_metrics(
    label: str,
    trades: list[FuturesTradeRecord],
    trading_days: int,
    starting_equity_usd: float,
    daily_kill_hits: int,
) -> WindowMetrics:
    n = len(trades)
    if n == 0:
        return WindowMetrics(
            label=label,
            trading_days=trading_days,
            trades=0,
            win_rate_pct=0.0,
            gross_pnl_usd=0.0,
            total_costs_usd=0.0,
            net_pnl_usd=0.0,
            expectancy_usd=0.0,
            profit_factor=0.0,
            max_drawdown_usd=0.0,
            max_drawdown_pct=0.0,
            daily_kill_hits=daily_kill_hits,
            passed_stage1=False,
        )

    gross = sum(t.gross_pnl_usd for t in trades)
    costs = sum(t.commission_usd + t.slippage_usd for t in trades)
    net = sum(t.net_pnl_usd for t in trades)
    wins = sum(1 for t in trades if t.net_pnl_usd > 0.0)
    gross_wins = sum(t.net_pnl_usd for t in trades if t.net_pnl_usd > 0.0)
    gross_losses = abs(sum(t.net_pnl_usd for t in trades if t.net_pnl_usd < 0.0))
    pf = (gross_wins / gross_losses) if gross_losses > 1e-9 else (99.0 if gross_wins > 0.0 else 0.0)

    eq = starting_equity_usd
    peak = starting_equity_usd
    max_dd_usd = 0.0
    max_dd_pct = 0.0
    for t in trades:
        eq += t.net_pnl_usd
        if eq > peak:
            peak = eq
        dd = peak - eq
        if dd > max_dd_usd:
            max_dd_usd = dd
        dd_pct = (dd / peak) * 100.0 if peak > 0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    passed = net > 0.0 and pf >= 1.15 and max_dd_pct <= 15.0 and n >= 8
    return WindowMetrics(
        label=label,
        trading_days=trading_days,
        trades=n,
        win_rate_pct=round((wins / n) * 100.0, 2),
        gross_pnl_usd=round(gross, 2),
        total_costs_usd=round(costs, 2),
        net_pnl_usd=round(net, 2),
        expectancy_usd=round(net / n, 2),
        profit_factor=round(pf, 3),
        max_drawdown_usd=round(max_dd_usd, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        daily_kill_hits=daily_kill_hits,
        passed_stage1=passed,
    )


_EARLY_CLOSE_HARD_FLAT_ET = time(12, 55)
_EARLY_CLOSE_LAST_ENTRY_ET = time(12, 0)


def _group_rth_days(
    bars: list[FuturesBar],
    cfg: FuturesRiskConfig,
    calendar: UsMarketCalendar | None = None,
) -> dict[date, list[tuple[datetime, FuturesBar]]]:
    cal = calendar or UsMarketCalendar()
    days: dict[date, list[tuple[datetime, FuturesBar]]] = {}
    for b in bars:
        dt_et = b.ts_utc.astimezone(ET_TZ)
        d_et = dt_et.date()
        if not cal.is_trading_day(d_et):
            continue
        t_et = dt_et.time()
        day_hard_flat = (
            min(cfg.hard_flat_time, _EARLY_CLOSE_HARD_FLAT_ET)
            if cal.is_early_close(d_et)
            else cfg.hard_flat_time
        )
        if cfg.rth_start <= t_et <= day_hard_flat:
            days.setdefault(d_et, []).append((dt_et, b))
    return dict(sorted(days.items()))


def run_futures_backtest(
    bars: list[FuturesBar],
    *,
    symbol: str,
    strategy: StrategyName,
    risk: FuturesRiskConfig | None = None,
    source: str = "custom",
    bar_interval: str = "5m",
) -> FuturesBacktestReport:
    """Run a strict, zero-lookahead intraday RTH backtest with hard stops and daily kill-switch."""
    sym = symbol.strip().upper()
    if sym not in CME_MICRO_SPECS:
        raise ValueError(f"Unsupported CME Micro Futures symbol: {sym}")
    spec = CME_MICRO_SPECS[sym]
    cfg = risk or FuturesRiskConfig()
    contracts = max(1, int(cfg.max_contracts))
    slip_pts = spec.slippage_ticks_per_side * spec.tick_size

    cal = UsMarketCalendar()
    rth_days = _group_rth_days(bars, cfg, calendar=cal)
    all_dates = list(rth_days.keys())
    if not all_dates:
        raise RuntimeError(f"No RTH bars found for {sym}")

    split_idx = max(1, len(all_dates) // 2)
    is_dates = set(all_dates[:split_idx])
    oos_dates = set(all_dates[split_idx:])

    trades: list[FuturesTradeRecord] = []
    kill_hits_by_date: set[date] = set()
    total_rth_bars = 0

    for trade_dt, day_bars in rth_days.items():
        total_rth_bars += len(day_bars)
        if len(day_bars) < 6:
            continue

        day_pnl = 0.0
        day_trades = 0
        day_locked = False

        # Intraday state reset cleanly at 09:30 ET every morning
        cum_pv = 0.0
        cum_vol = 0.0
        vwap_sq_diffs: list[float] = []
        trs: list[float] = []
        prev_close: float | None = None

        orb_high = -math.inf
        orb_low = math.inf
        orb_ready = False
        orb_end_minute = cfg.rth_start.hour * 60 + cfg.rth_start.minute + cfg.orb_minutes

        # Open position state (strictly single-position intraday, max_contracts capped)
        pos_side: Literal["LONG", "SHORT"] | None = None
        entry_px = 0.0
        entry_time_et = ""
        stop_px = 0.0
        target_px = 0.0
        prev_bar_close: float | None = None
        prev_bar_vwap: float | None = None

        def _close_position(raw_exit_px: float, exit_dt_et: datetime, reason: str) -> None:
            nonlocal pos_side, day_pnl, day_locked
            assert pos_side is not None
            # Apply conservative adverse exit slippage
            if pos_side == "LONG":
                fill_exit = spec.round_to_tick(raw_exit_px - slip_pts)
                pts = fill_exit - entry_px
            else:
                fill_exit = spec.round_to_tick(raw_exit_px + slip_pts)
                pts = entry_px - fill_exit

            # Slippage dollars across both entry & exit legs
            slippage_usd = 2.0 * slip_pts * spec.multiplier_usd * contracts
            # Gross PnL before commissions and slippage (so net = gross - commission - slippage)
            gross_pts = (raw_exit_px - (entry_px - slip_pts)) if pos_side == "LONG" else ((entry_px + slip_pts) - raw_exit_px)
            gross_usd = gross_pts * spec.multiplier_usd * contracts
            comm_usd = spec.round_trip_commission_usd * contracts
            net_usd = (pts * spec.multiplier_usd * contracts) - comm_usd

            trades.append(
                FuturesTradeRecord(
                    trade_date=trade_dt.isoformat(),
                    symbol=sym,
                    strategy=strategy,
                    side=pos_side,
                    contracts=contracts,
                    entry_time_et=entry_time_et,
                    exit_time_et=exit_dt_et.strftime("%H:%M"),
                    entry_price=round(entry_px, 4),
                    exit_price=round(fill_exit, 4),
                    stop_price=round(stop_px, 4),
                    target_price=round(target_px, 4),
                    exit_reason=reason,
                    gross_pnl_usd=round(gross_usd, 2),
                    commission_usd=round(comm_usd, 2),
                    slippage_usd=round(slippage_usd, 2),
                    net_pnl_usd=round(net_usd, 2),
                )
            )
            day_pnl += net_usd
            if day_pnl <= -abs(cfg.max_daily_loss_usd):
                day_locked = True
                kill_hits_by_date.add(trade_dt)
            pos_side = None

        is_early_close_day = cal.is_early_close(trade_dt)
        day_hard_flat_time = (
            min(cfg.hard_flat_time, _EARLY_CLOSE_HARD_FLAT_ET)
            if is_early_close_day
            else cfg.hard_flat_time
        )
        day_last_entry_time = (
            min(cfg.last_entry_time, _EARLY_CLOSE_LAST_ENTRY_ET)
            if is_early_close_day
            else cfg.last_entry_time
        )
        eod_reason = "EOD_FLAT_EARLY_1255" if is_early_close_day else "EOD_FLAT_1555"

        for idx, (dt_et, bar) in enumerate(day_bars):
            t_et = dt_et.time()
            bar_min = t_et.hour * 60 + t_et.minute
            is_last_bar = (idx == len(day_bars) - 1) or (t_et >= day_hard_flat_time)

            # 1. Manage existing open position FIRST (worst-case intra-bar: stop checked BEFORE target;
            #    account honestly for gaps through resting stops via min(stop, open) / max(stop, open))
            if pos_side is not None:
                if pos_side == "LONG":
                    if bar.low <= stop_px:
                        _close_position(min(stop_px, bar.open), dt_et, "HARD_STOP")
                    elif bar.high >= target_px:
                        _close_position(target_px, dt_et, "TAKE_PROFIT")
                    elif is_last_bar:
                        _close_position(bar.close, dt_et, eod_reason)
                else:
                    if bar.high >= stop_px:
                        _close_position(max(stop_px, bar.open), dt_et, "HARD_STOP")
                    elif bar.low <= target_px:
                        _close_position(target_px, dt_et, "TAKE_PROFIT")
                    elif is_last_bar:
                        _close_position(bar.close, dt_et, eod_reason)

            # 2. Update intraday indicators (VWAP, ATR, Opening Range) using current closed bar
            typical = (bar.high + bar.low + bar.close) / 3.0
            eff_vol = bar.volume if bar.volume > 0.0 else 1.0
            cum_pv += typical * eff_vol
            cum_vol += eff_vol
            vwap = cum_pv / cum_vol
            vwap_sq_diffs.append((bar.close - vwap) ** 2)
            vwap_std = math.sqrt(sum(vwap_sq_diffs[-20:]) / max(1, len(vwap_sq_diffs[-20:])))

            tr = (
                bar.high - bar.low
                if prev_close is None
                else max(bar.high - bar.low, abs(bar.high - prev_close), abs(bar.low - prev_close))
            )
            trs.append(tr)
            atr = sum(trs[-cfg.atr_period :]) / max(1, len(trs[-cfg.atr_period :]))

            if bar_min < orb_end_minute:
                orb_high = max(orb_high, bar.high)
                orb_low = min(orb_low, bar.low)
            else:
                if orb_high > orb_low:
                    orb_ready = True

            # 3. Evaluate new entry at bar close (fill on next bar open / current close + adverse slippage)
            # Only enter if flat, not daily-locked, under max trades/day, and before last_entry_time
            if (
                pos_side is None
                and not day_locked
                and day_trades < cfg.max_trades_per_day
                and not is_last_bar
                and t_et <= day_last_entry_time
                and atr > 0.0
                and idx < len(day_bars) - 1
            ):
                signal: Literal["LONG", "SHORT"] | None = None
                custom_target: float | None = None

                if strategy == "orb" and orb_ready:
                    orb_range = orb_high - orb_low
                    # Skip dead tiny ranges or blown-out opening spikes (> 4x ATR)
                    if 0.5 * atr <= orb_range <= 4.0 * atr:
                        if bar.close > orb_high and bar.close > vwap and (prev_bar_close is None or prev_bar_close <= orb_high):
                            signal = "LONG"
                        elif bar.close < orb_low and bar.close < vwap and (prev_bar_close is None or prev_bar_close >= orb_low):
                            signal = "SHORT"

                elif strategy == "vwap_pullback" and len(trs) >= 6 and prev_bar_close is not None and prev_bar_vwap is not None:
                    # Trend pullback: price dipped to/through VWAP and rejected back in trend direction
                    if bar.low <= vwap <= bar.close and bar.close > bar.open and prev_bar_close > prev_bar_vwap:
                        signal = "LONG"
                    elif bar.high >= vwap >= bar.close and bar.close < bar.open and prev_bar_close < prev_bar_vwap:
                        signal = "SHORT"

                elif strategy == "vwap_reversion" and len(trs) >= 12 and vwap_std > 0.0 and t_et >= time(10, 30):
                    z = (bar.close - vwap) / vwap_std
                    if z <= -cfg.vwap_reversion_z and bar.close > bar.open:
                        signal = "LONG"
                        custom_target = vwap
                    elif z >= cfg.vwap_reversion_z and bar.close < bar.open:
                        signal = "SHORT"
                        custom_target = vwap

                if signal is not None:
                    # Zero-lookahead fill on next bar's open + adverse slippage
                    next_dt_et, next_bar = day_bars[idx + 1]
                    stop_dist = max(spec.tick_size * 4.0, spec.round_to_tick(atr * cfg.stop_atr_mult))
                    stop_risk_usd = stop_dist * spec.multiplier_usd * contracts
                    if stop_risk_usd <= cfg.max_stop_usd:
                        raw_entry = next_bar.open
                        if signal == "LONG":
                            entry_px = spec.round_to_tick(raw_entry + slip_pts)
                            stop_px = spec.round_to_tick(entry_px - stop_dist)
                            default_tgt = spec.round_to_tick(entry_px + stop_dist * cfg.reward_risk_ratio)
                            target_px = (
                                spec.round_to_tick(custom_target)
                                if (custom_target is not None and custom_target > entry_px + spec.tick_size * 4.0)
                                else default_tgt
                            )
                        else:
                            entry_px = spec.round_to_tick(raw_entry - slip_pts)
                            stop_px = spec.round_to_tick(entry_px + stop_dist)
                            default_tgt = spec.round_to_tick(entry_px - stop_dist * cfg.reward_risk_ratio)
                            target_px = (
                                spec.round_to_tick(custom_target)
                                if (custom_target is not None and custom_target < entry_px - spec.tick_size * 4.0)
                                else default_tgt
                            )
                        pos_side = signal
                        entry_time_et = next_dt_et.strftime("%H:%M")
                        day_trades += 1

            prev_close = bar.close
            prev_bar_close = bar.close
            prev_bar_vwap = vwap

        # Safety invariant: never carry an open position overnight
        assert pos_side is None, f"Overnight carry invariant violated on {trade_dt}"

    is_trades = [t for t in trades if date.fromisoformat(t.trade_date) in is_dates]
    oos_trades = [t for t in trades if date.fromisoformat(t.trade_date) in oos_dates]

    full_m = _compute_window_metrics("FULL", trades, len(all_dates), cfg.starting_equity_usd, len(kill_hits_by_date))
    is_m = _compute_window_metrics(
        "IN_SAMPLE", is_trades, len(is_dates), cfg.starting_equity_usd, len(kill_hits_by_date & is_dates)
    )
    oos_m = _compute_window_metrics(
        "OUT_OF_SAMPLE", oos_trades, len(oos_dates), cfg.starting_equity_usd, len(kill_hits_by_date & oos_dates)
    )

    return FuturesBacktestReport(
        symbol=sym,
        strategy=strategy,
        source=source,
        bar_interval=bar_interval,
        start_date=all_dates[0].isoformat(),
        end_date=all_dates[-1].isoformat(),
        bars_rth=total_rth_bars,
        starting_equity_usd=cfg.starting_equity_usd,
        ending_equity_usd=round(cfg.starting_equity_usd + full_m.net_pnl_usd, 2),
        full=full_m,
        in_sample=is_m,
        out_of_sample=oos_m,
        sample_trades=[asdict(t) for t in trades[-20:]],
    )


def run_futures_strategy_suite(
    *,
    symbols: tuple[str, ...] = ("MES", "MNQ"),
    strategies: tuple[StrategyName, ...] = ("orb", "vwap_pullback", "vwap_reversion"),
    data_dir: Path,
    risk: FuturesRiskConfig | None = None,
    interval: str = "5m",
    range_str: str = "60d",
    refresh: bool = False,
) -> list[FuturesBacktestReport]:
    """Run all Stage 1 CME Micro Futures strategies head-to-head and persist summary JSON."""
    cache_dir = Path(data_dir) / "cache" / "futures"
    reports: list[FuturesBacktestReport] = []
    for sym in symbols:
        bars, src = load_or_fetch_futures_bars(
            sym,
            cache_dir=cache_dir,
            interval=interval,
            range_str=range_str,
            refresh=refresh,
        )
        for strat in strategies:
            reports.append(
                run_futures_backtest(
                    bars,
                    symbol=sym,
                    strategy=strat,
                    risk=risk,
                    source=src,
                    bar_interval=interval,
                )
            )
    out_path = Path(data_dir) / "futures_stage1_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([r.to_dict() for r in reports], indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return reports
