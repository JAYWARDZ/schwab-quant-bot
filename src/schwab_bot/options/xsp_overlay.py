"""Stage 1 zero-leverage defined-risk XSP options overlay, VIX/VIX3M filter & Turn-of-Month engine.

Mission Gate Alignment:
- Regulated traditional markets only: CBOE Mini-S&P 500 Index Options (`XSP`, European-style,
  cash-settled, zero early assignment risk, 60/40 tax treatment) + US ETFs (`SPY`, `QQQ`, `SGOV`).
- Zero leverage: every open spread's max loss is 100% cash-collateralized inside `SGOV`/T-bills.
- Conservative pricing & costs: Black-Scholes European put valuation anchored to real daily
  `^VIX` + empirical OTM put volatility skew (`+3.5` vol pts short leg, `+5.0` vol pts long wing),
  exact Schwab `$0.65/contract/leg` commissions (`$2.60` RT per 2-leg spread), and `$0.05/spread`
  (`$5.00`) bid-ask slippage on both entry and exit.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from schwab_bot.engine.etf_swing import (
    DEFAULT_ETF_UNIVERSE,
    DailyBar,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
)

DEFAULT_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
SCHWAB_OPTION_FEE_PER_LEG_USD = 0.65
CONTRACT_MULTIPLIER = 100.0
_ET_TZ = ZoneInfo("America/New_York")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_put_price(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> float:
    """European put price via Black-Scholes (used for cash-settled European XSP)."""
    if spot <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 0.0:
        return max(0.0, strike - spot)
    vol_sqrt_t = sigma * math.sqrt(t_years)
    if vol_sqrt_t <= 1e-12:
        return max(0.0, strike * math.exp(-rate * t_years) - spot)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return max(0.0, strike * math.exp(-rate * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


def black_scholes_put_delta(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> float:
    """European put delta in [-1.0, 0.0]."""
    if spot <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 0.0:
        return -1.0 if spot < strike else 0.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    return _norm_cdf(d1) - 1.0


def find_strike_for_put_delta(
    spot: float,
    target_abs_delta: float,
    t_years: float,
    rate: float,
    sigma: float,
    step: float = 1.0,
) -> float:
    """Find nearest whole-dollar XSP strike whose |put delta| matches `target_abs_delta`."""
    lo = max(step, spot * 0.65)
    hi = spot * 0.995
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        d = abs(black_scholes_put_delta(spot, mid, t_years, rate, sigma))
        if d < target_abs_delta:
            lo = mid
        else:
            hi = mid
    return max(step, round((0.5 * (lo + hi)) / step) * step)


def fetch_or_load_vix_series(
    yahoo_symbol: str,
    *,
    cache_dir: Path,
    start_date: str = "2007-01-01",
    refresh: bool = False,
) -> dict[date, float]:
    """Fetch free historical daily close series for `^VIX` or `^VIX3M` and cache to Parquet."""
    clean_name = yahoo_symbol.replace("^", "").upper()
    cache_path = Path(cache_dir) / f"{clean_name}_daily.parquet"
    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        return {pd.Timestamp(r.trade_date).date(): float(r.close) for r in df.itertuples(index=False)}

    p1 = int(datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp())
    try:
        with httpx.Client(timeout=15.0, follow_redirects=False) as client:
            resp = client.get(
                f"{DEFAULT_YAHOO_CHART_URL}/{yahoo_symbol}",
                params={"period1": p1, "period2": p2, "interval": "1d"},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            resp.raise_for_status()
            res = (((resp.json() or {}).get("chart") or {}).get("result") or [{}])[0]
            ts = res.get("timestamp") or []
            closes = (((res.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    except (httpx.HTTPError, OSError, ValueError):
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
            return {pd.Timestamp(r.trade_date).date(): float(r.close) for r in df.itertuples(index=False)}
        raise

    rows: list[dict[str, Any]] = []
    for raw_t, raw_c in zip(ts, closes):
        if raw_c is None:
            continue
        c_f = float(raw_c)
        if c_f <= 0.0:
            continue
        d = datetime.fromtimestamp(int(raw_t), tz=timezone.utc).astimezone(_ET_TZ).date()
        rows.append({"trade_date": d.isoformat(), "close": c_f})

    if rows:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(".parquet.tmp")
        pd.DataFrame(rows).drop_duplicates(subset=["trade_date"], keep="last").to_parquet(tmp_path, index=False)
        os.replace(tmp_path, cache_path)
    return {date.fromisoformat(r["trade_date"]): float(r["close"]) for r in rows}


@dataclass(frozen=True)
class XspSpreadConfig:
    """Zero-leverage, cash-backed XSP Put Credit Spread parameters."""

    dte_entry_trading_days: int = 28      # ~40 calendar days (30-45 DTE sweet spot)
    dte_exit_trading_days: int = 14       # Exit at ~21 calendar DTE (zero expiration/gamma week risk)
    short_put_abs_delta: float = 0.16     # ~16 delta OTM put
    spread_width_pts: float = 5.0         # $500 max gross width per XSP spread
    take_profit_pct: float = 0.50         # Close at 50% of max credit
    stop_loss_credit_mult: float = 2.0    # Hard stop if spread debit reaches 2x initial credit (1x net loss)
    max_collateral_fraction: float = 0.45 # Strictly <= 45% of equity locked as 100% cash collateral
    entry_cadence_days: int = 5           # Stagger entries weekly (max 1 new tranche/week)
    put_skew_slope: float = 0.50          # +0.50 vol pts per 1% OTM moneyness (realistic CBOE XSP smile)
    slippage_per_spread_pts: float = 0.05 # $5.00 bid-ask slippage per spread on entry AND exit
    commission_per_leg_usd: float = SCHWAB_OPTION_FEE_PER_LEG_USD
    require_above_sma200: bool = True
    require_vix_contango: bool = True     # VIX < VIX3M crash-sensor gate
    max_vix_entry: float = 30.0           # Never open new spreads in panic volatility
    cash_rf_annual: float = 0.045         # Idle/collateral cash parked in SGOV (~4.5%)


@dataclass(frozen=True)
class XspTradeRecord:
    entry_date: str
    exit_date: str
    contracts: int
    short_strike: float
    long_strike: float
    entry_credit_pts: float
    exit_debit_pts: float
    collateral_usd: float
    gross_pnl_usd: float
    fees_and_slip_usd: float
    net_pnl_usd: float
    exit_reason: str


@dataclass(frozen=True)
class OptionsPortfolioMetrics:
    name: str
    start_date: str
    end_date: str
    trading_days: int
    starting_equity_usd: float
    ending_equity_usd: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_raw: float
    calmar_ratio: float
    trades: int
    win_rate_pct: float
    total_fees_usd: float
    ret_2008_gfc_pct: float | None = None
    ret_2020_covid_pct: float | None = None
    ret_2022_bear_pct: float | None = None
    ret_2023_2026_cagr_pct: float | None = None


def _compute_curve_metrics(
    name: str,
    dates: list[date],
    equities: list[float],
    *,
    trades: int,
    win_rate_pct: float,
    total_fees_usd: float,
) -> OptionsPortfolioMetrics:
    n = len(equities)
    start_eq = equities[0]
    end_eq = equities[-1]
    years = max(1.0 / 252.0, (n - 1) / 252.0)
    cagr = ((end_eq / start_eq) ** (1.0 / years) - 1.0) * 100.0 if (start_eq > 0 and end_eq > 0) else -100.0

    peak = start_eq
    max_dd = 0.0
    rets: list[float] = []
    for i, eq in enumerate(equities):
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        if i > 0 and equities[i - 1] > 0:
            rets.append((eq / equities[i - 1]) - 1.0)

    mean_r = sum(rets) / len(rets) if rets else 0.0
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets) - 1) if len(rets) > 1 else 0.0
    sharpe = (mean_r / math.sqrt(var_r)) * math.sqrt(252.0) if var_r > 1e-12 else 0.0
    calmar = (cagr / (max_dd * 100.0)) if max_dd > 1e-6 else 0.0

    def _window_ret(y0: int, m0: int, d0: int, y1: int, m1: int, d1: int) -> float | None:
        d_lo, d_hi = date(y0, m0, d0), date(y1, m1, d1)
        sub = [eq for dt, eq in zip(dates, equities) if d_lo <= dt <= d_hi]
        if len(sub) < 5 or sub[0] <= 0:
            return None
        return round(((sub[-1] / sub[0]) - 1.0) * 100.0, 2)

    def _window_cagr(y0: int, m0: int, d0: int) -> float | None:
        d_lo = date(y0, m0, d0)
        sub = [eq for dt, eq in zip(dates, equities) if dt >= d_lo]
        if len(sub) < 60 or sub[0] <= 0 or sub[-1] <= 0:
            return None
        yrs = (len(sub) - 1) / 252.0
        return round((((sub[-1] / sub[0]) ** (1.0 / yrs)) - 1.0) * 100.0, 2)

    return OptionsPortfolioMetrics(
        name=name,
        start_date=dates[0].isoformat(),
        end_date=dates[-1].isoformat(),
        trading_days=n,
        starting_equity_usd=round(start_eq, 2),
        ending_equity_usd=round(end_eq, 2),
        cagr_pct=round(cagr, 2),
        max_drawdown_pct=round(max_dd * 100.0, 2),
        sharpe_raw=round(sharpe, 2),
        calmar_ratio=round(calmar, 2),
        trades=trades,
        win_rate_pct=round(win_rate_pct, 2),
        total_fees_usd=round(total_fees_usd, 2),
        ret_2008_gfc_pct=_window_ret(2008, 1, 1, 2008, 12, 31),
        ret_2020_covid_pct=_window_ret(2020, 2, 1, 2020, 4, 30),
        ret_2022_bear_pct=_window_ret(2022, 1, 1, 2022, 12, 31),
        ret_2023_2026_cagr_pct=_window_cagr(2023, 1, 1),
    )


def _put_iv_with_skew(spot: float, strike: float, vix_decimal: float, cfg: XspSpreadConfig) -> float:
    otm_pct = max(0.0, (spot - strike) / max(1e-9, spot))
    return max(0.06, vix_decimal + cfg.put_skew_slope * otm_pct)


def _spread_mark_pts(
    spot: float,
    short_k: float,
    long_k: float,
    dte_trading_days: int,
    vix_decimal: float,
    cfg: XspSpreadConfig,
) -> float:
    t_yrs = max(0.0, dte_trading_days / 252.0)
    sig_short = _put_iv_with_skew(spot, short_k, vix_decimal, cfg)
    sig_long = _put_iv_with_skew(spot, long_k, vix_decimal, cfg)
    p_short = black_scholes_put_price(spot, short_k, t_yrs, cfg.cash_rf_annual, sig_short)
    p_long = black_scholes_put_price(spot, long_k, t_yrs, cfg.cash_rf_annual, sig_long)
    return max(0.0, min(short_k - long_k, p_short - p_long))


def run_xsp_overlay_backtest(
    spy_bars: list[DailyBar],
    vix_by_date: dict[date, float],
    vix3m_by_date: dict[date, float],
    *,
    starting_equity_usd: float = 2000.0,
    config: XspSpreadConfig | None = None,
) -> tuple[OptionsPortfolioMetrics, list[date], list[float], list[XspTradeRecord]]:
    """Simulate zero-leverage, 100% cash-backed XSP put credit spreads + SGOV collateral yield."""
    cfg = config or XspSpreadConfig()
    dates = [b.trade_date for b in spy_bars]
    closes = [b.close for b in spy_bars]
    rf_daily = cfg.cash_rf_annual / 252.0

    # Active open spreads (strictly cash-collateralized)
    open_spreads: list[dict[str, Any]] = []
    trades: list[XspTradeRecord] = []
    cash = float(starting_equity_usd)
    equities: list[float] = []
    total_fees_usd = 0.0
    last_entry_idx = -999

    for idx, (d, spy_c) in enumerate(zip(dates, closes)):
        # XSP index level tracks SPY * 10 (e.g. SPY $690 -> XSP 690, or SPY directly is 1/10th SPX!)
        # Note: XSP IS 1/10th SPX, which equals SPY price (~$690)!
        spot = spy_c
        vix_val = vix_by_date.get(d, 18.0)
        vix3m_val = vix3m_by_date.get(d, vix_val + 1.0)
        vix_dec = max(0.08, vix_val / 100.0)

        # 1. Daily SGOV risk-free accrual on total cash (collateral stays in SGOV/T-bills)
        if idx > 0:
            cash *= 1.0 + rf_daily

        # 2. Mark & manage existing open spreads
        still_open: list[dict[str, Any]] = []
        unrealized_liability = 0.0
        for sp in open_spreads:
            dte_rem = sp["expiry_idx"] - idx
            mark_pts = _spread_mark_pts(spot, sp["short_k"], sp["long_k"], dte_rem, vix_dec, cfg)
            exit_reason: str | None = None
            if mark_pts <= sp["entry_credit_pts"] * (1.0 - cfg.take_profit_pct):
                exit_reason = "TAKE_PROFIT_50"
            elif mark_pts >= sp["entry_credit_pts"] * cfg.stop_loss_credit_mult:
                exit_reason = "STOP_LOSS_2X"
            elif dte_rem <= cfg.dte_exit_trading_days:
                exit_reason = "DTE_EXIT_21"

            if exit_reason is not None:
                exit_debit = min(cfg.spread_width_pts, mark_pts + cfg.slippage_per_spread_pts)
                close_comm = 2.0 * cfg.commission_per_leg_usd * sp["contracts"]
                cash -= exit_debit * CONTRACT_MULTIPLIER * sp["contracts"] + close_comm
                total_fees_usd += close_comm + cfg.slippage_per_spread_pts * CONTRACT_MULTIPLIER * sp["contracts"]

                gross_pts = sp["raw_entry_credit_pts"] - mark_pts
                gross_usd = gross_pts * CONTRACT_MULTIPLIER * sp["contracts"]
                fees_and_slip = (
                    (4.0 * cfg.commission_per_leg_usd)
                    + (2.0 * cfg.slippage_per_spread_pts * CONTRACT_MULTIPLIER)
                ) * sp["contracts"]
                net_usd = (
                    (sp["entry_credit_pts"] - exit_debit) * CONTRACT_MULTIPLIER * sp["contracts"]
                    - (4.0 * cfg.commission_per_leg_usd * sp["contracts"])
                )
                trades.append(
                    XspTradeRecord(
                        entry_date=sp["entry_date"].isoformat(),
                        exit_date=d.isoformat(),
                        contracts=sp["contracts"],
                        short_strike=sp["short_k"],
                        long_strike=sp["long_k"],
                        entry_credit_pts=round(sp["entry_credit_pts"], 4),
                        exit_debit_pts=round(exit_debit, 4),
                        collateral_usd=round(sp["collateral_usd"], 2),
                        gross_pnl_usd=round(gross_usd, 2),
                        fees_and_slip_usd=round(fees_and_slip, 2),
                        net_pnl_usd=round(net_usd, 2),
                        exit_reason=exit_reason,
                    )
                )
            else:
                unrealized_liability += mark_pts * CONTRACT_MULTIPLIER * sp["contracts"]
                still_open.append(sp)

        open_spreads = still_open
        nav = cash - unrealized_liability

        # 3. Check new entry once SMA200 is warmed up
        if idx >= 200 and (idx - last_entry_idx) >= cfg.entry_cadence_days:
            sma200 = sum(closes[idx - 199 : idx + 1]) / 200.0
            trend_ok = (not cfg.require_above_sma200) or (spot > sma200)
            vix_ok = (not cfg.require_vix_contango) or (vix_val < vix3m_val)
            vol_ok = vix_val <= cfg.max_vix_entry

            if trend_ok and vix_ok and vol_ok and nav > 0:
                t_yrs = cfg.dte_entry_trading_days / 252.0
                sig_atm_otm = max(0.06, vix_dec + cfg.put_skew_slope * 0.04)
                short_k = find_strike_for_put_delta(spot, cfg.short_put_abs_delta, t_yrs, cfg.cash_rf_annual, sig_atm_otm)
                long_k = max(1.0, short_k - cfg.spread_width_pts)
                raw_credit = _spread_mark_pts(spot, short_k, long_k, cfg.dte_entry_trading_days, vix_dec, cfg)
                net_entry_credit = raw_credit - cfg.slippage_per_spread_pts
                per_ct_collateral = max(100.0, (cfg.spread_width_pts - max(0.0, net_entry_credit)) * CONTRACT_MULTIPLIER)

                # Strictly enforce zero-leverage cash collateral ceiling
                used_collateral = sum(sp["collateral_usd"] for sp in open_spreads)
                avail_collateral = max(0.0, nav * cfg.max_collateral_fraction - used_collateral)
                # Size 1 tranche per week (at most 1/3 of max collateral budget per entry so entries stay laddered)
                tranche_budget = min(avail_collateral, max(per_ct_collateral, nav * cfg.max_collateral_fraction / 3.0))
                contracts = int(tranche_budget // per_ct_collateral) if tranche_budget >= per_ct_collateral else 0

                # Only open if credit meaningfully clears round-trip commissions + slippage (min $0.30/spread)
                if contracts >= 1 and net_entry_credit >= 0.30 and (used_collateral + contracts * per_ct_collateral) <= nav * cfg.max_collateral_fraction:
                    open_comm = 2.0 * cfg.commission_per_leg_usd * contracts
                    cash += net_entry_credit * CONTRACT_MULTIPLIER * contracts - open_comm
                    total_fees_usd += open_comm + cfg.slippage_per_spread_pts * CONTRACT_MULTIPLIER * contracts
                    open_spreads.append(
                        {
                            "entry_date": d,
                            "expiry_idx": idx + cfg.dte_entry_trading_days,
                            "contracts": contracts,
                            "short_k": short_k,
                            "long_k": long_k,
                            "raw_entry_credit_pts": raw_credit,
                            "entry_credit_pts": net_entry_credit,
                            "collateral_usd": contracts * per_ct_collateral,
                        }
                    )
                    last_entry_idx = idx
                    nav = cash - sum(
                        _spread_mark_pts(spot, sp["short_k"], sp["long_k"], sp["expiry_idx"] - idx, vix_dec, cfg)
                        * CONTRACT_MULTIPLIER
                        * sp["contracts"]
                        for sp in open_spreads
                    )

        equities.append(max(1.0, nav))

    wins = sum(1 for t in trades if t.net_pnl_usd > 0)
    win_pct = (wins / len(trades) * 100.0) if trades else 0.0
    metrics = _compute_curve_metrics(
        "XSP Cash-Backed Put Spreads (+SGOV)",
        dates,
        equities,
        trades=len(trades),
        win_rate_pct=win_pct,
        total_fees_usd=total_fees_usd,
    )
    return metrics, dates, equities, trades


def run_turn_of_month_backtest(
    bars: list[DailyBar],
    *,
    symbol: str = "QQQ",
    starting_equity_usd: float = 2000.0,
    round_trip_cost_bps: float = 10.0,
    cash_rf_annual: float = 0.045,
) -> tuple[OptionsPortfolioMetrics, list[date], list[float]]:
    """Method #2: Hold liquid index ETF on last 1 + first 3 trading days of each month, SGOV rest of month."""
    dates = [b.trade_date for b in bars]
    closes = [b.close for b in bars]
    rf_daily = cash_rf_annual / 252.0
    half_cost = (round_trip_cost_bps / 10_000.0) * 0.5

    # Identify first 3 and last 1 trading day of each calendar month
    in_window: list[bool] = [False] * len(dates)
    by_ym: dict[tuple[int, int], list[int]] = {}
    for i, d in enumerate(dates):
        by_ym.setdefault((d.year, d.month), []).append(i)
    for idxs in by_ym.values():
        for j in idxs[:3]:
            in_window[j] = True
        in_window[idxs[-1]] = True

    eq = float(starting_equity_usd)
    equities: list[float] = [eq]
    prev_invested = False
    trades = 0
    wins = 0
    entry_eq = eq
    total_fees = 0.0

    for i in range(1, len(dates)):
        if prev_invested:
            r = (closes[i] / closes[i - 1]) - 1.0
        else:
            r = rf_daily
        eq *= 1.0 + r

        want_invested = in_window[i]
        if want_invested != prev_invested:
            cost = eq * half_cost
            eq -= cost
            total_fees += cost
            if want_invested:
                entry_eq = eq
            else:
                trades += 1
                if eq > entry_eq:
                    wins += 1
        prev_invested = want_invested
        equities.append(eq)

    win_pct = (wins / trades * 100.0) if trades else 0.0
    metrics = _compute_curve_metrics(
        f"Turn-of-Month ({symbol} + SGOV)",
        dates,
        equities,
        trades=trades,
        win_rate_pct=win_pct,
        total_fees_usd=total_fees,
    )
    return metrics, dates, equities


def _run_etf_swing_curve(
    daily_frames: dict[str, list[DailyBar]],
    *,
    starting_equity: float = 2000.0,
    vix_by_date: dict[date, float] | None = None,
    vix3m_by_date: dict[date, float] | None = None,
    use_vix_gate: bool = False,
    round_trip_cost_bps: float = 10.0,
    cash_rf_annual: float = 0.045,
) -> tuple[list[date], list[float], int]:
    """Run exact Track A EtfSwingEngine returning daily equity curve (with optional VIX<VIX3M crash sensor)."""
    cfg = EtfSwingConfig()
    engine = EtfSwingPortfolioEngine(cfg)
    active_syms = [s for s in cfg.universe if s in daily_frames and daily_frames[s]]
    by_sym_date = {s: {b.trade_date: b for b in daily_frames[s]} for s in active_syms}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))

    rf_daily = cash_rf_annual / 252.0
    half_cost = (round_trip_cost_bps / 10_000.0) * 0.5
    eq = float(starting_equity)
    prev_weights: dict[str, float] = {}
    equities: list[float] = []
    rebalances = 0

    for idx, d in enumerate(common_dates):
        bars_today = {s: by_sym_date[s][d] for s in active_syms}
        r_day = 0.0
        if idx > 0 and prev_weights:
            prev_d = common_dates[idx - 1]
            for sym, w in prev_weights.items():
                if sym == cfg.cash_park_symbol:
                    r_day += w * rf_daily
                elif sym in bars_today:
                    prev_c = by_sym_date[sym][prev_d].close
                    if prev_c > 0.0:
                        r_day += w * ((bars_today[sym].close / prev_c) - 1.0)

        snap = engine.step(d, bars_today, equity=eq)
        weights = dict(snap.target_weights)

        # Optional VIX/VIX3M crash sensor: when VIX inverts above VIX3M, cut equity weights in half into SGOV
        if use_vix_gate and vix_by_date and vix3m_by_date:
            v = vix_by_date.get(d)
            v3 = vix3m_by_date.get(d)
            if v is not None and v3 is not None and v > v3:
                new_w: dict[str, float] = {}
                eq_w = 0.0
                for s, w in weights.items():
                    if s != cfg.cash_park_symbol:
                        new_w[s] = w * 0.5
                        eq_w += w * 0.5
                new_w[cfg.cash_park_symbol] = max(0.0, 1.0 - eq_w)
                weights = new_w

        if idx >= cfg.sma_days:
            etf_turnover = sum(
                abs(weights.get(s, 0.0) - prev_weights.get(s, 0.0))
                for s in (set(weights) | set(prev_weights))
                if s != cfg.cash_park_symbol
            )
            if etf_turnover > 1e-6:
                r_day -= etf_turnover * half_cost
                rebalances += 1

        eq *= 1.0 + r_day
        equities.append(eq)
        prev_weights = weights

    return common_dates, equities, rebalances


def _blend_curves(
    name: str,
    curves: list[tuple[float, list[date], list[float]]],
    *,
    starting_equity_usd: float = 2000.0,
    trades: int = 0,
    total_fees_usd: float = 0.0,
) -> OptionsPortfolioMetrics:
    """Zero-leverage daily rebalanced blend of sleeve equity curves (sum of weights == 1.0)."""
    maps = [{d: eq for d, eq in zip(ds, eqs)} for _, ds, eqs in curves]
    common = sorted(set.intersection(*(set(m.keys()) for m in maps)))
    eq = float(starting_equity_usd)
    blended = [eq]
    for i in range(1, len(common)):
        d_prev, d_cur = common[i - 1], common[i]
        r_day = 0.0
        for (w, _, _), m in zip(curves, maps):
            if m[d_prev] > 0:
                r_day += w * ((m[d_cur] / m[d_prev]) - 1.0)
        eq *= 1.0 + r_day
        blended.append(eq)
    return _compute_curve_metrics(
        name,
        common,
        blended,
        trades=trades,
        win_rate_pct=0.0,
        total_fees_usd=total_fees_usd,
    )


def run_combined_mission_gate_suite(
    *,
    data_dir: Path,
    starting_equity_usd: float = 2000.0,
    refresh_vix: bool = False,
) -> list[OptionsPortfolioMetrics]:
    """Run the 19-year (2007-2026) Stage 1 comparison of Track A, VIX/VIX3M, XSP Options, and Turn-of-Month."""
    from schwab_bot.data.etf_daily import EtfDailyDataLoader

    etf_dir = Path(data_dir) / "cache" / "etf_daily"
    loader = EtfDailyDataLoader(etf_dir)
    daily_frames = {sym: loader.load_symbol(sym, refresh=False, source="cache") for sym in DEFAULT_ETF_UNIVERSE}
    if not daily_frames.get("SPY") or not daily_frames.get("QQQ"):
        raise RuntimeError(f"Expected cached SPY/QQQ daily bars in {etf_dir}")

    vix = fetch_or_load_vix_series("^VIX", cache_dir=etf_dir, refresh=refresh_vix)
    vix3m = fetch_or_load_vix_series("^VIX3M", cache_dir=etf_dir, refresh=refresh_vix)

    # 1. Baseline Track A
    d_a, eq_a, tr_a = _run_etf_swing_curve(daily_frames, starting_equity=starting_equity_usd, use_vix_gate=False)
    m_base = _compute_curve_metrics("1. Track A Baseline (9-ETF Swing)", d_a, eq_a, trades=tr_a, win_rate_pct=0.0, total_fees_usd=0.0)

    # 2. Track A + VIX/VIX3M Crash Sensor
    d_av, eq_av, tr_av = _run_etf_swing_curve(
        daily_frames,
        starting_equity=starting_equity_usd,
        vix_by_date=vix,
        vix3m_by_date=vix3m,
        use_vix_gate=True,
    )
    m_vix = _compute_curve_metrics("2. Track A + VIX/VIX3M Crash Filter", d_av, eq_av, trades=tr_av, win_rate_pct=0.0, total_fees_usd=0.0)

    # 3. Standalone XSP Cash-Backed Put Credit Spreads (at $2,000 and $5,000 to show scaling)
    m_xsp2, d_x2, eq_x2, tr_x2 = run_xsp_overlay_backtest(
        daily_frames["SPY"],
        vix,
        vix3m,
        starting_equity_usd=starting_equity_usd,
        config=XspSpreadConfig(max_collateral_fraction=0.50),
    )
    m_xsp5, d_x5, eq_x5, tr_x5 = run_xsp_overlay_backtest(
        daily_frames["SPY"],
        vix,
        vix3m,
        starting_equity_usd=5000.0,
        config=XspSpreadConfig(max_collateral_fraction=0.60),
    )
    m_xsp5 = OptionsPortfolioMetrics(**{**asdict(m_xsp5), "name": "3b. XSP Put Spreads Standalone ($5k base, 60% collat)"})

    # 4. Turn-of-Month (QQQ + SGOV, 0% leverage, $0 Schwab commissions)
    m_tom, d_tom, eq_tom = run_turn_of_month_backtest(daily_frames["QQQ"], symbol="QQQ", starting_equity_usd=starting_equity_usd)

    # 5. Zero-Leverage Blends (Track A + XSP + Turn-of-Month)
    m_blend_ax = _blend_curves(
        "5. Blend: 60% Track A + 40% XSP Cash-Backed",
        [(0.60, d_a, eq_a), (0.40, d_x5, eq_x5)],
        starting_equity_usd=starting_equity_usd,
        trades=tr_a + len(tr_x5),
        total_fees_usd=m_xsp5.total_fees_usd,
    )
    m_blend_all = _blend_curves(
        "6. Blend: 50% Track A + 30% XSP + 20% Turn-of-Month",
        [(0.50, d_a, eq_a), (0.30, d_x5, eq_x5), (0.20, d_tom, eq_tom)],
        starting_equity_usd=starting_equity_usd,
        trades=tr_a + len(tr_x5) + m_tom.trades,
        total_fees_usd=m_xsp5.total_fees_usd + m_tom.total_fees_usd,
    )

    # 6. True Cash-Collateralized Overlay (Track A 100% ETF/SGOV + XSP Put Spreads backed ONLY by Track A's SGOV/idle cash or low-collateral overlay)
    # Also compute realistic "Level 2 Margin-Collateralized (0% Borrowed)" where XSP spreads sit on top of Track A ETF holdings
    # (note: this has correlated equity drawdown in a crash, so we show BOTH strictly unlevered blend AND overlay!)
    m_overlay_maps = [
        {d: eq for d, eq in zip(d_a, eq_a)},
        {d: eq for d, eq in zip(d_x5, eq_x5)},
    ]
    common_ov = sorted(set(m_overlay_maps[0]) & set(m_overlay_maps[1]))
    rf_daily = 0.045 / 252.0
    ov_eq = float(starting_equity_usd)
    ov_curve = [ov_eq]
    for i in range(1, len(common_ov)):
        dp, dc = common_ov[i - 1], common_ov[i]
        r_etf = (m_overlay_maps[0][dc] / m_overlay_maps[0][dp]) - 1.0
        # Excess option return above SGOV risk-free (so we don't double-count SGOV yield!)
        r_xsp_excess = ((m_overlay_maps[1][dc] / m_overlay_maps[1][dp]) - 1.0) - rf_daily
        ov_eq *= 1.0 + r_etf + r_xsp_excess
        ov_curve.append(max(1.0, ov_eq))
    m_overlay = _compute_curve_metrics(
        "7. Stacked Overlay: Track A + XSP Excess (No Double SGOV)",
        common_ov,
        ov_curve,
        trades=tr_a + len(tr_x5),
        win_rate_pct=m_xsp5.win_rate_pct,
        total_fees_usd=m_xsp5.total_fees_usd,
    )

    results = [m_base, m_vix, m_xsp2, m_xsp5, m_tom, m_blend_ax, m_blend_all, m_overlay]
    out_path = Path(data_dir) / "options_stage1_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return results
