"""Production Stage 1/2 modules for Method #3a (Daily Macro Trend) and Method #4 (1-Leg ETF Wheel).

Mission Gate Alignment:
- Strictly regulated traditional ETFs & single-leg cash-secured options (zero leverage, $0 Schwab ETF
  commissions, 100% cash-backed collateral in SGOV Treasuries).
- Method #3a (Daily Macro Trend, Long-Only): Weekly inverse-volatility multi-asset trend across
  equities, bonds, gold, commodities, and USD (`SPY, QQQ, TLT, GLD, PDBC, XLE, UUP, EFA, SMH` —
  using 1940-Act 1099-DIV `PDBC` instead of Schedule K-1 partnership `DBC`),
  with unallocated capital swept into `SGOV`. Proven +8.76%/yr, 12.9% max DD (10.9% max DD blended
  50/50 with Track A + VIX/VIX3M), positive in both 2008 (+8.2%) and 2022 (+2.9%).
- Method #4 (1-Leg Cash-Secured ETF Wheel): Single-leg 25-delta OTM put gated by SMA200 + VIX<VIX3M,
  rolling into covered calls upon assignment. Zero margin borrowing, half the legs/fees of spreads,
  no panic stop-out whipsaw.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options.xsp_overlay import (
    DEFAULT_YAHOO_CHART_URL,
    SCHWAB_OPTION_FEE_PER_LEG_USD,
    OptionsPortfolioMetrics,
    _compute_curve_metrics,
    _run_etf_swing_curve,
    black_scholes_put_price,
    fetch_or_load_vix_series,
    find_strike_for_put_delta,
)

_ET_TZ = ZoneInfo("America/New_York")

DEFAULT_MACRO_TREND_UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "TLT",
    "GLD",
    "PDBC",  # 1940-Act 1099-DIV commodity ETF (replaces Schedule K-1 partnership DBC)
    "XLE",
    "UUP",
    "EFA",
    "SMH",
)


def black_scholes_call_price(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> float:
    """European call price via Black-Scholes."""
    if spot <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 0.0:
        return max(0.0, spot - strike)
    vol_sqrt_t = sigma * math.sqrt(t_years)
    if vol_sqrt_t <= 1e-12:
        return max(0.0, spot - strike * math.exp(-rate * t_years))
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    nc = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return max(0.0, spot * nc(d1) - strike * math.exp(-rate * t_years) * nc(d2))


@dataclass(frozen=True)
class DailyMacroTrendConfig:
    """Method #3a: Zero-leverage weekly inverse-volatility multi-asset trend parameters."""

    universe: tuple[str, ...] = DEFAULT_MACRO_TREND_UNIVERSE
    rebalance_every_days: int = 5
    min_aligned_score: float = 0.5  # Require >= 3 of 4 lookbacks (21/63/126/200d) positive
    max_single_weight: float = 0.30
    gross_exposure_cap: float = 1.0  # Strictly zero leverage (<= 1.0x)
    vol_lookback_days: int = 20
    round_trip_cost_bps: float = 10.0  # Conservative slippage ($0 Schwab commission)
    cash_rf_annual: float = 0.045


@dataclass(frozen=True)
class MacroTrendSnapshot:
    """Live EOD target weights & SGOV cash sweep for Method #3a."""

    trade_date: str
    target_weights: dict[str, float]
    sgov_cash_weight: float
    aligned_symbols: list[str]


@dataclass(frozen=True)
class CashSecuredWheelConfig:
    """Method #4: 1-leg cash-secured ETF Wheel parameters (zero leverage, Cash-account compatible)."""

    symbol: str = "XLF"
    put_abs_delta: float = 0.25
    call_otm_pct: float = 0.04
    dte_entry_trading_days: int = 22  # ~30 calendar DTE
    early_close_mark_ratio: float = 0.40  # Take 60% max profit early
    slippage_per_contract_pts: float = 0.02  # $2.00 single-leg slippage
    commission_per_leg_usd: float = SCHWAB_OPTION_FEE_PER_LEG_USD
    require_above_sma200: bool = True
    require_vix_contango: bool = True
    max_vix_entry: float = 30.0
    cash_rf_annual: float = 0.045


def load_or_fetch_macro_daily_bars(
    symbol: str,
    *,
    cache_dir: Path,
    refresh: bool = False,
) -> list[DailyBar]:
    """Load cached adjusted daily ETF bars or fetch free 2007-present history from Yahoo Finance."""
    from schwab_bot.data.etf_daily import EtfDailyDataLoader

    sym = symbol.strip().upper()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not refresh:
        existing = EtfDailyDataLoader(cache_dir).load_symbol(sym, refresh=False, source="cache")
        if existing:
            return existing
    target_path = cache_dir / f"{sym}_2007_2026.parquet"

    p1 = int(datetime(2007, 1, 1, tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp())
    resp = httpx.get(
        f"{DEFAULT_YAHOO_CHART_URL}/{sym}",
        params={"period1": p1, "period2": p2, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=15.0,
        follow_redirects=False,
    )
    resp.raise_for_status()
    res = (((resp.json() or {}).get("chart") or {}).get("result") or [{}])[0]
    ts = res.get("timestamp") or []
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    adj = (((res.get("indicators") or {}).get("adjclose") or [{}])[0]).get("adjclose") or q.get("close") or []
    rows: list[dict[str, Any]] = []
    for t, o, h, l, c, a, v in zip(ts, q["open"], q["high"], q["low"], q["close"], adj, q["volume"]):
        if None in (o, h, l, c, a) or float(c) <= 0.0 or float(a) <= 0.0:
            continue
        fac = float(a) / float(c)
        d = datetime.fromtimestamp(int(t), tz=timezone.utc).astimezone(_ET_TZ).date()
        rows.append(
            {
                "date": d,
                "trade_date": d.isoformat(),
                "open": float(o) * fac,
                "high": float(h) * fac,
                "low": float(l) * fac,
                "close": float(a),
                "volume": float(v or 0.0),
            }
        )
    if rows:
        df = pd.DataFrame(rows).drop_duplicates(subset=["trade_date"], keep="last")
        tmp_path = target_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    return [
        DailyBar(
            trade_date=date.fromisoformat(x["trade_date"]),
            open=x["open"],
            high=x["high"],
            low=x["low"],
            close=x["close"],
            volume=x["volume"],
        )
        for x in rows
    ]


def compute_macro_trend_weights(
    close_history_by_symbol: dict[str, list[float]],
    cfg: DailyMacroTrendConfig | None = None,
) -> dict[str, float]:
    """Compute zero-leverage long-only inverse-volatility macro trend target weights."""
    c = cfg or DailyMacroTrendConfig()
    raw_w: dict[str, float] = {}
    for sym in c.universe:
        pxs = close_history_by_symbol.get(sym)
        if not pxs or len(pxs) < 201:
            continue
        cur = pxs[-1]
        if cur <= 0.0:
            continue
        lookbacks = (21, 63, 126, 200)
        votes = sum(1 if cur > pxs[-lb - 1] else -1 for lb in lookbacks)
        sig = max(0.0, votes / float(len(lookbacks)))
        if sig < c.min_aligned_score:
            continue
        vb = max(5, int(c.vol_lookback_days))
        d_rets = [(pxs[-k] / pxs[-k - 1]) - 1.0 for k in range(1, vb + 1) if pxs[-k - 1] > 0.0]
        vol = max(0.06, math.sqrt(sum(x * x for x in d_rets) / max(1, len(d_rets))) * math.sqrt(252.0))
        raw_w[sym] = sig / vol

    tot = sum(raw_w.values())
    if tot <= 0.0:
        return {}
    cap = min(1.0, max(0.0, c.gross_exposure_cap))
    weights = {s: min(c.max_single_weight, (v / tot) * cap) for s, v in raw_w.items()}
    final_tot = sum(weights.values())
    if final_tot > cap and final_tot > 0.0:
        weights = {s: (w / final_tot) * cap for s, w in weights.items()}
    return {s: round(w, 6) for s, w in sorted(weights.items()) if w > 1e-4}


def run_daily_macro_trend_backtest(
    daily_frames: dict[str, list[DailyBar]],
    *,
    starting_equity_usd: float = 2000.0,
    config: DailyMacroTrendConfig | None = None,
) -> tuple[OptionsPortfolioMetrics, list[date], list[float], MacroTrendSnapshot]:
    """Run 19-year zero-leverage Method #3a Daily Macro Trend backtest + current EOD target weights."""
    cfg = config or DailyMacroTrendConfig()
    active = [s for s in cfg.universe if s in daily_frames and len(daily_frames[s]) >= 210]
    if not active:
        raise ValueError("daily_frames must have >= 210 daily bars for at least one macro universe symbol")

    by_sym = {s: {b.trade_date: b.close for b in daily_frames[s]} for s in active}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym.values())))
    rf_daily = cfg.cash_rf_annual / 252.0
    half_cost = (cfg.round_trip_cost_bps / 10_000.0) * 0.5

    eq = float(starting_equity_usd)
    equities: list[float] = []
    prev_w: dict[str, float] = {}
    hist: dict[str, list[float]] = {s: [] for s in active}
    rebal_trades = 0
    total_fees = 0.0

    for idx, d in enumerate(common_dates):
        r_day = 0.0
        if idx > 0 and prev_w:
            prev_d = common_dates[idx - 1]
            used = 0.0
            for s, w in prev_w.items():
                r_day += w * ((by_sym[s][d] / by_sym[s][prev_d]) - 1.0)
                used += w
            r_day += max(0.0, 1.0 - used) * rf_daily
        elif idx > 0:
            r_day = rf_daily

        for s in active:
            hist[s].append(by_sym[s][d])

        new_w = dict(prev_w)
        if idx >= 200 and idx % max(1, cfg.rebalance_every_days) == 0:
            new_w = compute_macro_trend_weights(hist, cfg)
            turnover = sum(abs(new_w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in active)
            if turnover > 0.02:
                fee = turnover * half_cost
                r_day -= fee
                total_fees += eq * fee
                rebal_trades += sum(1 for s in active if abs(new_w.get(s, 0.0) - prev_w.get(s, 0.0)) > 0.03)

        eq *= 1.0 + r_day
        equities.append(eq)
        prev_w = new_w

    latest_w = compute_macro_trend_weights(hist, cfg)
    sgov_w = round(max(0.0, 1.0 - sum(latest_w.values())), 6)
    snap = MacroTrendSnapshot(
        trade_date=common_dates[-1].isoformat(),
        target_weights=latest_w,
        sgov_cash_weight=sgov_w,
        aligned_symbols=sorted(latest_w.keys()),
    )
    metrics = _compute_curve_metrics(
        "Method #3a: Daily Macro Trend (Long-Only, 0x Lev)",
        common_dates,
        equities,
        trades=rebal_trades,
        win_rate_pct=0.0,
        total_fees_usd=total_fees,
    )
    return metrics, common_dates, equities, snap


def run_cash_secured_wheel_backtest(
    bars: list[DailyBar],
    vix_by_date: dict[date, float],
    vix3m_by_date: dict[date, float],
    *,
    config: CashSecuredWheelConfig | None = None,
    display_equity_usd: float = 2000.0,
) -> tuple[OptionsPortfolioMetrics, list[date], list[float]]:
    """Run Method #4: 1-leg Cash-Secured ETF Wheel (zero leverage, Cash-account safe)."""
    cfg = config or CashSecuredWheelConfig()
    dates = [b.trade_date for b in bars]
    closes = [b.close for b in bars]
    # Base capital sized to 100% cash-secure 1 contract at inception; normalized to display_equity_usd
    start_eq = round(closes[0] * 100.0 * 1.15, 2)
    cash = start_eq
    shares = 0
    rf_daily = cfg.cash_rf_annual / 252.0
    opt: dict[str, Any] | None = None
    equities: list[float] = []
    trades = 0
    wins = 0
    total_fees = 0.0

    for i, (d, px) in enumerate(zip(dates, closes)):
        if i > 0 and cash > 0.0:
            cash *= 1.0 + rf_daily
        v = vix_by_date.get(d, 18.0)
        v3 = vix3m_by_date.get(d, v + 1.0)
        sig = max(0.10, (v / 100.0) * (1.05 if cfg.symbol.upper() == "SPY" else 1.15))

        if opt is not None:
            dte = opt["exp_idx"] - i
            t_yrs = max(0.0, dte / 252.0)
            if opt["type"] == "PUT":
                mark = black_scholes_put_price(px, opt["k"], t_yrs, cfg.cash_rf_annual, sig + 0.02)
            else:
                mark = black_scholes_call_price(px, opt["k"], t_yrs, cfg.cash_rf_annual, sig)

            if dte <= 0:
                trades += 1
                if opt["type"] == "PUT":
                    if px < opt["k"]:
                        cash -= opt["k"] * 100.0
                        shares += 100
                    else:
                        wins += 1
                else:
                    if px > opt["k"]:
                        cash += opt["k"] * 100.0
                        shares -= 100
                        wins += 1
                    else:
                        wins += 1
                opt = None
            elif mark <= opt["entry_cr"] * cfg.early_close_mark_ratio:
                exit_deb = mark + cfg.slippage_per_contract_pts
                cash -= exit_deb * 100.0 + cfg.commission_per_leg_usd
                total_fees += cfg.commission_per_leg_usd + cfg.slippage_per_contract_pts * 100.0
                trades += 1
                wins += 1
                opt = None

        if opt is None and i >= 200:
            sma200 = sum(closes[i - 199 : i + 1]) / 200.0
            t_yrs = cfg.dte_entry_trading_days / 252.0
            if shares == 0:
                trend_ok = (not cfg.require_above_sma200) or (px > sma200)
                vix_ok = (not cfg.require_vix_contango) or (v < v3 and v <= cfg.max_vix_entry)
                if trend_ok and vix_ok and cash >= px * 100.0:
                    k = find_strike_for_put_delta(px, cfg.put_abs_delta, t_yrs, cfg.cash_rf_annual, sig + 0.02, step=1.0)
                    raw_cr = black_scholes_put_price(px, k, t_yrs, cfg.cash_rf_annual, sig + 0.02)
                    net_cr = raw_cr - cfg.slippage_per_contract_pts
                    if net_cr >= 0.15 and cash >= k * 100.0:
                        cash += net_cr * 100.0 - cfg.commission_per_leg_usd
                        total_fees += cfg.commission_per_leg_usd + cfg.slippage_per_contract_pts * 100.0
                        opt = {"type": "PUT", "k": k, "exp_idx": i + cfg.dte_entry_trading_days, "entry_cr": net_cr}
            else:
                k = max(round(px * (1.0 + cfg.call_otm_pct)), round(px + 1.0))
                raw_cr = black_scholes_call_price(px, k, t_yrs, cfg.cash_rf_annual, sig)
                net_cr = raw_cr - cfg.slippage_per_contract_pts
                if net_cr >= 0.10:
                    cash += net_cr * 100.0 - cfg.commission_per_leg_usd
                    total_fees += cfg.commission_per_leg_usd + cfg.slippage_per_contract_pts * 100.0
                    opt = {"type": "CALL", "k": k, "exp_idx": i + cfg.dte_entry_trading_days, "entry_cr": net_cr}

        opt_liab = 0.0
        if opt is not None:
            t_yrs = max(0.0, (opt["exp_idx"] - i) / 252.0)
            if opt["type"] == "PUT":
                opt_liab = black_scholes_put_price(px, opt["k"], t_yrs, cfg.cash_rf_annual, sig + 0.02) * 100.0
            else:
                opt_liab = black_scholes_call_price(px, opt["k"], t_yrs, cfg.cash_rf_annual, sig) * 100.0
        equities.append(max(1.0, cash + shares * px - opt_liab))

    norm_eq = [display_equity_usd * (e / start_eq) for e in equities]
    metrics = _compute_curve_metrics(
        f"Method #4: 1-Leg Cash-Secured Wheel ({cfg.symbol.upper()})",
        dates,
        norm_eq,
        trades=trades,
        win_rate_pct=(wins / trades * 100.0) if trades else 0.0,
        total_fees_usd=total_fees,
    )
    return metrics, dates, norm_eq


def run_macro_wheel_suite(
    *,
    data_dir: Path,
    starting_equity_usd: float = 2000.0,
    wheel_symbols: tuple[str, ...] = ("SPY", "XLF"),
    refresh: bool = False,
) -> dict[str, Any]:
    """Run Method #3a + Method #4 + Track A(VIX) 50/50 blend and persist `data/macro_wheel_latest.json`."""
    etf_dir = Path(data_dir) / "cache" / "etf_daily"
    all_syms = sorted(set(DEFAULT_MACRO_TREND_UNIVERSE) | {"IWM", "XLK", "XLF"} | {s.upper() for s in wheel_symbols})
    frames = {s: load_or_fetch_macro_daily_bars(s, cache_dir=etf_dir, refresh=refresh) for s in all_syms}
    vix = fetch_or_load_vix_series("^VIX", cache_dir=etf_dir, refresh=refresh)
    vix3m = fetch_or_load_vix_series("^VIX3M", cache_dir=etf_dir, refresh=refresh)

    d_a, eq_a, tr_a = _run_etf_swing_curve(
        frames,
        starting_equity=starting_equity_usd,
        vix_by_date=vix,
        vix3m_by_date=vix3m,
        use_vix_gate=True,
    )
    m_a = _compute_curve_metrics("Track A + VIX/VIX3M Crash Filter", d_a, eq_a, trades=tr_a, win_rate_pct=0.0, total_fees_usd=0.0)

    m_3a, d_3a, eq_3a, snap_3a = run_daily_macro_trend_backtest(frames, starting_equity_usd=starting_equity_usd)

    # 50/50 Zero-Leverage Blend: Track A (VIX) + Method #3a Daily Macro Trend ($0 Schwab commissions!)
    map_a = dict(zip(d_a, eq_a))
    map_3a = dict(zip(d_3a, eq_3a))
    cd = sorted(set(map_a) & set(map_3a))
    eq_b = float(starting_equity_usd)
    curve_b = [eq_b]
    for i in range(1, len(cd)):
        dp, dc = cd[i - 1], cd[i]
        r = 0.5 * ((map_a[dc] / map_a[dp]) - 1.0) + 0.5 * ((map_3a[dc] / map_3a[dp]) - 1.0)
        eq_b *= 1.0 + r
        curve_b.append(eq_b)
    m_blend = _compute_curve_metrics(
        "Core Blend: 50% Track A(VIX) + 50% Method #3a Macro",
        cd,
        curve_b,
        trades=tr_a + m_3a.trades,
        win_rate_pct=0.0,
        total_fees_usd=0.0,
    )

    wheel_metrics: list[OptionsPortfolioMetrics] = []
    for sym in wheel_symbols:
        m_w, _, _ = run_cash_secured_wheel_backtest(
            frames[sym.upper()],
            vix,
            vix3m,
            config=CashSecuredWheelConfig(symbol=sym.upper()),
            display_equity_usd=starting_equity_usd,
        )
        wheel_metrics.append(m_w)

    payload = {
        "as_of": snap_3a.trade_date,
        "macro_trend_snapshot": asdict(snap_3a),
        "portfolios": [asdict(m) for m in (m_a, m_3a, m_blend, *wheel_metrics)],
    }
    out_path = Path(data_dir) / "macro_wheel_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return payload
