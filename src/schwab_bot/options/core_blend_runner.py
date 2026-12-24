"""Stage 2 parallel daily paper runner for Core Blend (50% Track A + 50% Method #3a Macro Trend) + News Shield.

Runs cleanly alongside Track A (`etf_paper_state.json`) in its own isolated state files
(`data/core_blend_paper_state.json` & `data/core_blend_rebalance_log.jsonl`) so Track A's
5-day graduation is never disturbed while Core Blend builds its own audited daily paper record.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from schwab_bot.data.etf_daily import EtfDailyDataLoader
from schwab_bot.data.news_shield import NewsShieldAssessment, fetch_live_news_shield
from schwab_bot.engine.etf_swing import (
    DEFAULT_CASH_ETF,
    DEFAULT_ETF_UNIVERSE,
    TECH_CLUSTER_ETFS,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
)
from schwab_bot.engine.etf_tiers import (
    SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    execution_twin_symbols_for,
    map_target_weights_to_execution_tier,
    resolve_tier_with_hysteresis,
)
from schwab_bot.engine.ledger import SettledCashLedger, UsMarketCalendar
from schwab_bot.options.macro_wheel import (
    DEFAULT_MACRO_TREND_UNIVERSE,
    DailyMacroTrendConfig,
    compute_macro_trend_weights,
    load_or_fetch_macro_daily_bars,
)
from schwab_bot.options.xsp_overlay import fetch_or_load_vix_series

# Strictly T-bill cash equivalents exempt from News/VIX Shield crash scaling.
# NEVER exempt duration, commodity, or FX ETFs (TLT, GLD, UUP) — sovereign/inflation shocks
# can break stock-bond-FX correlations simultaneously and must de-risk into SGOV.
SAFE_HAVEN_ETFS: frozenset[str] = frozenset({DEFAULT_CASH_ETF, "SHV", "BIL"})


class CoreBlendHaltedError(RuntimeError):
    """Raised when Core Blend paper execution is blocked by an active emergency kill switch."""


def _assert_core_blend_not_killed(data_dir: Path) -> None:
    kill_path = data_dir / "kill_switch.json"
    if kill_path.exists():
        try:
            payload = json.loads(kill_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CoreBlendHaltedError(
                f"Core Blend blocked: kill_switch.json is unreadable or corrupt ({type(exc).__name__}); failing closed."
            ) from exc
        if not isinstance(payload, dict):
            raise CoreBlendHaltedError(
                "Core Blend blocked: kill_switch.json has invalid non-object payload; failing closed."
            )
        if payload.get("active") is True or payload.get("tripped") is True:
            raise CoreBlendHaltedError(
                "Core Blend blocked: emergency kill switch is ACTIVE (run `bot kill --reset` to clear)."
            )


def _resolve_latest_series_value(
    series: dict[date, float],
    target_date: date,
    *,
    max_stale_trading_days: int = 1,
    max_stale_calendar_days: int | None = None,
) -> float | None:
    """Return value on `target_date`, or the most recent prior date within `max_stale_trading_days` NYSE sessions."""
    if not series:
        return None
    if target_date in series:
        return float(series[target_date])
    prior_dates = [d for d in series if d <= target_date]
    if not prior_dates:
        return None
    latest = max(prior_dates)
    cal_gap = (target_date - latest).days
    if max_stale_calendar_days is not None and cal_gap > max_stale_calendar_days:
        return None
    if cal_gap > max(10, max_stale_trading_days * 7):
        return None
    cal = UsMarketCalendar()
    trading_days_elapsed = sum(
        1
        for offset in range(1, cal_gap + 1)
        if cal.is_trading_day(latest + timedelta(days=offset))
    )
    if trading_days_elapsed > max_stale_trading_days:
        return None
    return float(series[latest])


@dataclass
class CoreBlendPaperResult:
    trade_date: str
    executed_at_utc: str
    skipped_duplicate: bool
    equity_before_usd: float
    equity_after_usd: float
    cash_after_usd: float
    trading_days_completed: int
    track_a_regime: str
    news_shield_status: str
    news_risk_scale: float
    vix: float | None
    vix3m: float | None
    target_weights: dict[str, float]
    positions_after: dict[str, int]
    execution_tier: str = ""
    settled_cash_after_usd: float = 0.0
    unsettled_cash_after_usd: float = 0.0
    orders: list[dict[str, Any]] = field(default_factory=list)
    shield_reasons: list[str] = field(default_factory=list)
    top_headlines: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_shielded_core_blend_weights(
    *,
    track_a_weights: dict[str, float],
    macro_trend_weights: dict[str, float],
    risk_scale_factor: float = 1.0,
    track_a_share: float = 0.50,
    macro_share: float = 0.50,
    max_tech_cluster_weight: float | None = 0.35,
) -> dict[str, float]:
    """Blend Track A + Method #3a Macro Trend (zero leverage), enforce post-blend tech cap, and apply News/VIX Shield."""
    raw: dict[str, float] = {}
    for s, w in track_a_weights.items():
        if s != DEFAULT_CASH_ETF and w > 0.0:
            raw[s] = raw.get(s, 0.0) + w * track_a_share
    for s, w in macro_trend_weights.items():
        if s != DEFAULT_CASH_ETF and w > 0.0:
            raw[s] = raw.get(s, 0.0) + w * macro_share

    scale = max(0.0, min(1.0, float(risk_scale_factor)))
    scaled: dict[str, float] = {}
    for s, w in raw.items():
        # Trim ALL non-T-bill positions (including TLT/GLD/UUP) into SGOV when shield is AMBER/RED
        eff_w = w if s in SAFE_HAVEN_ETFS else (w * scale)
        if eff_w > 1e-4:
            scaled[s] = eff_w

    # Post-blend tech/semiconductor cluster concentration cap (sweep excess into SGOV)
    if max_tech_cluster_weight is not None:
        cap = max(0.0, min(1.0, float(max_tech_cluster_weight)))
        tech_w = sum(w for s, w in scaled.items() if s in TECH_CLUSTER_ETFS)
        if tech_w > cap + 1e-9:
            k = cap / tech_w
            for s in list(scaled):
                if s in TECH_CLUSTER_ETFS:
                    scaled[s] *= k

    tot = sum(scaled.values())
    if tot > 1.0:
        scaled = {s: w / tot for s, w in scaled.items()}
        tot = 1.0

    sgov_w = max(0.0, 1.0 - tot)
    out = {s: round(w, 6) for s, w in sorted(scaled.items())}
    if sgov_w > 1e-4:
        out[DEFAULT_CASH_ETF] = round(sgov_w, 6)
    return out


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_core_blend_paper_step(
    *,
    data_dir: Path,
    starting_equity_usd: float = 2000.0,
    refresh: bool = True,
    slippage_bps: float = 5.0,
    force: bool = False,
    use_live_news: bool = True,
    shield_override: NewsShieldAssessment | None = None,
    auto_small_account_tier: bool = True,
    tier_threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
) -> CoreBlendPaperResult:
    """Execute one idempotent EOD paper step for Core Blend + VIX/VIX3M + Defensive Live News Shield."""
    data_dir = Path(data_dir)
    _assert_core_blend_not_killed(data_dir)
    etf_dir = data_dir / "cache" / "etf_daily"
    signal_syms = set(DEFAULT_ETF_UNIVERSE) | set(DEFAULT_MACRO_TREND_UNIVERSE)
    twin_syms = set(execution_twin_symbols_for(signal_syms)) if auto_small_account_tier else set()
    all_syms = sorted(signal_syms | twin_syms | {DEFAULT_CASH_ETF})

    # Refresh/load daily bars (twins load best-effort so offline caches never break signal runs)
    loader = EtfDailyDataLoader(etf_dir)
    frames: dict[str, list[Any]] = {}
    for sym in all_syms:
        try:
            if sym in DEFAULT_ETF_UNIVERSE or sym == DEFAULT_CASH_ETF or sym in twin_syms:
                bars = loader.load_symbol(sym, refresh=refresh, source="yahoo" if refresh else "cache")
                if not bars:
                    bars = load_or_fetch_macro_daily_bars(sym, cache_dir=etf_dir, refresh=refresh)
            else:
                bars = load_or_fetch_macro_daily_bars(sym, cache_dir=etf_dir, refresh=refresh)
        except Exception:
            if sym in twin_syms:
                bars = []
            else:
                raise
        if bars:
            frames[sym] = bars

    vix_map = fetch_or_load_vix_series("^VIX", cache_dir=etf_dir, refresh=refresh)
    vix3m_map = fetch_or_load_vix_series("^VIX3M", cache_dir=etf_dir, refresh=refresh)

    # Align on common dates of core Track A + Macro symbols
    core_syms = [s for s in set(DEFAULT_ETF_UNIVERSE) | set(DEFAULT_MACRO_TREND_UNIVERSE) if s in frames and len(frames[s]) >= 210]
    by_sym_date = {s: {b.trade_date: b for b in frames[s]} for s in core_syms}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))
    if len(common_dates) < 205:
        raise RuntimeError(f"Insufficient aligned daily history for Core Blend ({len(common_dates)} days)")

    latest_date = common_dates[-1]
    latest_prices: dict[str, float] = {s: by_sym_date[s][latest_date].close for s in core_syms}
    for twin_sym in twin_syms:
        t_bars = frames.get(twin_sym) or []
        if t_bars and t_bars[-1].close > 0.0:
            latest_prices[twin_sym] = float(t_bars[-1].close)
    sgov_bars = frames.get(DEFAULT_CASH_ETF) or []
    latest_prices[DEFAULT_CASH_ETF] = sgov_bars[-1].close if sgov_bars else 100.50

    # 1. Track A snapshot on latest date
    etf_engine = EtfSwingPortfolioEngine(EtfSwingConfig())
    last_snap = None
    for d in common_dates:
        bars_today = {s: by_sym_date[s][d] for s in DEFAULT_ETF_UNIVERSE if s in by_sym_date}
        last_snap = etf_engine.step(d, bars_today, equity=starting_equity_usd, cash_etf_price=latest_prices[DEFAULT_CASH_ETF])
    assert last_snap is not None
    track_a_weights = dict(last_snap.target_weights)

    # 2. Load / initialize isolated Core Blend paper state + SQLite T+1 SettledCashLedger
    state_path = data_dir / "core_blend_paper_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "starting_equity_usd": float(starting_equity_usd),
            "cash_usd": float(starting_equity_usd),
            "settled_cash_usd": float(starting_equity_usd),
            "unsettled_cash_usd": 0.0,
            "positions": {},
            "last_trade_date": None,
            "trading_days_completed": 0,
            "equity_curve": [],
        }

    ledger_path = data_dir / "core_blend_ledger.db"
    seed_cash = float(state.get("settled_cash_usd", state.get("cash_usd", starting_equity_usd)))
    ledger = SettledCashLedger(ledger_path, initial_settled_cash=seed_cash)
    # Settle any T+1 proceeds maturing on or before latest_date before evaluating buying power
    ledger.settle_due(latest_date)

    # 2b. Method #3a Macro Trend weights — ISO-calendar weekly rebalance matching 19-year backtest
    iso_yr, iso_wk, _ = latest_date.isocalendar()
    current_iso_week = f"{iso_yr}-W{iso_wk:02d}"
    prior_macro_weights = state.get("last_macro_weights")
    if (
        isinstance(prior_macro_weights, dict)
        and prior_macro_weights
        and state.get("last_macro_rebalance_week") == current_iso_week
        and not force
    ):
        macro_weights = {str(k): float(v) for k, v in prior_macro_weights.items()}
    else:
        hist_closes = {
            s: [by_sym_date[s][d].close for d in common_dates]
            for s in DEFAULT_MACRO_TREND_UNIVERSE
            if s in by_sym_date
        }
        macro_weights = compute_macro_trend_weights(hist_closes, DailyMacroTrendConfig())

    # 3. Live VIX/VIX3M + Defensive News Shield (date-sorted lookup with staleness guard)
    vix_val = _resolve_latest_series_value(vix_map, latest_date)
    vix3m_val = _resolve_latest_series_value(vix3m_map, latest_date)
    if shield_override is not None:
        shield = shield_override
    elif use_live_news:
        shield = fetch_live_news_shield(vix=vix_val, vix3m=vix3m_val, data_dir=data_dir)
    else:
        from schwab_bot.data.news_shield import evaluate_news_shield

        shield = evaluate_news_shield([], vix=vix_val, vix3m=vix3m_val, source="vix_only")

    signal_target_weights = compute_shielded_core_blend_weights(
        track_a_weights=track_a_weights,
        macro_trend_weights=macro_weights,
        risk_scale_factor=shield.risk_scale_factor,
    )

    positions: dict[str, int] = {k: int(v) for k, v in (state.get("positions") or {}).items() if int(v) > 0}
    settled_before = ledger.available_settled_cash(latest_date)
    unsettled_before = ledger.unsettled_cash(latest_date)
    cash_before = settled_before + unsettled_before
    eq_before = cash_before + sum(qty * latest_prices.get(sym, 0.0) for sym, qty in positions.items())

    # Route execution through <$15k institutional twins with hysteresis band to prevent boundary churn
    raw_prev_tier = state.get("tier_is_small")
    prev_tier_is_small: bool | None = raw_prev_tier if isinstance(raw_prev_tier, bool) else None
    tier_is_small = resolve_tier_with_hysteresis(
        eq_before,
        current_is_small=prev_tier_is_small,
        threshold_usd=tier_threshold_usd,
        enabled=auto_small_account_tier,
    )
    exec_tier_label = (
        f"SMALL_ACCOUNT_TWINS(<${tier_threshold_usd:,.0f})"
        if tier_is_small
        else f"INSTITUTIONAL_PRIMARY(>=${tier_threshold_usd:,.0f})"
    )
    target_weights = map_target_weights_to_execution_tier(
        signal_target_weights,
        eq_before,
        available_prices=latest_prices,
        threshold_usd=tier_threshold_usd,
        enabled=auto_small_account_tier,
        current_is_small=prev_tier_is_small,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    if state.get("last_trade_date") == latest_date.isoformat() and not force:
        ledger.close()
        return CoreBlendPaperResult(
            trade_date=latest_date.isoformat(),
            executed_at_utc=now_iso,
            skipped_duplicate=True,
            equity_before_usd=round(eq_before, 2),
            equity_after_usd=round(eq_before, 2),
            cash_after_usd=round(cash_before, 2),
            settled_cash_after_usd=round(settled_before, 2),
            unsettled_cash_after_usd=round(unsettled_before, 2),
            trading_days_completed=int(state.get("trading_days_completed", 0)),
            track_a_regime=last_snap.regime_decision.regime.value,
            news_shield_status=shield.status,
            news_risk_scale=shield.risk_scale_factor,
            vix=shield.vix,
            vix3m=shield.vix3m,
            target_weights=target_weights,
            positions_after=positions,
            execution_tier=exec_tier_label,
            orders=[],
            shield_reasons=list(shield.reasons),
            top_headlines=list(shield.top_headlines[:5]),
        )

    # Compute whole-share targets & execute paper LIMIT rebalances under strict T+1 settlement (zero GFV)
    target_shares: dict[str, int] = {}
    for sym, w in target_weights.items():
        px = latest_prices.get(sym, 0.0)
        if px > 0.0:
            target_shares[sym] = int((eq_before * w) // px)

    slip = max(0.0, float(slippage_bps)) / 10_000.0
    orders: list[dict[str, Any]] = []
    all_trade_syms = sorted(set(positions) | set(target_shares))
    order_seq = 0
    for side_pass in ("SELL", "BUY"):
        for sym in all_trade_syms:
            cur_q = positions.get(sym, 0)
            tgt_q = target_shares.get(sym, 0)
            delta = tgt_q - cur_q
            px = latest_prices.get(sym, 0.0)
            if px <= 0.0:
                continue
            if side_pass == "SELL" and delta < 0:
                order_seq += 1
                sh = abs(delta)
                fill_px = round(px * (1.0 - slip), 4)
                gross = sh * fill_px
                oid = f"cb-paper-{latest_date.isoformat()}-{order_seq}-sell-{sym}"
                settles_on = ledger.on_sell_fill(oid, gross, 0.0, latest_date)
                new_q = cur_q - sh
                if new_q > 0:
                    positions[sym] = new_q
                else:
                    positions.pop(sym, None)
                orders.append(
                    {
                        "symbol": sym,
                        "side": "SELL",
                        "shares": sh,
                        "requested_shares": sh,
                        "fill_price": fill_px,
                        "commission": 0.0,
                        "status": "FILLED",
                        "settles_on": settles_on.isoformat(),
                    }
                )
            elif side_pass == "BUY" and delta > 0:
                order_seq += 1
                fill_px = round(px * (1.0 + slip), 4)
                avail_settled = ledger.available_settled_cash(latest_date)
                max_aff = int(max(0.0, avail_settled) // fill_px) if fill_px > 0 else 0
                sh = min(delta, max_aff)
                if sh > 0:
                    cost = sh * fill_px
                    oid = f"cb-paper-{latest_date.isoformat()}-{order_seq}-buy-{sym}"
                    ledger.reserve_buy(oid, cost, 0.0, latest_date)
                    ledger.on_buy_fill(oid, cost, 0.0, True)
                    positions[sym] = cur_q + sh
                    orders.append(
                        {
                            "symbol": sym,
                            "side": "BUY",
                            "shares": sh,
                            "requested_shares": delta,
                            "fill_price": fill_px,
                            "commission": 0.0,
                            "status": "FILLED" if sh == delta else "PARTIAL_T1_CAPPED",
                        }
                    )
                else:
                    orders.append(
                        {
                            "symbol": sym,
                            "side": "BUY",
                            "shares": 0,
                            "requested_shares": delta,
                            "fill_price": None,
                            "commission": 0.0,
                            "status": "DEFERRED_T1",
                        }
                    )

    settled_after = ledger.available_settled_cash(latest_date)
    unsettled_after = ledger.unsettled_cash(latest_date)
    ledger.close()
    cash_after = settled_after + unsettled_after
    eq_after = cash_after + sum(qty * latest_prices.get(sym, 0.0) for sym, qty in positions.items())
    days_done = int(state.get("trading_days_completed", 0)) + (0 if state.get("last_trade_date") == latest_date.isoformat() else 1)

    state["cash_usd"] = round(cash_after, 2)
    state["settled_cash_usd"] = round(settled_after, 2)
    state["unsettled_cash_usd"] = round(unsettled_after, 2)
    state["t1_ledger_active"] = True
    state["positions"] = dict(sorted(positions.items()))
    state["last_trade_date"] = latest_date.isoformat()
    state["last_macro_rebalance_week"] = current_iso_week
    state["last_macro_weights"] = macro_weights
    state["trading_days_completed"] = days_done
    state["current_equity_usd"] = round(eq_after, 2)
    state["last_regime"] = last_snap.regime_decision.regime.value
    state["last_news_shield"] = {
        "status": shield.status,
        "risk_scale_factor": shield.risk_scale_factor,
        "vix": shield.vix,
        "vix3m": shield.vix3m,
        "reasons": shield.reasons,
        "top_headlines": shield.top_headlines[:5],
    }
    state["target_weights"] = target_weights
    state["execution_tier"] = exec_tier_label
    state["tier_is_small"] = tier_is_small
    curve = [pt for pt in (state.get("equity_curve") or []) if pt.get("date") != latest_date.isoformat()]
    curve.append(
        {
            "date": latest_date.isoformat(),
            "equity_usd": round(eq_after, 2),
            "cash_usd": round(cash_after, 2),
            "settled_cash_usd": round(settled_after, 2),
            "unsettled_cash_usd": round(unsettled_after, 2),
            "regime": last_snap.regime_decision.regime.value,
            "shield": shield.status,
        }
    )
    state["equity_curve"] = curve[-500:]
    _write_json(state_path, state)

    result = CoreBlendPaperResult(
        trade_date=latest_date.isoformat(),
        executed_at_utc=now_iso,
        skipped_duplicate=False,
        equity_before_usd=round(eq_before, 2),
        equity_after_usd=round(eq_after, 2),
        cash_after_usd=round(cash_after, 2),
        settled_cash_after_usd=round(settled_after, 2),
        unsettled_cash_after_usd=round(unsettled_after, 2),
        trading_days_completed=days_done,
        track_a_regime=last_snap.regime_decision.regime.value,
        news_shield_status=shield.status,
        news_risk_scale=shield.risk_scale_factor,
        vix=shield.vix,
        vix3m=shield.vix3m,
        target_weights=target_weights,
        positions_after=dict(sorted(positions.items())),
        execution_tier=exec_tier_label,
        orders=orders,
        shield_reasons=list(shield.reasons),
        top_headlines=list(shield.top_headlines[:5]),
    )
    log_path = data_dir / "core_blend_rebalance_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict()) + "\n")
    return result
