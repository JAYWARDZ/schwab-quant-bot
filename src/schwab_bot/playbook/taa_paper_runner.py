"""Stage 2 parallel daily paper runner for Monthly Multi-Asset TAA / Crisis Alpha (`PREDMA_TAA_CRISIS_ALPHA`).

Runs cleanly alongside Track A (`etf_paper_state.json`) and Core Blend (`core_blend_paper_state.json`)
in its own isolated state & SQLite T+1 settlement ledger:
  - `data/taa_crisis_paper_state.json`
  - `data/taa_crisis_rebalance_log.jsonl`
  - `data/taa_crisis_ledger.db`

Strictly paper-only — zero broker execution imports.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from schwab_bot.data.etf_daily import EtfDailyDataLoader
from schwab_bot.engine.etf_swing import DEFAULT_CASH_ETF, DailyBar
from schwab_bot.engine.etf_tiers import (
    SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    execution_twin_symbols_for,
    map_target_weights_to_execution_tier,
    resolve_tier_with_hysteresis,
)
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.options.macro_wheel import load_or_fetch_macro_daily_bars
from schwab_bot.playbook.models import load_cached_scalar_series
from schwab_bot.playbook.predma_strategies import _normalize_irx, _realized_vol_ann, _rf_daily, _sma

# K-1-free liquid ETF universe matching `PREDMA_TAA_CRISIS_ALPHA`
TAA_CRISIS_UNIVERSE: tuple[str, ...] = ("SPY", "QQQ", "EFA", "GLD", "PDBC", "TLT")


class TaaPaperHaltedError(RuntimeError):
    """Raised when TAA Crisis Alpha paper execution is blocked by an active emergency kill switch."""


def _assert_not_killed(data_dir: Path) -> None:
    kill_path = data_dir / "kill_switch.json"
    if kill_path.exists():
        try:
            payload = json.loads(kill_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TaaPaperHaltedError(
                f"TAA Crisis Alpha blocked: kill_switch.json unreadable ({type(exc).__name__}); failing closed."
            ) from exc
        if not isinstance(payload, dict):
            raise TaaPaperHaltedError(
                "TAA Crisis Alpha blocked: kill_switch.json has invalid non-object payload; failing closed."
            )
        if payload.get("active") is True or payload.get("tripped") is True:
            raise TaaPaperHaltedError(
                "TAA Crisis Alpha blocked: emergency kill switch is ACTIVE (run `bot kill --reset` to clear)."
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_taa_crisis_weights(
    closes_by_symbol: dict[str, list[float]],
    *,
    rf_daily_rate: float = 0.0,
    max_single_weight: float = 0.45,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute strictly causal Top-3 Dual Momentum + Inverse-63d Volatility weights.

    Returns `(target_weights_including_sgov, signal_diagnostics)`.
    """
    scores: list[tuple[float, str, float]] = []
    diagnostics: dict[str, dict[str, float]] = {}

    for sym in sorted(closes_by_symbol):
        closes = closes_by_symbol[sym]
        n = len(closes)
        if n < 201:
            continue
        t = n - 1
        lbs = (63, 126, 252) if n >= 253 else (63, 126)
        mom_vals: list[float] = []
        for lb in lbs:
            p0 = closes[t - lb]
            p1 = closes[t]
            if p0 > 0.0 and p1 > 0.0:
                mom_vals.append(((p1 / p0) - 1.0) - rf_daily_rate * lb)
        if not mom_vals:
            continue
        mom_score = sum(mom_vals) / len(mom_vals)
        sma200 = _sma(closes, t, 200)
        vol63 = _realized_vol_ann(closes, t, 63)
        above_sma200 = closes[t] > sma200
        qualifies = (mom_score > 0.0) and above_sma200
        diagnostics[sym] = {
            "mom_score_pct": round(mom_score * 100.0, 2),
            "above_sma200": 1.0 if above_sma200 else 0.0,
            "vol63_pct": round(vol63 * 100.0, 2),
            "qualifies": 1.0 if qualifies else 0.0,
        }
        if qualifies:
            scores.append((mom_score, sym, vol63))

    scores.sort(key=lambda item: (-item[0], item[1]))
    top = scores[:3]

    weights: dict[str, float] = {}
    if top:
        deploy_cap = len(top) / 3.0
        inv_v = {sym: 1.0 / max(0.05, vol) for _, sym, vol in top}
        tot_iv = sum(inv_v.values())
        for _, sym, _ in top:
            w = min(max_single_weight, deploy_cap * (inv_v[sym] / tot_iv))
            if w > 1e-4:
                weights[sym] = round(w, 6)

    used = sum(weights.values())
    sgov_w = max(0.0, 1.0 - used)
    if sgov_w > 1e-4:
        weights[DEFAULT_CASH_ETF] = round(sgov_w, 6)
    return weights, diagnostics


@dataclass
class TaaPaperResult:
    trade_date: str
    executed_at_utc: str
    skipped_duplicate: bool
    rebalanced_month: bool
    rebalance_month_key: str
    equity_before_usd: float
    equity_after_usd: float
    cash_after_usd: float
    settled_cash_after_usd: float
    unsettled_cash_after_usd: float
    trading_days_completed: int
    signal_weights: dict[str, float]
    target_weights: dict[str, float]
    positions_after: dict[str, int]
    execution_tier: str = ""
    orders: list[dict[str, Any]] = field(default_factory=list)
    signal_diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_taa_crisis_paper_step(
    *,
    data_dir: Path,
    starting_equity_usd: float = 2000.0,
    refresh: bool = True,
    slippage_bps: float = 5.0,
    force: bool = False,
    auto_small_account_tier: bool = True,
    tier_threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
) -> TaaPaperResult:
    """Execute one idempotent daily EOD paper step for Monthly Multi-Asset TAA / Crisis Alpha."""
    data_dir = Path(data_dir)
    _assert_not_killed(data_dir)
    etf_dir = data_dir / "cache" / "etf_daily"

    signal_syms = set(TAA_CRISIS_UNIVERSE)
    twin_syms = set(execution_twin_symbols_for(signal_syms)) if auto_small_account_tier else set()
    all_syms = sorted(signal_syms | twin_syms | {DEFAULT_CASH_ETF})

    loader = EtfDailyDataLoader(etf_dir)
    frames: dict[str, list[DailyBar]] = {}
    for sym in all_syms:
        try:
            bars = loader.load_symbol(sym, refresh=refresh, source="yahoo" if refresh else "cache")
            if not bars:
                bars = load_or_fetch_macro_daily_bars(sym, cache_dir=etf_dir, refresh=refresh)
        except Exception:
            if sym in twin_syms:
                bars = []
            else:
                raise
        if bars:
            frames[sym] = bars

    core_syms = [s for s in TAA_CRISIS_UNIVERSE if s in frames and len(frames[s]) >= 205]
    if len(core_syms) < 4:
        raise RuntimeError(f"Insufficient TAA Crisis Alpha cached history ({len(core_syms)} symbols)")

    by_sym_date = {s: {b.trade_date: b for b in frames[s]} for s in core_syms}
    common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))
    if len(common_dates) < 205:
        raise RuntimeError(f"Insufficient aligned daily history for TAA Crisis Alpha ({len(common_dates)} days)")

    latest_date = common_dates[-1]
    latest_prices: dict[str, float] = {s: float(by_sym_date[s][latest_date].close) for s in core_syms}
    for twin_sym in twin_syms:
        t_bars = frames.get(twin_sym) or []
        if t_bars and t_bars[-1].close > 0.0:
            latest_prices[twin_sym] = float(t_bars[-1].close)
    sgov_bars = frames.get(DEFAULT_CASH_ETF) or []
    latest_prices[DEFAULT_CASH_ETF] = float(sgov_bars[-1].close) if sgov_bars else 100.50

    irx_dates, irx_rates = _normalize_irx(load_cached_scalar_series(etf_dir, "IRX"))
    rf_day = _rf_daily(latest_date, irx_dates, irx_rates)

    state_path = data_dir / "taa_crisis_paper_state.json"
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
            "last_rebalance_month": None,
            "last_signal_weights": {},
            "trading_days_completed": 0,
            "equity_curve": [],
        }

    ledger_path = data_dir / "taa_crisis_ledger.db"
    seed_cash = float(state.get("settled_cash_usd", state.get("cash_usd", starting_equity_usd)))
    ledger = SettledCashLedger(ledger_path, initial_settled_cash=seed_cash)
    ledger.settle_due(latest_date)

    positions: dict[str, int] = {k: int(v) for k, v in (state.get("positions") or {}).items() if int(v) > 0}
    settled_before = ledger.available_settled_cash(latest_date)
    unsettled_before = ledger.unsettled_cash(latest_date)
    cash_before = settled_before + unsettled_before
    eq_before = cash_before + sum(qty * latest_prices.get(sym, 0.0) for sym, qty in positions.items())

    # Monthly calendar rebalance cadence: recompute signal on Day 1 or new YYYY-MM calendar month
    month_key = latest_date.strftime("%Y-%m")
    prior_sig = state.get("last_signal_weights")
    need_rebalance = (
        force
        or not isinstance(prior_sig, dict)
        or not prior_sig
        or state.get("last_rebalance_month") != month_key
    )

    closes_map = {s: [float(by_sym_date[s][d].close) for d in common_dates] for s in core_syms}
    computed_weights, diagnostics = compute_taa_crisis_weights(closes_map, rf_daily_rate=rf_day)
    if need_rebalance:
        signal_weights = computed_weights
    else:
        signal_weights = {str(k): float(v) for k, v in prior_sig.items()}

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
        signal_weights,
        eq_before,
        available_prices=latest_prices,
        threshold_usd=tier_threshold_usd,
        enabled=auto_small_account_tier,
        current_is_small=prev_tier_is_small,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    if state.get("last_trade_date") == latest_date.isoformat() and not force:
        ledger.close()
        return TaaPaperResult(
            trade_date=latest_date.isoformat(),
            executed_at_utc=now_iso,
            skipped_duplicate=True,
            rebalanced_month=False,
            rebalance_month_key=month_key,
            equity_before_usd=round(eq_before, 2),
            equity_after_usd=round(eq_before, 2),
            cash_after_usd=round(cash_before, 2),
            settled_cash_after_usd=round(settled_before, 2),
            unsettled_cash_after_usd=round(unsettled_before, 2),
            trading_days_completed=int(state.get("trading_days_completed", 0)),
            signal_weights=signal_weights,
            target_weights=target_weights,
            positions_after=positions,
            execution_tier=exec_tier_label,
            orders=[],
            signal_diagnostics=diagnostics,
        )

    # Execute monthly rebalance (or settle pending T+1 buys from prior day's monthly rebalance)
    pending_t1_finish = bool(state.get("pending_t1_buys"))
    orders: list[dict[str, Any]] = []
    any_deferred_t1 = False
    if need_rebalance or pending_t1_finish:
        target_shares: dict[str, int] = {}
        for sym, w in target_weights.items():
            px = latest_prices.get(sym, 0.0)
            if px > 0.0:
                target_shares[sym] = int((eq_before * w) // px)

        slip = max(0.0, float(slippage_bps)) / 10_000.0
        all_trade_syms = sorted(set(positions) | set(target_shares))
        order_seq = 0
        side_passes = ("SELL", "BUY") if need_rebalance else ("BUY",)
        for side_pass in side_passes:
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
                    oid = f"taa-paper-{latest_date.isoformat()}-{order_seq}-sell-{sym}"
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
                        oid = f"taa-paper-{latest_date.isoformat()}-{order_seq}-buy-{sym}"
                        ledger.reserve_buy(oid, cost, 0.0, latest_date)
                        ledger.on_buy_fill(oid, cost, 0.0, True)
                        positions[sym] = cur_q + sh
                        status = "FILLED" if sh == delta else "PARTIAL_T1_CAPPED"
                        if sh < delta:
                            any_deferred_t1 = True
                        orders.append(
                            {
                                "symbol": sym,
                                "side": "BUY",
                                "shares": sh,
                                "requested_shares": delta,
                                "fill_price": fill_px,
                                "commission": 0.0,
                                "status": status,
                            }
                        )
                    else:
                        any_deferred_t1 = True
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
    days_done = int(state.get("trading_days_completed", 0)) + (
        0 if state.get("last_trade_date") == latest_date.isoformat() else 1
    )

    state["cash_usd"] = round(cash_after, 2)
    state["settled_cash_usd"] = round(settled_after, 2)
    state["unsettled_cash_usd"] = round(unsettled_after, 2)
    state["t1_ledger_active"] = True
    state["pending_t1_buys"] = any_deferred_t1
    state["positions"] = dict(sorted(positions.items()))
    state["last_trade_date"] = latest_date.isoformat()
    state["last_rebalance_month"] = month_key
    state["last_signal_weights"] = signal_weights
    state["target_weights"] = target_weights
    state["signal_diagnostics"] = diagnostics
    state["trading_days_completed"] = days_done
    state["current_equity_usd"] = round(eq_after, 2)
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
            "rebalanced_month": bool(need_rebalance),
        }
    )
    state["equity_curve"] = curve[-500:]
    _write_json(state_path, state)

    result = TaaPaperResult(
        trade_date=latest_date.isoformat(),
        executed_at_utc=now_iso,
        skipped_duplicate=False,
        rebalanced_month=bool(need_rebalance),
        rebalance_month_key=month_key,
        equity_before_usd=round(eq_before, 2),
        equity_after_usd=round(eq_after, 2),
        cash_after_usd=round(cash_after, 2),
        settled_cash_after_usd=round(settled_after, 2),
        unsettled_cash_after_usd=round(unsettled_after, 2),
        trading_days_completed=days_done,
        signal_weights=signal_weights,
        target_weights=target_weights,
        positions_after=dict(sorted(positions.items())),
        execution_tier=exec_tier_label,
        orders=orders,
        signal_diagnostics=diagnostics,
    )
    log_path = data_dir / "taa_crisis_rebalance_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict()) + "\n")
    return result
