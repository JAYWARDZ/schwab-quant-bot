"""Stage 2 persistent daily RTH paper runner for Track C: CME Micro Futures (MES / MNQ).

Evaluates the latest completed RTH session (09:30-15:55 ET) across all Track C intraday
strategies (`orb`, `vwap_pullback`, `vwap_reversion`) on regulated CME Globex micro
contracts (`MES`, `MNQ`) with zero overnight holds, 1-contract cap, $100 daily loss lock,
and exact commissions + slippage.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from schwab_bot.engine.ledger import UsMarketCalendar

from schwab_bot.futures.engine import (
    CME_MICRO_SPECS,
    ET_TZ,
    FuturesBar,
    FuturesRiskConfig,
    StrategyName,
    load_or_fetch_futures_bars,
    run_futures_backtest,
)

DEFAULT_TRACK_C_SYMBOLS: tuple[str, ...] = ("MES", "MNQ")
DEFAULT_TRACK_C_STRATEGIES: tuple[StrategyName, ...] = (
    "orb",
    "vwap_pullback",
    "vwap_reversion",
)


class FuturesPaperHaltedError(RuntimeError):
    """Raised when Track C futures paper execution is blocked by an active kill switch."""


@dataclass
class FuturesPaperStepResult:
    trade_date: str
    executed_at_utc: str
    skipped_duplicate: bool
    trading_days_completed: int
    starting_equity_per_model_usd: float
    total_models: int
    session_trades: int
    session_net_pnl_usd: float
    cumulative_net_pnl_usd: float
    best_model: str | None
    best_model_equity_usd: float
    models_summary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_not_killed(data_dir: Path) -> None:
    kill_path = data_dir / "kill_switch.json"
    if kill_path.exists():
        try:
            payload = json.loads(kill_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FuturesPaperHaltedError(
                f"Track C futures paper blocked (fail-closed): corrupt or unreadable kill_switch.json ({exc})."
            ) from exc
        if not isinstance(payload, dict):
            raise FuturesPaperHaltedError(
                "Track C futures paper blocked (fail-closed): kill_switch.json must be a JSON object."
            )
        if payload.get("active") is True or payload.get("tripped") is True:
            raise FuturesPaperHaltedError(
                "Track C futures paper blocked: emergency kill switch is ACTIVE (run `bot kill --reset` to clear)."
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _rth_bars_by_date(bars: list[FuturesBar], cfg: FuturesRiskConfig) -> dict[date, list[FuturesBar]]:
    cal = UsMarketCalendar()
    out: dict[date, list[FuturesBar]] = {}
    for b in bars:
        dt_et = b.ts_utc.astimezone(ET_TZ)
        d_et = dt_et.date()
        if not cal.is_trading_day(d_et):
            continue
        day_hard_flat = min(cfg.hard_flat_time, time(12, 55)) if cal.is_early_close(d_et) else cfg.hard_flat_time
        if cfg.rth_start <= dt_et.time() <= day_hard_flat:
            out.setdefault(d_et, []).append(b)
    return out


def _safe_load_bars(
    symbol: str,
    *,
    cache_dir: Path,
    interval: str,
    range_str: str,
    refresh: bool,
) -> tuple[list[FuturesBar], str]:
    try:
        return load_or_fetch_futures_bars(
            symbol,
            cache_dir=cache_dir,
            interval=interval,
            range_str=range_str,
            refresh=refresh,
        )
    except Exception:
        if refresh:
            return load_or_fetch_futures_bars(
                symbol,
                cache_dir=cache_dir,
                interval=interval,
                range_str=range_str,
                refresh=False,
            )
        raise


def run_futures_paper_step(
    *,
    data_dir: Path,
    symbols: tuple[str, ...] = DEFAULT_TRACK_C_SYMBOLS,
    strategies: tuple[StrategyName, ...] = DEFAULT_TRACK_C_STRATEGIES,
    starting_equity_usd: float = 2000.0,
    risk: FuturesRiskConfig | None = None,
    interval: str = "5m",
    range_str: str = "5d",
    refresh: bool = True,
    force: bool = False,
    min_rth_bars: int = 35,
    bars_by_symbol: dict[str, list[FuturesBar]] | None = None,
) -> FuturesPaperStepResult:
    """Run one idempotent EOD walk-forward paper step for Track C CME Micro Futures."""
    data_dir = Path(data_dir)
    _assert_not_killed(data_dir)
    cfg = risk or FuturesRiskConfig(starting_equity_usd=float(starting_equity_usd))
    cache_dir = data_dir / "cache" / "futures"

    norm_syms = tuple(s.strip().upper() for s in symbols if s.strip().upper() in CME_MICRO_SPECS)
    if not norm_syms:
        raise ValueError(f"No supported CME micro futures symbols provided: {symbols}")

    rth_map: dict[str, dict[date, list[FuturesBar]]] = {}
    sources: dict[str, str] = {}
    for sym in norm_syms:
        if bars_by_symbol is not None and sym in bars_by_symbol:
            bars, src = bars_by_symbol[sym], "injected"
        else:
            bars, src = _safe_load_bars(
                sym,
                cache_dir=cache_dir,
                interval=interval,
                range_str=range_str,
                refresh=refresh,
            )
        sources[sym] = src
        cal = UsMarketCalendar()
        by_d = {
            d: bl
            for d, bl in _rth_bars_by_date(bars, cfg).items()
            if len(bl) >= (max(6, int(min_rth_bars * 0.5)) if cal.is_early_close(d) else min_rth_bars)
        }
        if not by_d:
            raise RuntimeError(f"No completed RTH sessions (>={min_rth_bars} bars) available for {sym}")
        rth_map[sym] = by_d

    common_dates = sorted(set.intersection(*(set(m.keys()) for m in rth_map.values())))
    if not common_dates:
        raise RuntimeError("No common completed RTH trading dates across Track C futures symbols")
    latest_date = common_dates[-1]
    latest_iso = latest_date.isoformat()

    state_path = data_dir / "futures_paper_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "starting_equity_per_model_usd": float(cfg.starting_equity_usd),
            "interval": interval,
            "last_trade_date": None,
            "trading_days_completed": 0,
            "models": {},
        }

    models: dict[str, dict[str, Any]] = dict(state.get("models") or {})
    now_iso = datetime.now(timezone.utc).isoformat()

    def _build_result(*, skipped: bool, sess_trades: int, sess_pnl: float) -> FuturesPaperStepResult:
        cum_pnl = round(sum(float(m.get("cumulative_net_pnl_usd", 0.0)) for m in models.values()), 2)
        best_key: str | None = None
        best_eq = float(cfg.starting_equity_usd)
        for mk, mv in sorted(models.items()):
            eq = float(mv.get("current_equity_usd", cfg.starting_equity_usd))
            if best_key is None or eq > best_eq:
                best_key = mk
                best_eq = eq
        summary_view = {
            mk: {
                "symbol": mv["symbol"],
                "strategy": mv["strategy"],
                "current_equity_usd": mv["current_equity_usd"],
                "cumulative_net_pnl_usd": mv["cumulative_net_pnl_usd"],
                "total_trades": mv["total_trades"],
                "win_rate_pct": mv["win_rate_pct"],
                "daily_kill_hits": mv["daily_kill_hits"],
                "last_session_net_pnl_usd": mv.get("last_session_net_pnl_usd", 0.0),
                "last_session_trades": mv.get("last_session_trades", 0),
            }
            for mk, mv in sorted(models.items())
        }
        return FuturesPaperStepResult(
            trade_date=latest_iso,
            executed_at_utc=now_iso,
            skipped_duplicate=skipped,
            trading_days_completed=int(state.get("trading_days_completed", 0)),
            starting_equity_per_model_usd=float(cfg.starting_equity_usd),
            total_models=len(models),
            session_trades=sess_trades,
            session_net_pnl_usd=round(sess_pnl, 2),
            cumulative_net_pnl_usd=cum_pnl,
            best_model=best_key,
            best_model_equity_usd=round(best_eq, 2),
            models_summary=summary_view,
        )

    if state.get("last_trade_date") == latest_iso and not force:
        return _build_result(skipped=True, sess_trades=0, sess_pnl=0.0)

    is_rerun_same_date = state.get("last_trade_date") == latest_iso
    session_trades_total = 0
    session_pnl_total = 0.0

    for sym in norm_syms:
        day_bars = rth_map[sym][latest_date]
        for strat in strategies:
            key = f"{sym}:{strat}"
            m = dict(
                models.get(key)
                or {
                    "symbol": sym,
                    "strategy": strat,
                    "starting_equity_usd": float(cfg.starting_equity_usd),
                    "current_equity_usd": float(cfg.starting_equity_usd),
                    "cumulative_gross_pnl_usd": 0.0,
                    "cumulative_costs_usd": 0.0,
                    "cumulative_net_pnl_usd": 0.0,
                    "total_trades": 0,
                    "winning_trades": 0,
                    "win_rate_pct": 0.0,
                    "daily_kill_hits": 0,
                    "equity_curve": [],
                    "recent_trades": [],
                }
            )
            # If --force re-runs the same trade_date, roll back the prior same-date entry first
            if is_rerun_same_date:
                prev_pts = [pt for pt in (m.get("equity_curve") or []) if pt.get("date") == latest_iso]
                if prev_pts:
                    prev_pt = prev_pts[-1]
                    m["current_equity_usd"] = round(
                        float(m["current_equity_usd"]) - float(prev_pt.get("session_net_pnl_usd", 0.0)), 2
                    )
                    m["cumulative_gross_pnl_usd"] = round(
                        float(m["cumulative_gross_pnl_usd"]) - float(prev_pt.get("session_gross_pnl_usd", 0.0)), 2
                    )
                    m["cumulative_costs_usd"] = round(
                        float(m["cumulative_costs_usd"]) - float(prev_pt.get("session_costs_usd", 0.0)), 2
                    )
                    m["cumulative_net_pnl_usd"] = round(
                        float(m["cumulative_net_pnl_usd"]) - float(prev_pt.get("session_net_pnl_usd", 0.0)), 2
                    )
                    m["total_trades"] = max(0, int(m["total_trades"]) - int(prev_pt.get("trades", 0)))
                    m["winning_trades"] = max(0, int(m["winning_trades"]) - int(prev_pt.get("wins", 0)))
                    m["daily_kill_hits"] = max(0, int(m["daily_kill_hits"]) - int(prev_pt.get("kill_hits", 0)))

            day_cfg = FuturesRiskConfig(
                starting_equity_usd=float(m["current_equity_usd"]),
                max_contracts=cfg.max_contracts,
                max_daily_loss_usd=cfg.max_daily_loss_usd,
                max_trades_per_day=cfg.max_trades_per_day,
                rth_start=cfg.rth_start,
                last_entry_time=cfg.last_entry_time,
                hard_flat_time=cfg.hard_flat_time,
                atr_period=cfg.atr_period,
                orb_minutes=cfg.orb_minutes,
                stop_atr_mult=cfg.stop_atr_mult,
                reward_risk_ratio=cfg.reward_risk_ratio,
                vwap_reversion_z=cfg.vwap_reversion_z,
                max_stop_usd=cfg.max_stop_usd,
            )
            rep = run_futures_backtest(
                day_bars,
                symbol=sym,
                strategy=strat,
                risk=day_cfg,
                source=sources[sym],
                bar_interval=interval,
            )
            day_trades = rep.sample_trades
            wins_today = sum(1 for t in day_trades if float(t.get("net_pnl_usd", 0.0)) > 0.0)
            gross_today = float(rep.full.gross_pnl_usd)
            costs_today = float(rep.full.total_costs_usd)
            net_today = float(rep.full.net_pnl_usd)
            kills_today = int(rep.full.daily_kill_hits)

            m["current_equity_usd"] = round(float(m["current_equity_usd"]) + net_today, 2)
            m["cumulative_gross_pnl_usd"] = round(float(m["cumulative_gross_pnl_usd"]) + gross_today, 2)
            m["cumulative_costs_usd"] = round(float(m["cumulative_costs_usd"]) + costs_today, 2)
            m["cumulative_net_pnl_usd"] = round(float(m["cumulative_net_pnl_usd"]) + net_today, 2)
            m["total_trades"] = int(m["total_trades"]) + int(rep.full.trades)
            m["winning_trades"] = int(m["winning_trades"]) + wins_today
            m["win_rate_pct"] = round(
                (100.0 * m["winning_trades"] / m["total_trades"]) if m["total_trades"] > 0 else 0.0, 2
            )
            m["daily_kill_hits"] = int(m["daily_kill_hits"]) + kills_today
            m["last_session_trades"] = int(rep.full.trades)
            m["last_session_net_pnl_usd"] = round(net_today, 2)

            curve = [pt for pt in (m.get("equity_curve") or []) if pt.get("date") != latest_iso]
            curve.append(
                {
                    "date": latest_iso,
                    "equity_usd": m["current_equity_usd"],
                    "trades": int(rep.full.trades),
                    "wins": wins_today,
                    "kill_hits": kills_today,
                    "session_gross_pnl_usd": round(gross_today, 2),
                    "session_costs_usd": round(costs_today, 2),
                    "session_net_pnl_usd": round(net_today, 2),
                }
            )
            m["equity_curve"] = curve[-500:]

            prev_trades = [t for t in (m.get("recent_trades") or []) if t.get("trade_date") != latest_iso]
            m["recent_trades"] = (prev_trades + day_trades)[-40:]
            models[key] = m

            session_trades_total += int(rep.full.trades)
            session_pnl_total += net_today

    days_done = int(state.get("trading_days_completed", 0)) + (0 if is_rerun_same_date else 1)
    state["starting_equity_per_model_usd"] = float(cfg.starting_equity_usd)
    state["interval"] = interval
    state["last_trade_date"] = latest_iso
    state["trading_days_completed"] = days_done
    state["updated_at_utc"] = now_iso
    state["models"] = dict(sorted(models.items()))
    state["aggregate"] = {
        "total_models": len(models),
        "total_trades": sum(int(m["total_trades"]) for m in models.values()),
        "cumulative_net_pnl_usd": round(sum(float(m["cumulative_net_pnl_usd"]) for m in models.values()), 2),
        "last_session_trades": session_trades_total,
        "last_session_net_pnl_usd": round(session_pnl_total, 2),
    }
    _write_json(state_path, state)

    result = _build_result(skipped=False, sess_trades=session_trades_total, sess_pnl=session_pnl_total)
    log_path = data_dir / "futures_paper_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict()) + "\n")
    return result
