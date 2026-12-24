"""Unified CLI entrypoint for scanning, tuning, verifying, paper/live execution, kill switch, and UI."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from schwab_bot.adapters.paper_adapter import (
    CompletedPaperTrade,
    GraduationReport,
    PaperExecutionPort,
    PaperOrder,
    PaperPosition,
    SimulatedPaperAdapter,
    evaluate_paper_graduation,
)
from schwab_bot.adapters.schwab_adapter import (
    SchwabLiveAdapter,
    authorize_schwab_manual_from_env,
    create_schwab_client_from_env,
    verify_schwab_readonly,
)
from schwab_bot.config import AccountMode, BotConfig, TradingStage, load_dotenv_file
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import DailyScanner, WatchlistStore
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import (
    LiveStageLockedError,
    ModeSwitchDeniedError,
    OrderIntent,
    RiskGuard,
)
from schwab_bot.engine.strategy_core import StrategyCore
from schwab_bot.explainability.models import ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier, VectorBTSweeper
from schwab_bot.strategies import STRATEGY_REGISTRY
from schwab_bot.strategies.incremental import BarEvent

_ET_TZ = ZoneInfo("America/New_York")
_DEFAULT_DATA_DIR = Path("data")


def default_synthetic_snapshots() -> list[dict[str, Any]]:
    """Return deterministic offline market snapshots for synthetic scanner demos."""
    return [
        {
            "symbol": "XYZ",
            "venue": "NASDAQ",
            "price": 6.85,
            "volume": 1_250_000,
            "rvol": 2.4,
            "bid": 6.84,
            "ask": 6.86,
        },
        {
            "symbol": "LMN",
            "venue": "NYSE",
            "price": 7.35,
            "volume": 890_000,
            "rvol": 1.9,
            "bid": 7.34,
            "ask": 7.36,
        },
        {
            "symbol": "PENY",
            "venue": "NASDAQ",
            "price": 4.25,
            "volume": 720_000,
            "rvol": 3.1,
            "bid": 4.24,
            "ask": 4.26,
        },
        {
            "symbol": "OTCX",
            "venue": "OTC",
            "price": 2.40,
            "volume": 650_000,
            "rvol": 2.8,
            "bid": 2.38,
            "ask": 2.42,
        },
    ]


def _load_bars_for_cli(
    data_dir: Path,
    symbol: str,
    venue: str,
    source: str,
    weeks: int,
) -> pd.DataFrame:
    loader = HistoricalDataLoader(data_dir / "cache")
    if source == "synthetic":
        return loader.generate_synthetic_fixture(symbol=symbol, venue=venue, weeks=weeks)
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=weeks * 7 + 5)
    return loader.load_bars(
        symbol=symbol,
        start=start_dt,
        end=end_dt,
        interval="1m",
        source=source,  # type: ignore[arg-type]
    )


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, default=str)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_explanation_store(data_dir: Path) -> ExplanationStore:
    return ExplanationStore(data_dir / "explanations.db", data_dir / "explanations.jsonl")


def _inspect_kill_switch_file(
    kill_path: Path,
) -> tuple[bool, bool, dict[str, Any] | None, str | None]:
    """Inspect kill_switch.json fail-closed.

    Returns ``(exists, is_halted, payload, corrupt_error)``.
    Treats unreadable/corrupt JSON, non-dict JSON, ``active=True``, ``tripped=True``,
    or ambiguous/missing boolean flags as halted (fail-closed).
    """
    if not kill_path.exists():
        return False, False, None, None
    try:
        raw = json.loads(kill_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return True, True, None, f"{type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return True, True, None, f"expected JSON object, got {type(raw).__name__}"
    if raw.get("active") is True or raw.get("tripped") is True:
        return True, True, raw, None
    if (
        ("active" in raw or "tripped" in raw)
        and raw.get("active", False) is False
        and raw.get("tripped", False) is False
    ):
        return True, False, raw, None
    return True, True, raw, "ambiguous or missing active/tripped flags in kill_switch.json"


def _active_halt_reason(data_dir: Path, include_paper_state: bool = False) -> str | None:
    ks_exists, ks_halted, _ks_payload, ks_err = _inspect_kill_switch_file(
        data_dir / "kill_switch.json"
    )
    if ks_exists and ks_halted:
        if ks_err is not None:
            return (
                f"Corrupt or unreadable kill_switch.json (fail-closed halt: {ks_err}; "
                "inspect state and run 'bot kill --reset' to resume)"
            )
        return (
            "Emergency kill switch is active in kill_switch.json "
            "(run 'bot kill --reset' or pass '--reset-kill-switch' to resume)"
        )
    if include_paper_state:
        paper_path = data_dir / "paper_state.json"
        if paper_path.exists():
            paper_state = _read_json_if_exists(paper_path)
            if paper_state is None:
                return (
                    "Corrupt or unreadable paper_state.json (fail-closed halt; "
                    "inspect state or reset paper state before resuming)"
                )
            if paper_state.get("halted") is True:
                return (
                    "Paper session is halted in paper_state.json "
                    "(run 'bot kill --reset' or pass '--reset-kill-switch' to resume)"
                )
    return None


def clear_kill_switch(data_dir: Path) -> None:
    """Acknowledge and clear active emergency kill-switch / paper halt state."""
    now_iso = datetime.now(timezone.utc).isoformat()
    kill_path = data_dir / "kill_switch.json"
    ks_exists, ks_halted, kill_payload, ks_err = _inspect_kill_switch_file(kill_path)
    if ks_exists and (ks_halted or ks_err is not None):
        if kill_payload is None:
            _write_json(
                kill_path,
                {
                    "active": False,
                    "tripped": False,
                    "cleared_at": now_iso,
                    "cleared_corrupt_file": True,
                },
            )
        else:
            kill_payload["active"] = False
            kill_payload["tripped"] = False
            kill_payload["cleared_at"] = now_iso
            _write_json(kill_path, kill_payload)

    state_path = data_dir / "paper_state.json"
    paper_state = _read_json_if_exists(state_path)
    if paper_state is not None and paper_state.get("halted") is True:
        paper_state["halted"] = False
        paper_state["resumed_at"] = now_iso
        _write_json(state_path, paper_state)

    etf_state_path = data_dir / "etf_paper_state.json"
    etf_state = _read_json_if_exists(etf_state_path)
    if etf_state is not None and etf_state.get("halted") is True:
        etf_state["halted"] = False
        etf_state["resumed_at"] = now_iso
        _write_json(etf_state_path, etf_state)


def _marketable_buy_limit(ask: float) -> float:
    """Round an ask price up to the valid tick (>=1.00: $0.01, <1.00: $0.0001)."""
    if ask <= 0.0:
        raise ValueError(f"ask price must be positive (got {ask})")
    if ask >= 1.0:
        tick = 0.01
        decimals = 2
    else:
        tick = 0.0001
        decimals = 4
    return round(math.ceil((ask - 1e-12) / tick) * tick, decimals)


def _kill_switch_triggered_since(data_dir: Path, since_utc: datetime) -> bool:
    ks_exists, ks_halted, payload, ks_err = _inspect_kill_switch_file(
        data_dir / "kill_switch.json"
    )
    if not ks_exists or not ks_halted:
        return False
    if ks_err is not None or payload is None:
        return True
    raw_ts = payload.get("triggered_at") or payload.get("ts_utc")
    if not raw_ts:
        return True
    try:
        triggered = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
    except ValueError:
        return True
    if triggered.tzinfo is None:
        triggered = triggered.replace(tzinfo=timezone.utc)
    return triggered.astimezone(timezone.utc) >= since_utc


def _serialize_paper_state(
    strategy: str,
    symbol: str,
    mode: AccountMode,
    adapter: SimulatedPaperAdapter,
    halted: bool = False,
) -> dict[str, Any]:
    scorecard = adapter.compute_scorecard()
    snap = adapter.get_account_snapshot()
    return {
        "strategy": strategy,
        "symbol": symbol,
        "mode": mode.value,
        "halted": halted,
        "starting_equity": float(adapter.starting_equity),
        "snapshot": snap,
        "open_buy_reservations": dict(adapter._reserved_amounts),
        "completed_trades": [
            trade.model_dump(mode="json") for trade in adapter.completed_trades
        ],
        "realized_net_pnl": float(adapter._realized_net_pnl),
        "option_b_cash_delta": float(adapter._option_b_cash_delta),
        "open_positions": {
            sym: pos.model_dump(mode="json")
            for sym, pos in adapter.positions.items()
        },
        "working_orders": {
            oid: order.model_dump(mode="json")
            for oid, order in adapter.working_orders.items()
        },
        "last_quotes": {
            sym: quote.model_dump(mode="json")
            for sym, quote in adapter.last_quotes.items()
        },
        "scorecard": scorecard.model_dump(mode="json"),
        "latency": [
            {
                "order_id": rec.order_id,
                "internal_engine_us": rec.internal_engine_us,
                "wire_ack_ms": rec.wire_ack_ms,
            }
            for rec in adapter.latency_records[-50:]
        ],
    }


def _run_scan(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    cfg = BotConfig()
    store = WatchlistStore(data_dir / "watchlist.db", max_active=cfg.max_active_symbols)

    try:
        if args.pin:
            store.pin(args.pin)
        if args.add:
            price = float(args.price)
            if price <= 0.0 or price >= cfg.max_price:
                raise ValueError(
                    f"Manual watchlist price ${price:.2f} must be strictly in (0, ${cfg.max_price:.2f})"
                )
            store.add_manual(args.add, args.venue, price)
        if args.remove:
            store.remove(args.remove)
        if args.blacklist:
            store.blacklist(args.blacklist)
    except ValueError as exc:
        print(f"Watchlist update failed: {exc}", file=sys.stderr)
        return 1

    use_synthetic = args.source == "synthetic" or (
        args.source == "auto" and not os.environ.get("POLYGON_API_KEY", "").strip()
    )
    provider = default_synthetic_snapshots if use_synthetic else None
    scanner = DailyScanner(cfg, snapshot_provider=provider)
    try:
        candidates = scanner.scan()
    except Exception as exc:
        print(f"Scan failed: {exc}", file=sys.stderr)
        return 1

    active = store.apply_scan(candidates)
    print(f"Scanned {len(candidates)} candidate(s); active watchlist holds {len(active)} symbol(s).")
    for cand in candidates[:10]:
        fee_label = f"${cand.commission:.2f} OTC" if cand.commission > 0 else "$0.00"
        print(
            f"  {cand.symbol:<6} {cand.venue:<7} ${cand.price:>5.2f} "
            f"RVOL={cand.rvol:>4.2f}x spread={cand.spread_pct * 100:>4.2f}% fee={fee_label}"
        )
    return 0


def _run_sweep(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    cfg = BotConfig(mode=AccountMode(args.mode))
    try:
        bars_df = _load_bars_for_cli(
            data_dir=data_dir,
            symbol=args.symbol,
            venue=args.venue,
            source=args.source,
            weeks=int(args.weeks),
        )
        results = VectorBTSweeper(cfg).sweep(
            strategy_name=args.strategy,
            bars_df=bars_df,
            starting_equity=float(args.equity),
            spread_multipliers=tuple(float(m) for m in args.spread_mult),
        )
    except Exception as exc:
        print(f"Sweep failed: {exc}", file=sys.stderr)
        return 1

    if not results:
        print("Sweep produced no candidates.", file=sys.stderr)
        return 1

    best = results[0]
    _write_json(
        data_dir / f"best_{args.strategy}_{args.symbol.upper()}.json",
        {
            "strategy": best.strategy,
            "symbol": args.symbol.upper(),
            "params": best.params,
            "spread_multiplier": best.spread_multiplier,
            "in_sample_net_pnl": best.scorecard.total_net_pnl,
            "in_sample_win_rate": best.scorecard.weekly_win_rate,
            "oos_net_pnl": (
                best.out_of_sample_scorecard.total_net_pnl
                if best.out_of_sample_scorecard is not None
                else None
            ),
        },
    )
    print(
        f"Sweep [{args.strategy} on {args.symbol.upper()}] evaluated {len(results)} config(s). "
        f"Best params={best.params} | IS Net=${best.scorecard.total_net_pnl:+.2f} "
        f"({best.scorecard.weekly_win_rate * 100:.0f}% weeks)"
    )
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    cfg = BotConfig(mode=AccountMode(args.mode))
    params: dict[str, float] = {}
    if args.params_json:
        params = {str(k): float(v) for k, v in json.loads(args.params_json).items()}
    else:
        saved = _read_json_if_exists(
            data_dir / f"best_{args.strategy}_{args.symbol.upper()}.json"
        )
        if saved and isinstance(saved.get("params"), dict):
            params = {str(k): float(v) for k, v in saved["params"].items()}

    try:
        bars_df = _load_bars_for_cli(
            data_dir=data_dir,
            symbol=args.symbol,
            venue=args.venue,
            source=args.source,
            weeks=int(args.weeks),
        )
        store = _build_explanation_store(data_dir)
        scorecard, explanations = NautilusVerifier(cfg).verify(
            strategy_name=args.strategy,
            params=params,
            bars_df=bars_df,
            starting_equity=float(args.equity),
            explanation_store=store,
            symbol=args.symbol,
        )
    except Exception as exc:
        print(f"Verify failed: {exc}", file=sys.stderr)
        return 1

    stage1_ok = len(scorecard.weeks) > 0 and scorecard.total_net_pnl > 0.0
    _write_json(
        data_dir / "stage1_verified.json",
        {
            "verified": True,
            "net_positive": stage1_ok,
            "strategy": args.strategy,
            "symbol": args.symbol.upper(),
            "params": params,
            "total_net_pnl": scorecard.total_net_pnl,
            "weekly_win_rate": scorecard.weekly_win_rate,
            "explanations_count": len(explanations),
        },
    )
    print(
        f"Nautilus verify [{args.strategy} on {args.symbol.upper()}]: "
        f"weeks={len(scorecard.weeks)} net=${scorecard.total_net_pnl:+.2f} "
        f"win_rate={scorecard.weekly_win_rate * 100:.0f}% explanations={len(explanations)}"
    )
    return 0


def _run_paper(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if getattr(args, "reset_kill_switch", False):
        clear_kill_switch(data_dir)
    halt_reason = _active_halt_reason(data_dir, include_paper_state=True)
    if halt_reason is not None:
        print(f"Paper trading blocked: {halt_reason}", file=sys.stderr)
        return 1

    days_req = max(1, int(args.days))
    cfg = BotConfig(stage=TradingStage.PAPER, mode=AccountMode(args.mode))
    strategy_cls = STRATEGY_REGISTRY.get(args.strategy)
    if strategy_cls is None:
        print(f"Unknown strategy {args.strategy!r}", file=sys.stderr)
        return 1

    try:
        bars_df = _load_bars_for_cli(
            data_dir=data_dir,
            symbol=args.symbol,
            venue=args.venue,
            source=args.source,
            weeks=max(1, (days_req + 4) // 5),
        )
    except Exception as exc:
        print(f"Paper data load failed: {exc}", file=sys.stderr)
        return 1

    if bars_df.empty:
        print("Paper simulation received zero bars.", file=sys.stderr)
        return 1

    bars_df = bars_df.copy()
    ts_utc = pd.to_datetime(bars_df["ts_utc"], utc=True)
    bars_df["ts_utc"] = ts_utc
    et_dates = ts_utc.dt.tz_convert(_ET_TZ).dt.date
    unique_dates = sorted(dict.fromkeys(et_dates.tolist()))[:days_req]
    bars_df = bars_df[et_dates.isin(set(unique_dates))].reset_index(drop=True)

    ledger_path = data_dir / "paper_ledger.db"
    if ledger_path.exists():
        ledger_path.unlink()
    ledger = SettledCashLedger(ledger_path, initial_settled_cash=float(args.equity))
    guard = RiskGuard(cfg, ledger, start_of_day_equity=float(args.equity))
    if cfg.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
        try:
            guard.set_mode(
                AccountMode.OPTION_B_HIGH_TURNOVER_1X,
                verified_equity=float(args.equity),
                is_margin_approved=True,
            )
        except Exception as exc:
            print(f"Paper mode setup failed: {exc}", file=sys.stderr)
            return 1

    store = _build_explanation_store(data_dir)
    adapter = SimulatedPaperAdapter(
        cfg,
        ledger,
        guard,
        explanation_store=store,
        starting_equity=float(args.equity),
        managed_by_core=True,
    )
    port = PaperExecutionPort(adapter)

    sym = args.symbol.strip().upper()
    params = dict(strategy_cls.meta().default_params)
    raw_params_json = getattr(args, "params_json", None)
    if raw_params_json:
        try:
            loaded_params = json.loads(raw_params_json)
            if not isinstance(loaded_params, dict):
                raise ValueError("--params-json must decode to a JSON object")
            params.update({str(k): float(v) for k, v in loaded_params.items()})
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"Paper params parse failed: {exc}", file=sys.stderr)
            return 1
    else:
        saved_best = _read_json_if_exists(data_dir / f"best_{args.strategy}_{sym}.json")
        if saved_best and isinstance(saved_best.get("params"), dict):
            params.update({str(k): float(v) for k, v in saved_best["params"].items()})

    if hasattr(strategy_cls, "create_signal_engine"):
        signal_engine = strategy_cls.create_signal_engine(
            params,
            session_policy=cfg.to_session_policy(),
        )
    else:
        from schwab_bot.strategies.base import _DataFrameFallbackSignalEngine

        signal_engine = _DataFrameFallbackSignalEngine(strategy_cls, params)
    core = StrategyCore(
        symbol=sym,
        venue=args.venue,
        strategy_name=strategy_cls.meta().name,
        display_name=strategy_cls.meta().display_name,
        params=params,
        bot_config=cfg,
        signal_engine=signal_engine,
        execution_port=port,
        risk_guard=guard,
        explanation_store=store,
        trailing_stop=bool(getattr(strategy_cls, "trailing_stop", False)),
    )
    port.register_core(core)

    seen_days: set[date] = set()
    session_start_utc = datetime.now(timezone.utc)
    halted = False

    for row in bars_df.itertuples(index=False):
        if _kill_switch_triggered_since(data_dir, session_start_utc):
            adapter.cancel_all_and_flatten(
                lambda s: adapter.last_quotes.get(s)
                or QuoteSnapshot(
                    symbol=s,
                    venue=args.venue,
                    bid=6.50,
                    ask=6.52,
                    bid_size=100,
                    ask_size=100,
                    ts_utc=datetime.now(timezone.utc),
                )
            )
            halted = True
            break

        bar_ts = pd.Timestamp(row.ts_utc).to_pydatetime()
        if bar_ts.tzinfo is None:
            bar_ts = bar_ts.replace(tzinfo=timezone.utc)
        et_date = bar_ts.astimezone(_ET_TZ).date()
        seen_days.add(et_date)

        row_venue = str(getattr(row, "venue", None) or args.venue)
        bid_px = float(getattr(row, "bid", max(1e-4, float(row.close) - 0.01)))
        ask_px = float(getattr(row, "ask", max(bid_px, float(row.close) + 0.01)))
        bid_sz = int(getattr(row, "bid_size", 100))
        ask_sz = int(getattr(row, "ask_size", 100))

        quote = QuoteSnapshot(
            symbol=sym,
            venue=row_venue,
            bid=bid_px,
            ask=ask_px,
            bid_size=bid_sz,
            ask_size=ask_sz,
            ts_utc=bar_ts,
        )
        port.process_quote(quote)
        core.on_bar(
            BarEvent.from_utc(
                ts_utc=bar_ts,
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
                bid=bid_px,
                ask=ask_px,
                bid_size=bid_sz,
                ask_size=ask_sz,
                venue=row_venue,
            )
        )
    core.on_stop()

    scorecard = adapter.compute_scorecard()
    days_completed = len(seen_days)
    report = evaluate_paper_graduation(
        scorecard=scorecard,
        trading_days_completed=days_completed,
        violation_count=adapter.violation_count,
    )
    grad_payload = report.model_dump(mode="json")
    grad_payload["source"] = str(args.source)
    grad_payload["execution_mode"] = "offline_batch_replay"
    # Offline batch replays (synthetic/auto/paper_sim/historical) can never unlock Stage 3 live
    grad_payload["live_eligible"] = False
    _write_json(data_dir / "paper_graduation.json", grad_payload)
    _write_json(
        data_dir / "paper_state.json",
        _serialize_paper_state(
            strategy=args.strategy,
            symbol=sym,
            mode=cfg.mode,
            adapter=adapter,
            halted=halted,
        ),
    )
    if halted:
        print("Paper simulation halted by emergency kill switch.", file=sys.stderr)
        return 1
    print(
        f"Paper simulation complete ({days_completed} day(s), {len(adapter.completed_trades)} trade(s)): "
        f"{report.summary}"
    )
    return 0


def _run_live(args: argparse.Namespace) -> int:
    if getattr(args, "stage", "paper") != "live":
        print(
            "Live trading blocked: explicit '--stage live' flag is required",
            file=sys.stderr,
        )
        return 1

    data_dir = Path(args.data_dir)
    if getattr(args, "reset_kill_switch", False):
        ks_exists, ks_halted, ks_payload, ks_err = _inspect_kill_switch_file(
            data_dir / "kill_switch.json"
        )
        if ks_exists and ks_halted and (
            ks_err is not None or (ks_payload or {}).get("target") != "paper"
        ):
            print(
                "Live trading blocked: cannot combine '--reset-kill-switch' with an active "
                "live, global, or corrupt kill switch. Inspect broker positions and run "
                "'bot kill --reset' in a separate command first.",
                file=sys.stderr,
            )
            return 1
        clear_kill_switch(data_dir)
    halt_reason = _active_halt_reason(data_dir, include_paper_state=False)
    if halt_reason is not None:
        print(f"Live trading blocked: {halt_reason}", file=sys.stderr)
        return 1
    requested_mode = AccountMode(args.mode)
    cfg = BotConfig(stage=TradingStage.LIVE, mode=AccountMode.OPTION_A_CASH_T1)
    ledger = SettledCashLedger(
        data_dir / "live_ledger.db",
        initial_settled_cash=float(args.equity),
    )
    guard = RiskGuard(cfg, ledger, start_of_day_equity=float(args.equity))

    grad_data = _read_json_if_exists(data_dir / "paper_graduation.json")
    grad_source = str((grad_data or {}).get("source", "")).strip().lower()
    grad_mode = str((grad_data or {}).get("execution_mode", "")).strip().lower()
    paper_graduated = bool(
        grad_data
        and grad_data.get("passed") is True
        and grad_data.get("live_eligible", True) is True
        and grad_source not in {"synthetic", "paper_sim", "auto"}
        and grad_mode != "offline_batch_replay"
    )

    try:
        guard.assert_live_stage_allowed(os.environ, paper_graduated=paper_graduated)
        token_path = (
            Path(args.token_path)
            if args.token_path
            else data_dir / "schwab_token.json"
        )
        client = create_schwab_client_from_env(
            env=os.environ,
            token_path=token_path,
            account_hash=args.account_hash,
            account_number=args.account_number,
        )
        adapter = SchwabLiveAdapter(
            config=cfg,
            ledger=ledger,
            risk_guard=guard,
            client=client,
            env=os.environ,
            paper_graduated=paper_graduated,
            explanation_store=_build_explanation_store(data_dir),
            token_path=token_path if token_path.exists() else None,
        )
        recon = adapter.reconcile_account(datetime.now(timezone.utc).astimezone(_ET_TZ).date())
        guard.reset_daily_equity(float(recon["equity"]))
        if requested_mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
            margin_fn = getattr(client, "is_margin_approved", None)
            is_margin_approved = (
                bool(margin_fn())
                if callable(margin_fn)
                else bool(recon.get("is_margin_approved", False))
            )
            guard.set_mode(
                AccountMode.OPTION_B_HIGH_TURNOVER_1X,
                verified_equity=float(recon["equity"]),
                is_margin_approved=is_margin_approved,
            )
            adapter.config = guard.config
        token_status = adapter.get_token_status()
    except (
        LiveStageLockedError,
        ModeSwitchDeniedError,
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError,
    ) as exc:
        print(f"Live trading blocked: {exc}", file=sys.stderr)
        return 1

    print(
        f"Live adapter reconciled ({guard.mode.value}): equity=${recon['equity']:,.2f}, "
        f"settled_cash=${recon['settled_cash']:,.2f}, "
        f"token_refresh_warning={token_status.refresh_warning if token_status else 'unknown'}"
    )
    return 0


def _rehydrate_paper_adapter(
    data_dir: Path,
    equity: float,
    mode: AccountMode,
) -> tuple[SimulatedPaperAdapter, dict[str, Any] | None]:
    paper_state = _read_json_if_exists(data_dir / "paper_state.json")
    resolved_mode = AccountMode((paper_state or {}).get("mode", mode.value))
    persisted_snap = (paper_state or {}).get("snapshot") or {}
    raw_equity = persisted_snap.get("equity") or (paper_state or {}).get("equity") or equity
    resolved_equity = float(raw_equity) if float(raw_equity) > 0.0 else float(equity)
    raw_starting_equity = (paper_state or {}).get("starting_equity") or resolved_equity
    resolved_starting_equity = (
        float(raw_starting_equity) if float(raw_starting_equity) > 0.0 else resolved_equity
    )
    cfg = BotConfig(stage=TradingStage.PAPER, mode=resolved_mode)
    ledger = SettledCashLedger(data_dir / "paper_ledger.db", resolved_equity)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=resolved_equity)
    adapter = SimulatedPaperAdapter(
        cfg,
        ledger,
        guard,
        explanation_store=_build_explanation_store(data_dir),
        starting_equity=resolved_starting_equity,
    )
    adapter._reserved_amounts = ledger.open_reservations()

    if paper_state:
        for item in paper_state.get("completed_trades") or []:
            trade = CompletedPaperTrade.model_validate(item)
            adapter.completed_trades.append(trade)
            adapter._trading_dates.add(trade.exit_ts.astimezone(_ET_TZ).date())
        if "realized_net_pnl" in paper_state:
            adapter._realized_net_pnl = float(paper_state["realized_net_pnl"])
        elif adapter.completed_trades:
            adapter._realized_net_pnl = sum(t.net_pnl for t in adapter.completed_trades)
        if "option_b_cash_delta" in paper_state:
            adapter._option_b_cash_delta = float(paper_state["option_b_cash_delta"])
        for sym, raw_quote in (paper_state.get("last_quotes") or {}).items():
            quote = QuoteSnapshot.model_validate(raw_quote)
            adapter.last_quotes[sym] = quote
            adapter._trading_dates.add(quote.ts_utc.astimezone(_ET_TZ).date())
        for sym, raw_pos in (paper_state.get("open_positions") or {}).items():
            pos = PaperPosition.model_validate(raw_pos)
            adapter.positions[sym] = pos
            adapter._trading_dates.add(pos.entry_ts.astimezone(_ET_TZ).date())
            guard.acquire_symbol_lock(sym, pos.strategy)
        for oid, raw_order in (paper_state.get("working_orders") or {}).items():
            order = PaperOrder.model_validate(raw_order)
            adapter.orders[oid] = order
            adapter.working_orders[oid] = order
            if order.side == "BUY":
                guard.acquire_symbol_lock(order.symbol, order.strategy)

    return adapter, paper_state


def execute_kill_switch(
    data_dir: Path,
    target: str = "auto",
    equity: float = 2000.0,
    token_path: Path | None = None,
    mode: AccountMode = AccountMode.OPTION_A_CASH_T1,
    account_hash: str | None = None,
    account_number: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Execute emergency cancel-all-and-flatten against paper or guarded live adapter."""
    now_utc = datetime.now(timezone.utc)
    if target == "live" or (
        target == "auto"
        and os.environ.get("LIVE_TRADING_CONFIRMED", "").strip().lower() == "true"
        and os.environ.get("SCHWAB_APP_KEY", "").strip()
    ):
        cfg = BotConfig(stage=TradingStage.LIVE, mode=mode)
        ledger = SettledCashLedger(data_dir / "live_ledger.db", float(equity))
        guard = RiskGuard(cfg, ledger, start_of_day_equity=float(equity))
        resolved_token = token_path if token_path is not None else data_dir / "schwab_token.json"
        resolved_hash = (
            account_hash
            if account_hash is not None
            else (os.environ.get("SCHWAB_ACCOUNT_HASH", "").strip() or None)
        )
        resolved_number = (
            account_number
            if account_number is not None
            else (os.environ.get("SCHWAB_ACCOUNT_NUMBER", "").strip() or None)
        )
        client = create_schwab_client_from_env(
            os.environ,
            resolved_token,
            account_hash=resolved_hash,
            account_number=resolved_number,
        )
        adapter = SchwabLiveAdapter(
            config=cfg,
            ledger=ledger,
            risk_guard=guard,
            client=client,
            env=os.environ,
            paper_graduated=False,
            explanation_store=_build_explanation_store(data_dir),
            token_path=resolved_token if resolved_token.exists() else None,
            for_kill_switch=True,
        )
        res = adapter.cancel_all_and_flatten(lambda sym: adapter.get_quote(sym))
        _write_json(
            data_dir / "kill_switch.json",
            {
                "triggered_at": now_utc.isoformat(),
                "ts_utc": now_utc.isoformat(),
                "active": True,
                "tripped": True,
                "target": "live",
                "result": res,
            },
        )
        return "live", res

    paper_adapter, paper_state = _rehydrate_paper_adapter(data_dir, float(equity), mode)

    def _paper_quote_for_symbol(sym: str) -> QuoteSnapshot:
        quote = paper_adapter.last_quotes.get(sym)
        if (
            quote is not None
            and math.isfinite(quote.bid)
            and math.isfinite(quote.ask)
            and quote.bid > 0.0
            and quote.ask > 0.0
            and quote.ask >= quote.bid
        ):
            return quote
        pos = paper_adapter.positions.get(sym)
        if pos is not None and math.isfinite(pos.last_price) and pos.last_price > 0.0:
            return QuoteSnapshot(
                symbol=sym,
                venue=pos.venue or "UNKNOWN",
                bid=pos.last_price,
                ask=pos.last_price,
                bid_size=100,
                ask_size=100,
                ts_utc=now_utc,
            )
        raise ValueError(f"Missing or invalid persisted L1 quote for open paper position {sym}")

    res = paper_adapter.cancel_all_and_flatten(_paper_quote_for_symbol)
    if paper_state is not None:
        _write_json(
            data_dir / "paper_state.json",
            _serialize_paper_state(
                strategy=str(paper_state.get("strategy", "unknown")),
                symbol=str(paper_state.get("symbol", "")),
                mode=paper_adapter.risk_guard.mode,
                adapter=paper_adapter,
                halted=True,
            ),
        )
    _write_json(
        data_dir / "kill_switch.json",
        {
            "triggered_at": now_utc.isoformat(),
            "ts_utc": now_utc.isoformat(),
            "active": True,
            "tripped": True,
            "target": "paper",
            "result": res,
        },
    )
    return "paper", res


def _run_kill(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    if getattr(args, "reset", False):
        clear_kill_switch(data_dir)
        print("Emergency kill switch / paper halt cleared.")
        return 0
    token_path = Path(args.token_path) if args.token_path else None
    mode = AccountMode(getattr(args, "mode", AccountMode.OPTION_A_CASH_T1.value))
    try:
        resolved_target, res = execute_kill_switch(
            data_dir=data_dir,
            target=args.target,
            equity=float(args.equity),
            token_path=token_path,
            mode=mode,
            account_hash=getattr(args, "account_hash", None),
            account_number=getattr(args, "account_number", None),
        )
    except Exception as exc:
        print(f"Kill switch failed: {exc}", file=sys.stderr)
        return 1

    print(f"{resolved_target.capitalize()} Kill Switch executed: {res}")
    if res.get("failed_symbols") or res.get("cancel_errors"):
        print(
            f"Kill switch reported errors/unflattened symbols: {res}",
            file=sys.stderr,
        )
        return 1
    return 0


def _run_etf_swing(args: argparse.Namespace) -> int:
    from schwab_bot.data.etf_daily import EtfDailyDataLoader, fetch_or_load_irx_yield_series
    from schwab_bot.engine.etf_executor import (
        EtfExecutionHaltedError,
        EtfPaperExecutor,
        EtfSchwabLiveExecutor,
    )
    from schwab_bot.engine.etf_swing import (
        ControlMode,
        EtfSwingConfig,
        EtfSwingPortfolioEngine,
    )
    from schwab_bot.engine.etf_tiers import execution_twin_symbols_for

    data_dir = Path(args.data_dir)
    etf_dir = Path(args.etf_dir) if args.etf_dir else (data_dir / "cache" / "etf_daily")
    control = ControlMode(args.control.upper())
    manual_sleeves = (
        tuple(s.strip() for s in args.sleeves.split(",") if s.strip())
        if args.sleeves
        else None
    )
    auto_tier = bool(getattr(args, "auto_tier", False))
    tier_threshold = float(getattr(args, "tier_threshold", 15_000.0))
    cfg = EtfSwingConfig(
        sleeve_trend_weight=float(args.trend_weight),
        sleeve_ibs_weight=float(args.ibs_weight),
        control_mode=control,
        manual_enabled_sleeves=manual_sleeves,
        auto_small_account_tier=auto_tier,
        small_account_tier_threshold_usd=tier_threshold,
    )

    refresh = bool(getattr(args, "refresh", False))
    source = str(getattr(args, "source", "cache"))
    if refresh and source == "cache":
        source = "auto"

    loader = EtfDailyDataLoader(etf_dir)
    frames = loader.load_universe(cfg.universe, refresh=refresh, source=source)  # type: ignore[arg-type]
    if not frames:
        print(f"No ETF daily Parquet files found in {etf_dir}", file=sys.stderr)
        return 1

    twin_frames: dict[str, list[Any]] = {}
    twin_latest_prices: dict[str, float] = {}
    if auto_tier:
        twin_syms = execution_twin_symbols_for(cfg.universe)
        twin_frames = loader.load_universe(twin_syms, refresh=refresh, source=source)  # type: ignore[arg-type]
        for t_sym, t_bars in twin_frames.items():
            if t_bars and t_bars[-1].close > 0.0:
                twin_latest_prices[t_sym] = float(t_bars[-1].close)

    cash_etf_price = loader.resolve_cash_etf_price(
        cfg.cash_park_symbol,
        refresh=refresh,
        source=source,  # type: ignore[arg-type]
        fallback=100.0,
    )

    rf_series: dict[date, float] | None = None
    if bool(getattr(args, "use_irx", False)):
        rf_series = fetch_or_load_irx_yield_series(etf_dir, refresh=refresh)

    engine = EtfSwingPortfolioEngine(cfg)
    metrics = engine.backtest(
        frames,
        starting_equity=float(args.equity),
        round_trip_cost_bps=float(args.cost_bps),
        cash_rf_annual=float(args.sgov_yield),
        rf_annual_by_date=rf_series,
        integer_shares=bool(getattr(args, "integer_shares", False)),
        execution_frames=twin_frames if twin_frames else None,
    )

    common_dates = sorted(
        set.intersection(*({b.trade_date for b in bars} for bars in frames.values()))
    )
    by_sym_date = {s: {b.trade_date: b for b in bars} for s, bars in frames.items()}
    execute_mode = str(getattr(args, "execute", "plan"))
    account_mode = AccountMode(getattr(args, "mode", AccountMode.OPTION_A_CASH_T1.value))
    slippage_bps = float(getattr(args, "slippage_bps", 5.0))
    latest_snap = None
    exec_report = None

    if execute_mode == "plan":
        latest_engine = EtfSwingPortfolioEngine(cfg)
        existing_paper = _read_json_if_exists(data_dir / "etf_paper_state.json") or {}
        held = {k: int(v) for k, v in (existing_paper.get("positions") or {}).items() if int(v) > 0}
        for idx, d in enumerate(common_dates):
            is_last = idx == len(common_dates) - 1
            latest_snap = latest_engine.step(
                d,
                {s: by_sym_date[s][d] for s in frames},
                equity=float(args.equity),
                current_shares=held if is_last else None,
                cash_etf_price=cash_etf_price,
                execution_prices=twin_latest_prices if (is_last and twin_latest_prices) else None,
            )
    elif execute_mode == "paper":
        executor = EtfPaperExecutor(
            data_dir,
            starting_equity=float(args.equity),
            account_mode=account_mode,
            slippage_bps=slippage_bps,
            sgov_annual_yield=float(args.sgov_yield),
            cash_park_symbol=cfg.cash_park_symbol,
        )
        try:
            warm_engine = EtfSwingPortfolioEngine(cfg)
            for d in common_dates[:-1]:
                warm_engine.step(
                    d,
                    {s: by_sym_date[s][d] for s in frames},
                    equity=float(args.equity),
                    cash_etf_price=cash_etf_price,
                )
            last_d = common_dates[-1]
            latest_snap, exec_report = executor.step_day(
                last_d,
                {s: by_sym_date[s][last_d] for s in frames},
                engine=warm_engine,
                cash_etf_price=cash_etf_price,
                execution_prices=twin_latest_prices or None,
                force=bool(getattr(args, "force", False)),
            )
        except EtfExecutionHaltedError as exc:
            print(f"ETF paper execution blocked: {exc}", file=sys.stderr)
            return 1
        finally:
            executor.close()
    elif execute_mode == "paper-sim":
        sim_days = max(1, int(getattr(args, "sim_days", 5)))
        # Strictly isolate offline paper-sim artifacts so they NEVER overwrite real Stage 2 graduation state
        sim_data_dir = data_dir / "paper_sim"
        executor = EtfPaperExecutor(
            sim_data_dir,
            starting_equity=float(args.equity),
            account_mode=account_mode,
            slippage_bps=slippage_bps,
            sgov_annual_yield=float(args.sgov_yield),
            cash_park_symbol=cfg.cash_park_symbol,
        )
        try:
            reports, grad = executor.run_simulation(
                frames,
                cfg,
                sim_days=sim_days,
                cash_etf_price=cash_etf_price,
            )
            exec_report = reports[-1] if reports else None
            # Build latest snapshot matching final simulated holdings
            latest_engine = EtfSwingPortfolioEngine(cfg)
            for idx, d in enumerate(common_dates):
                latest_snap = latest_engine.step(
                    d,
                    {s: by_sym_date[s][d] for s in frames},
                    equity=exec_report.equity_after if exec_report else float(args.equity),
                    current_shares=exec_report.positions_after if (idx == len(common_dates) - 1 and exec_report) else None,
                    cash_etf_price=cash_etf_price,
                )
            print(f"ETF Paper Simulation ({sim_days}d): {grad.summary}")
        except (EtfExecutionHaltedError, ValueError) as exc:
            print(f"ETF paper simulation failed: {exc}", file=sys.stderr)
            return 1
        finally:
            executor.close()
    elif execute_mode == "live":
        dry_run = bool(getattr(args, "dry_run", False))
        token_path = (
            Path(args.token_path)
            if getattr(args, "token_path", None)
            else data_dir / "schwab_token.json"
        )
        account_hash = (
            getattr(args, "account_hash", None)
            or os.environ.get("SCHWAB_ACCOUNT_HASH", "").strip()
            or None
        )
        account_number = (
            getattr(args, "account_number", None)
            or os.environ.get("SCHWAB_ACCOUNT_NUMBER", "").strip()
            or None
        )
        try:
            client = create_schwab_client_from_env(
                os.environ,
                token_path,
                account_hash=account_hash,
                account_number=account_number,
            )
            bot_cfg = BotConfig(
                stage=TradingStage.PAPER if dry_run else TradingStage.LIVE,
                mode=account_mode,
            )
            live_exec = EtfSchwabLiveExecutor(
                client=client,
                data_dir=data_dir,
                bot_config=bot_cfg,
                slippage_bps=slippage_bps,
                token_path=token_path,
            )
            warm_engine = EtfSwingPortfolioEngine(cfg)
            for d in common_dates[:-1]:
                warm_engine.step(
                    d,
                    {s: by_sym_date[s][d] for s in frames},
                    equity=float(args.equity),
                    cash_etf_price=cash_etf_price,
                )
            last_d = common_dates[-1]
            latest_snap, exec_report = live_exec.execute_rebalance(
                last_d,
                {s: by_sym_date[s][last_d] for s in frames},
                engine=warm_engine,
                cash_etf_price=cash_etf_price,
                execution_prices=twin_latest_prices or None,
                dry_run=dry_run,
                env=os.environ,
            )
        except (
            EtfExecutionHaltedError,
            LiveStageLockedError,
            ValueError,
            FileNotFoundError,
            RuntimeError,
            OSError,
        ) as exc:
            print(f"ETF live execution blocked: {exc}", file=sys.stderr)
            return 1
    else:
        print(f"Unsupported --execute mode: {execute_mode}", file=sys.stderr)
        return 1

    assert latest_snap is not None
    payload = {
        "control_mode": cfg.control_mode.value,
        "regime": latest_snap.regime_decision.regime.value,
        "regime_reason": latest_snap.regime_decision.reason,
        "enabled_sleeves": list(latest_snap.regime_decision.enabled_sleeves),
        "as_of": latest_snap.trade_date.isoformat(),
        "execute_mode": execute_mode,
        "cash_etf_price": round(cash_etf_price, 4),
        "target_weights": latest_snap.target_weights,
        "target_shares": latest_snap.target_shares,
        "orders": [
            {
                "symbol": o.symbol,
                "side": o.side,
                "shares": o.shares,
                "reference_price": o.reference_price,
                "target_weight": o.target_weight,
                "sleeve": o.sleeve,
                "reason": o.reason,
            }
            for o in latest_snap.orders
        ],
        "backtest": {
            "start_date": metrics.start_date.isoformat(),
            "end_date": metrics.end_date.isoformat(),
            "trading_days": metrics.trading_days,
            "starting_equity": metrics.starting_equity,
            "ending_equity": metrics.ending_equity,
            "cagr_pct": metrics.cagr_pct,
            "max_drawdown_pct": metrics.max_drawdown_pct,
            "raw_sharpe": metrics.raw_sharpe,
            "excess_sharpe_vs_tbill": metrics.excess_sharpe_vs_tbill,
            "total_rebalance_trades": metrics.total_rebalance_trades,
        },
    }
    if exec_report is not None:
        payload["last_execution"] = exec_report.model_dump()
    _write_json(data_dir / "etf_swing_latest.json", payload)
    print(
        f"ETF Swing ({metrics.start_date}..{metrics.end_date}, {metrics.trading_days}d): "
        f"CAGR={metrics.cagr_pct:+.2f}% | MaxDD={metrics.max_drawdown_pct:.2f}% | "
        f"Sharpe={metrics.raw_sharpe:.2f} | ExcessSR={metrics.excess_sharpe_vs_tbill:+.2f}"
    )
    print(f"Regime [{latest_snap.regime_decision.control_mode.value}]: {latest_snap.regime_decision.reason}")
    print(f"Target weights ({latest_snap.trade_date}): {latest_snap.target_weights}")
    if exec_report is not None:
        print(
            f"Execution [{exec_report.stage}{' DRY-RUN' if exec_report.dry_run else ''}]: "
            f"equity=${exec_report.equity_after:,.2f} | settled=${exec_report.settled_cash_after:,.2f} | "
            f"unsettled=${exec_report.unsettled_cash_after:,.2f} | orders={len(exec_report.orders)}"
        )
    return 0


def _run_kalshi_sim(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from schwab_bot.kalshi import PassiveMmConfig, run_kalshi_paper_sim

    data_dir = Path(args.data_dir)
    cfg = PassiveMmConfig(
        min_spread_ticks=int(args.min_spread_ticks),
        quote_size=int(args.quote_size),
        max_abs_inventory=int(args.max_inventory),
        cancel_jump_ticks=int(args.cancel_jump_ticks),
    )
    summary = run_kalshi_paper_sim(
        steps=int(args.steps),
        mm_config=cfg,
        arb_fee_ticks_per_leg=int(args.arb_fee_ticks),
    )
    _write_json(data_dir / "kalshi_sim_latest.json", asdict(summary))
    print(
        f"Kalshi L2 Sim ({summary.ticks_processed} ticks, avg={summary.avg_decision_latency_us:.2f}us): "
        f"MM quotes={summary.mm_quote_updates} | cancels={summary.mm_cancel_on_news_triggers} | "
        f"fills={summary.mm_passive_fills} | MM PnL=${summary.mm_realized_pnl_usd:+.4f} | "
        f"Arbs={summary.arb_opportunities_detected} (+${summary.arb_locked_profit_usd:.4f})"
    )
    return 0


def _run_kalshi_scan(args: argparse.Namespace) -> int:
    from schwab_bot.kalshi import (
        DEFAULT_FINANCIAL_SERIES,
        DEFAULT_KALSHI_DEMO_BASE_URL,
        DEFAULT_KALSHI_PUBLIC_BASE_URL,
        KalshiPublicScanner,
    )

    data_dir = Path(args.data_dir)
    base_url = DEFAULT_KALSHI_DEMO_BASE_URL if getattr(args, "demo", False) else DEFAULT_KALSHI_PUBLIC_BASE_URL
    scanner = KalshiPublicScanner(base_url=base_url)
    series_list = DEFAULT_FINANCIAL_SERIES if getattr(args, "financial", False) else None
    max_days = float(args.max_days) if getattr(args, "max_days", None) is not None else None
    try:
        report = scanner.scan_live(
            max_events=int(args.max_events),
            max_markets_per_event=int(args.max_markets_per_event),
            series_ticker=getattr(args, "series", None),
            series_list=series_list,
            max_days_to_expiry=max_days,
            min_mm_spread_ticks=int(args.min_spread_ticks),
            min_top_depth=int(args.min_depth),
        )
    except Exception as exc:
        print(f"Kalshi public scan failed: {exc}", file=sys.stderr)
        return 1

    _write_json(data_dir / "kalshi_scan_latest.json", report.to_dict())
    print(
        f"Kalshi Live Scan ({report.events_scanned} events, {report.books_fetched} L2 books): "
        f"MM candidates={len(report.mm_candidates)} | Mutually-exclusive bracket groups={len(report.bracket_events)}"
    )
    for c in report.mm_candidates[:10]:
        print(
            f"  MM  {c.ticker:32s} bid/ask=${c.best_yes_bid_usd:.2f}/${c.best_yes_ask_usd:.2f} "
            f"spread={c.spread_cents:4.1f}c depth={c.top_bid_qty}/{c.top_ask_qty} "
            f"quote=Y@{c.proposed_yes_bid_usd} N@{c.proposed_no_bid_usd}"
        )
    for b in report.bracket_events[:8]:
        print(
            f"  ARB {b.event_ticker:28s} legs={b.leg_count} exh={b.is_exhaustive} sum_asks=${b.sum_yes_asks_usd} "
            f"fee10=${b.taker_fee_10_sets_usd} net10=${b.underround_net_edge_10_sets_usd} [{b.arb_signal}]"
        )
    return 0


def _run_kalshi_demo_check(args: argparse.Namespace) -> int:
    from schwab_bot.kalshi import KalshiDemoRestClient

    try:
        client = KalshiDemoRestClient.from_env(os.environ, allow_live=False)
        bal = client.get_balance()
        positions = client.get_positions()
    except Exception as exc:
        print(f"Kalshi Demo check failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Kalshi Demo connected (READ-ONLY, {client.base_url}): "
        f"balance=${bal['balance_usd']:,.2f} | portfolio=${bal['portfolio_value_usd']:,.2f} | "
        f"open_positions={len(positions)}"
    )
    return 0


def _run_kalshi_demo_paper(args: argparse.Namespace) -> int:
    import asyncio
    from schwab_bot.kalshi import KalshiDemoPaperConfig, run_kalshi_demo_paper_session

    data_dir = Path(args.data_dir)
    tickers = (
        [t.strip() for t in args.tickers.split(",") if t.strip()]
        if getattr(args, "tickers", None)
        else None
    )
    cfg = KalshiDemoPaperConfig(
        quote_size=int(args.quote_size),
        max_abs_inventory=int(args.max_inventory),
        max_notional_usd=float(args.max_notional),
        min_spread_ticks=int(args.min_spread_ticks),
        cancel_jump_ticks=int(args.cancel_jump_ticks),
        penny_improve_min_spread_ticks=int(getattr(args, "penny_improve_spread_ticks", 0)),
        duration_sec=float(args.duration_sec),
        max_tickers=int(args.max_tickers),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    try:
        rep = asyncio.run(
            run_kalshi_demo_paper_session(
                data_dir=data_dir,
                tickers=tickers,
                series_ticker=getattr(args, "series", None),
                paper_config=cfg,
            )
        )
    except Exception as exc:
        print(f"Kalshi Demo paper session failed: {exc}", file=sys.stderr)
        return 1

    markout_str = f"{rep.avg_markout_cents:+.2f}c" if rep.avg_markout_cents is not None else "n/a"
    print(
        f"Kalshi Demo Paper ({'DRY-RUN' if rep.dry_run else 'LIVE-DEMO'}, {len(rep.tickers)} tickers, "
        f"avg={rep.avg_decision_latency_us:.2f}us): WS={rep.ws_updates_processed} | "
        f"placed={rep.orders_placed} | canceled={rep.orders_canceled} | rejected={rep.orders_rejected} | "
        f"fills={rep.fills_count} ({rep.volume_contracts} cts) | "
        f"netPnL=${rep.net_pnl_usd:+.4f} (real=${rep.realized_pnl_usd:+.4f}, "
        f"unreal=${rep.unrealized_pnl_usd:+.4f}, fees=${rep.fees_paid_usd:.4f}) | "
        f"markout={markout_str} | inv={rep.net_yes_inventory} | "
        f"bal=${rep.balance_before_usd:.2f}->${rep.balance_after_usd:.2f} | "
        f"port=${rep.portfolio_before_usd:.2f}->${rep.portfolio_after_usd:.2f}"
    )
    if rep.errors:
        print(f"  Warnings/errors ({len(rep.errors)}): {rep.errors[:3]}")
    return 0


def _run_kalshi_shadow_sim(args: argparse.Namespace) -> int:
    import asyncio
    from schwab_bot.kalshi import (
        KalshiShadowSimConfig,
        replay_kalshi_shadow_tape,
        run_kalshi_production_shadow_sim,
    )

    data_dir = Path(args.data_dir)
    cfg = KalshiShadowSimConfig(
        quote_size=int(args.quote_size),
        max_abs_inventory=int(args.max_inventory),
        min_spread_ticks=int(args.min_spread_ticks),
        cancel_jump_ticks=int(args.cancel_jump_ticks),
        penny_improve_min_spread_ticks=int(args.penny_improve_spread_ticks),
        quote_latency_ms=int(args.quote_latency_ms),
        min_seconds_to_expiry=int(getattr(args, "min_expiry_sec", 300)),
        max_tickers_per_event=int(getattr(args, "max_per_event", 1)),
        financial_only=not bool(getattr(args, "allow_non_financial", False)),
        duration_sec=float(args.duration_sec),
        poll_interval_sec=float(args.poll_interval_sec),
        max_tickers=int(args.max_tickers),
    )
    try:
        if getattr(args, "replay_tape", None):
            rep = replay_kalshi_shadow_tape(Path(args.replay_tape), config=cfg, data_dir=data_dir)
        else:
            tickers = (
                [t.strip() for t in args.tickers.split(",") if t.strip()]
                if getattr(args, "tickers", None)
                else None
            )
            rep = asyncio.run(
                run_kalshi_production_shadow_sim(
                    data_dir=data_dir,
                    tickers=tickers,
                    prefix=getattr(args, "prefix", None),
                    config=cfg,
                )
            )
    except Exception as exc:
        print(f"Kalshi production shadow sim failed: {exc}", file=sys.stderr)
        return 1

    mk = f"{rep.avg_markout_cents:+.2f}c" if rep.avg_markout_cents is not None else "n/a"
    mk5 = f"{rep.avg_markout_5s_cents:+.2f}c" if rep.avg_markout_5s_cents is not None else "n/a"
    mk15 = f"{rep.avg_markout_15s_cents:+.2f}c" if rep.avg_markout_15s_cents is not None else "n/a"
    print(
        f"Kalshi Prod Shadow ({rep.mode}, {len(rep.tickers)} tickers, avg={rep.avg_decision_latency_us:.2f}us): "
        f"books={rep.book_snapshots_processed} | prod_trades={rep.public_trades_processed} | "
        f"fills={rep.fills_count} ({rep.volume_contracts} cts) | "
        f"net0c=${rep.net_pnl_0c_maker_usd:+.4f} | net1.75%=${rep.net_pnl_parabolic_maker_usd:+.4f} "
        f"(real=${rep.realized_pnl_usd:+.4f}, unreal=${rep.unrealized_pnl_usd:+.4f}, parabFee=${rep.fees_parabolic_maker_usd:.4f}) | "
        f"markout(end/5s/15s)={mk}/{mk5}/{mk15} | inv={rep.net_yes_inventory}"
    )
    print(f"  Tickers: {rep.tickers} | Trades/ticker: {rep.per_ticker_trades_seen}")
    if rep.errors:
        print(f"  Warnings ({len(rep.errors)}): {rep.errors[:3]}")
    return 0


def _run_kalshi_fv_sim(args: argparse.Namespace) -> int:
    import asyncio
    from schwab_bot.kalshi import (
        DEFAULT_FV_FINANCIAL_SERIES,
        KalshiFvShadowConfig,
        run_kalshi_fair_value_shadow_sim,
    )

    data_dir = Path(args.data_dir)
    series = tuple(s.strip().upper() for s in str(args.series).split(",") if s.strip())
    spot_prod = str(args.spot_product).strip().upper() if getattr(args, "spot_product", None) else None
    init_sig = float(args.initial_sigma) if getattr(args, "initial_sigma", None) is not None else None
    cfg = KalshiFvShadowConfig(
        series=series or DEFAULT_FV_FINANCIAL_SERIES,
        spot_product=spot_prod,
        initial_sigma=init_sig,
        half_edge_ticks=int(args.half_edge_ticks),
        quote_size=int(args.quote_size),
        max_abs_inventory=int(args.max_inventory),
        skew_ticks_per_contract=int(args.skew_ticks),
        quadratic_skew_ticks=int(getattr(args, "quad_skew_ticks", 15)),
        gamma_widen_horizon_sec=float(getattr(args, "gamma_horizon_sec", 1800.0)),
        max_gamma_extra_edge_ticks=int(getattr(args, "max_gamma_extra_edge", 150)),
        basis_ewma_alpha=float(getattr(args, "basis_alpha", 0.15)),
        quote_latency_ms=int(args.quote_latency_ms),
        min_seconds_to_expiry=int(args.min_expiry_sec),
        max_tickers=int(args.max_tickers),
        duration_sec=float(args.duration_sec),
        poll_interval_sec=float(args.poll_interval_sec),
        spot_poll_interval_sec=float(getattr(args, "spot_poll_interval_sec", 0.5)),
        record_tape=not bool(getattr(args, "no_record_tape", False)),
        session_window=str(getattr(args, "session_window", "ad_hoc")).strip().lower() or "ad_hoc",
    )
    try:
        rep = asyncio.run(run_kalshi_fair_value_shadow_sim(data_dir=data_dir, config=cfg))
    except Exception as exc:
        print(f"Kalshi Black-Scholes FV shadow sim failed: {exc}", file=sys.stderr)
        return 1

    mk = f"{rep.avg_markout_cents:+.2f}c" if rep.avg_markout_cents is not None else "n/a"
    mk5 = f"{rep.avg_markout_5s_cents:+.2f}c" if rep.avg_markout_5s_cents is not None else "n/a"
    mk15 = f"{rep.avg_markout_15s_cents:+.2f}c" if rep.avg_markout_15s_cents is not None else "n/a"
    print(
        f"Kalshi Black-Scholes FV Shadow ({rep.spot_product} {rep.spot_start_usd:,.4f}->{rep.spot_end_usd:,.4f}, "
        f"{len(rep.tickers)} brackets, avg={rep.avg_decision_latency_us:.2f}us): "
        f"books={rep.book_snapshots_processed} | trades={rep.public_trades_processed} | "
        f"fills={rep.fills_count} ({rep.volume_contracts} cts) | "
        f"net0c=${rep.net_pnl_0c_maker_usd:+.4f} | net1.75%=${rep.net_pnl_parabolic_maker_usd:+.4f} "
        f"(real=${rep.realized_pnl_usd:+.4f}, unreal=${rep.unrealized_pnl_usd:+.4f}, parabFee=${rep.fees_parabolic_maker_usd:.4f}) | "
        f"markout(end/5s/15s)={mk}/{mk5}/{mk15} | inv={rep.net_yes_inventory}"
    )
    print(f"  Underlyings: {rep.spot_by_symbol}")
    print(f"  Calibrated IV: {rep.calibrated_sigma_by_ticker} | Basis(c): {rep.basis_offset_cents_by_ticker}")
    print(f"  Last FV vs Mid (c): {rep.last_fv_vs_mid_cents}")
    if rep.tape_path:
        print(f"  Training Tape [{rep.session_window}]: {rep.tape_path} ({rep.tape_size_bytes / 1024:.1f} KB)")
    if rep.errors:
        print(f"  Warnings ({len(rep.errors)}): {rep.errors[:3]}")
    return 0


def _run_futures_sim(args: argparse.Namespace) -> int:
    from schwab_bot.futures import FuturesRiskConfig, run_futures_strategy_suite

    symbols = tuple(s.strip().upper() for s in str(args.symbols).split(",") if s.strip())
    strategies = tuple(s.strip().lower() for s in str(args.strategies).split(",") if s.strip())
    risk = FuturesRiskConfig(
        starting_equity_usd=float(args.equity),
        max_contracts=max(1, int(args.max_contracts)),
        max_daily_loss_usd=float(args.max_daily_loss),
        max_trades_per_day=int(args.max_trades_per_day),
        orb_minutes=int(args.orb_minutes),
        stop_atr_mult=float(args.stop_atr_mult),
        reward_risk_ratio=float(args.rr),
        max_stop_usd=float(args.max_stop_usd),
    )
    try:
        reports = run_futures_strategy_suite(
            symbols=symbols or ("MES", "MNQ"),
            strategies=strategies or ("orb", "vwap_pullback", "vwap_reversion"),  # type: ignore[arg-type]
            data_dir=Path(args.data_dir),
            risk=risk,
            interval=str(args.interval),
            range_str=str(args.range_str),
            refresh=bool(args.refresh),
        )
    except Exception as exc:
        print(f"CME Micro Futures Stage 1 sim failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"CME Micro Futures Stage 1 ({args.interval}, {args.range_str}, max_ct={risk.max_contracts}, "
        f"daily_lock=-${risk.max_daily_loss_usd:.0f}, max_stop=${risk.max_stop_usd:.0f}, flat=15:55 ET):"
    )
    for r in reports:
        f = r.full
        i = r.in_sample
        o = r.out_of_sample
        verdict = "PASS" if (f.passed_stage1 and o.net_pnl_usd > 0) else "FAIL"
        print(
            f"  [{verdict}] {r.symbol:3s} {r.strategy:14s} | "
            f"FULL: {f.trades:3d} tr, win={f.win_rate_pct:5.1f}%, net=${f.net_pnl_usd:+7.2f} "
            f"(gross=${f.gross_pnl_usd:+7.2f}, cost=${f.total_costs_usd:6.2f}), PF={f.profit_factor:4.2f}, "
            f"DD=${f.max_drawdown_usd:6.2f} ({f.max_drawdown_pct:4.1f}%), locks={f.daily_kill_hits} | "
            f"IS=${i.net_pnl_usd:+7.2f} ({i.trades}t) | OOS=${o.net_pnl_usd:+7.2f} ({o.trades}t)"
        )
    return 0


def _run_options_sim(args: argparse.Namespace) -> int:
    from schwab_bot.options import run_combined_mission_gate_suite

    try:
        results = run_combined_mission_gate_suite(
            data_dir=Path(args.data_dir),
            starting_equity_usd=float(args.equity),
            refresh_vix=bool(args.refresh_vix),
        )
    except Exception as exc:
        print(f"Options / Mission Gate Stage 1 sim failed: {exc}", file=sys.stderr)
        return 1

    print(f"19-Year Stage 1 Comparison (Starting Equity=${float(args.equity):,.0f}, Schwab $0.65/leg + $5/spread slip):")
    print(f"{'Portfolio / Strategy':52s} | {'CAGR':>6s} | {'MaxDD':>6s} | {'Shrp':>4s} | {'2008':>6s} | {'2020':>6s} | {'2022':>6s} | {'23-26':>6s} | {'End$':>9s}")
    print("-" * 124)
    for r in results:
        def _fmt(v: float | None) -> str:
            return f"{v:+5.1f}%" if v is not None else "   n/a"
        print(
            f"{r.name[:52]:52s} | {r.cagr_pct:+5.2f}% | {r.max_drawdown_pct:5.1f}% | {r.sharpe_raw:4.2f} | "
            f"{_fmt(r.ret_2008_gfc_pct)} | {_fmt(r.ret_2020_covid_pct)} | {_fmt(r.ret_2022_bear_pct)} | "
            f"{_fmt(r.ret_2023_2026_cagr_pct)} | ${r.ending_equity_usd:8,.0f}"
        )
    return 0


def _run_macro_wheel_sim(args: argparse.Namespace) -> int:
    from schwab_bot.options import run_macro_wheel_suite

    wheel_syms = tuple(s.strip().upper() for s in str(args.wheel_symbols).split(",") if s.strip())
    try:
        res = run_macro_wheel_suite(
            data_dir=Path(args.data_dir),
            starting_equity_usd=float(args.equity),
            wheel_symbols=wheel_syms or ("SPY", "XLF"),
            refresh=bool(args.refresh),
        )
    except Exception as exc:
        print(f"Method #3a / #4 simulation failed: {exc}", file=sys.stderr)
        return 1

    snap = res["macro_trend_snapshot"]
    print(f"Method #3a Daily Macro Trend Snapshot (as of {snap['trade_date']}):")
    print(f"  Target Weights: {snap['target_weights']} | SGOV Cash Sweep: {snap['sgov_cash_weight']:.1%}")
    print(f"{'Portfolio / Strategy':52s} | {'CAGR':>6s} | {'MaxDD':>6s} | {'Shrp':>4s} | {'2008':>6s} | {'2020':>6s} | {'2022':>6s} | {'23-26':>6s}")
    print("-" * 114)
    for r in res["portfolios"]:
        def _fmt(v: float | None) -> str:
            return f"{v:+5.1f}%" if v is not None else "   n/a"
        print(
            f"{r['name'][:52]:52s} | {r['cagr_pct']:+5.2f}% | {r['max_drawdown_pct']:5.1f}% | {r['sharpe_raw']:4.2f} | "
            f"{_fmt(r['ret_2008_gfc_pct'])} | {_fmt(r['ret_2020_covid_pct'])} | {_fmt(r['ret_2022_bear_pct'])} | "
            f"{_fmt(r['ret_2023_2026_cagr_pct'])}"
        )
    return 0


def _run_dma_plan(args: argparse.Namespace) -> int:
    from schwab_bot.analytics import BROKER_TIERS, project_dma_timeline

    start = float(args.start)
    target = float(args.target)
    monthly = float(args.monthly)
    cagr = float(args.cagr)
    proj = project_dma_timeline(
        starting_equity_usd=start,
        target_equity_usd=target,
        monthly_deposit_usd=monthly,
        annual_cagr=cagr,
    )
    print(
        f"DMA Flywheel (${start:,.0f} -> ${target:,.0f} @ {cagr*100:.1f}%/yr + ${monthly:,.0f}/mo): "
        f"{proj.years_required:.2f} yrs ({proj.months_required} mos) | "
        f"Contributed=${proj.total_contributed_usd:,.0f} | Trading Profit=${proj.total_trading_profit_usd:,.0f}"
    )
    for t in BROKER_TIERS:
        status = "UNLOCKED" if start >= t.min_equity_usd else f"needs ${t.min_equity_usd:,.0f}"
        print(f"  [{status:14s}] {t.tier_name} ({t.brokers}): {t.key_unlocks}")
    return 0


def _run_news_shield(args: argparse.Namespace) -> int:
    from schwab_bot.data.news_shield import fetch_live_news_shield
    from schwab_bot.options import fetch_or_load_vix_series

    data_dir = Path(args.data_dir)
    etf_dir = data_dir / "cache" / "etf_daily"
    vix_map = fetch_or_load_vix_series("^VIX", cache_dir=etf_dir, refresh=bool(args.refresh_vix))
    vix3m_map = fetch_or_load_vix_series("^VIX3M", cache_dir=etf_dir, refresh=bool(args.refresh_vix))
    vix_val = vix_map[max(vix_map)] if vix_map else None
    vix3m_val = vix3m_map[max(vix3m_map)] if vix3m_map else None

    shield = fetch_live_news_shield(
        lookback_hours=int(args.hours),
        vix=vix_val,
        vix3m=vix3m_val,
        data_dir=data_dir,
    )
    print(
        f"Defensive News/Macro Shield [{shield.status}] (risk_scale={shield.risk_scale_factor:.2f}x, "
        f"VIX={shield.vix} vs VIX3M={shield.vix3m}, headlines={shield.headlines_analyzed}, "
        f"neg={shield.negative_headlines}, severe={shield.severe_keyword_hits}):"
    )
    for r in shield.reasons:
        print(f"  Reason: {r}")
    for h in shield.top_headlines[:5]:
        print(f"  - [{h['sentiment']:8s}] ({h['publisher']}) {h['title']}")
    if shield.error:
        print(f"  Warning: {shield.error}")
    return 0


def _run_taa_paper(args: argparse.Namespace) -> int:
    from schwab_bot.playbook.taa_paper_runner import run_taa_crisis_paper_step

    try:
        res = run_taa_crisis_paper_step(
            data_dir=Path(args.data_dir),
            starting_equity_usd=float(args.equity),
            refresh=bool(args.refresh),
            slippage_bps=float(args.slippage_bps),
            force=bool(args.force),
        )
    except Exception as exc:
        print(f"TAA Crisis Alpha paper runner failed: {exc}", file=sys.stderr)
        return 1

    status_tag = "SKIPPED-DUP" if res.skipped_duplicate else ("MONTH-REBAL" if res.rebalanced_month else "MTM-HOLD")
    print(
        f"TAA Crisis Alpha [{status_tag}] ({res.trade_date}, Day {res.trading_days_completed}, {res.rebalance_month_key}): "
        f"equity=${res.equity_before_usd:,.2f}->${res.equity_after_usd:,.2f} | "
        f"cash=${res.cash_after_usd:,.2f} (settled=${res.settled_cash_after_usd:,.2f})"
    )
    print(f"  Target Weights: {res.target_weights} | Positions: {res.positions_after} | Orders: {len(res.orders)}")
    return 0


def _run_core_blend(args: argparse.Namespace) -> int:
    from schwab_bot.options import run_core_blend_paper_step

    try:
        res = run_core_blend_paper_step(
            data_dir=Path(args.data_dir),
            starting_equity_usd=float(args.equity),
            refresh=bool(args.refresh),
            slippage_bps=float(args.slippage_bps),
            force=bool(args.force),
            use_live_news=not bool(args.no_news),
        )
    except Exception as exc:
        print(f"Core Blend paper runner failed: {exc}", file=sys.stderr)
        return 1

    status_tag = "SKIPPED-DUP" if res.skipped_duplicate else "PAPER-EXECUTED"
    print(
        f"Core Blend [{status_tag}] ({res.trade_date}, Day {res.trading_days_completed}): "
        f"equity=${res.equity_before_usd:,.2f}->${res.equity_after_usd:,.2f} | cash=${res.cash_after_usd:,.2f} | "
        f"regime={res.track_a_regime} | shield={res.news_shield_status} ({res.news_risk_scale:.2f}x, VIX={res.vix}/{res.vix3m})"
    )
    print(f"  Target Weights: {res.target_weights} | Positions: {res.positions_after} | Orders: {len(res.orders)}")
    return 0


def _run_futures_paper(args: argparse.Namespace) -> int:
    from schwab_bot.futures import FuturesRiskConfig, run_futures_paper_step

    symbols = tuple(s.strip().upper() for s in str(args.symbols).split(",") if s.strip())
    strategies = tuple(s.strip().lower() for s in str(args.strategies).split(",") if s.strip())
    risk = FuturesRiskConfig(
        starting_equity_usd=float(args.equity),
        max_contracts=max(1, int(args.max_contracts)),
        max_daily_loss_usd=float(args.max_daily_loss),
        max_trades_per_day=int(args.max_trades_per_day),
        max_stop_usd=float(args.max_stop_usd),
    )
    try:
        res = run_futures_paper_step(
            data_dir=Path(args.data_dir),
            symbols=symbols or ("MES", "MNQ"),
            strategies=strategies or ("orb", "vwap_pullback", "vwap_reversion"),  # type: ignore[arg-type]
            starting_equity_usd=float(args.equity),
            risk=risk,
            interval=str(args.interval),
            range_str=str(args.range_str),
            refresh=bool(args.refresh),
            force=bool(args.force),
        )
    except Exception as exc:
        print(f"Track C futures paper runner failed: {exc}", file=sys.stderr)
        return 1

    tag = "SKIPPED-DUP" if res.skipped_duplicate else "PAPER-EXECUTED"
    print(
        f"Track C CME Futures [{tag}] ({res.trade_date}, Day {res.trading_days_completed}): "
        f"models={res.total_models} | session_trades={res.session_trades} | "
        f"session_net=${res.session_net_pnl_usd:+.2f} | cum_net=${res.cumulative_net_pnl_usd:+.2f} | "
        f"best={res.best_model} (${res.best_model_equity_usd:,.2f})"
    )
    for mk, mv in sorted(res.models_summary.items()):
        print(
            f"  {mk:18s}: eq=${mv['current_equity_usd']:,.2f} "
            f"(net=${mv['cumulative_net_pnl_usd']:+.2f}, tr={mv['total_trades']}, "
            f"win={mv['win_rate_pct']:.1f}%, today=${mv['last_session_net_pnl_usd']:+.2f})"
        )
    return 0


def _run_wheel_paper(args: argparse.Namespace) -> int:
    from schwab_bot.options import run_wheel_paper_step

    try:
        res = run_wheel_paper_step(
            data_dir=Path(args.data_dir),
            symbol=str(args.symbol),
            starting_equity_usd=float(args.equity),
            refresh=bool(args.refresh),
            force=bool(args.force),
        )
    except Exception as exc:
        print(f"Method #4 Wheel paper runner failed: {exc}", file=sys.stderr)
        return 1

    tag = "SKIPPED-DUP" if res.skipped_duplicate else res.action
    print(
        f"Method #4 Wheel [{tag}] ({res.symbol} {res.trade_date}, Day {res.trading_days_completed}): "
        f"spot=${res.spot_price:.2f} (SMA200=${res.sma200:.2f}) | "
        f"equity=${res.equity_before_usd:,.2f}->${res.equity_after_usd:,.2f} | "
        f"cash=${res.cash_after_usd:,.2f} | shares={res.shares_held} | {res.reason}"
    )
    return 0


def _run_kalshi_paper_sync(args: argparse.Namespace) -> int:
    from schwab_bot.kalshi import sync_kalshi_paper_portfolio

    state = sync_kalshi_paper_portfolio(
        Path(args.data_dir),
        starting_equity_usd=float(args.equity),
    )
    print(
        f"Track B Kalshi Paper Portfolio ({state['total_sessions']} sessions / {state['trading_days_completed']}d): "
        f"eq0c=${state['current_equity_0c_usd']:,.4f} | eq1.75%=${state['current_equity_parabolic_usd']:,.4f} | "
        f"cum_net=${state['cumulative_net_pnl_parabolic_usd']:+.4f} | "
        f"fills={state['total_fills']} ({state['total_contracts']} cts)"
    )
    return 0


def _run_ops_health(args: argparse.Namespace) -> int:
    from schwab_bot.ops import evaluate_ops_health

    rep = evaluate_ops_health(
        Path(args.data_dir),
        token_warn_hours=float(args.warn_hours),
        notify=bool(args.notify),
    )
    print(f"Ops Health [{rep.overall_status}] (expected_date={rep.expected_trade_date}):")
    for c in rep.checks:
        mark = "OK  " if c.ok else c.severity[:4].ljust(4)
        print(f"  [{mark}] {c.name:20s}: {c.detail}")
    if rep.alerts_dispatched:
        print(f"  Alerts dispatched: {rep.alerts_dispatched}")
    return 0 if rep.overall_status == "OK" else (2 if rep.overall_status == "CRITICAL" else 1)


def _run_schwab_auth(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    token_path = (
        Path(args.token_path)
        if getattr(args, "token_path", None)
        else data_dir / "schwab_token.json"
    )
    account_hash = (
        getattr(args, "account_hash", None)
        or os.environ.get("SCHWAB_ACCOUNT_HASH", "").strip()
        or None
    )
    account_number = (
        getattr(args, "account_number", None)
        or os.environ.get("SCHWAB_ACCOUNT_NUMBER", "").strip()
        or None
    )
    verify_only = bool(getattr(args, "verify_only", False))
    quote_symbol = str(getattr(args, "quote_symbol", "SPY")).strip().upper() or "SPY"

    try:
        if verify_only:
            if not token_path.exists():
                print(
                    f"Schwab token file not found at {token_path}. Run `bot schwab-auth` first.",
                    file=sys.stderr,
                )
                return 1
            client = create_schwab_client_from_env(
                os.environ,
                token_path,
                account_hash=account_hash,
                account_number=account_number,
            )
        else:
            client = authorize_schwab_manual_from_env(
                os.environ,
                token_path,
                account_hash=account_hash,
                account_number=account_number,
            )
        summary = verify_schwab_readonly(client, token_path, quote_symbol=quote_symbol)
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Schwab auth/verification failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Schwab OAuth verified (READ-ONLY): account={summary['account_hash_prefix']}... | "
        f"equity=${summary['equity']:,.2f} | settled_cash=${summary['settled_cash']:,.2f} | "
        f"margin={summary['margin_approved']} | positions={summary['position_count']} | "
        f"{summary['quote_symbol']} NBBO=${summary['quote_bid']:.2f}/${summary['quote_ask']:.2f} | "
        f"refresh_rem={summary['token_refresh_hours_remaining']}h"
    )
    return 0


def _run_playbook_arena(args: argparse.Namespace) -> int:
    from schwab_bot.playbook.concurrent_arena import run_playbook_arena

    data_dir = Path(args.data_dir)
    try:
        res = run_playbook_arena(
            data_dir=data_dir,
            starting_equity_usd=float(args.equity),
            commission_per_leg_usd=float(args.option_fee),
        )
    except Exception as exc:
        print(f"Playbook arena failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"10-Strategy Playbook & Concurrent Arena (as_of={res.get('as_of', '')}, "
        f"equity=${float(res.get('starting_equity_usd', args.equity)):,.0f}, "
        f"option_fee=${float(res.get('commission_per_leg_usd', args.option_fee)):.2f}/leg, "
        f"warmup={int(res.get('warmup_days', 200))}d, real ^IRX):"
    )
    header = (
        f"  {'ID':<22s} {'Cat':<9s} {'Tier':>6s} {'CAGR%':>7s} {'ExShp':>6s} "
        f"{'Calm':>5s} {'MaxDD%':>7s} {'Tax%':>7s} {'rCore':>6s} "
        f"{'dSPY%':>7s} {'dShpC':>6s} {'Grd':>3s} {'Verdict':<14s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    rows = [*(res.get("benchmarks") or []), *(res.get("strategies") or [])]
    for m in rows:
        tier_val = int(m.get("min_capital_tier_usd", 0))
        tier_lbl = f"${tier_val // 1000}k" if tier_val >= 1000 else f"${tier_val}"
        print(
            f"  {str(m.get('strategy_id', '')):<22s} {str(m.get('category', ''))[:9]:<9s} "
            f"{tier_lbl:>6s} {float(m.get('cagr_pct', 0.0)):>+6.2f}% "
            f"{float(m.get('excess_sharpe', 0.0)):>6.2f} {float(m.get('calmar_ratio', 0.0)):>5.2f} "
            f"{float(m.get('max_drawdown_pct', 0.0)):>6.2f}% {float(m.get('after_tax_cagr_pct', 0.0)):>+6.2f}% "
            f"{float(m.get('corr_core_blend', 0.0)):>6.2f} "
            f"{float(m.get('delta_cagr_vs_spy_pct', 0.0)):>+6.2f}% "
            f"{float(m.get('delta_sharpe_vs_core', 0.0)):>+6.2f} "
            f"{str(m.get('grade', '')):>3s} {str(m.get('mission_verdict', '')):<14s}"
        )

    tiers = res.get("concurrent_tiers") or []
    if tiers:
        print("\nConcurrent Capital-Tier Portfolios (Monthly Rebalanced, 10 bps RT Slippage):")
        for t in tiers:
            tm = t.get("metrics") or {}
            vs_spy = t.get("vs_spy") or {}
            vs_core = t.get("vs_core_blend") or {}
            wt_str = ", ".join(
                f"{sid}:{w * 100:.0f}%"
                for sid, w in (t.get("target_weights") or {}).items()
            )
            print(
                f"  {str(t.get('tier_id', '')):<22s} (${float(t.get('starting_equity_usd', 0.0)):>7,.0f}, "
                f"{t.get('account_type', '')}) | "
                f"CAGR={float(tm.get('cagr_pct', 0.0)):+.2f}% | "
                f"ExShp={float(tm.get('excess_sharpe', 0.0)):.2f} | "
                f"MaxDD={float(tm.get('max_drawdown_pct', 0.0)):.2f}% | "
                f"Tax={float(tm.get('after_tax_cagr_pct', 0.0)):+.2f}% | "
                f"vsSPY={float(vs_spy.get('delta_cagr_pct', 0.0)):+.2f}%/{float(vs_spy.get('delta_sharpe', 0.0)):+.2f}s | "
                f"vsCore={float(vs_core.get('delta_cagr_pct', 0.0)):+.2f}%/{float(vs_core.get('delta_sharpe', 0.0)):+.2f}s | "
                f"[{tm.get('grade', '')}/{tm.get('mission_verdict', '')}]"
            )
            print(f"    Sleeves: {wt_str}")

    summary = res.get("summary") or {}
    print(
        f"\nVerdicts: DEPLOY_NOW={summary.get('deploy_now_ids', [])} | "
        f"POST_DMA_HOLD={summary.get('post_dma_hold_ids', [])} | "
        f"PAPER_LAB={summary.get('paper_lab_ids', [])} | "
        f"KILL={len(summary.get('kill_ids', []))}"
    )
    print(f"Saved: {data_dir / 'playbook_arena_latest.json'}")
    return 0


def _run_ui(args: argparse.Namespace) -> int:
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    env = dict(os.environ)
    env["SCHWAB_BOT_DATA_DIR"] = str(Path(args.data_dir).resolve())
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.address",
            str(args.host),
            "--server.port",
            str(args.port),
        ],
        env=env,
        check=False,
    )
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    """Build the unified argparse parser for the schwab-bot CLI."""
    parser = argparse.ArgumentParser(
        prog="bot",
        description="Schwab Quant Bot: scan, tune, verify, paper trade, live trade, kill, or launch UI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Run daily universe scanner and manage watchlist")
    p_scan.add_argument("--source", choices=["auto", "polygon", "synthetic"], default="auto")
    p_scan.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))
    p_scan.add_argument("--pin", default=None)
    p_scan.add_argument("--add", default=None)
    p_scan.add_argument("--venue", default="NASDAQ")
    p_scan.add_argument("--price", type=float, default=6.50)
    p_scan.add_argument("--remove", default=None)
    p_scan.add_argument("--blacklist", default=None)

    p_sweep = sub.add_parser("sweep", help="Run VectorBT Stage 1 parameter sweep")
    p_sweep.add_argument("--strategy", choices=sorted(STRATEGY_REGISTRY), default="vwap_pullback")
    p_sweep.add_argument("--symbol", default="XYZ")
    p_sweep.add_argument("--venue", default="NASDAQ")
    p_sweep.add_argument(
        "--source", choices=["auto", "polygon", "databento", "synthetic"], default="auto"
    )
    p_sweep.add_argument("--weeks", type=int, default=4)
    p_sweep.add_argument("--equity", type=float, default=2000.0)
    p_sweep.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_sweep.add_argument("--spread-mult", nargs="+", type=float, default=[1.0, 2.0])
    p_sweep.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_verify = sub.add_parser("verify", help="Run NautilusTrader event-driven parity verification")
    p_verify.add_argument("--strategy", choices=sorted(STRATEGY_REGISTRY), default="vwap_pullback")
    p_verify.add_argument("--symbol", default="XYZ")
    p_verify.add_argument("--venue", default="NASDAQ")
    p_verify.add_argument(
        "--source", choices=["auto", "polygon", "databento", "synthetic"], default="synthetic"
    )
    p_verify.add_argument("--weeks", type=int, default=4)
    p_verify.add_argument("--equity", type=float, default=2000.0)
    p_verify.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_verify.add_argument("--params-json", default=None)
    p_verify.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_paper = sub.add_parser("paper", help="Run Stage 2 simulated paper trading session")
    p_paper.add_argument("--strategy", choices=sorted(STRATEGY_REGISTRY), default="vwap_pullback")
    p_paper.add_argument("--symbol", default="XYZ")
    p_paper.add_argument("--venue", default="NASDAQ")
    p_paper.add_argument(
        "--source", choices=["auto", "polygon", "databento", "synthetic"], default="synthetic"
    )
    p_paper.add_argument("--days", type=int, default=5)
    p_paper.add_argument("--equity", type=float, default=2000.0)
    p_paper.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_paper.add_argument("--params-json", default=None)
    p_paper.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))
    p_paper.add_argument("--reset-kill-switch", action="store_true")

    p_live = sub.add_parser("live", help="Start guarded Stage 3 Charles Schwab live session")
    p_live.add_argument("--stage", choices=["paper", "live"], default="paper")
    p_live.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))
    p_live.add_argument("--equity", type=float, default=2000.0)
    p_live.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_live.add_argument("--token-path", default=None)
    p_live.add_argument("--account-hash", default=None)
    p_live.add_argument("--account-number", default=None)
    p_live.add_argument("--reset-kill-switch", action="store_true")

    p_kill = sub.add_parser("kill", help="Emergency Kill Switch: cancel all orders and flatten")
    p_kill.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))
    p_kill.add_argument("--target", choices=["auto", "paper", "live"], default="auto")
    p_kill.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_kill.add_argument("--token-path", default=None)
    p_kill.add_argument("--equity", type=float, default=2000.0)
    p_kill.add_argument("--account-hash", default=None)
    p_kill.add_argument("--account-number", default=None)
    p_kill.add_argument("--reset", "--clear", dest="reset", action="store_true")

    p_etf = sub.add_parser("etf-swing", help="Run multi-asset ETF swing backtest, refresh, paper, or guarded live rebalance")
    p_etf.add_argument("--control", choices=["auto", "manual"], default="auto")
    p_etf.add_argument("--sleeves", default=None, help="Comma-separated sleeves for manual mode")
    p_etf.add_argument("--trend-weight", type=float, default=0.50)
    p_etf.add_argument("--ibs-weight", type=float, default=0.50)
    p_etf.add_argument("--equity", type=float, default=2000.0)
    p_etf.add_argument("--cost-bps", type=float, default=10.0)
    p_etf.add_argument("--sgov-yield", type=float, default=0.045)
    p_etf.add_argument("--etf-dir", default=None)
    p_etf.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))
    p_etf.add_argument("--refresh", action="store_true", help="Refresh daily ETF Parquet bars before evaluating")
    p_etf.add_argument("--source", choices=["cache", "auto", "yahoo", "polygon", "stooq"], default="cache")
    p_etf.add_argument("--execute", choices=["plan", "paper", "paper-sim", "live"], default="plan")
    p_etf.add_argument("--mode", choices=[m.value for m in AccountMode], default=AccountMode.OPTION_A_CASH_T1.value)
    p_etf.add_argument("--sim-days", type=int, default=5, help="Trading days to simulate in paper-sim mode")
    p_etf.add_argument("--slippage-bps", type=float, default=5.0, help="Marketable LIMIT offset in bps")
    p_etf.add_argument("--dry-run", action="store_true", help="Preview exact Schwab LIMIT payloads without placing orders")
    p_etf.add_argument("--force", action="store_true", help="Force re-execution even if trade_date already ran")
    p_etf.add_argument(
        "--auto-tier",
        action="store_true",
        help="Route <$15k equity through low-price institutional ETF twins (SPYM/SCHG/IAU/SCHA/SOXQ), kicking back >=$15k",
    )
    p_etf.add_argument("--tier-threshold", type=float, default=15000.0, help="Equity threshold to switch back to primary ETFs")
    p_etf.add_argument("--use-irx", action="store_true", help="Use real historical ^IRX T-bill yields instead of flat --sgov-yield in backtest")
    p_etf.add_argument("--integer-shares", action="store_true", help="Simulate exact whole-share sizing in backtest")
    p_etf.add_argument("--token-path", default=None)
    p_etf.add_argument("--account-hash", default=None)
    p_etf.add_argument("--account-number", default=None)

    p_kalshi = sub.add_parser("kalshi-sim", help="Run Track B Kalshi L2 passive MM & cross-bracket arb simulation")
    p_kalshi.add_argument("--steps", type=int, default=200)
    p_kalshi.add_argument("--min-spread-ticks", type=int, default=200)
    p_kalshi.add_argument("--quote-size", type=int, default=10)
    p_kalshi.add_argument("--max-inventory", type=int, default=50)
    p_kalshi.add_argument("--cancel-jump-ticks", type=int, default=300)
    p_kalshi.add_argument("--arb-fee-ticks", type=int, default=50)
    p_kalshi.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_kscan = sub.add_parser("kalshi-scan", help="Read-only live scan of public Kalshi L2 order books and bracket arbs")
    p_kscan.add_argument("--series", default=None, help="Optional Kalshi series ticker filter (e.g. KXINXU, KXNASDAQ100, KXWTI, KXFED)")
    p_kscan.add_argument("--financial", action="store_true", help="Scan traditional financial series (KXINXU, KXINX, KXNASDAQ100, KXWTI, KXEURUSD, KXFED)")
    p_kscan.add_argument("--max-days", type=float, default=14.0, help="Max days to contract expiry")
    p_kscan.add_argument("--max-events", type=int, default=12)
    p_kscan.add_argument("--max-markets-per-event", type=int, default=10)
    p_kscan.add_argument("--min-spread-ticks", type=int, default=200)
    p_kscan.add_argument("--min-depth", type=int, default=5)
    p_kscan.add_argument("--demo", action="store_true", help="Query demo-api.kalshi.co instead of production public feed")
    p_kscan.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_kdemo = sub.add_parser("kalshi-demo-check", help="Verify RSA-PSS Kalshi Demo sandbox credentials (read-only)")

    p_kpaper = sub.add_parser("kalshi-demo-paper", help="Run Stage 2 Kalshi Demo WebSocket L2 passive MM session (play money)")
    p_kpaper.add_argument("--tickers", default=None, help="Comma-separated Demo tickers (auto-discovers if omitted)")
    p_kpaper.add_argument("--series", default=None, help="Optional series filter for auto-discovery")
    p_kpaper.add_argument("--duration-sec", type=float, default=30.0)
    p_kpaper.add_argument("--max-tickers", type=int, default=2)
    p_kpaper.add_argument("--quote-size", type=int, default=2)
    p_kpaper.add_argument("--max-inventory", type=int, default=6)
    p_kpaper.add_argument("--max-notional", type=float, default=25.0)
    p_kpaper.add_argument("--min-spread-ticks", type=int, default=200)
    p_kpaper.add_argument("--cancel-jump-ticks", type=int, default=300)
    p_kpaper.add_argument(
        "--penny-improve-spread-ticks",
        type=int,
        default=0,
        help="Optional min spread in ticks (e.g. 400 = 4c) to step +1c inside queue while remaining post_only",
    )
    p_kpaper.add_argument("--dry-run", action="store_true", help="Shadow-quote without placing Demo orders")
    p_kpaper.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_kshadow = sub.add_parser(
        "kalshi-shadow-sim",
        help="Read-only Kalshi production-tape recorder & passive MM simulator (traditional financial markets by default, $0 risk)",
    )
    p_kshadow.add_argument("--tickers", default=None, help="Comma-separated production tickers (auto-discovers liquid financial markets if omitted)")
    p_kshadow.add_argument("--prefix", default=None, help="Optional ticker prefix filter (e.g. KXINXU, KXNASDAQ100, KXWTI, KXEURUSD, KXFED)")
    p_kshadow.add_argument("--allow-non-financial", action="store_true", help="Allow non-financial categories during auto-discovery (disabled by default)")
    p_kshadow.add_argument("--replay-tape", default=None, help="Optional path to recorded kalshi_shadow_tape.jsonl for offline replay")
    p_kshadow.add_argument("--duration-sec", type=float, default=60.0)
    p_kshadow.add_argument("--poll-interval-sec", type=float, default=1.0)
    p_kshadow.add_argument("--max-tickers", type=int, default=3)
    p_kshadow.add_argument("--quote-size", type=int, default=2)
    p_kshadow.add_argument("--max-inventory", type=int, default=6)
    p_kshadow.add_argument("--min-spread-ticks", type=int, default=200)
    p_kshadow.add_argument("--cancel-jump-ticks", type=int, default=300)
    p_kshadow.add_argument("--penny-improve-spread-ticks", type=int, default=400)
    p_kshadow.add_argument("--quote-latency-ms", type=int, default=100)
    p_kshadow.add_argument("--min-expiry-sec", type=int, default=300, help="Auto-skip/cancel quotes within N seconds of settlement")
    p_kshadow.add_argument("--max-per-event", type=int, default=1, help="Max correlated tickers per underlying event")
    p_kshadow.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_kfv = sub.add_parser(
        "kalshi-fv-sim",
        help="Read-only Black-Scholes N(d2) + Basis-EWMA fair-value shadow quoter on Traditional Financials ($0 risk)",
    )
    p_kfv.add_argument(
        "--series",
        default="KXINXU,KXINX,KXNASDAQ100U,KXNASDAQ100,KXWTI,KXEURUSD,KXUSDJPY",
        help="Comma-separated Kalshi traditional financial series",
    )
    p_kfv.add_argument("--spot-product", default=None, help="Optional underlying override (auto-mapped per series: ES=F, NQ=F, CL=F, EURUSD=X)")
    p_kfv.add_argument("--initial-sigma", type=float, default=None, help="Optional initial IV override (auto-mapped per asset class)")
    p_kfv.add_argument("--half-edge-ticks", type=int, default=150)
    p_kfv.add_argument("--quote-size", type=int, default=2)
    p_kfv.add_argument("--max-inventory", type=int, default=6)
    p_kfv.add_argument("--skew-ticks", type=int, default=50)
    p_kfv.add_argument("--quad-skew-ticks", type=int, default=15, help="Quadratic inventory skew ticks*inv^2 to aggressively flatten near cap")
    p_kfv.add_argument("--gamma-horizon-sec", type=float, default=1800.0, help="Widen half-edge inside N seconds of expiry")
    p_kfv.add_argument("--max-gamma-extra-edge", type=int, default=150, help="Max extra half-edge ticks right before expiry cutoff")
    p_kfv.add_argument("--basis-alpha", type=float, default=0.15, help="EWMA alpha for futures-to-settlement-index basis offset")
    p_kfv.add_argument("--quote-latency-ms", type=int, default=100)
    p_kfv.add_argument("--min-expiry-sec", type=int, default=300)
    p_kfv.add_argument("--max-tickers", type=int, default=3)
    p_kfv.add_argument("--duration-sec", type=float, default=120.0)
    p_kfv.add_argument("--poll-interval-sec", type=float, default=1.0)
    p_kfv.add_argument("--spot-poll-interval-sec", type=float, default=0.5)
    p_kfv.add_argument(
        "--session-window",
        default="ad_hoc",
        help="Training regime tag stored in SQLite catalog (open, midday, close, ad_hoc)",
    )
    p_kfv.add_argument("--no-record-tape", action="store_true", help="Disable compressed .jsonl.gz training tape capture")
    p_kfv.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_fut = sub.add_parser(
        "futures-sim",
        help="Run Track C CME Micro Futures (MES/MNQ) Stage 1 intraday backtest suite ($0 Yahoo data)",
    )
    p_fut.add_argument("--symbols", default="MES,MNQ", help="Comma-separated CME Micro symbols (MES,MNQ)")
    p_fut.add_argument("--strategies", default="orb,vwap_pullback,vwap_reversion", help="Comma-separated strategies")
    p_fut.add_argument("--interval", default="5m", help="Bar interval (default 5m)")
    p_fut.add_argument("--range-str", default="60d", help="Yahoo Finance lookback range (default 60d)")
    p_fut.add_argument("--equity", type=float, default=2000.0)
    p_fut.add_argument("--max-contracts", type=int, default=1)
    p_fut.add_argument("--max-daily-loss", type=float, default=100.0)
    p_fut.add_argument("--max-stop-usd", type=float, default=100.0)
    p_fut.add_argument("--max-trades-per-day", type=int, default=2)
    p_fut.add_argument("--orb-minutes", type=int, default=15)
    p_fut.add_argument("--stop-atr-mult", type=float, default=1.5)
    p_fut.add_argument("--rr", type=float, default=2.0, help="Reward-to-risk target multiple")
    p_fut.add_argument("--refresh", action="store_true", help="Force refresh Yahoo Finance cache")
    p_fut.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_opt = sub.add_parser(
        "options-sim",
        help="Run 19-year Stage 1 zero-leverage XSP options overlay, VIX/VIX3M filter, and Turn-of-Month comparison ($0)",
    )
    p_opt.add_argument("--equity", type=float, default=2000.0)
    p_opt.add_argument("--refresh-vix", action="store_true", help="Force refresh ^VIX and ^VIX3M from Yahoo Finance")
    p_opt.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_mw = sub.add_parser(
        "macro-wheel-sim",
        help="Run Method #3a (Daily Macro Trend) + Method #4 (1-Leg Cash-Secured Wheel) + Track A(VIX) blend ($0)",
    )
    p_mw.add_argument("--equity", type=float, default=2000.0)
    p_mw.add_argument("--wheel-symbols", default="SPY,XLF", help="Comma-separated ETFs for Method #4 Wheel")
    p_mw.add_argument("--refresh", action="store_true", help="Refresh cached daily ETF & VIX histories")
    p_mw.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_dma = sub.add_parser("dma-plan", help="Project DMA flywheel timeline ($2k->$50k->$1M) & unlocked broker tiers")
    p_dma.add_argument("--start", type=float, default=2000.0)
    p_dma.add_argument("--target", type=float, default=50000.0)
    p_dma.add_argument("--monthly", type=float, default=1000.0)
    p_dma.add_argument("--cagr", type=float, default=0.12)

    p_ns = sub.add_parser("news-shield", help="Evaluate live Polygon financial news + VIX/VIX3M defensive risk shield")
    p_ns.add_argument("--hours", type=int, default=24, help="Headline lookback window in hours")
    p_ns.add_argument("--refresh-vix", action="store_true")
    p_ns.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_cb = sub.add_parser("core-blend", help="Run parallel daily Stage 2 paper step for Core Blend (Track A + Macro Trend + News Shield)")
    p_cb.add_argument("--equity", type=float, default=2000.0)
    p_cb.add_argument("--refresh", action="store_true")
    p_cb.add_argument("--slippage-bps", type=float, default=5.0)
    p_cb.add_argument("--force", action="store_true")
    p_cb.add_argument("--no-news", action="store_true", help="Use VIX/VIX3M only without querying Polygon news")
    p_cb.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_taa = sub.add_parser("taa-paper", help="Run parallel daily Stage 2 paper step for Monthly Multi-Asset TAA / Crisis Alpha ($2k Cash T+1)")
    p_taa.add_argument("--equity", type=float, default=2000.0)
    p_taa.add_argument("--refresh", action="store_true")
    p_taa.add_argument("--slippage-bps", type=float, default=5.0)
    p_taa.add_argument("--force", action="store_true")
    p_taa.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_fp = sub.add_parser("futures-paper", help="Run Stage 2 daily RTH paper step for Track C CME Micro Futures (MES/MNQ)")
    p_fp.add_argument("--symbols", default="MES,MNQ")
    p_fp.add_argument("--strategies", default="orb,vwap_pullback,vwap_reversion")
    p_fp.add_argument("--interval", default="5m")
    p_fp.add_argument("--range-str", default="5d")
    p_fp.add_argument("--equity", type=float, default=2000.0)
    p_fp.add_argument("--max-contracts", type=int, default=1)
    p_fp.add_argument("--max-daily-loss", type=float, default=100.0)
    p_fp.add_argument("--max-stop-usd", type=float, default=100.0)
    p_fp.add_argument("--max-trades-per-day", type=int, default=2)
    p_fp.add_argument("--refresh", action="store_true")
    p_fp.add_argument("--force", action="store_true")
    p_fp.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_wp = sub.add_parser("wheel-paper", help="Run Stage 2 daily paper step for Method #4 Cash-Secured ETF Wheel (1:1 BSM)")
    p_wp.add_argument("--symbol", default="XLF")
    p_wp.add_argument("--equity", type=float, default=5500.0)
    p_wp.add_argument("--refresh", action="store_true")
    p_wp.add_argument("--force", action="store_true")
    p_wp.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_ks = sub.add_parser("kalshi-paper-sync", help="Rebuild cumulative Track B Kalshi paper portfolio ledger from training_catalog.db")
    p_ks.add_argument("--equity", type=float, default=2000.0)
    p_ks.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_ops = sub.add_parser("ops-health", help="Run dead-man cron watchdog, OAuth expiry (<48h), and kill-switch health check")
    p_ops.add_argument("--warn-hours", type=float, default=48.0, help="Warn when Schwab OAuth refresh token has <= N hours left")
    p_ops.add_argument("--notify", action="store_true", help="Dispatch out-of-band alerts when status is WARNING or CRITICAL")
    p_ops.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_auth = sub.add_parser("schwab-auth", help="Run headless Schwab OAuth2 manual flow and read-only account check")
    p_auth.add_argument("--verify-only", action="store_true", help="Skip login flow and verify existing schwab_token.json read-only")
    p_auth.add_argument("--quote-symbol", default="SPY", help="Ticker to verify live L1 NBBO quote")
    p_auth.add_argument("--token-path", default=None)
    p_auth.add_argument("--account-hash", default=None)
    p_auth.add_argument("--account-number", default=None)
    p_auth.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_arena = sub.add_parser(
        "playbook-arena",
        help="Run 10-Strategy Playbook & Concurrent Multi-Tier Arena vs SPY Buy-and-Hold & Core Blend",
    )
    p_arena.add_argument("--equity", type=float, default=25000.0)
    p_arena.add_argument("--option-fee", type=float, default=0.65)
    p_arena.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    p_ui = sub.add_parser("ui", help="Launch 5-view local Streamlit explainer dashboard")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint dispatching schwab-bot subcommands."""
    if argv is None and os.environ.get("SCHWAB_BOT_DISABLE_DOTENV") != "1":
        load_dotenv_file(os.environ.get("SCHWAB_BOT_ENV_FILE", ".env"))
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "scan": _run_scan,
        "sweep": _run_sweep,
        "verify": _run_verify,
        "paper": _run_paper,
        "live": _run_live,
        "kill": _run_kill,
        "etf-swing": _run_etf_swing,
        "kalshi-sim": _run_kalshi_sim,
        "kalshi-scan": _run_kalshi_scan,
        "kalshi-demo-check": _run_kalshi_demo_check,
        "kalshi-demo-paper": _run_kalshi_demo_paper,
        "kalshi-shadow-sim": _run_kalshi_shadow_sim,
        "kalshi-fv-sim": _run_kalshi_fv_sim,
        "futures-sim": _run_futures_sim,
        "options-sim": _run_options_sim,
        "macro-wheel-sim": _run_macro_wheel_sim,
        "dma-plan": _run_dma_plan,
        "news-shield": _run_news_shield,
        "core-blend": _run_core_blend,
        "taa-paper": _run_taa_paper,
        "futures-paper": _run_futures_paper,
        "wheel-paper": _run_wheel_paper,
        "kalshi-paper-sync": _run_kalshi_paper_sync,
        "ops-health": _run_ops_health,
        "schwab-auth": _run_schwab_auth,
        "playbook-arena": _run_playbook_arena,
        "ui": _run_ui,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
