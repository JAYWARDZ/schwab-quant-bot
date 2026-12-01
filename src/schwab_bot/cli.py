"""Unified CLI entrypoint for scanning, tuning, verifying, paper/live execution, kill switch, and UI."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from schwab_bot.adapters.paper_adapter import (
    CompletedPaperTrade,
    GraduationReport,
    PaperOrder,
    PaperPosition,
    SimulatedPaperAdapter,
    evaluate_paper_graduation,
)
from schwab_bot.adapters.schwab_adapter import (
    SchwabLiveAdapter,
    create_schwab_client_from_env,
)
from schwab_bot.config import AccountMode, BotConfig, TradingStage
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
from schwab_bot.explainability.models import ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier, VectorBTSweeper
from schwab_bot.strategies import STRATEGY_REGISTRY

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
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _build_explanation_store(data_dir: Path) -> ExplanationStore:
    return ExplanationStore(data_dir / "explanations.db", data_dir / "explanations.jsonl")


def _active_halt_reason(data_dir: Path, include_paper_state: bool = False) -> str | None:
    kill_payload = _read_json_if_exists(data_dir / "kill_switch.json")
    if kill_payload and kill_payload.get("active") is True:
        return (
            "Emergency kill switch is active in kill_switch.json "
            "(run 'bot kill --reset' or pass '--reset-kill-switch' to resume)"
        )
    if include_paper_state:
        paper_state = _read_json_if_exists(data_dir / "paper_state.json")
        if paper_state and paper_state.get("halted") is True:
            return (
                "Paper session is halted in paper_state.json "
                "(run 'bot kill --reset' or pass '--reset-kill-switch' to resume)"
            )
    return None


def clear_kill_switch(data_dir: Path) -> None:
    """Acknowledge and clear active emergency kill-switch / paper halt state."""
    now_iso = datetime.now(timezone.utc).isoformat()
    kill_path = data_dir / "kill_switch.json"
    kill_payload = _read_json_if_exists(kill_path)
    if kill_payload is not None and kill_payload.get("active") is True:
        kill_payload["active"] = False
        kill_payload["cleared_at"] = now_iso
        _write_json(kill_path, kill_payload)

    state_path = data_dir / "paper_state.json"
    paper_state = _read_json_if_exists(state_path)
    if paper_state is not None and paper_state.get("halted") is True:
        paper_state["halted"] = False
        paper_state["resumed_at"] = now_iso
        _write_json(state_path, paper_state)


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
    payload = _read_json_if_exists(data_dir / "kill_switch.json")
    if not payload or not payload.get("active"):
        return False
    raw_ts = payload.get("triggered_at")
    if not raw_ts:
        return True
    try:
        triggered = datetime.fromisoformat(str(raw_ts))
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
    )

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

    sig_df = strategy_cls.evaluate_signals_df(bars_df, params)
    eod_time = time.fromisoformat(cfg.eod_flat_et)
    max_hold_bars = int(params.get("max_hold_bars", 0))
    use_trailing_stop = bool(getattr(strategy_cls, "trailing_stop", False))

    active_target_px: float | None = None
    active_stop_px: float | None = None
    active_stop_pct: float = 0.0
    active_highest_px: float | None = None
    active_bars_held: int = 0
    has_pending_entry_levels: bool = False
    pending_target_move: float = 0.0
    pending_stop_pct: float = 0.0
    order_seq = 0
    seen_days: set[date] = set()
    session_start_utc = datetime.now(timezone.utc)
    halted = False

    for idx, row in bars_df.iterrows():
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

        bar_ts = row["ts_utc"].to_pydatetime()
        et_dt = bar_ts.astimezone(_ET_TZ)
        et_date = et_dt.date()
        quote = QuoteSnapshot(
            symbol=sym,
            venue=str(row.get("venue") or args.venue),
            bid=float(row["bid"]),
            ask=float(row["ask"]),
            bid_size=int(row["bid_size"]),
            ask_size=int(row["ask_size"]),
            ts_utc=bar_ts,
        )
        adapter.on_quote(quote)
        if et_date not in seen_days:
            if seen_days:
                guard.reset_daily_equity(float(adapter.get_account_snapshot()["equity"]))
            seen_days.add(et_date)
        pos = adapter.positions.get(sym)

        just_filled_entry = False
        if pos is not None and has_pending_entry_levels:
            active_target_px = pos.avg_entry_price + pending_target_move
            active_stop_pct = pending_stop_pct
            active_stop_px = (
                round(pos.avg_entry_price * (1.0 - active_stop_pct), 4)
                if active_stop_pct > 0.0
                else None
            )
            active_highest_px = pos.avg_entry_price
            active_bars_held = 0
            pending_target_move = 0.0
            pending_stop_pct = 0.0
            has_pending_entry_levels = False
            just_filled_entry = True

        if et_dt.time() >= eod_time and adapter.working_orders:
            for oid in list(adapter.working_orders):
                adapter.cancel_order(oid)
            if pos is None:
                has_pending_entry_levels = False
                pending_target_move = 0.0
                pending_stop_pct = 0.0

        if pos is not None and not just_filled_entry:
            active_bars_held += 1
            if use_trailing_stop and active_stop_pct > 0.0:
                active_highest_px = max(active_highest_px or float(row["high"]), float(row["high"]))
                trail_px = round(active_highest_px * (1.0 - active_stop_pct), 4)
                active_stop_px = max(active_stop_px or 0.0, trail_px)

        if pos is not None and not adapter.working_orders:
            should_exit = et_dt.time() >= eod_time
            if (
                not should_exit
                and active_stop_px is not None
                and (float(row["low"]) <= active_stop_px or float(row["close"]) <= active_stop_px)
            ):
                should_exit = True
            if not should_exit and active_target_px is not None and float(row["close"]) >= active_target_px:
                should_exit = True
            if not should_exit and not just_filled_entry and max_hold_bars > 0 and active_bars_held >= max_hold_bars:
                should_exit = True
            if not should_exit and not just_filled_entry and bool(sig_df.iloc[idx]["exit_long"]):
                should_exit = True
            if should_exit:
                order_seq += 1
                exit_limit = round(max(1e-4, quote.bid * (1.0 - cfg.max_exit_slippage_pct)), 4)
                adapter.submit_limit_order(
                    OrderIntent(
                        order_id=f"paper-sell-{order_seq}",
                        symbol=sym,
                        strategy=args.strategy,
                        side="SELL",
                        shares=pos.shares,
                        limit_price=exit_limit,
                        target_move_per_share=0.0,
                        quote=quote,
                        now_utc=bar_ts,
                    )
                )
                active_target_px = None
                active_stop_px = None
                active_stop_pct = 0.0
                active_highest_px = None
                active_bars_held = 0
            continue

        if pos is None and not adapter.working_orders and et_dt.time() < eod_time:
            sig_row = sig_df.iloc[idx]
            if bool(sig_row["enter_long"]):
                buy_limit = _marketable_buy_limit(quote.ask)
                if cfg.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
                    equity_now = adapter.get_account_snapshot()["equity"]
                    if equity_now >= cfg.min_slot_notional and buy_limit > 0.0:
                        active_slots = max(
                            1, min(cfg.target_slots, int(equity_now // cfg.min_slot_notional))
                        )
                        shares_to_buy = int((equity_now / active_slots) // buy_limit)
                    else:
                        shares_to_buy = 0
                else:
                    alloc = ledger.compute_slot_allocation(et_dt.date(), buy_limit, cfg)
                    shares_to_buy = alloc.shares
                if shares_to_buy >= 1:
                    order_seq += 1
                    pending_target_move = float(sig_row["target_move_per_share"])
                    pending_stop_pct = float(sig_row["stop_pct"])
                    order = adapter.submit_limit_order(
                        OrderIntent(
                            order_id=f"paper-buy-{order_seq}",
                            symbol=sym,
                            strategy=args.strategy,
                            side="BUY",
                            shares=shares_to_buy,
                            limit_price=buy_limit,
                            target_move_per_share=pending_target_move,
                            quote=quote,
                            now_utc=bar_ts,
                        )
                    )
                    if order.status == "FILLED":
                        fill_px = float(order.fill_price or buy_limit)
                        active_target_px = fill_px + pending_target_move
                        active_stop_pct = pending_stop_pct
                        active_stop_px = (
                            round(fill_px * (1.0 - active_stop_pct), 4)
                            if active_stop_pct > 0.0
                            else None
                        )
                        active_highest_px = fill_px
                        active_bars_held = 0
                        pending_target_move = 0.0
                        pending_stop_pct = 0.0
                        has_pending_entry_levels = False
                    elif order.status == "WORKING":
                        has_pending_entry_levels = True
                    else:
                        pending_target_move = 0.0
                        pending_stop_pct = 0.0
                        has_pending_entry_levels = False

    scorecard = adapter.compute_scorecard()
    days_completed = len(seen_days)
    report = evaluate_paper_graduation(
        scorecard=scorecard,
        trading_days_completed=days_completed,
        violation_count=adapter.violation_count,
    )
    _write_json(data_dir / "paper_graduation.json", report.model_dump(mode="json"))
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
    paper_graduated = bool(grad_data and grad_data.get("passed") is True)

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
                "active": True,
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
            "active": True,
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

    p_ui = sub.add_parser("ui", help="Launch 5-view local Streamlit explainer dashboard")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8501)
    p_ui.add_argument("--data-dir", default=str(_DEFAULT_DATA_DIR))

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint dispatching schwab-bot subcommands."""
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "scan": _run_scan,
        "sweep": _run_sweep,
        "verify": _run_verify,
        "paper": _run_paper,
        "live": _run_live,
        "kill": _run_kill,
        "ui": _run_ui,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
