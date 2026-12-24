"""5-view local Streamlit + Plotly interactive explainer dashboard."""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from schwab_bot.adapters.paper_adapter import (
    GraduationReport,
    evaluate_paper_graduation,
)
from schwab_bot.adapters.schwab_adapter import SchwabTokenStatus, inspect_schwab_token
from schwab_bot.cli import clear_kill_switch, default_synthetic_snapshots, execute_kill_switch
from schwab_bot.config import AccountMode, BotConfig, load_dotenv_file
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import DailyScanner, WatchlistStore
from schwab_bot.explainability.models import ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier, VectorBTSweeper
from schwab_bot.lab.weekly_metrics import WeeklyScorecard
from schwab_bot.strategies import STRATEGY_REGISTRY
from schwab_bot.ui.viewmodels import (
    build_graduation_checklist,
    build_paper_ops_snapshot,
    build_scanner_rows,
    build_strategy_chart_figure,
    build_sweep_comparison_rows,
    build_watchlist_rows,
    build_weekly_return_figure,
)

TAB_TITLES = (
    "Daily Scanner & Watchlist",
    "Strategy Explorer",
    "Weekly Tuner & Comparison Lab",
    "Paper & Live Operations Monitor",
    "Graduation Gate & Kill Switch",
)


def _data_dir() -> Path:
    return Path(os.environ.get("SCHWAB_BOT_DATA_DIR", "data"))


def _configured_ui_passcode() -> str:
    return os.environ.get("SCHWAB_UI_PASSCODE", "").strip()


def _is_operator_unlocked() -> bool:
    """Return True when no UI passcode is configured or operator verified it in session."""
    expected = _configured_ui_passcode()
    if not expected:
        return True
    entered = str(st.session_state.get("ui_operator_passcode", ""))
    return bool(entered) and hmac.compare_digest(entered, expected)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _render_scanner_tab(data_dir: Path, config: BotConfig) -> None:
    st.subheader("Daily Scanner & Editable Watchlist")
    wl_store = WatchlistStore(data_dir / "watchlist.db", max_active=config.max_active_symbols)

    col_scan, col_source = st.columns([1, 2])
    source_choice = col_source.selectbox(
        "Scanner Source",
        options=["synthetic", "polygon"],
        index=0,
        key="scanner_source",
    )
    if col_scan.button("Run Daily Scan", key="btn_run_scan"):
        provider = default_synthetic_snapshots if source_choice == "synthetic" else None
        try:
            candidates = DailyScanner(config, snapshot_provider=provider).scan()
            wl_store.apply_scan(candidates)
            st.session_state["last_scan_candidates"] = candidates
            st.success(f"Found {len(candidates)} candidate(s) under ${config.max_price:.2f}.")
        except Exception as exc:
            st.error(f"Scanner failed: {exc}")

    candidates = st.session_state.get("last_scan_candidates", [])
    if candidates:
        st.caption("Latest Scanner Candidates")
        st.dataframe(build_scanner_rows(candidates), width="stretch")

    st.caption("Active Watchlist Controls")
    c1, c2, c3, c4 = st.columns(4)
    target_sym = c1.text_input("Symbol", value="XYZ", key="wl_sym")
    target_venue = c2.text_input("Venue", value="NASDAQ", key="wl_venue")
    target_price = c3.number_input("Price ($)", min_value=0.01, max_value=7.99, value=6.80, key="wl_px")
    action = c4.selectbox("Action", ["Pin", "Add Manual", "Remove", "Blacklist"], key="wl_action")

    if st.button("Apply Watchlist Edit", key="btn_wl_edit"):
        if not _is_operator_unlocked():
            st.error("Operator passcode required in sidebar before editing the watchlist.")
        else:
            try:
                if action == "Pin":
                    wl_store.pin(target_sym)
                elif action == "Add Manual":
                    wl_store.add_manual(target_sym, target_venue, float(target_price))
                elif action == "Remove":
                    wl_store.remove(target_sym)
                else:
                    wl_store.blacklist(target_sym)
                st.success(f"Applied {action} to {target_sym.upper()}.")
            except Exception as exc:
                st.error(f"Watchlist update failed: {exc}")

    active_entries = wl_store.active_symbols()
    if active_entries:
        st.dataframe(build_watchlist_rows(active_entries), width="stretch")
    else:
        st.info("Watchlist is empty. Run a scan or add a manual symbol above.")


def _render_explorer_tab(data_dir: Path, config: BotConfig, starting_equity: float = 2000.0) -> None:
    st.subheader("Strategy Explorer & Plain-English Trade Rationales")
    strat_name = st.selectbox("Strategy", options=sorted(STRATEGY_REGISTRY), key="exp_strategy")
    strategy_cls = STRATEGY_REGISTRY[strat_name]
    meta = strategy_cls.meta()
    st.info(f"**{meta.display_name} ({meta.archetype})**: {meta.plain_english_guide}")

    c1, c2, c3 = st.columns(3)
    symbol = c1.text_input("Symbol", value="XYZ", key="exp_symbol").strip().upper() or "XYZ"
    venue = c2.text_input("Venue", value="NASDAQ", key="exp_venue").strip().upper() or "NASDAQ"
    weeks = int(c3.slider("Weeks (Synthetic Demo)", min_value=1, max_value=6, value=2, key="exp_weeks"))

    if st.button("Replay Strategy & Generate Trade Narratives", key="btn_exp_replay"):
        try:
            loader = HistoricalDataLoader(data_dir / "cache")
            bars_df = loader.generate_synthetic_fixture(symbol, venue, weeks=weeks)
            store = ExplanationStore(
                data_dir / "demo_explanations.db",
                data_dir / "demo_explanations.jsonl",
            )
            scorecard, explanations = NautilusVerifier(config).verify(
                strategy_name=strat_name,
                params=dict(meta.default_params),
                bars_df=bars_df,
                starting_equity=float(starting_equity),
                explanation_store=store,
                symbol=symbol,
            )
            st.session_state["exp_bars"] = bars_df
            st.session_state["exp_events"] = explanations
            st.session_state["exp_scorecard"] = scorecard
        except Exception as exc:
            st.error(f"Strategy replay failed: {exc}")

    bars_df = st.session_state.get("exp_bars")
    events = st.session_state.get("exp_events")
    if bars_df is not None and events is not None:
        fig = build_strategy_chart_figure(bars_df, events)
        st.plotly_chart(fig, width="stretch")
        if events:
            st.caption("Plain-English Trade Audit Log")
            st.dataframe(
                [
                    {
                        "UTC Time": e.ts_utc.isoformat(),
                        "Event": e.event_type.value,
                        "Symbol": e.symbol,
                        "Shares": e.shares,
                        "Limit ($)": e.limit_price,
                        "Narrative": e.narrative,
                    }
                    for e in events
                ],
                width="stretch",
            )


def _render_tuner_tab(data_dir: Path, config: BotConfig, starting_equity: float = 2000.0) -> None:
    st.subheader("Weekly Tuner & Walk-Forward Comparison Lab")
    strat_name = st.selectbox("Strategy to Tune", options=sorted(STRATEGY_REGISTRY), key="tune_strategy")
    meta = STRATEGY_REGISTRY[strat_name].meta()

    c1, c2, c3 = st.columns(3)
    symbol = c1.text_input("Symbol", value="XYZ", key="tune_sym").strip().upper() or "XYZ"
    weeks = int(c2.slider("History Weeks", min_value=4, max_value=12, value=5, key="tune_weeks"))
    stress_2x = c3.checkbox("Include 2x Spread Stress Test", value=True, key="tune_stress")

    slider_params: dict[str, float] = {}
    if meta.param_grid:
        cols = st.columns(len(meta.param_grid))
        for col, (param_name, grid_vals) in zip(cols, meta.param_grid.items()):
            default_val = meta.default_params.get(param_name, grid_vals[0])
            options = sorted({*grid_vals, default_val})
            slider_params[param_name] = float(
                col.select_slider(
                    param_name,
                    options=options,
                    value=default_val,
                    key=f"tune_p_{strat_name}_{param_name}",
                )
            )

    if st.button("Run VectorBT Sweep & Nautilus Parity Check", key="btn_tune_run"):
        try:
            loader = HistoricalDataLoader(data_dir / "cache")
            bars_df = loader.generate_synthetic_fixture(symbol, "NASDAQ", weeks=weeks)
            mults = (1.0, 2.0) if stress_2x else (1.0,)
            cands = VectorBTSweeper(config).sweep(
                strategy_name=strat_name,
                bars_df=bars_df,
                starting_equity=float(starting_equity),
                spread_multipliers=mults,
            )
            store = ExplanationStore(
                data_dir / "demo_explanations.db",
                data_dir / "demo_explanations.jsonl",
            )
            verified_card, _ = NautilusVerifier(config).verify(
                strategy_name=strat_name,
                params=slider_params or (cands[0].params if cands else {}),
                bars_df=bars_df,
                starting_equity=float(starting_equity),
                explanation_store=store,
                symbol=symbol,
            )
            st.session_state["tune_cands"] = cands
            st.session_state["tune_card"] = verified_card
        except Exception as exc:
            st.error(f"Sweep / verification failed: {exc}")

    cands = st.session_state.get("tune_cands")
    card = st.session_state.get("tune_card")
    if card is not None:
        st.plotly_chart(build_weekly_return_figure(card), width="stretch")
    if cands:
        st.caption("VectorBT Ranked Parameter Candidates")
        st.dataframe(build_sweep_comparison_rows(cands), width="stretch")


def _render_ops_tab(data_dir: Path, config: BotConfig, starting_equity: float = 2000.0) -> None:
    st.subheader("Paper & Live Operations Monitor")

    ops_health = _read_json(data_dir / "ops_health_latest.json")
    if ops_health:
        oh_status = str(ops_health.get("overall_status", "OK")).upper()
        failed_checks = [c for c in (ops_health.get("checks") or []) if not c.get("ok", True)]
        if oh_status == "OK":
            st.success(
                f"Ops Health Watchdog: ALL OK (expected date {ops_health.get('expected_trade_date', '')})"
            )
        elif oh_status == "WARNING":
            st.warning(
                "Ops Health Watchdog WARNING: " + "; ".join(str(c.get("detail", "")) for c in failed_checks)
            )
        else:
            st.error(
                "Ops Health Watchdog CRITICAL: " + "; ".join(str(c.get("detail", "")) for c in failed_checks)
            )

    # Master All-Models Stage 2 Paper Scoreboard (Track A, Core Blend, Wheel, Track B, Track C)
    etf_paper_top = _read_json(data_dir / "etf_paper_state.json")
    core_blend_top = _read_json(data_dir / "core_blend_paper_state.json")
    wheel_paper_top = _read_json(data_dir / "wheel_paper_state.json")
    kalshi_port_top = _read_json(data_dir / "kalshi_paper_portfolio_state.json")
    futures_paper_top = _read_json(data_dir / "futures_paper_state.json")
    scoreboard_rows: list[dict[str, Any]] = []
    if etf_paper_top:
        s_eq = float(etf_paper_top.get("starting_equity", 2000.0))
        c_eq = float(etf_paper_top.get("current_equity", s_eq))
        scoreboard_rows.append(
            {
                "Track / Model": "Track A: ETF Swing",
                "Days / Sessions": f"{int(etf_paper_top.get('trading_days_completed', 0))}d",
                "Start ($)": round(s_eq, 2),
                "Current ($)": round(c_eq, 2),
                "Net P&L ($)": round(c_eq - s_eq, 2),
                "Return (%)": round(((c_eq / s_eq) - 1.0) * 100.0, 2) if s_eq > 0 else 0.0,
                "Status": str(etf_paper_top.get("last_regime", "ACTIVE")),
            }
        )
    if core_blend_top:
        s_eq = float(core_blend_top.get("starting_equity_usd", 2000.0))
        c_eq = float(core_blend_top.get("current_equity_usd", s_eq))
        sh = (core_blend_top.get("last_news_shield") or {}).get("status", "UNKNOWN")
        scoreboard_rows.append(
            {
                "Track / Model": "Track A+: Core Blend + Shield",
                "Days / Sessions": f"{int(core_blend_top.get('trading_days_completed', 0))}d",
                "Start ($)": round(s_eq, 2),
                "Current ($)": round(c_eq, 2),
                "Net P&L ($)": round(c_eq - s_eq, 2),
                "Return (%)": round(((c_eq / s_eq) - 1.0) * 100.0, 2) if s_eq > 0 else 0.0,
                "Status": f"{core_blend_top.get('last_regime', '')} / Shield {sh}",
            }
        )
    if wheel_paper_top:
        s_eq = float(wheel_paper_top.get("starting_equity_usd", 5500.0))
        c_eq = float(wheel_paper_top.get("current_equity_usd", s_eq))
        scoreboard_rows.append(
            {
                "Track / Model": f"Track A Opts: {wheel_paper_top.get('symbol', 'XLF')} Wheel",
                "Days / Sessions": f"{int(wheel_paper_top.get('trading_days_completed', 0))}d",
                "Start ($)": round(s_eq, 2),
                "Current ($)": round(c_eq, 2),
                "Net P&L ($)": round(c_eq - s_eq, 2),
                "Return (%)": round(((c_eq / s_eq) - 1.0) * 100.0, 2) if s_eq > 0 else 0.0,
                "Status": str(wheel_paper_top.get("last_action", "ACTIVE")),
            }
        )
    if kalshi_port_top:
        s_eq = float(kalshi_port_top.get("starting_equity_usd", 2000.0))
        c_eq = float(kalshi_port_top.get("current_equity_parabolic_usd", s_eq))
        scoreboard_rows.append(
            {
                "Track / Model": "Track B: Kalshi BSM Financials",
                "Days / Sessions": f"{int(kalshi_port_top.get('trading_days_completed', 0))}d / {int(kalshi_port_top.get('total_sessions', 0))}s",
                "Start ($)": round(s_eq, 2),
                "Current ($)": round(c_eq, 2),
                "Net P&L ($)": round(c_eq - s_eq, 4),
                "Return (%)": round(((c_eq / s_eq) - 1.0) * 100.0, 3) if s_eq > 0 else 0.0,
                "Status": f"{int(kalshi_port_top.get('total_fills', 0))} fills ({int(kalshi_port_top.get('total_contracts', 0))} cts)",
            }
        )
    if futures_paper_top and isinstance(futures_paper_top.get("models"), dict):
        f_days = int(futures_paper_top.get("trading_days_completed", 0))
        for mk, mv in sorted(futures_paper_top["models"].items()):
            s_eq = float(mv.get("starting_equity_usd", 2000.0))
            c_eq = float(mv.get("current_equity_usd", s_eq))
            scoreboard_rows.append(
                {
                    "Track / Model": f"Track C: {mk}",
                    "Days / Sessions": f"{f_days}d",
                    "Start ($)": round(s_eq, 2),
                    "Current ($)": round(c_eq, 2),
                    "Net P&L ($)": round(c_eq - s_eq, 2),
                    "Return (%)": round(((c_eq / s_eq) - 1.0) * 100.0, 2) if s_eq > 0 else 0.0,
                    "Status": f"{int(mv.get('total_trades', 0))} tr (win {float(mv.get('win_rate_pct', 0.0)):.0f}%)",
                }
            )
    if scoreboard_rows:
        st.caption("All-Models Stage 2 Paper Scoreboard (Live Paper Tracking)")
        st.dataframe(scoreboard_rows, width="stretch")

    paper_state = _read_json(data_dir / "paper_state.json")
    snap = (paper_state or {}).get("snapshot", {})
    scorecard_data = (paper_state or {}).get("scorecard", {})
    raw_state_mode = (paper_state or {}).get("mode")
    try:
        effective_mode = AccountMode(raw_state_mode) if raw_state_mode else config.mode
    except ValueError:
        effective_mode = config.mode
    effective_config = config.model_copy(update={"mode": effective_mode})
    default_eq = float(starting_equity)

    ops = build_paper_ops_snapshot(
        equity=float(snap.get("equity", default_eq)),
        settled_cash=float(snap.get("settled_cash", default_eq)),
        unsettled_cash=float(snap.get("unsettled_cash", 0.0)),
        open_long_mv=float(snap.get("open_long_market_value", 0.0)),
        mode=effective_mode,
        config=effective_config,
        weekly_net_pnl=float(scorecard_data.get("total_net_pnl", 0.0)),
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Account Equity", f"${ops['equity']:,.2f}")
    m2.metric("Settled Cash", f"${ops['settled_cash']:,.2f}")
    m3.metric(
        "Active Slots (Option A)"
        if effective_mode == AccountMode.OPTION_A_CASH_T1
        else "1.0x Utilization (Option B)",
        f"{ops['active_slots']}/{ops['target_slots']}"
        if effective_mode == AccountMode.OPTION_A_CASH_T1
        else f"{ops['utilization_pct']:.1f}%",
    )
    m4.metric("Weekly Net P&L", f"${ops['weekly_net_pnl']:+.2f}")

    latency_rows = (paper_state or {}).get("latency", [])
    if latency_rows:
        st.caption("Tick-to-Order Latency Telemetry (us internal / ms wire)")
        st.dataframe(latency_rows, width="stretch")

    exp_db = data_dir / "explanations.db"
    recent = (
        ExplanationStore(exp_db, data_dir / "explanations.jsonl").query(limit=50)
        if exp_db.exists()
        else []
    )
    if recent:
        st.caption("Live Plain-English Decision Feed")
        for ev in recent[:20]:
            st.text(ev.narrative)
    else:
        st.info("No trade explanations logged yet. Run `bot verify` or `bot paper`.")

    st.divider()
    st.subheader("Multi-Asset ETF Swing & RegimeGate")
    etf_latest = _read_json(data_dir / "etf_swing_latest.json")
    etf_paper = _read_json(data_dir / "etf_paper_state.json")
    etf_grad = _read_json(data_dir / "etf_paper_graduation.json")
    if etf_latest:
        regime_val = str(etf_latest.get("regime", "UNKNOWN"))
        ctrl_mode = str(etf_latest.get("control_mode", "AUTO"))
        bt = etf_latest.get("backtest", {})
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("RegimeGate", f"{regime_val} ({ctrl_mode})")
        e2.metric("19y CAGR", f"{float(bt.get('cagr_pct', 0.0)):+.2f}%")
        e3.metric("Max Drawdown", f"{float(bt.get('max_drawdown_pct', 0.0)):.2f}%")
        e4.metric("Sharpe Ratio", f"{float(bt.get('raw_sharpe', 0.0)):.2f}")
        st.info(str(etf_latest.get("regime_reason", "")))
        weights = etf_latest.get("target_weights", {})
        shares = etf_latest.get("target_shares", {})
        if weights:
            st.caption(f"Target Allocation (as of {etf_latest.get('as_of', 'latest')})")
            st.dataframe(
                [
                    {
                        "ETF": sym,
                        "Target Weight (%)": round(float(w) * 100.0, 2),
                        "Target Shares": int(shares.get(sym, 0)),
                        "Held Paper Shares": int((etf_paper or {}).get("positions", {}).get(sym, 0)),
                    }
                    for sym, w in sorted(weights.items())
                ],
                width="stretch",
            )
    else:
        st.info("No ETF swing plan generated yet. Run `bot etf-swing --control auto`.")

    if etf_paper:
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("ETF Paper Equity", f"${float(etf_paper.get('current_equity', starting_equity)):,.2f}")
        p2.metric("ETF Settled Cash", f"${float(etf_paper.get('settled_cash', 0.0)):,.2f}")
        p3.metric("ETF Unsettled (T+1)", f"${float(etf_paper.get('unsettled_cash', 0.0)):,.2f}")
        p4.metric("ETF Paper Days", str(int(etf_paper.get("trading_days_completed", 0))))
        if etf_grad:
            if etf_grad.get("passed"):
                st.success(f"Stage 2 ETF Paper Gate: {etf_grad.get('summary', 'PASSED')}")
            else:
                st.warning(f"Stage 2 ETF Paper Gate: {etf_grad.get('summary', 'PENDING')}")
        last_exec = (etf_latest or {}).get("last_execution")
        if last_exec and last_exec.get("orders"):
            st.caption(f"Latest ETF Rebalance Orders ({last_exec.get('trade_date', '')})")
            st.dataframe(
                [
                    {
                        "Symbol": o.get("symbol"),
                        "Side": o.get("side"),
                        "Req": o.get("requested_shares"),
                        "Exec": o.get("executed_shares"),
                        "Limit ($)": o.get("limit_price"),
                        "Status": o.get("status"),
                        "Reason": o.get("reason"),
                    }
                    for o in last_exec["orders"]
                ],
                width="stretch",
            )

    st.divider()
    st.subheader("Core Blend Paper Portfolio (50% Track A + 50% Daily Macro Trend + News Shield)")
    core_blend = _read_json(data_dir / "core_blend_paper_state.json")
    news_shield = _read_json(data_dir / "news_shield_latest.json")
    if core_blend:
        cb1, cb2, cb3, cb4 = st.columns(4)
        cb_eq = float(core_blend.get("current_equity_usd", starting_equity))
        cb1.metric("Core Blend Equity", f"${cb_eq:,.2f}")
        cb2.metric("Cash", f"${float(core_blend.get('cash_usd', 0.0)):,.2f}")
        cb3.metric("Paper Days", str(int(core_blend.get("trading_days_completed", 0))))
        sh_info = core_blend.get("last_news_shield") or {}
        sh_status = str(sh_info.get("status", "UNKNOWN"))
        sh_scale = float(sh_info.get("risk_scale_factor", 1.0))
        cb4.metric("News/VIX Shield", f"{sh_status} ({sh_scale:.2f}x)")

        cb_weights = core_blend.get("target_weights") or {}
        cb_pos = core_blend.get("positions") or {}
        if cb_weights or cb_pos:
            all_cb_syms = sorted(set(cb_weights) | set(cb_pos))
            st.dataframe(
                [
                    {
                        "Symbol": sym,
                        "Target Weight": f"{float(cb_weights.get(sym, 0.0)):.1%}",
                        "Held Paper Shares": int(cb_pos.get(sym, 0)),
                    }
                    for sym in all_cb_syms
                ],
                width="stretch",
            )
    else:
        st.info("No Core Blend paper step recorded yet. Run `bot core-blend --refresh`.")

    if news_shield:
        st.subheader("Defensive Live News & Macro Shield (Polygon + VIX/VIX3M)")
        ns_status = str(news_shield.get("status", "GREEN")).upper()
        ns_banner = (
            f"Shield {ns_status} ({float(news_shield.get('risk_scale_factor', 1.0)):.2f}x risk scale) | "
            f"VIX={news_shield.get('vix')} vs VIX3M={news_shield.get('vix3m')} | "
            f"Headlines={int(news_shield.get('headlines_analyzed', 0))} "
            f"(neg={int(news_shield.get('negative_headlines', 0))}, severe={int(news_shield.get('severe_keyword_hits', 0))}) — "
            f"{'; '.join(news_shield.get('reasons') or [])}"
        )
        if ns_status == "GREEN":
            st.success(ns_banner)
        elif ns_status == "AMBER":
            st.warning(ns_banner)
        else:
            st.error(ns_banner)
        if news_shield.get("error"):
            st.warning(f"News Shield Fetch Warning: {news_shield['error']}")
        top_h = news_shield.get("top_headlines") or []
        if top_h:
            st.dataframe(
                [
                    {
                        "Time (UTC)": str(h.get("published_utc", ""))[:19],
                        "Sentiment": h.get("sentiment"),
                        "Publisher": h.get("publisher"),
                        "Headline": h.get("title"),
                        "Tickers": ", ".join(h.get("tickers") or []),
                    }
                    for h in top_h[:8]
                ],
                width="stretch",
            )
    else:
        st.info("No Live News Shield snapshot yet. Run `bot news-shield --refresh-vix`.")

    schwab_tok = data_dir / "schwab_token.json"
    if schwab_tok.exists():
        st.success(f"Schwab Live Auth: Linked (`{schwab_tok.name}` present — ready after Day 5 graduation)")
    else:
        st.info("Schwab Live Auth: Not linked yet — run `bot schwab-auth` interactively on `linux-vm` when ready for Stage 3.")

    st.divider()
    st.subheader("Track A Options: Method #4 Cash-Secured ETF Wheel (1:1 BSM Paper Lab)")
    wheel_state = _read_json(data_dir / "wheel_paper_state.json")
    if wheel_state:
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Wheel Equity", f"${float(wheel_state.get('current_equity_usd', 5500.0)):,.2f}")
        w2.metric("Cash (SGOV Carry)", f"${float(wheel_state.get('cash_usd', 0.0)):,.2f}")
        w3.metric("Shares Held", f"{int(wheel_state.get('shares', 0))} {wheel_state.get('symbol', 'XLF')}")
        w4.metric("Paper Days / Cycles", f"{int(wheel_state.get('trading_days_completed', 0))}d / {int(wheel_state.get('completed_cycles', 0))}")
        st.caption(
            f"Last Date: {wheel_state.get('last_trade_date', '')} | "
            f"Spot: ${float(wheel_state.get('last_spot', 0.0)):.2f} vs SMA200: ${float(wheel_state.get('last_sma200', 0.0)):.2f} | "
            f"Action: {wheel_state.get('last_action', '')} — {wheel_state.get('last_reason', '')}"
        )
        if wheel_state.get("open_option"):
            st.json(wheel_state["open_option"])
    else:
        st.info("No Method #4 Wheel paper step recorded yet. Run `bot wheel-paper --refresh`.")

    st.divider()
    st.subheader("Track C: CME Micro Futures Daily Paper (MES / MNQ, 1-ct Cap, 15:55 ET Flat)")
    fut_state = _read_json(data_dir / "futures_paper_state.json")
    if fut_state and isinstance(fut_state.get("models"), dict):
        agg = fut_state.get("aggregate") or {}
        fc1, fc2, fc3, fc4 = st.columns(4)
        fc1.metric("Futures Paper Days", str(int(fut_state.get("trading_days_completed", 0))))
        fc2.metric("Tracked Sub-Models", str(int(agg.get("total_models", len(fut_state["models"])))))
        fc3.metric("Total Paper Trades", str(int(agg.get("total_trades", 0))))
        fc4.metric("Aggregate Net P&L", f"${float(agg.get('cumulative_net_pnl_usd', 0.0)):+,.2f}")
        st.dataframe(
            [
                {
                    "Model": mk,
                    "Equity ($)": float(mv.get("current_equity_usd", 2000.0)),
                    "Cum Net ($)": float(mv.get("cumulative_net_pnl_usd", 0.0)),
                    "Last Day ($)": float(mv.get("last_session_net_pnl_usd", 0.0)),
                    "Trades": int(mv.get("total_trades", 0)),
                    "Win (%)": float(mv.get("win_rate_pct", 0.0)),
                    "Daily Locks": int(mv.get("daily_kill_hits", 0)),
                }
                for mk, mv in sorted(fut_state["models"].items())
            ],
            width="stretch",
        )
    else:
        st.info("No Track C futures paper session recorded yet. Run `bot futures-paper --refresh`.")

    st.divider()
    st.subheader("Track B: Kalshi Cumulative Paper Ledger (Traditional Financials, $0 Risk)")
    k_port = _read_json(data_dir / "kalshi_paper_portfolio_state.json")
    if k_port:
        kp1, kp2, kp3, kp4 = st.columns(4)
        kp1.metric("Track B Equity (1.75%)", f"${float(k_port.get('current_equity_parabolic_usd', 2000.0)):,.2f}")
        kp2.metric(
            "Cum Net (0c / 1.75%)",
            f"${float(k_port.get('cumulative_net_pnl_0c_usd', 0.0)):+.2f} / ${float(k_port.get('cumulative_net_pnl_parabolic_usd', 0.0)):+.2f}",
        )
        kp3.metric(
            "Sessions / Days",
            f"{int(k_port.get('total_sessions', 0))} / {int(k_port.get('trading_days_completed', 0))}d",
        )
        kp4.metric(
            "Fills / Contracts",
            f"{int(k_port.get('total_fills', 0))} / {int(k_port.get('total_contracts', 0))}",
        )
        if k_port.get("by_window"):
            st.dataframe(
                [
                    {
                        "Window": wname,
                        "Sessions": int(wstat.get("sessions", 0)),
                        "Fills": int(wstat.get("fills", 0)),
                        "Contracts": int(wstat.get("contracts", 0)),
                        "Net 0c ($)": float(wstat.get("net_pnl_0c_usd", 0.0)),
                        "Net 1.75% ($)": float(wstat.get("net_pnl_parabolic_usd", 0.0)),
                    }
                    for wname, wstat in sorted(k_port["by_window"].items())
                ],
                width="stretch",
            )
    else:
        st.info("No cumulative Track B ledger yet. Run `bot kalshi-paper-sync`.")

    st.divider()
    st.subheader("Track B: Kalshi Demo L2 Passive MM (Play Money)")
    k_paper = _read_json(data_dir / "kalshi_demo_paper_state.json")
    if k_paper:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Demo Balance", f"${float(k_paper.get('balance_after_usd', 0.0)):,.2f}")
        k2.metric("Session Net P&L", f"${float(k_paper.get('net_pnl_usd', 0.0)):+,.4f}")
        k3.metric(
            "Fills / Contracts",
            f"{int(k_paper.get('fills_count', 0))} / {int(k_paper.get('volume_contracts', 0))}",
        )
        mk = k_paper.get("avg_markout_cents")
        k4.metric("Avg Markout", f"{float(mk):+.2f}c" if mk is not None else "n/a")
        st.caption(
            f"Tickers: {', '.join(k_paper.get('tickers', []))} | "
            f"Quotes Placed/Canceled: {int(k_paper.get('orders_placed', 0))}/{int(k_paper.get('orders_canceled', 0))} | "
            f"Realized: ${float(k_paper.get('realized_pnl_usd', 0.0)):+.4f} | "
            f"Unrealized: ${float(k_paper.get('unrealized_pnl_usd', 0.0)):+.4f} | "
            f"Fees: ${float(k_paper.get('fees_paid_usd', 0.0)):.4f} | "
            f"Avg Latency: {float(k_paper.get('avg_decision_latency_us', 0.0)):.2f} us | "
            f"Net Inv: {k_paper.get('net_yes_inventory', {})} | "
            f"Last Run: {k_paper.get('finished_at_utc', '')}"
        )
        if k_paper.get("fills"):
            st.dataframe(k_paper["fills"][-15:], width="stretch")
        elif k_paper.get("events"):
            st.dataframe(k_paper["events"][-15:], width="stretch")
    else:
        st.info("No Kalshi Demo paper session recorded yet. Run `bot kalshi-demo-paper`.")

    k_shadow = _read_json(data_dir / "kalshi_shadow_sim_state.json")
    if k_shadow:
        st.subheader("Track B: Production-Tape Shadow MM ($0 Risk, Queue-Priority)")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Net P&L (0c Maker)", f"${float(k_shadow.get('net_pnl_0c_maker_usd', 0.0)):+,.4f}")
        s2.metric("Net P&L (1.75% Maker)", f"${float(k_shadow.get('net_pnl_parabolic_maker_usd', 0.0)):+,.4f}")
        s3.metric(
            "Shadow Fills / Prod Trades",
            f"{int(k_shadow.get('fills_count', 0))} / {int(k_shadow.get('public_trades_processed', 0))}",
        )
        smk = k_shadow.get("avg_markout_cents")
        s4.metric("Avg Markout", f"{float(smk):+.2f}c" if smk is not None else "n/a")
        st.caption(
            f"Tickers: {', '.join(k_shadow.get('tickers', []))} | "
            f"Realized: ${float(k_shadow.get('realized_pnl_usd', 0.0)):+.4f} | "
            f"Unrealized: ${float(k_shadow.get('unrealized_pnl_usd', 0.0)):+.4f} | "
            f"1.75% Fees: ${float(k_shadow.get('fees_parabolic_maker_usd', 0.0)):.4f} | "
            f"Net Inv: {k_shadow.get('net_yes_inventory', {})}"
        )

    k_fv = _read_json(data_dir / "kalshi_fv_shadow_state.json")
    if k_fv:
        st.subheader("Track B: Black-Scholes Fair-Value Quoter ($0 Risk, Live Spot -> Kalshi)")
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Spot Move", f"${float(k_fv.get('spot_end_usd', 0.0)):,.2f}")
        f2.metric("Net P&L (0c / 1.75%)", f"${float(k_fv.get('net_pnl_0c_maker_usd', 0.0)):+.4f} / ${float(k_fv.get('net_pnl_parabolic_maker_usd', 0.0)):+.4f}")
        f3.metric("Fills / Prod Trades", f"{int(k_fv.get('fills_count', 0))} / {int(k_fv.get('public_trades_processed', 0))}")
        fmk = k_fv.get("avg_markout_cents")
        f4.metric("Avg Markout", f"{float(fmk):+.2f}c" if fmk is not None else "n/a")
        st.caption(
            f"Brackets: {', '.join(k_fv.get('tickers', []))} | "
            f"Calibrated IV: {k_fv.get('calibrated_sigma_by_ticker', {})} | "
            f"Last FV vs Mid (c): {k_fv.get('last_fv_vs_mid_cents', {})}"
        )

    st.divider()
    with st.expander("10-Strategy Playbook & Concurrent Arena (Mission Gate Scorecard)", expanded=False):
        arena = _read_json(data_dir / "playbook_arena_latest.json")
        if arena:
            summary = arena.get("summary") or {}
            spy_s = summary.get("spy_bh") or {}
            core_s = summary.get("core_blend") or {}
            a1, a2, a3, a4 = st.columns(4)
            a1.metric(
                "SPY Buy-and-Hold",
                f"{float(spy_s.get('cagr_pct', 0.0)):+.2f}%",
                f"ExShp {float(spy_s.get('excess_sharpe', 0.0)):.2f}",
            )
            a2.metric(
                "Core Blend (Real ^IRX)",
                f"{float(core_s.get('cagr_pct', 0.0)):+.2f}%",
                f"ExShp {float(core_s.get('excess_sharpe', 0.0)):.2f}",
            )
            n_pass = len(summary.get("deploy_now_ids") or []) + len(summary.get("post_dma_hold_ids") or [])
            a3.metric(
                "Passing Strategies (A/B)",
                f"{n_pass} / {int(summary.get('total_strategies', len(arena.get('strategies') or [])))}",
                f"Lab: {len(summary.get('paper_lab_ids') or [])}",
            )
            best_tid = summary.get("best_tier_id") or "n/a"
            best_tshp = summary.get("best_tier_excess_sharpe")
            a4.metric(
                "Best Concurrent Tier",
                str(best_tid),
                f"ExShp {float(best_tshp):.2f}" if best_tshp is not None else "n/a",
            )
            st.caption(
                f"As of: {arena.get('as_of', '')} | Warmup: {int(arena.get('warmup_days', 200))}d | "
                f"Option Fee: ${float(arena.get('commission_per_leg_usd', 0.65)):.2f}/leg | "
                f"DEPLOY_NOW: {', '.join(summary.get('deploy_now_ids') or []) or 'none'}"
            )

            scorecard_items = [*(arena.get("benchmarks") or []), *(arena.get("strategies") or [])]
            if scorecard_items:
                st.caption("Mission Gate Ranked Scorecard (vs SPY Buy-and-Hold & Core Blend)")
                st.dataframe(
                    [
                        {
                            "ID": m.get("strategy_id"),
                            "Strategy": m.get("name"),
                            "Category": m.get("category"),
                            "Min Tier ($)": int(m.get("min_capital_tier_usd", 0)),
                            "CAGR (%)": float(m.get("cagr_pct", 0.0)),
                            "Ex Sharpe": float(m.get("excess_sharpe", 0.0)),
                            "Calmar": float(m.get("calmar_ratio", 0.0)),
                            "Max DD (%)": float(m.get("max_drawdown_pct", 0.0)),
                            "After-Tax (%)": float(m.get("after_tax_cagr_pct", 0.0)),
                            "Corr(Core)": float(m.get("corr_core_blend", 0.0)),
                            "ΔCAGR vs SPY": float(m.get("delta_cagr_vs_spy_pct", 0.0)),
                            "ΔShp vs Core": float(m.get("delta_sharpe_vs_core", 0.0)),
                            "Grade": m.get("grade"),
                            "Verdict": m.get("mission_verdict"),
                        }
                        for m in scorecard_items
                    ],
                    width="stretch",
                )

            tiers = arena.get("concurrent_tiers") or []
            if tiers:
                st.caption("Concurrent Multi-Strategy Capital-Tier Portfolios (Monthly Rebalanced, 10 bps RT)")
                st.dataframe(
                    [
                        {
                            "Tier": t.get("tier_id"),
                            "Capital ($)": float(t.get("starting_equity_usd", 0.0)),
                            "Account": t.get("account_type"),
                            "Sleeves": ", ".join(
                                f"{sid}:{w * 100:.0f}%"
                                for sid, w in (t.get("target_weights") or {}).items()
                            ),
                            "CAGR (%)": float((t.get("metrics") or {}).get("cagr_pct", 0.0)),
                            "Ex Sharpe": float((t.get("metrics") or {}).get("excess_sharpe", 0.0)),
                            "Max DD (%)": float((t.get("metrics") or {}).get("max_drawdown_pct", 0.0)),
                            "After-Tax (%)": float((t.get("metrics") or {}).get("after_tax_cagr_pct", 0.0)),
                            "ΔCAGR vs SPY": float((t.get("vs_spy") or {}).get("delta_cagr_pct", 0.0)),
                            "ΔShp vs Core": float((t.get("vs_core_blend") or {}).get("delta_sharpe", 0.0)),
                            "Grade": (t.get("metrics") or {}).get("grade"),
                            "Verdict": (t.get("metrics") or {}).get("mission_verdict"),
                        }
                        for t in tiers
                    ],
                    width="stretch",
                )

            corr_mat = arena.get("correlation_matrix") or {}
            if corr_mat:
                st.caption("Pairwise Post-Warmup Daily Return Correlation Matrix")
                st.dataframe(corr_mat, width="stretch")
        else:
            st.info("No Playbook Arena report yet. Run `bot playbook-arena` to generate `data/playbook_arena_latest.json`.")


def _render_graduation_tab(data_dir: Path, config: BotConfig, starting_equity: float = 2000.0) -> None:
    st.subheader("Graduation Gate & Emergency Kill Switch")
    stage1_data = _read_json(data_dir / "stage1_verified.json") or {}
    stage1_ok = bool(stage1_data.get("net_positive", False))

    grad_data = _read_json(data_dir / "paper_graduation.json")
    if grad_data is not None:
        paper_report = GraduationReport.model_validate(grad_data)
    else:
        empty_card = WeeklyScorecard(
            weeks=[],
            total_net_pnl=0.0,
            weekly_win_rate=0.0,
            worst_week_return_pct=0.0,
            gross_pnl=0.0,
            total_spread_cost=0.0,
            total_commission_cost=0.0,
        )
        paper_report = evaluate_paper_graduation(empty_card, trading_days_completed=0, violation_count=0)

    token_path = data_dir / "schwab_token.json"
    token_status: SchwabTokenStatus | None = None
    if token_path.exists():
        try:
            token_status = inspect_schwab_token(token_path)
        except Exception:
            token_status = None

    checklist = build_graduation_checklist(stage1_ok, paper_report, token_status)
    for item in checklist:
        icon = "✅" if item["passed"] else "⬜"
        st.markdown(f"{icon} **{item['stage']} — {item['item']}**: {item['detail']}")

    st.divider()
    st.error("Emergency Kill Switch: cancels all working orders/stops and flattens positions.")
    kill_col1, kill_col2, kill_col3 = st.columns(3)
    kill_target = kill_col1.selectbox(
        "Kill Switch Target",
        options=["auto", "paper", "live"],
        index=0,
        key="kill_target_select",
    )
    kill_account_hash = kill_col2.text_input(
        "Schwab Account Hash (optional)",
        value=os.environ.get("SCHWAB_ACCOUNT_HASH", ""),
        key="kill_account_hash",
    ).strip() or None
    kill_account_number = kill_col3.text_input(
        "Schwab Account Number (optional)",
        value=os.environ.get("SCHWAB_ACCOUNT_NUMBER", ""),
        key="kill_account_number",
    ).strip() or None
    if not _configured_ui_passcode():
        st.caption(
            "Security tip: set `SCHWAB_UI_PASSCODE` in `.env` (and optionally `SCHWAB_UI_REQUIRE_LOGIN=true`) "
            "before linking live Schwab OAuth tokens on a LAN-accessible dashboard."
        )
    confirm_kill = st.checkbox(
        "Confirm emergency kill-switch action (prevents accidental tap)",
        value=False,
        key="chk_confirm_kill_switch",
    )
    if st.button("TRIGGER EMERGENCY KILL SWITCH", type="primary", key="btn_kill_switch"):
        if not _is_operator_unlocked():
            st.error("Operator passcode required in sidebar before triggering the Emergency Kill Switch.")
        elif not confirm_kill:
            st.warning("Check the confirmation box above before triggering the Emergency Kill Switch.")
        else:
            try:
                resolved_target, res = execute_kill_switch(
                    data_dir=data_dir,
                    target=kill_target,
                    equity=float(starting_equity),
                    mode=config.mode,
                    account_hash=kill_account_hash,
                    account_number=kill_account_number,
                )
                if res.get("failed_symbols") or res.get("cancel_errors"):
                    st.error(f"{resolved_target.capitalize()} Kill Switch reported errors: {res}")
                else:
                    st.warning(f"{resolved_target.capitalize()} Kill Switch executed: {res}")
            except Exception as exc:
                st.error(f"Kill Switch failed: {exc}")

    kill_state = _read_json(data_dir / "kill_switch.json")
    paper_state = _read_json(data_dir / "paper_state.json")
    etf_paper_state = _read_json(data_dir / "etf_paper_state.json")
    if (
        (kill_state and kill_state.get("active") is True)
        or (paper_state and paper_state.get("halted") is True)
        or (etf_paper_state and etf_paper_state.get("halted") is True)
    ):
        st.warning("Kill Switch is currently ACTIVE. Clear/acknowledge below before resuming.")
        if st.button("Reset Kill Switch", key="btn_reset_kill_switch"):
            if not _is_operator_unlocked():
                st.error("Operator passcode required in sidebar before resetting the Kill Switch.")
            elif not confirm_kill:
                st.warning("Check the confirmation box above before resetting the Kill Switch.")
            else:
                clear_kill_switch(data_dir)
                st.success("Kill Switch / paper halt state cleared.")


def run_dashboard() -> None:
    """Render the 5-tab Streamlit explainer dashboard."""
    st.set_page_config(page_title="Schwab Quant Bot Lab", layout="wide")
    st.title("Schwab Quant Bot — Local Interactive Explainer Dashboard")

    if (
        "PYTEST_CURRENT_TEST" not in os.environ
        and os.environ.get("SCHWAB_BOT_DISABLE_DOTENV") != "1"
    ):
        load_dotenv_file(os.environ.get("SCHWAB_BOT_ENV_FILE", ".env"))

    data_dir = _data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    with st.sidebar:
        st.header("Runtime Mode")
        mode_val = st.selectbox(
            "Account Mode",
            options=[AccountMode.OPTION_A_CASH_T1.value, AccountMode.OPTION_B_HIGH_TURNOVER_1X.value],
            index=0,
            key="sidebar_mode",
        )
        default_eq = 26000.0 if mode_val == AccountMode.OPTION_B_HIGH_TURNOVER_1X.value else 2000.0
        starting_equity = float(
            st.number_input(
                "Starting Equity ($)",
                min_value=200.0,
                value=default_eq,
                step=500.0,
                key="sidebar_equity",
            )
        )
        config = BotConfig(mode=AccountMode(mode_val))
        if (
            config.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X
            and starting_equity < config.pdt_unlock_floor
        ):
            st.warning(
                f"Option B requires >= ${config.pdt_unlock_floor:,.0f} equity (PDT hard floor ${config.pdt_hard_floor:,.0f})."
            )
        st.caption(f"Data directory: `{data_dir}`")
        if _configured_ui_passcode():
            st.divider()
            st.subheader("Operator Auth")
            st.text_input(
                "Operator Passcode",
                type="password",
                key="ui_operator_passcode",
            )
            if _is_operator_unlocked():
                st.success("Operator unlocked")
            else:
                st.warning("Read-only locked (enter passcode for kill-switch / edits)")

    if (
        _configured_ui_passcode()
        and os.environ.get("SCHWAB_UI_REQUIRE_LOGIN", "").strip().lower() == "true"
        and not _is_operator_unlocked()
    ):
        st.warning("Dashboard is locked (`SCHWAB_UI_REQUIRE_LOGIN=true`). Enter Operator Passcode in the sidebar.")
        st.stop()

    tabs = st.tabs(list(TAB_TITLES))
    with tabs[0]:
        _render_scanner_tab(data_dir, config)
    with tabs[1]:
        _render_explorer_tab(data_dir, config, starting_equity=starting_equity)
    with tabs[2]:
        _render_tuner_tab(data_dir, config, starting_equity=starting_equity)
    with tabs[3]:
        _render_ops_tab(data_dir, config, starting_equity=starting_equity)
    with tabs[4]:
        _render_graduation_tab(data_dir, config, starting_equity=starting_equity)


if __name__ == "__main__":
    run_dashboard()
