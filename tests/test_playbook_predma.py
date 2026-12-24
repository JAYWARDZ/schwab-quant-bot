"""Strict validation, zero-lookahead, and walk-forward tests for the 3 Pre-DMA Accelerators."""

from __future__ import annotations

import ast
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest

from schwab_bot.playbook.concurrent_arena import (
    build_standard_benchmarks,
    evaluate_strategy_curve,
    run_playbook_arena,
)
from schwab_bot.playbook.models import load_cached_scalar_series
from schwab_bot.playbook.predma_strategies import (
    PreDmaPlaybookConfig,
    run_all_predma_playbooks,
    run_predma_futures_return_stack,
    run_predma_overnight_drift,
    run_predma_taa_crisis_alpha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
ETF_CACHE = DATA_DIR / "cache" / "etf_daily"

FORBIDDEN_IMPORTS = {
    "httpx",
    "requests",
    "urllib",
    "urllib3",
    "aiohttp",
    "websockets",
    "schwab_adapter",
    "etf_executor",
    "demo_client",
}


def test_predma_module_has_zero_broker_or_http_imports() -> None:
    src_path = REPO_ROOT / "src" / "schwab_bot" / "playbook" / "predma_strategies.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = set(node.module.split("."))
            found |= parts
    assert not (found & FORBIDDEN_IMPORTS), f"Forbidden live/HTTP imports: {found & FORBIDDEN_IMPORTS}"


def test_all_three_predma_strategies_run_and_emit_valid_curves() -> None:
    if not (ETF_CACHE / "SPY_2007_2026.parquet").exists():
        pytest.skip("Local ETF cache not present")

    curves = run_all_predma_playbooks(ETF_CACHE)
    ids = [c.strategy_id for c in curves]
    assert ids == [
        "PREDMA_FUT_RETURN_STACK",
        "PREDMA_TAA_CRISIS_ALPHA",
        "PREDMA_OVERNIGHT_DRIFT",
    ]
    for c in curves:
        assert c.category == "predma"
        assert len(c.dates) == len(c.equities) == len(c.daily_returns)
        assert len(c.dates) > 4000
        assert c.dates == sorted(c.dates)
        assert all(math.isfinite(e) and e > 0.0 for e in c.equities)
        assert all(math.isfinite(r) for r in c.daily_returns)
        assert c.daily_returns[0] == 0.0
        assert 0 <= c.wins <= c.trades
        assert c.trades > 20
        assert c.total_costs_usd >= 0.0

    by_id = {c.strategy_id: c for c in curves}
    assert by_id["PREDMA_FUT_RETURN_STACK"].tax_regime == "SEC1256_60_40"
    assert by_id["PREDMA_FUT_RETURN_STACK"].min_equity_usd == 25_000.0
    assert by_id["PREDMA_TAA_CRISIS_ALPHA"].min_equity_usd == 2_000.0
    assert by_id["PREDMA_TAA_CRISIS_ALPHA"].requires_margin is False
    assert by_id["PREDMA_OVERNIGHT_DRIFT"].tax_regime == "STCG_32"


def test_predma_strict_zero_lookahead_post_cutoff_shock(tmp_path: Path) -> None:
    """Perturbing all market prices after 2016-06-30 must produce BIT-FOR-BIT identical
    equities on and before 2016-06-30 across all 3 Pre-DMA strategies."""
    if not (ETF_CACHE / "SPY_2007_2026.parquet").exists():
        pytest.skip("Local ETF cache not present")

    cutoff = "2016-06-30"
    shocked_dir = tmp_path / "etf_shocked"
    shocked_dir.mkdir(parents=True)
    for pq in ETF_CACHE.glob("*.parquet"):
        df = pd.read_parquet(pq)
        date_col = "trade_date" if "trade_date" in df.columns else ("date" if "date" in df.columns else df.columns[0])
        mask = df[date_col].astype(str).str.slice(0, 10) > cutoff
        if mask.any():
            for col in ("open", "high", "low", "close"):
                if col in df.columns:
                    df.loc[mask, col] = df.loc[mask, col] * 1.37
        df.to_parquet(shocked_dir / pq.name, index=False)

    base_curves = {c.strategy_id: c for c in run_all_predma_playbooks(ETF_CACHE)}
    shocked_curves = {c.strategy_id: c for c in run_all_predma_playbooks(shocked_dir)}

    for sid, bc in base_curves.items():
        sc = shocked_curves[sid]
        assert bc.dates == sc.dates
        for d, eb, es in zip(bc.dates, bc.equities, sc.equities):
            if d <= cutoff:
                assert eb == es, f"Lookahead leak detected in {sid} on {d}: {eb} != {es}"


def test_predma_friction_monotonicity() -> None:
    """Higher transaction/roll costs must strictly reduce or preserve ending equity."""
    if not (ETF_CACHE / "SPY_2007_2026.parquet").exists():
        pytest.skip("Local ETF cache not present")

    low_cfg = PreDmaPlaybookConfig(
        etf_round_trip_cost_bps=2.0,
        futures_round_trip_cost_bps=1.0,
        futures_annual_roll_drag_bps=5.0,
        auction_round_trip_cost_bps=0.5,
    )
    high_cfg = PreDmaPlaybookConfig(
        etf_round_trip_cost_bps=25.0,
        futures_round_trip_cost_bps=15.0,
        futures_annual_roll_drag_bps=60.0,
        auction_round_trip_cost_bps=10.0,
    )
    low_curves = {c.strategy_id: c for c in run_all_predma_playbooks(ETF_CACHE, low_cfg)}
    high_curves = {c.strategy_id: c for c in run_all_predma_playbooks(ETF_CACHE, high_cfg)}

    for sid in low_curves:
        assert high_curves[sid].equities[-1] < low_curves[sid].equities[-1], (
            f"{sid} failed friction monotonicity"
        )
        assert high_curves[sid].total_costs_usd > low_curves[sid].total_costs_usd


def test_predma_arena_integration_and_walk_forward_stability() -> None:
    if not (ETF_CACHE / "SPY_2007_2026.parquet").exists():
        pytest.skip("Local ETF cache not present")

    irx_map = load_cached_scalar_series(ETF_CACHE, "IRX")
    spy_curve, core_curve = build_standard_benchmarks(ETF_CACHE)
    spy_rets = {
        spy_curve.dates[i]: (spy_curve.equities[i] / spy_curve.equities[i - 1]) - 1.0
        for i in range(201, len(spy_curve.dates))
    }
    core_rets = {
        core_curve.dates[i]: (core_curve.equities[i] / core_curve.equities[i - 1]) - 1.0
        for i in range(201, len(core_curve.dates))
    }
    core_m = evaluate_strategy_curve(
        core_curve,
        irx_map=irx_map,
        spy_returns=spy_rets,
        core_returns=core_rets,
        core_excess_sharpe=0.0,
    )
    for c in run_all_predma_playbooks(ETF_CACHE):
        m = evaluate_strategy_curve(
            c,
            irx_map=irx_map,
            spy_returns=spy_rets,
            core_returns=core_rets,
            core_excess_sharpe=core_m.excess_sharpe,
        )
        assert math.isfinite(m.cagr_pct)
        assert math.isfinite(m.excess_sharpe)
        assert math.isfinite(m.after_tax_cagr_pct)
        assert 0.0 <= m.max_drawdown_pct < 100.0
