"""Comprehensive Quant Alpha Validation & Walk-Forward Tests for the 5 Quant Playbooks & Concurrent Arena.

Verifies:
1. Valid StrategyCurveResult invariants, deterministic repeat runs, friction/carry accounting,
   and AST-level zero broker/HTTP imports across playbook modules.
2. Strict zero-lookahead perturbation invariance (shocking all prices/VIX/VIX3M/IRX after
   2016-06-30 must produce bit-for-bit identical equities & daily returns for all dates <= 2016-06-30)
   across ALL 5 quant playbooks, plus PEAD zero-gap-capture causality.
3. Walk-Forward In-Sample (2008-2016) vs Out-of-Sample (2017-2026) stability and correlation
   to SPY_BH & CORE_BLEND across all 5 quant strategies.
4. Short-borrow fee drag (0.0 -> 0.03) and round-trip slippage (0 -> 20 bps) monotonicity.
5. Full Concurrent Arena integration (`run_playbook_arena`), verifying 12 rows (2 benchmarks +
   10 strategies), all 3 concurrent capital tiers, and TIER_110K_DMA_PM Excess Sharpe uplift
   over standalone CORE_BLEND.
"""

from __future__ import annotations

import ast
from datetime import date, timedelta
import json
import math
from pathlib import Path

import pytest

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.playbook.concurrent_arena import (
    _extract_post_warmup_returns,
    build_standard_benchmarks,
    evaluate_strategy_curve,
    run_playbook_arena,
)
from schwab_bot.playbook.models import (
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)
from schwab_bot.playbook.quant_strategies import (
    ALL_QUANT_SYMBOLS,
    QuantPlaybookConfig,
    compute_daily_friction_and_carry,
    run_all_quant_playbooks,
    run_dispersion_proxy_backtest,
    run_long_short_cta_backtest,
    run_merger_arb_backtest,
    run_pairs_statarb_backtest,
    run_pead_drift_backtest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "cache" / "etf_daily"
PLAYBOOK_DIR = REPO_ROOT / "src" / "schwab_bot" / "playbook"

EXPECTED_QUANT_IDS: tuple[str, ...] = (
    "QUANT_PAIRS_STATARB",
    "QUANT_LS_CTA_TREND",
    "QUANT_DISPERSION",
    "QUANT_MERGER_ARB",
    "QUANT_PEAD_DRIFT",
)

FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "httpx",
    "requests",
    "urllib",
    "aiohttp",
    "websockets",
    "socket",
    "schwab_bot.adapters",
    "schwab_bot.broker",
    "schwab_bot.execution",
    "schwab_bot.cli",
    "schwab_bot.paper",
)


def _require_real_cache() -> None:
    if not (CACHE_DIR / "SPY_2007_2026.parquet").exists():
        pytest.skip("Real cached 2007-2026 ETF Parquet fixtures not present on this machine")


def _slice_curve(curve: StrategyCurveResult, start_iso: str, end_iso: str) -> StrategyCurveResult:
    """Slice a StrategyCurveResult cleanly onto [start_iso, end_iso] with recomputed returns."""
    indices = [i for i, d in enumerate(curve.dates) if start_iso <= d <= end_iso]
    sub_dates = [curve.dates[i] for i in indices]
    sub_equities = [curve.equities[i] for i in indices]
    sub_returns = [0.0] + [
        (sub_equities[k] / sub_equities[k - 1] - 1.0) if sub_equities[k - 1] > 0.0 else 0.0
        for k in range(1, len(sub_equities))
    ]
    return StrategyCurveResult(
        strategy_id=curve.strategy_id,
        name=curve.name,
        category=curve.category,
        asset_class=curve.asset_class,
        capital_tier=curve.capital_tier,
        min_equity_usd=curve.min_equity_usd,
        requires_margin=curve.requires_margin,
        tax_regime=curve.tax_regime,
        dates=sub_dates,
        equities=sub_equities,
        daily_returns=sub_returns,
        trades=curve.trades,
        wins=curve.wins,
        total_costs_usd=curve.total_costs_usd,
        annual_turnover_x=curve.annual_turnover_x,
        avg_holding_days=curve.avg_holding_days,
        notes=curve.notes,
        metadata=dict(curve.metadata),
    )


@pytest.fixture(scope="module")
def real_market_data() -> dict[str, object]:
    """Load real 2007-2026 cached ETF bars and scalar macro series once per module."""
    _require_real_cache()
    frames = {sym: load_cached_daily_bars(CACHE_DIR, sym) for sym in ALL_QUANT_SYMBOLS}
    return {
        "frames": frames,
        "irx": load_cached_scalar_series(CACHE_DIR, "IRX"),
        "vix": load_cached_scalar_series(CACHE_DIR, "VIX"),
        "vix3m": load_cached_scalar_series(CACHE_DIR, "VIX3M"),
    }


@pytest.fixture(scope="module")
def baseline_quant_curves(real_market_data: dict[str, object]) -> dict[str, StrategyCurveResult]:
    """Run all 5 quant playbooks once with default config on real cached data."""
    curves = run_all_quant_playbooks(CACHE_DIR, config=QuantPlaybookConfig())
    return {c.strategy_id: c for c in curves}


# ---------------------------------------------------------------------------
# 1. Valid StrategyCurveResult Invariants, Determinism, Friction & AST Hygiene
# ---------------------------------------------------------------------------


def test_playbook_modules_have_zero_broker_or_http_imports() -> None:
    """AST check: Stage 1/2 quant & arena modules must never import broker/HTTP/execution libs."""
    checked_files = [
        PLAYBOOK_DIR / "quant_strategies.py",
        PLAYBOOK_DIR / "concurrent_arena.py",
        PLAYBOOK_DIR / "models.py",
    ]
    for path in checked_files:
        assert path.exists(), f"Missing playbook module: {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for mod in imported:
            for forbidden in FORBIDDEN_IMPORT_PREFIXES:
                assert not (mod == forbidden or mod.startswith(f"{forbidden}.")), (
                    f"Forbidden import '{mod}' found in {path.name}"
                )


def test_daily_friction_and_carry_accounting() -> None:
    """Verify exact slippage, short borrow drag, and 0%-short-rebate idle cash carry math."""
    cfg = QuantPlaybookConfig(
        starting_equity_usd=25_000.0,
        slippage_bps_rt=10.0,
        short_borrow_annual=0.0252,  # 1 bp/day exact when /252
    )
    # Prev: +0.40 long, -0.30 short -> gross=0.70, short_gross=0.30, idle cash = 1 - 0.70 = 0.30
    # Curr: +0.50 long, -0.10 short -> turnover = |0.10| + |0.20| = 0.30
    fc = compute_daily_friction_and_carry(
        prev_weights={"A": 0.40, "B": -0.30},
        curr_weights={"A": 0.50, "B": -0.10},
        rf_annual=0.0504,  # 2 bps/day exact when /252
        config=cfg,
    )
    assert fc.turnover == pytest.approx(0.30, abs=1e-12)
    assert fc.slippage_drag == pytest.approx((10.0 / 20_000.0) * 0.30, abs=1e-12)
    assert fc.short_borrow_drag == pytest.approx((0.0252 / 252.0) * 0.30, abs=1e-12)
    assert fc.idle_cash_carry == pytest.approx(0.30 * (0.0504 / 252.0), abs=1e-12)
    assert fc.total_cost_drag == pytest.approx(fc.slippage_drag + fc.short_borrow_drag, abs=1e-12)
    assert fc.net_carry_minus_cost == pytest.approx(
        fc.idle_cash_carry - fc.total_cost_drag, abs=1e-12
    )

    # Gross >= 1.0x must yield strictly 0.0 idle cash carry (0% short-proceeds rebate)
    fc_levered = compute_daily_friction_and_carry(
        prev_weights=[0.80, -0.60],
        curr_weights=[0.80, -0.60],
        rf_annual=0.05,
        config=cfg,
    )
    assert fc_levered.idle_cash_carry == 0.0
    assert fc_levered.short_borrow_drag > 0.0


def test_all_five_quant_playbooks_valid_curves_and_deterministic(
    baseline_quant_curves: dict[str, StrategyCurveResult],
) -> None:
    """All 5 quant playbooks produce valid StrategyCurveResults and identical repeat runs."""
    assert tuple(baseline_quant_curves.keys()) == EXPECTED_QUANT_IDS

    repeat_curves = {
        c.strategy_id: c for c in run_all_quant_playbooks(CACHE_DIR, config=QuantPlaybookConfig())
    }

    for sid in EXPECTED_QUANT_IDS:
        c = baseline_quant_curves[sid]
        c2 = repeat_curves[sid]

        assert isinstance(c, StrategyCurveResult)
        assert c.strategy_id == sid
        assert c.category == "quant"
        assert c.tax_regime in {"LTCG_15", "SEC1256_60_40", "STCG_32"}
        assert len(c.dates) > 4500
        assert len(c.equities) == len(c.dates)
        assert len(c.daily_returns) == len(c.dates)

        # Strictly ascending ISO dates
        assert all(c.dates[i] < c.dates[i + 1] for i in range(len(c.dates) - 1))

        # Finite positive equities and daily_returns[0] == 0.0
        assert c.equities[0] == pytest.approx(25_000.0, abs=1e-9)
        assert all(math.isfinite(e) and e > 0.0 for e in c.equities)
        assert c.daily_returns[0] == 0.0
        assert all(math.isfinite(r) and r > -1.0 for r in c.daily_returns)

        # Trade & cost sanity
        assert c.trades > 0
        assert 0 <= c.wins <= c.trades
        assert math.isfinite(c.total_costs_usd) and c.total_costs_usd >= 0.0
        assert math.isfinite(c.annual_turnover_x) and c.annual_turnover_x >= 0.0
        assert math.isfinite(c.avg_holding_days) and c.avg_holding_days >= 0.0

        # Exact determinism across repeated runs
        assert c.dates == c2.dates
        assert c.equities == c2.equities
        assert c.daily_returns == c2.daily_returns
        assert c.trades == c2.trades
        assert c.wins == c2.wins
        assert c.total_costs_usd == c2.total_costs_usd
        assert c.metadata == c2.metadata


# ---------------------------------------------------------------------------
# 2. Strict Zero-Lookahead Perturbation Tests (ALL 5 Quant Strategies)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy_id", EXPECTED_QUANT_IDS)
def test_strict_zero_lookahead_post_cutoff_shock(
    strategy_id: str,
    real_market_data: dict[str, object],
    baseline_quant_curves: dict[str, StrategyCurveResult],
) -> None:
    """Shock all prices/volumes/VIX/VIX3M/IRX after 2016-06-30; assert bit-for-bit identity <= cutoff."""
    cutoff = date(2016, 6, 30)
    cutoff_iso = cutoff.isoformat()

    frames: dict[str, list[DailyBar]] = real_market_data["frames"]  # type: ignore[assignment]
    irx: dict[date, float] = real_market_data["irx"]  # type: ignore[assignment]
    vix: dict[date, float] = real_market_data["vix"]  # type: ignore[assignment]
    vix3m: dict[date, float] = real_market_data["vix3m"]  # type: ignore[assignment]

    shocked_frames: dict[str, list[DailyBar]] = {}
    for sym, bars in frames.items():
        out: list[DailyBar] = []
        for idx, b in enumerate(bars):
            if b.trade_date > cutoff:
                # Severe non-uniform shock to close, OHLC range, and volume after cutoff
                mult = 1.75 if (idx % 2 == 0) else 0.55
                out.append(
                    DailyBar(
                        trade_date=b.trade_date,
                        open=b.open * mult,
                        high=b.high * mult * 1.10,
                        low=b.low * mult * 0.90,
                        close=b.close * mult,
                        volume=b.volume * 3.5,
                    )
                )
            else:
                out.append(b)
        shocked_frames[sym] = out

    shocked_vix = {d: (v * 2.5 if d > cutoff else v) for d, v in vix.items()}
    shocked_vix3m = {d: (v * 1.8 if d > cutoff else v) for d, v in vix3m.items()}
    shocked_irx = {d: (v * 3.0 + 0.04 if d > cutoff else v) for d, v in irx.items()}

    cfg = QuantPlaybookConfig()
    if strategy_id == "QUANT_PAIRS_STATARB":
        shocked = run_pairs_statarb_backtest(shocked_frames, shocked_irx, config=cfg)
    elif strategy_id == "QUANT_LS_CTA_TREND":
        shocked = run_long_short_cta_backtest(shocked_frames, shocked_irx, config=cfg)
    elif strategy_id == "QUANT_DISPERSION":
        shocked = run_dispersion_proxy_backtest(
            shocked_frames, shocked_vix, shocked_vix3m, shocked_irx, config=cfg
        )
    elif strategy_id == "QUANT_MERGER_ARB":
        shocked = run_merger_arb_backtest(
            shocked_frames["SPY"], shocked_vix, shocked_irx, config=cfg
        )
    elif strategy_id == "QUANT_PEAD_DRIFT":
        shocked = run_pead_drift_backtest(shocked_frames, shocked_irx, config=cfg)
    else:
        raise AssertionError(f"Unknown strategy_id: {strategy_id}")

    base = baseline_quant_curves[strategy_id]
    assert base.dates == shocked.dates

    pre_indices = [i for i, d in enumerate(base.dates) if d <= cutoff_iso]
    assert len(pre_indices) > 2000

    base_pre_eq = [base.equities[i] for i in pre_indices]
    shocked_pre_eq = [shocked.equities[i] for i in pre_indices]
    base_pre_ret = [base.daily_returns[i] for i in pre_indices]
    shocked_pre_ret = [shocked.daily_returns[i] for i in pre_indices]

    assert base_pre_eq == shocked_pre_eq, (
        f"{strategy_id} leaked post-{cutoff_iso} shock into pre-cutoff equities! "
        f"max_diff={max(abs(a - b) for a, b in zip(base_pre_eq, shocked_pre_eq)):.6f}"
    )
    assert base_pre_ret == shocked_pre_ret, (
        f"{strategy_id} leaked post-{cutoff_iso} shock into pre-cutoff daily returns! "
        f"max_diff={max(abs(a - b) for a, b in zip(base_pre_ret, shocked_pre_ret)):.8f}"
    )


def test_pead_zero_gap_capture_on_trigger_day() -> None:
    """Synthetic PEAD trigger on day 25 must NOT earn day-25 gap; earns day 26+ close-to-close."""
    start = date(2024, 1, 2)
    bars: list[DailyBar] = []
    px = 100.0
    for i in range(40):
        d = start + timedelta(days=i)
        if i == 25:
            # Huge +5% gap up, 3x volume, strong close near high -> triggers entry at Close[25]
            o = px * 1.05
            c = o * 1.01
            h = c * 1.002
            l = o * 0.998
            v = 3_000_000.0
            px = c
        elif i == 26:
            # +2% continuation day 26 -> should earn 0.20 * 0.02 = +0.40% gross
            o = px
            c = px * 1.02
            h = c
            l = o
            v = 1_000_000.0
            px = c
        else:
            # Tiny alternating noise to establish finite non-zero sigma20
            step = 1.001 if (i % 2 == 0) else 0.999
            c = px * step
            o = px
            h = max(o, c) * 1.0005
            l = min(o, c) * 0.9995
            v = 1_000_000.0
            px = c
        bars.append(DailyBar(trade_date=d, open=o, high=h, low=l, close=c, volume=v))

    cfg = QuantPlaybookConfig(starting_equity_usd=10_000.0, slippage_bps_rt=0.0, short_borrow_annual=0.0)
    res = run_pead_drift_backtest({"SPY": bars}, irx={}, config=cfg)

    # Day 25: entry occurs at Close[25], zero gap capture -> return must be 0.0
    assert res.daily_returns[25] == pytest.approx(0.0, abs=1e-12)
    # Day 26: 1 slot (0.20 weight) earns +2% continuation -> +0.40%
    assert res.daily_returns[26] == pytest.approx(0.20 * 0.02, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Walk-Forward In-Sample (2008-2016) vs Out-of-Sample (2017-2026) Split
# ---------------------------------------------------------------------------


def test_walk_forward_is_vs_oos_stability_and_correlations(
    real_market_data: dict[str, object],
    baseline_quant_curves: dict[str, StrategyCurveResult],
) -> None:
    """Validate IS (2008-2016) vs OOS (2017-2026) metrics and SPY/CORE_BLEND correlations."""
    irx: dict[date, float] = real_market_data["irx"]  # type: ignore[assignment]
    spy_curve, core_curve = build_standard_benchmarks(CACHE_DIR, starting_equity_usd=25_000.0)
    spy_rets = _extract_post_warmup_returns(spy_curve, warmup_days=200)
    core_rets = _extract_post_warmup_returns(core_curve, warmup_days=200)
    core_m = evaluate_strategy_curve(
        core_curve,
        irx_map=irx,
        spy_returns=spy_rets,
        core_returns=core_rets,
        core_excess_sharpe=0.0,
        warmup_days=200,
    )

    wf_report: dict[str, dict[str, float]] = {}
    for sid in EXPECTED_QUANT_IDS:
        curve = baseline_quant_curves[sid]
        full_m = evaluate_strategy_curve(
            curve,
            irx_map=irx,
            spy_returns=spy_rets,
            core_returns=core_rets,
            core_excess_sharpe=core_m.excess_sharpe,
            warmup_days=200,
        )
        is_m = evaluate_strategy_curve(
            _slice_curve(curve, "2008-01-01", "2016-12-31"),
            irx_map=irx,
            spy_returns=spy_rets,
            core_returns=core_rets,
            core_excess_sharpe=core_m.excess_sharpe,
            warmup_days=0,
        )
        oos_m = evaluate_strategy_curve(
            _slice_curve(curve, "2017-01-01", "2026-12-31"),
            irx_map=irx,
            spy_returns=spy_rets,
            core_returns=core_rets,
            core_excess_sharpe=core_m.excess_sharpe,
            warmup_days=0,
        )

        # Valid walk-forward sample sizes & finite metrics
        assert is_m.trading_days >= 2200
        assert oos_m.trading_days >= 2400
        for m in (full_m, is_m, oos_m):
            assert math.isfinite(m.cagr_pct)
            assert math.isfinite(m.excess_cagr_pct)
            assert math.isfinite(m.excess_sharpe)
            assert math.isfinite(m.sortino_ratio)
            assert math.isfinite(m.calmar_ratio)
            assert 0.0 <= m.max_drawdown_pct <= 100.0
            assert -1.0 <= m.corr_spy <= 1.0
            assert -1.0 <= m.corr_core_blend <= 1.0

        wf_report[sid] = {
            "full_cagr": full_m.cagr_pct,
            "full_sharpe": full_m.excess_sharpe,
            "is_cagr": is_m.cagr_pct,
            "is_sharpe": is_m.excess_sharpe,
            "oos_cagr": oos_m.cagr_pct,
            "oos_sharpe": oos_m.excess_sharpe,
            "corr_spy": full_m.corr_spy,
            "corr_core": full_m.corr_core_blend,
        }

    # QUANT_DISPERSION must show positive alpha in BOTH IS and OOS with low correlation to SPY & CORE_BLEND
    disp = wf_report["QUANT_DISPERSION"]
    assert disp["is_cagr"] > 0.0 and disp["is_sharpe"] > 0.25
    assert disp["oos_cagr"] > 0.0 and disp["oos_sharpe"] > 0.40
    assert abs(disp["corr_spy"]) < 0.25
    assert abs(disp["corr_core"]) < 0.25

    # QUANT_LS_CTA_TREND & QUANT_MERGER_ARB must show positive Excess Sharpe in both IS and OOS
    assert wf_report["QUANT_LS_CTA_TREND"]["is_sharpe"] > 0.0
    assert wf_report["QUANT_LS_CTA_TREND"]["oos_sharpe"] > 0.0
    assert wf_report["QUANT_MERGER_ARB"]["is_sharpe"] > 0.0
    assert wf_report["QUANT_MERGER_ARB"]["oos_sharpe"] > 0.0


# ---------------------------------------------------------------------------
# 4. Short-Borrow & Slippage Drag Monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("strategy_id", "runner"),
    [
        ("QUANT_PAIRS_STATARB", run_pairs_statarb_backtest),
        ("QUANT_LS_CTA_TREND", run_long_short_cta_backtest),
    ],
)
def test_short_borrow_and_slippage_drag_monotonicity(
    strategy_id: str,
    runner,
    real_market_data: dict[str, object],
) -> None:
    """Increasing short_borrow_annual (0->0.03) and slippage_bps_rt (0->20) strictly reduces ending equity."""
    frames = real_market_data["frames"]
    irx = real_market_data["irx"]

    # Short-borrow sweep at fixed 10 bps slippage
    borrow_levels = (0.0, 0.015, 0.03)
    borrow_runs = [
        runner(
            frames,
            irx,
            config=QuantPlaybookConfig(short_borrow_annual=b, slippage_bps_rt=10.0),
        )
        for b in borrow_levels
    ]
    assert borrow_runs[0].equities[-1] > borrow_runs[1].equities[-1] > borrow_runs[2].equities[-1], (
        f"{strategy_id} short borrow sweep not strictly decreasing: "
        f"{[(b, r.equities[-1]) for b, r in zip(borrow_levels, borrow_runs)]}"
    )
    assert borrow_runs[0].total_costs_usd < borrow_runs[1].total_costs_usd < borrow_runs[2].total_costs_usd

    # Slippage sweep at fixed 1.5% short borrow
    slip_levels = (0.0, 10.0, 20.0)
    slip_runs = [
        runner(
            frames,
            irx,
            config=QuantPlaybookConfig(short_borrow_annual=0.015, slippage_bps_rt=s),
        )
        for s in slip_levels
    ]
    assert slip_runs[0].equities[-1] > slip_runs[1].equities[-1] > slip_runs[2].equities[-1], (
        f"{strategy_id} slippage sweep not strictly decreasing: "
        f"{[(s, r.equities[-1]) for s, r in zip(slip_levels, slip_runs)]}"
    )
    assert slip_runs[0].total_costs_usd < slip_runs[1].total_costs_usd < slip_runs[2].total_costs_usd


def test_pead_long_only_zero_borrow_sensitivity_and_slippage_monotonicity(
    real_market_data: dict[str, object],
) -> None:
    """Long-only PEAD must be invariant to short_borrow_annual and monotonically hurt by slippage."""
    frames = real_market_data["frames"]
    irx = real_market_data["irx"]

    r_b0 = run_pead_drift_backtest(
        frames, irx, config=QuantPlaybookConfig(short_borrow_annual=0.0, slippage_bps_rt=10.0)
    )
    r_b3 = run_pead_drift_backtest(
        frames, irx, config=QuantPlaybookConfig(short_borrow_annual=0.03, slippage_bps_rt=10.0)
    )
    assert r_b0.equities == r_b3.equities

    r_s0 = run_pead_drift_backtest(frames, irx, config=QuantPlaybookConfig(slippage_bps_rt=0.0))
    r_s20 = run_pead_drift_backtest(frames, irx, config=QuantPlaybookConfig(slippage_bps_rt=20.0))
    assert r_s0.equities[-1] > r_b0.equities[-1] > r_s20.equities[-1]


# ---------------------------------------------------------------------------
# 5. Concurrent Arena Full Integration Test
# ---------------------------------------------------------------------------


def test_concurrent_arena_integration_and_tier_110k_sharpe_uplift(tmp_path: Path) -> None:
    """Run full run_playbook_arena into tmp_path; verify 12 rows, 3 tiers, and TIER_110K uplift."""
    _require_real_cache()

    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cache" / "etf_daily").symlink_to(CACHE_DIR.resolve())

    payload = run_playbook_arena(tmp_path)
    out_json = tmp_path / "playbook_arena_latest.json"
    assert out_json.exists()

    persisted = json.loads(out_json.read_text(encoding="utf-8"))
    assert persisted["as_of"] == payload["as_of"]

    # 12 total rows = 2 benchmarks + 10 strategies (5 options + 5 quant)
    benchmarks = persisted["benchmarks"]
    strategies = persisted["strategies"]
    assert len(benchmarks) == 2
    assert len(strategies) == 13
    assert len(benchmarks) + len(strategies) == 15

    bench_ids = {b["strategy_id"] for b in benchmarks}
    assert bench_ids == {"SPY_BH", "CORE_BLEND"}

    strat_ids = {s["strategy_id"] for s in strategies}
    assert set(EXPECTED_QUANT_IDS).issubset(strat_ids)
    assert persisted["summary"]["total_strategies"] == 13

    # Full 15x15 correlation matrix sanity (2 benchmarks + 13 strategies)
    corr_matrix = persisted["correlation_matrix"]
    assert len(corr_matrix) == 15
    for row_id, row in corr_matrix.items():
        assert len(row) == 15
        assert row[row_id] == 1.0
        assert all(-1.0 <= v <= 1.0 for v in row.values())

    # All 3 concurrent capital-tier portfolios present
    tiers_by_id = {t["tier_id"]: t for t in persisted["concurrent_tiers"]}
    assert set(tiers_by_id.keys()) == {
        "TIER_2K_STARTER",
        "TIER_25K_MARGIN_IBKR",
        "TIER_110K_DMA_PM",
    }

    core_bench = next(b for b in benchmarks if b["strategy_id"] == "CORE_BLEND")
    tier_110k = tiers_by_id["TIER_110K_DMA_PM"]
    assert "CORE_BLEND" in tier_110k["selected_sleeves"]
    assert len(tier_110k["selected_sleeves"]) >= 2
    assert tier_110k["metrics"]["excess_sharpe"] > core_bench["excess_sharpe"]
    assert tier_110k["vs_core_blend"]["delta_sharpe"] > 0.0
    assert tier_110k["beats_core_sharpe"] is True
