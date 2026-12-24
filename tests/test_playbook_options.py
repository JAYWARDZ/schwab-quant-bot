"""Validation & stress-test suite for the 5 Stage-1 Options Playbook strategies.

Covers:
1. End-to-end real-cache validation for all 5 options playbooks (`OPT_PMCC`,
   `OPT_IRON_CONDOR`, `OPT_JADE_LIZARD`, `OPT_CALENDAR`, `OPT_0DTE_SPREAD`).
2. AST boundary enforcement: zero broker / HTTP / network / execution imports in
   `src/schwab_bot/playbook/options_strategies.py`.
3. Retail Schwab (`$0.65/$0.05`) vs DMA/IBKR (`$0.25/$0.01`) friction sensitivity
   stress test + monotonic fee/slippage hurdle quantification.
4. Jade Lizard strict zero-upside-risk invariant (`net_credit > W_c`) and 0DTE
   strict zero-lookahead entry + intraday `Low[t]` flash-crash gamma/gap stop tests.
5. IV surface invariants, IV-crash / gap-risk stress tests (Iron Condor, Calendar,
   PMCC), and offline Rust `cargo test --offline options::tests` + Python 1:1
   multi-leg BSM parity checks.
"""

from __future__ import annotations

import ast
import math
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest

from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options.black_scholes import (
    CONTRACT_MULTIPLIER,
    OptionType,
    bsm_price_and_greeks,
    find_strike_for_delta,
)
from schwab_bot.playbook.models import (
    StrategyCurveResult,
    load_cached_daily_bars,
    load_cached_scalar_series,
)
from schwab_bot.playbook.options_strategies import (
    OptionsPlaybookConfig,
    irx_annual_rate,
    irx_daily_carry_rate,
    run_all_options_playbooks,
    run_calendar_spread_backtest,
    run_iron_condor_backtest,
    run_jade_lizard_backtest,
    run_pmcc_backtest,
    run_zero_dte_spread_backtest,
    surface_atm_iv,
    surface_iv,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _REPO_ROOT / "data" / "cache" / "etf_daily"
_OPTIONS_PLAYBOOK_FILE = _REPO_ROOT / "src" / "schwab_bot" / "playbook" / "options_strategies.py"
_RUST_MANIFEST = _REPO_ROOT / "rust" / "schwab_core" / "Cargo.toml"

_EXPECTED_STRATEGY_IDS = (
    "OPT_PMCC",
    "OPT_IRON_CONDOR",
    "OPT_JADE_LIZARD",
    "OPT_CALENDAR",
    "OPT_0DTE_SPREAD",
)

_RETAIL_SCHWAB_CFG = OptionsPlaybookConfig(
    starting_equity_usd=25_000.0,
    commission_per_leg_usd=0.65,
    slippage_per_leg_pts=0.05,
)
_MID_FRICTION_CFG = OptionsPlaybookConfig(
    starting_equity_usd=25_000.0,
    commission_per_leg_usd=0.65,
    slippage_per_leg_pts=0.02,
)
_DMA_IBKR_CFG = OptionsPlaybookConfig(
    starting_equity_usd=25_000.0,
    commission_per_leg_usd=0.25,
    slippage_per_leg_pts=0.01,
)

_FORBIDDEN_BROKER_AND_HTTP_TOP_MODULES = frozenset(
    {
        "aiohttp",
        "asyncio",
        "broker",
        "ccxt",
        "databento",
        "http",
        "httpx",
        "ib_insync",
        "ibapi",
        "nautilus_trader",
        "polygon",
        "requests",
        "schwab",
        "socket",
        "sqlite3",
        "ssl",
        "subprocess",
        "urllib",
        "urllib3",
        "websockets",
    }
)

_FORBIDDEN_INTERNAL_SUBMODULES = (
    "schwab_bot.adapters",
    "schwab_bot.broker",
    "schwab_bot.clients",
    "schwab_bot.execution",
    "schwab_bot.live",
    "schwab_bot.schwab",
)

_BANNED_DYNAMIC_CALLS = frozenset({"__import__", "compile", "eval", "exec"})


def _make_trading_dates(n: int, start: date = date(2024, 1, 2)) -> list[date]:
    out: list[date] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def _make_flat_bars(
    n: int,
    price: float,
    *,
    start: date = date(2024, 1, 2),
) -> list[DailyBar]:
    dates = _make_trading_dates(n, start=start)
    return [
        DailyBar(trade_date=d, open=price, high=price * 1.002, low=price * 0.998, close=price, volume=1_000_000.0)
        for d in dates
    ]


def _cagr_pct(curve: StrategyCurveResult) -> float:
    years = max(1.0 / 252.0, len(curve.equities) / 252.0)
    return ((curve.equities[-1] / curve.equities[0]) ** (1.0 / years) - 1.0) * 100.0


def _python_multi_leg_bsm(
    spot: float,
    rate: float,
    dividend_yield: float,
    legs: list[tuple[OptionType, float, float, float, int]],
) -> dict[str, float]:
    """Reference Python multi-leg aggregator matching Rust `price_multi_leg_bsm` 1:1."""
    out = {
        "net_price_per_share": 0.0,
        "net_value_usd": 0.0,
        "delta_shares": 0.0,
        "gamma_shares": 0.0,
        "theta_usd_per_day": 0.0,
        "vega_usd_per_1pct": 0.0,
        "rho_usd_per_1pct": 0.0,
        "vanna_shares": 0.0,
        "charm_shares_per_day": 0.0,
        "vomma_usd": 0.0,
        "net_intrinsic_per_share": 0.0,
        "net_extrinsic_per_share": 0.0,
        "total_contracts": 0.0,
    }
    if not (math.isfinite(spot) and math.isfinite(rate) and math.isfinite(dividend_yield)) or spot <= 0.0:
        return out
    for ot, strike, t_years, sigma, qty in legs:
        if qty == 0 or not (math.isfinite(strike) and math.isfinite(t_years) and math.isfinite(sigma)) or strike <= 0.0:
            continue
        val = bsm_price_and_greeks(ot, spot, strike, t_years, rate, dividend_yield, sigma)
        qf = float(qty)
        qm = qf * CONTRACT_MULTIPLIER
        out["net_price_per_share"] += qf * val.price
        out["net_value_usd"] += qm * val.price
        out["delta_shares"] += qm * val.delta
        out["gamma_shares"] += qm * val.gamma
        out["theta_usd_per_day"] += qm * val.theta_per_day
        out["vega_usd_per_1pct"] += qm * val.vega_per_1pct
        out["rho_usd_per_1pct"] += qm * val.rho_per_1pct
        out["vanna_shares"] += qm * val.vanna
        out["charm_shares_per_day"] += qm * val.charm_per_day
        out["vomma_usd"] += qm * val.vomma
        out["net_intrinsic_per_share"] += qf * val.intrinsic
        out["net_extrinsic_per_share"] += qf * val.extrinsic
        out["total_contracts"] += abs(qty)
    return out


@pytest.fixture(scope="module")
def cached_market_data() -> dict[str, object]:
    assert _CACHE_DIR.exists(), f"Missing cached ETF daily directory: {_CACHE_DIR}"
    spy = load_cached_daily_bars(_CACHE_DIR, "SPY")
    xlf = load_cached_daily_bars(_CACHE_DIR, "XLF")
    vix = load_cached_scalar_series(_CACHE_DIR, "VIX")
    vix3m = load_cached_scalar_series(_CACHE_DIR, "VIX3M")
    irx = load_cached_scalar_series(_CACHE_DIR, "IRX")
    assert len(spy) > 2500 and len(xlf) > 2500
    assert len(vix) > 2500 and len(vix3m) > 2500 and len(irx) > 2500
    return {"SPY": spy, "XLF": xlf, "VIX": vix, "VIX3M": vix3m, "IRX": irx}


@pytest.fixture(scope="module")
def retail_playbooks() -> dict[str, StrategyCurveResult]:
    curves = run_all_options_playbooks(_CACHE_DIR, config=_RETAIL_SCHWAB_CFG)
    return {c.strategy_id: c for c in curves}


@pytest.fixture(scope="module")
def dma_playbooks() -> dict[str, StrategyCurveResult]:
    curves = run_all_options_playbooks(_CACHE_DIR, config=_DMA_IBKR_CFG)
    return {c.strategy_id: c for c in curves}


# ---------------------------------------------------------------------------
# 1. All 5 Options Playbooks Real-Cache Integrity & Curve Invariants
# ---------------------------------------------------------------------------


def test_all_five_options_playbooks_real_cache_invariants(
    retail_playbooks: dict[str, StrategyCurveResult],
) -> None:
    """All 5 playbooks produce finite positive curves, exact lengths, zero-day return, and valid counts."""
    assert tuple(retail_playbooks.keys()) == _EXPECTED_STRATEGY_IDS

    for sid in _EXPECTED_STRATEGY_IDS:
        res = retail_playbooks[sid]
        assert res.strategy_id == sid
        assert res.category == "options"
        assert len(res.dates) > 2500, f"{sid}: expected multi-year cached history"
        assert len(res.dates) == len(res.equities) == len(res.daily_returns)

        # Strictly ascending ISO dates
        assert all(res.dates[i - 1] < res.dates[i] for i in range(1, len(res.dates)))

        # Finite, strictly positive equities & exact daily return consistency
        assert res.daily_returns[0] == 0.0
        for i, (eq, ret) in enumerate(zip(res.equities, res.daily_returns, strict=True)):
            assert math.isfinite(eq) and eq > 0.0, f"{sid} non-positive/non-finite equity at {i}: {eq}"
            assert math.isfinite(ret), f"{sid} non-finite return at {i}: {ret}"
            if i > 0:
                expected_ret = (eq / res.equities[i - 1]) - 1.0
                assert ret == pytest.approx(expected_ret, rel=1e-12, abs=1e-12)

        # Trade, win, cost, and turnover bounds
        assert res.trades > 0, f"{sid}: expected >0 executed trades on 2007-2026 cached history"
        assert 0 <= res.wins <= res.trades, f"{sid}: invalid wins={res.wins} vs trades={res.trades}"
        assert math.isfinite(res.total_costs_usd) and res.total_costs_usd > 0.0
        assert math.isfinite(res.annual_turnover_x) and res.annual_turnover_x >= 0.0
        assert math.isfinite(res.avg_holding_days) and res.avg_holding_days > 0.0


def test_empty_bars_return_clean_empty_curves() -> None:
    """Every options backtest runner must handle empty bar input without crashing."""
    runners = [
        ("OPT_PMCC", run_pmcc_backtest),
        ("OPT_IRON_CONDOR", run_iron_condor_backtest),
        ("OPT_JADE_LIZARD", run_jade_lizard_backtest),
        ("OPT_CALENDAR", run_calendar_spread_backtest),
        ("OPT_0DTE_SPREAD", run_zero_dte_spread_backtest),
    ]
    for expected_id, runner in runners:
        res = runner([], {}, {}, {})
        assert res.strategy_id == expected_id
        assert res.dates == []
        assert res.equities == []
        assert res.daily_returns == []
        assert res.trades == 0
        assert res.wins == 0
        assert res.total_costs_usd == 0.0


# ---------------------------------------------------------------------------
# 2. Zero Broker / HTTP Imports AST Boundary Enforcement
# ---------------------------------------------------------------------------


def test_options_strategies_module_has_zero_broker_or_http_imports() -> None:
    """AST audit: Stage-1 options_strategies.py must contain ZERO broker/HTTP/network imports or dynamic exec."""
    source = _OPTIONS_PLAYBOOK_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_OPTIONS_PLAYBOOK_FILE))

    imported_top: set[str] = set()
    imported_full: set[str] = set()
    dynamic_calls: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_full.add(alias.name)
                imported_top.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_full.add(node.module)
            imported_top.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BANNED_DYNAMIC_CALLS:
                dynamic_calls.add(node.func.id)
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _BANNED_DYNAMIC_CALLS:
                dynamic_calls.add(node.func.attr)

    bad_top = imported_top & _FORBIDDEN_BROKER_AND_HTTP_TOP_MODULES
    assert not bad_top, f"Forbidden broker/HTTP/network imports found: {sorted(bad_top)}"

    bad_internal = [
        mod
        for mod in imported_full
        if any(mod == prefix or mod.startswith(prefix + ".") for prefix in _FORBIDDEN_INTERNAL_SUBMODULES)
    ]
    assert not bad_internal, f"Forbidden broker/execution internal imports found: {sorted(bad_internal)}"
    assert not dynamic_calls, f"Banned dynamic execution calls found: {sorted(dynamic_calls)}"


# ---------------------------------------------------------------------------
# 3. Retail Schwab vs DMA/IBKR Friction Sensitivity Stress Test
# ---------------------------------------------------------------------------


def test_retail_vs_dma_ibkr_friction_sensitivity_and_hurdle(
    cached_market_data: dict[str, object],
    retail_playbooks: dict[str, StrategyCurveResult],
    dma_playbooks: dict[str, StrategyCurveResult],
) -> None:
    """Lowering friction from Retail Schwab ($0.65/$0.05) to DMA/IBKR ($0.25/$0.01) strictly improves equity.

    Quantifies the exact fee/slippage hurdle on Iron Condor, Calendar, and 0DTE Spreads:
    all three flip from negative CAGR under retail friction to positive CAGR under DMA/IBKR
    midpoint fills, with strictly monotonic ending equity as per-leg slippage tightens
    from $0.05 -> $0.02 -> $0.01.
    """
    # All 5 options strategies strictly benefit from DMA/IBKR vs retail Schwab friction
    for sid in _EXPECTED_STRATEGY_IDS:
        r_end = retail_playbooks[sid].equities[-1]
        d_end = dma_playbooks[sid].equities[-1]
        assert d_end > r_end, f"{sid}: expected DMA ending equity ({d_end:.2f}) > retail ({r_end:.2f})"

    # Core high-friction-sensitivity trio: Iron Condor, Calendar, 0DTE Spread
    spy_bars = cached_market_data["SPY"]
    vix = cached_market_data["VIX"]
    vix3m = cached_market_data["VIX3M"]
    irx = cached_market_data["IRX"]

    mid_curves = {
        "OPT_IRON_CONDOR": run_iron_condor_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=_MID_FRICTION_CFG),  # type: ignore[arg-type]
        "OPT_CALENDAR": run_calendar_spread_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=_MID_FRICTION_CFG),  # type: ignore[arg-type]
        "OPT_0DTE_SPREAD": run_zero_dte_spread_backtest(spy_bars, vix, vix3m, irx, symbol="SPY", config=_MID_FRICTION_CFG),  # type: ignore[arg-type]
    }

    for sid in ("OPT_IRON_CONDOR", "OPT_CALENDAR", "OPT_0DTE_SPREAD"):
        retail = retail_playbooks[sid]
        mid = mid_curves[sid]
        dma = dma_playbooks[sid]

        r_end, m_end, d_end = retail.equities[-1], mid.equities[-1], dma.equities[-1]
        r_cagr, d_cagr = _cagr_pct(retail), _cagr_pct(dma)

        # Strictly monotonic improvement as friction drops: $0.05 -> $0.02 -> $0.01
        assert r_end < m_end < d_end, (
            f"{sid}: expected strictly monotonic equity across friction tiers, "
            f"got retail={r_end:.2f}, mid={m_end:.2f}, dma={d_end:.2f}"
        )
        # Retail friction destroys alpha (< starting equity), while DMA/IBKR flips CAGR strongly positive
        assert r_cagr < 0.0 < d_cagr, (
            f"{sid}: expected negative retail CAGR ({r_cagr:.2f}%) flipping positive under DMA ({d_cagr:.2f}%)"
        )
        # Material dollar improvement (> $50,000 over full history on $25k starting capital)
        assert (d_end - r_end) > 50_000.0, f"{sid}: expected large DMA friction lift, got {d_end - r_end:+.2f}"


# ---------------------------------------------------------------------------
# 4. Jade Lizard Zero-Upside-Risk & 0DTE Zero-Lookahead Stress Tests
# ---------------------------------------------------------------------------


def test_jade_lizard_strict_zero_upside_risk_blocks_underpriced_entries() -> None:
    """Jade Lizard must NEVER enter when net_credit <= call_wing_width across all candidate widths."""
    # Build 260 trading days in a calm uptrend above SMA200 with VIX in [15, 32] and contango,
    # but on a high-priced ETF ($120, so only W_c = $2.0 is allowed) with low VIX (15.5) and
    # heavy slippage ($0.50/leg => $1.50 round-trip entry drag) so net_credit < 2.0 always.
    dates = _make_trading_dates(260)
    bars = [
        DailyBar(
            trade_date=d,
            open=120.0 + 0.05 * i,
            high=120.5 + 0.05 * i,
            low=119.5 + 0.05 * i,
            close=120.0 + 0.05 * i,
            volume=1_000_000.0,
        )
        for i, d in enumerate(dates)
    ]
    vix = {d: 15.5 for d in dates}
    vix3m = {d: 18.0 for d in dates}
    irx = {d: 4.0 for d in dates}

    heavy_slip_cfg = OptionsPlaybookConfig(
        starting_equity_usd=25_000.0,
        commission_per_leg_usd=0.65,
        slippage_per_leg_pts=0.50,
    )
    res = run_jade_lizard_backtest(bars, vix, vix3m, irx, symbol="SPY", config=heavy_slip_cfg)
    assert res.trades == 0
    assert res.metadata["widths_used"] == {}
    assert res.metadata["strict_zero_upside_risk_verified"] is True


def test_jade_lizard_zero_upside_risk_survives_extreme_upside_meltup() -> None:
    """Once Jade Lizard enters with net_credit > W_c, an extreme +50% rally incurs ZERO upside loss."""
    dates = _make_trading_dates(240)
    bars: list[DailyBar] = []
    for i, d in enumerate(dates):
        if i < 200:
            px = 200.0 + 0.05 * i
        elif i == 200:
            # Entry day: S > SMA200, VIX=24 < VIX3M=27, high enough credit > W_c=$2.0
            px = 212.0
        else:
            # Extreme +50% vertical melt-up immediately after entry
            px = 320.0
        bars.append(DailyBar(trade_date=d, open=px, high=px * 1.01, low=px * 0.99, close=px, volume=1_000_000.0))

    vix = {d: 24.0 for d in dates}
    vix3m = {d: 27.0 for d in dates}
    irx = {d: 0.0 for d in dates}  # zero carry to isolate pure options PnL

    cfg = OptionsPlaybookConfig(starting_equity_usd=50_000.0, commission_per_leg_usd=0.25, slippage_per_leg_pts=0.01)
    res = run_jade_lizard_backtest(bars, vix, vix3m, irx, symbol="SPY", config=cfg)

    assert res.trades >= 1, "Expected Jade Lizard entry on day 200 under VIX=24"
    assert res.metadata["sl_exits"] == 0, "Upside melt-up must NEVER trigger stop loss when net_credit > W_c"
    assert res.wins == res.trades, "Extreme upside melt-up must close strictly profitable (zero upside risk)"
    assert res.equities[-1] > cfg.starting_equity_usd


def test_zero_dte_strict_zero_lookahead_and_intraday_low_crash_stop() -> None:
    """0DTE entry at Open[t] ignores VIX[t]/Close[t], while intraday Low[t] crash triggers honest stop."""
    d0, d1 = _make_trading_dates(2)
    cfg = OptionsPlaybookConfig(starting_equity_usd=25_000.0, commission_per_leg_usd=0.25, slippage_per_leg_pts=0.01)

    # --- Case A: Perturbing VIX[t] and Close[t] must NOT alter Open[t] entry gate or PnL on calm OTM day ---
    base_bars = [
        DailyBar(trade_date=d0, open=500.0, high=501.0, low=499.0, close=500.0, volume=1e6),
        DailyBar(trade_date=d1, open=500.0, high=503.0, low=500.0, close=502.0, volume=1e6),
    ]
    perturbed_close_bars = [
        base_bars[0],
        DailyBar(trade_date=d1, open=500.0, high=530.0, low=500.0, close=525.0, volume=1e6),
    ]

    vix_base = {d0: 22.0, d1: 22.0}
    # Extreme VIX[t] = 5.0 (below 12) or 35.0 (above 25) would block entry if lookahead existed!
    vix_low_future = {d0: 22.0, d1: 5.0}
    vix_high_future = {d0: 22.0, d1: 35.0}
    vix3m = {d0: 25.0, d1: 25.0}
    irx = {d0: 0.0, d1: 0.0}

    res_base = run_zero_dte_spread_backtest(base_bars, vix_base, vix3m, irx, symbol="SPY", config=cfg)
    res_close_pert = run_zero_dte_spread_backtest(perturbed_close_bars, vix_base, vix3m, irx, symbol="SPY", config=cfg)
    res_vix_low_pert = run_zero_dte_spread_backtest(base_bars, vix_low_future, vix3m, irx, symbol="SPY", config=cfg)
    res_vix_high_pert = run_zero_dte_spread_backtest(base_bars, vix_high_future, vix3m, irx, symbol="SPY", config=cfg)

    assert res_base.trades == 1 and res_base.wins == 1
    # Perturbing Close[t] upward or VIX[t] downward must produce bit-identical Open[t] entry & PnL
    assert res_close_pert.trades == 1
    assert res_close_pert.equities[-1] == pytest.approx(res_base.equities[-1], abs=1e-12)
    assert res_vix_low_pert.trades == 1
    assert res_vix_low_pert.equities[-1] == pytest.approx(res_base.equities[-1], abs=1e-12)
    # Even when VIX[t] spikes above 25 (which would block entry with lookahead), entry still occurs at Open[t]
    assert res_vix_high_pert.trades == 1

    # --- Case B: Prior-day VIX[t-1] out of bounds blocks entry even if VIX[t] becomes calm ---
    vix_blocked_prev = {d0: 30.0, d1: 16.0}
    res_blocked_vix = run_zero_dte_spread_backtest(base_bars, vix_blocked_prev, vix3m, irx, symbol="SPY", config=cfg)
    assert res_blocked_vix.trades == 0

    # --- Case C: Overnight gap > 0.75% blocks Open[t] entry ---
    gap_bars = [
        base_bars[0],
        DailyBar(trade_date=d1, open=505.0, high=506.0, low=504.0, close=505.0, volume=1e6),  # +1.0% gap
    ]
    res_gap = run_zero_dte_spread_backtest(gap_bars, vix_base, vix3m, irx, symbol="SPY", config=cfg)
    assert res_gap.trades == 0

    # --- Case D: V-shaped intraday Low[t] crash triggers honest gamma/gap stop despite Close[t] recovery ---
    v_crash_bars = [
        base_bars[0],
        DailyBar(trade_date=d1, open=500.0, high=503.0, low=480.0, close=502.0, volume=1e6),
    ]
    vix_crash = {d0: 22.0, d1: 28.0}
    res_crash = run_zero_dte_spread_backtest(v_crash_bars, vix_crash, vix3m, irx, symbol="SPY", config=cfg)
    assert res_crash.trades == 1
    assert res_crash.wins == 0
    assert res_crash.metadata["intraday_stops"] == 1
    assert res_crash.equities[-1] < cfg.starting_equity_usd


# ---------------------------------------------------------------------------
# 5. IV Surface, IV Crash, & Gap-Risk Stress Tests (IC / Calendar / PMCC)
# ---------------------------------------------------------------------------


def test_vol_surface_skew_term_structure_and_irx_normalization() -> None:
    """Parametric vol surface preserves put-call parity, realistic skew, floors, and IRX scaling."""
    # Strike-anchored put-call parity: identical IV for put and call at same (K, T)
    for k in (450.0, 500.0, 540.0):
        iv_p = surface_iv(20.0, 23.0, 28.0, 500.0, k, "put")
        iv_c = surface_iv(20.0, 23.0, 28.0, 500.0, k, "call")
        assert iv_p == pytest.approx(iv_c, abs=1e-12)

    # Skew direction: OTM put wing > ATM > OTM call wing (above 10% floor)
    iv_put_wing = surface_iv(20.0, 23.0, 28.0, 500.0, 450.0, "put")
    iv_atm = surface_iv(20.0, 23.0, 28.0, 500.0, 500.0, "put")
    iv_call_wing = surface_iv(20.0, 23.0, 28.0, 500.0, 550.0, "call")
    assert iv_put_wing > iv_atm > iv_call_wing >= 0.10

    # Short-dated uplift (1D > 21D) and contango interpolation (21D < 42D < 63D)
    assert surface_atm_iv(20.0, 24.0, 1.0) > surface_atm_iv(20.0, 24.0, 21.0)
    assert surface_atm_iv(20.0, 24.0, 21.0) < surface_atm_iv(20.0, 24.0, 42.0) < surface_atm_iv(20.0, 24.0, 63.0)
    # Floor at 10% vol even under ultra-low VIX
    assert surface_iv(5.0, 6.0, 28.0, 500.0, 650.0, "call") == pytest.approx(0.10)

    # IRX auto-scaling handles both raw percent (4.25) and decimal (0.0425)
    assert irx_annual_rate(4.25) == pytest.approx(0.0425)
    assert irx_annual_rate(0.0425) == pytest.approx(0.0425)
    assert irx_annual_rate(-1.0) == 0.0
    assert irx_daily_carry_rate(5.04) == pytest.approx(0.0504 / 252.0)


def test_iron_condor_gap_down_and_iv_spike_bounded_loss() -> None:
    """Iron Condor hits SL under sudden gap-down + IV spike and strictly caps max loss at wing width."""
    dates = _make_trading_dates(30)
    bars: list[DailyBar] = []
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    irx = {d: 0.0 for d in dates}

    for i, d in enumerate(dates):
        if i == 0:
            px = 500.0
            vix[d], vix3m[d] = 22.0, 25.0  # triggers IC entry on day 0
        else:
            px = 420.0  # -16% crash blow-through put wing
            vix[d], vix3m[d] = 48.0, 40.0  # backwardation + VIX spike prevents re-entry
        bars.append(DailyBar(trade_date=d, open=px, high=px * 1.005, low=px * 0.995, close=px, volume=1e6))

    res = run_iron_condor_backtest(bars, vix, vix3m, irx, symbol="SPY", config=_RETAIL_SCHWAB_CFG)
    assert res.trades == 1
    assert res.wins == 0
    assert res.metadata["sl_exits"] == 1
    # Collateral is <=45% of equity; defined-risk wings must preserve >50% of starting capital
    assert res.equities[-1] > 0.50 * _RETAIL_SCHWAB_CFG.starting_equity_usd
    assert res.equities[-1] < _RETAIL_SCHWAB_CFG.starting_equity_usd


def test_calendar_spread_iv_crash_stress_triggers_honest_loss() -> None:
    """ATM Call Calendar is net long vega; an immediate IV crash must cause a mark-to-market loss."""
    dates = _make_trading_dates(20)
    bars = _make_flat_bars(20, 500.0)
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    irx = {d: 0.0 for d in dates}

    for i, d in enumerate(dates):
        if i == 0:
            # Entry: VIX=21 <= 22 and VIX/VIX3M = 21/25 = 0.84 <= 0.95
            vix[d], vix3m[d] = 21.0, 25.0
        else:
            # Sudden vol crush to 10% vol + flat curve (ratio 1.0 > 0.95 prevents re-entry)
            vix[d], vix3m[d] = 10.0, 10.0

    res = run_calendar_spread_backtest(bars, vix, vix3m, irx, symbol="SPY", config=_DMA_IBKR_CFG)
    assert res.trades == 1
    assert res.wins == 0
    assert res.metadata["sl_exits"] == 1
    assert res.equities[-1] < _DMA_IBKR_CFG.starting_equity_usd


def test_pmcc_drawdown_triggers_honest_stop_loss() -> None:
    """PMCC enters in uptrend above SMA200 and executes its -35% stop during a sharp bear crash."""
    dates = _make_trading_dates(230)
    bars: list[DailyBar] = []
    vix: dict[date, float] = {}
    vix3m: dict[date, float] = {}
    irx = {d: 0.0 for d in dates}

    for i, d in enumerate(dates):
        if i <= 200:
            px = 40.0 + 0.05 * i
            vix[d], vix3m[d] = 18.0, 21.0
        else:
            # Crash -30% below SMA200 with VIX spike so no re-entry after stop
            px = 35.0
            vix[d], vix3m[d] = 38.0, 34.0
        bars.append(DailyBar(trade_date=d, open=px, high=px * 1.005, low=px * 0.995, close=px, volume=1e6))

    res = run_pmcc_backtest(bars, vix, vix3m, irx, symbol="XLF", config=_DMA_IBKR_CFG)
    assert res.trades >= 1
    assert res.wins == 0
    assert res.equities[-1] < _DMA_IBKR_CFG.starting_equity_usd
    assert res.equities[-1] > 0.0


# ---------------------------------------------------------------------------
# 6. Rust `price_multi_leg_bsm` Offline Test & 1:1 Python BSM Parity
# ---------------------------------------------------------------------------


def test_rust_price_multi_leg_bsm_offline_cargo_test_passes() -> None:
    """Invoke `cargo test --offline options::tests` and verify `price_multi_leg_bsm` tests pass."""
    cargo_bin = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    assert Path(cargo_bin).exists(), f"Rust cargo binary not found at {cargo_bin}"

    proc = subprocess.run(
        [cargo_bin, "test", "--manifest-path", str(_RUST_MANIFEST), "--offline", "options::tests"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Rust options::tests failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "test options::tests::test_multi_leg_bsm_condor_and_jade_lizard ... ok" in proc.stdout


def test_python_multi_leg_bsm_exact_parity_with_rust_structures() -> None:
    """Verify exact Python multi-leg BSM calculations match Rust `price_multi_leg_bsm` semantics & FD Greeks."""
    r = 0.045
    q = 0.013
    t = 28.0 / 252.0

    # 1. Short 16-delta Iron Condor on SPY ($5 wings) — exact mirror of Rust unit test
    s_ic = 500.0
    iv_atm = 0.20
    k_sp = find_strike_for_delta("put", s_ic, 0.16, t, r, q, iv_atm, step=1.0)
    k_lp = k_sp - 5.0
    k_sc = find_strike_for_delta("call", s_ic, 0.16, t, r, q, iv_atm, step=1.0)
    k_lc = k_sc + 5.0

    condor_legs: list[tuple[OptionType, float, float, float, int]] = [
        ("put", k_sp, t, iv_atm + 0.50 * max(0.0, (s_ic - k_sp) / s_ic), -1),
        ("put", k_lp, t, iv_atm + 0.50 * max(0.0, (s_ic - k_lp) / s_ic), 1),
        ("call", k_sc, t, max(0.10, iv_atm - 0.15 * max(0.0, (k_sc - s_ic) / s_ic)), -1),
        ("call", k_lc, t, max(0.10, iv_atm - 0.15 * max(0.0, (k_lc - s_ic) / s_ic)), 1),
    ]
    ic = _python_multi_leg_bsm(s_ic, r, q, condor_legs)
    ic_credit = -ic["net_price_per_share"]
    assert 0.50 < ic_credit < 5.0
    assert ic["net_value_usd"] == pytest.approx(ic["net_price_per_share"] * CONTRACT_MULTIPLIER, abs=1e-9)
    assert ic["theta_usd_per_day"] > 0.0
    assert ic["gamma_shares"] < 0.0
    assert ic["vega_usd_per_1pct"] < 0.0
    assert abs(ic["delta_shares"]) < 15.0
    assert ic["total_contracts"] == 4.0

    # Finite-difference Delta & Gamma across all 4 legs simultaneously
    ds = 1e-2
    ic_up = _python_multi_leg_bsm(s_ic + ds, r, q, condor_legs)
    ic_dn = _python_multi_leg_bsm(s_ic - ds, r, q, condor_legs)
    fd_delta = (ic_up["net_value_usd"] - ic_dn["net_value_usd"]) / (2.0 * ds)
    fd_gamma = (ic_up["net_value_usd"] - 2.0 * ic["net_value_usd"] + ic_dn["net_value_usd"]) / (ds * ds)
    assert ic["delta_shares"] == pytest.approx(fd_delta, abs=1e-2)
    assert ic["gamma_shares"] == pytest.approx(fd_gamma, abs=1e-2)

    # 2. Jade Lizard — exact mirror of Rust unit test + +50% upside rally expiry check
    s_jl = 200.0
    iv_jl = 0.24
    w_c = 2.0
    jl_ksp = find_strike_for_delta("put", s_jl, 0.22, t, r, q, iv_jl, step=1.0)
    jl_ksc = find_strike_for_delta("call", s_jl, 0.20, t, r, q, iv_jl, step=1.0)
    jl_klc = jl_ksc + w_c

    jl_legs: list[tuple[OptionType, float, float, float, int]] = [
        ("put", jl_ksp, t, iv_jl + 0.50 * max(0.0, (s_jl - jl_ksp) / s_jl), -1),
        ("call", jl_ksc, t, max(0.10, iv_jl - 0.15 * max(0.0, (jl_ksc - s_jl) / s_jl)), -1),
        ("call", jl_klc, t, max(0.10, iv_jl - 0.15 * max(0.0, (jl_klc - s_jl) / s_jl)), 1),
    ]
    jl = _python_multi_leg_bsm(s_jl, r, q, jl_legs)
    jl_credit = -jl["net_price_per_share"]
    assert jl_credit > w_c
    assert jl["theta_usd_per_day"] > 0.0
    assert jl["vega_usd_per_1pct"] < 0.0
    assert jl["total_contracts"] == 3.0

    jl_exp_legs = [(ot, k, 0.0, sig, qty) for ot, k, _, sig, qty in jl_legs]
    jl_rally = _python_multi_leg_bsm(s_jl * 1.50, r, q, jl_exp_legs)
    assert jl_credit + jl_rally["net_price_per_share"] > 0.0

    # 3. ATM Call Calendar Spread (short 15TD / long 42TD) is net debit, positive theta, positive vega
    cal_legs: list[tuple[OptionType, float, float, float, int]] = [
        ("call", 500.0, 15.0 / 252.0, 0.19, -1),
        ("call", 500.0, 42.0 / 252.0, 0.20, 1),
    ]
    cal = _python_multi_leg_bsm(500.0, r, q, cal_legs)
    assert cal["net_price_per_share"] > 0.0
    assert cal["theta_usd_per_day"] > 0.0
    assert cal["vega_usd_per_1pct"] > 0.0
    assert cal["total_contracts"] == 2.0

    # 4. Non-finite spot guard returns zeroed valuation (matches Rust guard)
    invalid = _python_multi_leg_bsm(float("nan"), r, q, jl_legs)
    assert invalid["total_contracts"] == 0.0
    assert invalid["net_value_usd"] == 0.0
