"""1:1 Rust-portability AST guards and cross-language JSON conformance tests."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from schwab_bot.config import SessionMode
from schwab_bot.engine.session import SessionPolicy, parse_hhmm_to_sec
from schwab_bot.engine.ticks import (
    marketable_buy_limit_ticks,
    marketable_sell_limit_ticks,
    stop_price_ticks,
    tick_increment_for_ticks,
)
from schwab_bot.options.black_scholes import (
    OptionQuoteGateConfig,
    OptionValuation,
    bsm_price_and_greeks,
    evaluate_option_quote,
    find_strike_for_delta,
    implied_volatility_bsm,
)
from schwab_bot.strategies import STRATEGY_REGISTRY
from schwab_bot.strategies.incremental import BarEvent, create_signal_engine

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures" / "conformance"
_RUST_MANIFEST = _REPO_ROOT / "rust" / "schwab_core" / "Cargo.toml"

_FORBIDDEN_PURE_STDLIB = frozenset(
    {
        "pandas",
        "numpy",
        "pydantic",
        "nautilus_trader",
        "sqlite3",
        "schwab",
        "polygon",
        "databento",
        "httpx",
        "requests",
        "urllib",
        "streamlit",
        "plotly",
        "vectorbt",
    }
)

_FORBIDDEN_CORE = frozenset(
    {
        "pandas",
        "numpy",
        "nautilus_trader",
        "sqlite3",
        "schwab",
        "polygon",
        "databento",
        "httpx",
        "requests",
        "urllib",
        "streamlit",
        "plotly",
        "vectorbt",
    }
)


def _imported_top_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_pure_stdlib_core_modules_have_zero_third_party_dependencies() -> None:
    """ticks.py, session.py, signals.py, and incremental.py must use pure Python stdlib only."""
    pure_files = [
        _REPO_ROOT / "src" / "schwab_bot" / "session.py",
        _REPO_ROOT / "src" / "schwab_bot" / "engine" / "ticks.py",
        _REPO_ROOT / "src" / "schwab_bot" / "engine" / "session.py",
        _REPO_ROOT / "src" / "schwab_bot" / "engine" / "signals.py",
        _REPO_ROOT / "src" / "schwab_bot" / "strategies" / "incremental.py",
        _REPO_ROOT / "src" / "schwab_bot" / "options" / "black_scholes.py",
    ]
    stdlib_names = set(sys.stdlib_module_names) | {"__future__", "schwab_bot"}
    for path in pure_files:
        imported = _imported_top_modules(path)
        bad = imported & _FORBIDDEN_PURE_STDLIB
        assert not bad, f"{path.name} imported forbidden non-stdlib modules: {bad}"
        non_stdlib = imported - stdlib_names
        assert not non_stdlib, f"{path.name} imported non-stdlib modules: {non_stdlib}"


def test_strategy_core_and_execution_port_import_boundaries() -> None:
    """execution_port.py and strategy_core.py must never import Pandas, NumPy, Nautilus, SQLite, or HTTP."""
    core_files = [
        _REPO_ROOT / "src" / "schwab_bot" / "engine" / "execution_port.py",
        _REPO_ROOT / "src" / "schwab_bot" / "engine" / "strategy_core.py",
    ]
    for path in core_files:
        imported = _imported_top_modules(path)
        bad = imported & _FORBIDDEN_CORE
        assert not bad, f"{path.name} imported forbidden modules: {bad}"


def test_rust_crate_has_zero_external_dependencies() -> None:
    """rust/schwab_core/Cargo.toml must stay pure std (zero external crates)."""
    text = _RUST_MANIFEST.read_text(encoding="utf-8")
    deps_section = text.split("[dependencies]", maxsplit=1)[1].strip()
    assert deps_section == "", f"Expected zero external Rust crates, found: {deps_section!r}"


def test_python_matches_shared_json_conformance_fixtures() -> None:
    """Verify Python ticks, SessionPolicy, and all 4 signal engines match canonical JSON fixtures."""
    ticks_data = json.loads((_FIXTURES_DIR / "ticks_and_session.json").read_text(encoding="utf-8"))
    for case in ticks_data["buy_cases"]:
        min_inc = case["min_inc"] or None
        assert tick_increment_for_ticks(case["ask_ticks"], min_inc) == case["inc"]
        assert marketable_buy_limit_ticks(case["ask_ticks"], min_inc) == case["buy_limit_ticks"]
    for case in ticks_data["sell_cases"]:
        min_inc = case["min_inc"] or None
        assert marketable_sell_limit_ticks(case["bid_ticks"], case["slippage_pct"], min_inc) == case["sell_limit_ticks"]
        assert stop_price_ticks(case["bid_ticks"], 0.01) == case["stop_ticks"]

    overnight = SessionPolicy(
        mode=SessionMode.CONTINUOUS_24_5,
        entry_start_sec=parse_hhmm_to_sec("20:00"),
        entry_end_sec=parse_hhmm_to_sec("04:00"),
        flatten_sec=None,
        weekend_flatten_weekday=4,
        weekend_flatten_sec=parse_hhmm_to_sec("19:55"),
        vwap_reset_sec=parse_hhmm_to_sec("09:30"),
        order_session="SEAMLESS",
    )
    for case in ticks_data["overnight_session_cases"]:
        assert overnight.is_entry_allowed(case["et_sec"], case["et_weekday"], True) is case["entry_allowed"]
        assert overnight.should_flatten(case["et_sec"], case["et_weekday"]) is case["should_flatten"]

    sig_data = json.loads((_FIXTURES_DIR / "signals_all_four.json").read_text(encoding="utf-8"))
    bars = [BarEvent(**b) for b in sig_data["bars"]]
    for name, expected_list in sig_data["expected"].items():
        params = dict(STRATEGY_REGISTRY[name].meta().default_params)
        eng = create_signal_engine(name, params)
        for bar, exp in zip(bars, expected_list, strict=True):
            out = eng.on_bar(bar)
            assert out.enter_long is exp["enter_long"]
            assert out.exit_long is exp["exit_long"]
            assert out.target_move_per_share == pytest.approx(exp["target_move_per_share"], abs=1e-10)
            assert out.stop_pct == pytest.approx(exp["stop_pct"], abs=1e-10)

    bsm_data = json.loads((_FIXTURES_DIR / "bsm_options.json").read_text(encoding="utf-8"))
    for case in bsm_data["pricing_cases"]:
        got = bsm_price_and_greeks(
            case["option_type"],
            case["spot"],
            case["strike"],
            case["t_years"],
            case["rate"],
            case["dividend_yield"],
            case["sigma"],
        )
        exp = case["expected"]
        assert got.price == pytest.approx(exp["price"], abs=1e-9)
        assert got.delta == pytest.approx(exp["delta"], abs=1e-9)
        assert got.gamma == pytest.approx(exp["gamma"], abs=1e-9)
        assert got.theta_per_day == pytest.approx(exp["theta_per_day"], abs=1e-9)
        assert got.vega_per_1pct == pytest.approx(exp["vega_per_1pct"], abs=1e-9)
        assert got.rho_per_1pct == pytest.approx(exp["rho_per_1pct"], abs=1e-9)
    for case in bsm_data["iv_cases"]:
        got_iv = implied_volatility_bsm(
            case["option_type"],
            case["market_price"],
            case["spot"],
            case["strike"],
            case["t_years"],
            case["rate"],
            case["dividend_yield"],
        )
        if case["expected_iv"] is None:
            assert got_iv is None
        else:
            assert got_iv == pytest.approx(case["expected_iv"], abs=1e-7)
    for case in bsm_data["strike_cases"]:
        got_k = find_strike_for_delta(
            case["option_type"],
            case["spot"],
            case["target_abs_delta"],
            case["t_years"],
            case["rate"],
            case["dividend_yield"],
            case["sigma"],
            case["step"],
        )
        assert got_k == pytest.approx(case["expected_strike"], abs=1e-9)
    for case in bsm_data["quote_cases"]:
        val = OptionValuation(**case["val"])
        cfg = OptionQuoteGateConfig(**case["cfg"])
        dec = evaluate_option_quote(val, case["strike"], case["dte_days"], case["bid"], case["ask"], cfg)
        exp = case["expected"]
        assert dec.action == exp["action"]
        assert dec.reason == exp["reason"]
        assert dec.contracts == exp["contracts"]
        assert dec.limit_price == exp["limit_price"]
        assert dec.collateral_required_usd == pytest.approx(exp["collateral_required_usd"], abs=1e-6)
        assert dec.net_edge_usd_total == pytest.approx(exp["net_edge_usd_total"], abs=1e-6)


def test_rust_twin_passes_offline_cargo_test_and_conformance() -> None:
    """Run Rust `cargo test --offline` to enforce live 1:1 Python <-> Rust lockstep."""
    cargo_bin = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    assert Path(cargo_bin).exists(), "Rust cargo binary not found"
    proc = subprocess.run(
        [cargo_bin, "test", "--manifest-path", str(_RUST_MANIFEST), "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Rust cargo test failed:\n{proc.stdout}\n{proc.stderr}"
