"""Unit & integration tests for the Monthly Multi-Asset TAA / Crisis Alpha daily paper runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from schwab_bot.playbook.taa_paper_runner import (
    TaaPaperHaltedError,
    compute_taa_crisis_weights,
    run_taa_crisis_paper_step,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ETF_CACHE = REPO_ROOT / "data" / "cache" / "etf_daily"


def test_compute_taa_crisis_weights_all_downtrend_parks_in_sgov() -> None:
    # Monotonically declining closes -> zero assets qualify -> 100% SGOV
    down = [100.0 - 0.1 * i for i in range(260)]
    weights, diags = compute_taa_crisis_weights({"SPY": down, "QQQ": down, "GLD": down, "TLT": down})
    assert weights == {"SGOV": 1.0}
    assert all(d["qualifies"] == 0.0 for d in diags.values())


def test_compute_taa_crisis_weights_selects_top_three_capped_inv_vol() -> None:
    up_fast = [100.0 * (1.0012**i) for i in range(260)]
    up_mid = [100.0 * (1.0008**i) for i in range(260)]
    up_slow = [100.0 * (1.0004**i) for i in range(260)]
    down = [100.0 * (0.9995**i) for i in range(260)]
    weights, _ = compute_taa_crisis_weights(
        {"QQQ": up_fast, "SPY": up_mid, "GLD": up_slow, "TLT": down}
    )
    assert "TLT" not in weights
    assert set(weights.keys()) >= {"QQQ", "SPY", "GLD"}
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert all(v <= 0.450001 for k, v in weights.items() if k != "SGOV")


def test_taa_paper_step_day1_idempotency_t1_ledger_and_kill_switch(tmp_path: Path) -> None:
    if not (ETF_CACHE / "SPY_2007_2026.parquet").exists():
        pytest.skip("Local ETF cache not present")

    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cache" / "etf_daily").symlink_to(ETF_CACHE.resolve())

    # Day 1 bootstrap at $2,000 Cash T+1 (offline cached bars)
    res1 = run_taa_crisis_paper_step(
        data_dir=tmp_path,
        starting_equity_usd=2000.0,
        refresh=False,
    )
    assert res1.skipped_duplicate is False
    assert res1.rebalanced_month is True
    assert res1.trading_days_completed == 1
    assert res1.equity_after_usd > 1980.0
    assert res1.settled_cash_after_usd >= 0.0
    assert len(res1.positions_after) >= 1
    assert (tmp_path / "taa_crisis_paper_state.json").exists()
    assert (tmp_path / "taa_crisis_ledger.db").exists()
    assert (tmp_path / "taa_crisis_rebalance_log.jsonl").exists()

    # Same-day second call must be strictly idempotent
    res2 = run_taa_crisis_paper_step(
        data_dir=tmp_path,
        starting_equity_usd=2000.0,
        refresh=False,
    )
    assert res2.skipped_duplicate is True
    assert res2.orders == []
    assert res2.positions_after == res1.positions_after

    # Active kill switch must fail closed
    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    with pytest.raises(TaaPaperHaltedError):
        run_taa_crisis_paper_step(data_dir=tmp_path, refresh=False, force=True)
