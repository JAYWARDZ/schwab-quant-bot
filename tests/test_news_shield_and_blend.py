"""Unit tests for Defensive Live News/Macro Shield and Core Blend daily paper runner."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from schwab_bot.data.news_shield import (
    NewsHeadlineItem,
    evaluate_news_shield,
    fetch_live_news_shield,
    parse_polygon_news_item,
)
from schwab_bot.options import (
    CoreBlendHaltedError,
    compute_shielded_core_blend_weights,
    fetch_or_load_vix_series,
    run_core_blend_paper_step,
)
from schwab_bot.options.core_blend_runner import _resolve_latest_series_value


def test_parse_polygon_news_and_evaluate_green_amber_red_states():
    raw_normal = {
        "title": "S&P 500 edges higher as tech earnings beat estimates",
        "description": "Broad market index climbs smoothly.",
        "published_utc": "2026-12-15T18:00:00Z",
        "publisher": {"name": "MarketWatch"},
        "tickers": ["SPY", "QQQ"],
        "insights": [{"ticker": "SPY", "sentiment": "positive"}],
    }
    h_ok = parse_polygon_news_item(raw_normal)
    assert h_ok is not None
    assert h_ok.sentiment == "positive"
    assert not h_ok.matched_severe

    # 1. GREEN: normal VIX contango + calm news
    g = evaluate_news_shield([h_ok], vix=15.5, vix3m=18.2)
    assert g.status == "GREEN"
    assert g.risk_scale_factor == 1.0
    assert not g.vix_inverted

    # 2. AMBER: single severe systemic headline (without VIX inversion) -> 0.75x scale
    h_sev1 = parse_polygon_news_item(
        {
            "title": "Regional lender hit by bank run concerns after deposit outflow",
            "published_utc": "2026-12-15T19:00:00Z",
            "publisher": {"name": "Reuters"},
            "tickers": ["XLF", "SPY"],
            "insights": [{"ticker": "XLF", "sentiment": "negative"}],
        }
    )
    assert h_sev1 is not None and "bank run" in h_sev1.matched_severe
    a = evaluate_news_shield([h_ok, h_sev1], vix=19.0, vix3m=20.5)
    assert a.status == "AMBER"
    assert a.risk_scale_factor == 0.75

    # 3. RED: VIX inversion (VIX > VIX3M) -> 0.50x scale
    r_vix = evaluate_news_shield([h_ok], vix=24.5, vix3m=21.0)
    assert r_vix.status == "RED"
    assert r_vix.risk_scale_factor == 0.50
    assert r_vix.vix_inverted

    # 4. RED: >= 2 severe headlines -> 0.50x scale
    h_sev2 = NewsHeadlineItem(
        published_utc="2026-12-15T19:10:00Z",
        publisher="Bloomberg",
        title="NYSE triggers circuit breaker amid flash crash",
        tickers=["SPY"],
        sentiment="negative",
        matched_severe=["circuit breaker", "flash crash"],
    )
    r_news = evaluate_news_shield([h_sev1, h_sev2], vix=22.0, vix3m=23.0)
    assert r_news.status == "RED"
    assert r_news.risk_scale_factor == 0.50


def test_shielded_core_blend_trims_equities_but_preserves_safe_havens():
    # Track A holds 60% SPY + 40% SGOV; Macro holds 40% QQQ + 30% UUP + 30% TLT
    # Under RED shield (0.50x): all non-T-bill assets (SPY, QQQ, UUP, TLT) get cut in half into SGOV,
    # protecting against simultaneous stock+bond+FX crashes with total weight == 1.00 (zero leverage).
    w = compute_shielded_core_blend_weights(
        track_a_weights={"SPY": 0.60, "SGOV": 0.40},
        macro_trend_weights={"QQQ": 0.40, "UUP": 0.30, "TLT": 0.30},
        risk_scale_factor=0.50,
    )
    assert abs(w["SPY"] - 0.15) < 1e-5   # 0.60 * 0.50 * 0.50
    assert abs(w["QQQ"] - 0.10) < 1e-5   # 0.40 * 0.50 * 0.50
    assert abs(w["UUP"] - 0.075) < 1e-5  # 0.30 * 0.50 * 0.50 (trimmed under T-bill-only safe-haven rule)
    assert abs(w["TLT"] - 0.075) < 1e-5  # 0.30 * 0.50 * 0.50 (trimmed under T-bill-only safe-haven rule)
    assert abs(w["SGOV"] - 0.60) < 1e-5  # Remainder swept cleanly into SGOV
    assert abs(sum(w.values()) - 1.0) < 1e-5


def test_news_shield_uses_bearer_header_redacts_secrets_and_word_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret_key = "poly_super_secret_key_12345"
    captured: list[dict[str, object]] = []

    class _FailClient:
        def __init__(self, *args, **kwargs):
            captured.append({"headers": dict(kwargs.get("headers") or {})})

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            captured.append({"url": url, "params": dict(params or {})})
            raise httpx.HTTPError(f"boom calling {url}?apiKey={secret_key}")

    monkeypatch.setattr(httpx, "Client", _FailClient)
    assessment = fetch_live_news_shield(
        tickers=("SPY", "QQQ", "TLT"),
        vix=18.0,
        vix3m=20.0,
        api_key=secret_key,
        data_dir=tmp_path,
        request_delay_sec=0.0,
    )
    assert captured[0]["headers"] == {"Authorization": f"Bearer {secret_key}"}
    assert "apiKey" not in (captured[1]["params"] or {})
    assert assessment.error is not None
    assert secret_key not in assessment.error
    assert "[REDACTED]" in assessment.error
    saved = (tmp_path / "news_shield_latest.json").read_text(encoding="utf-8")
    assert secret_key not in saved

    # Word-boundary keyword matching catches "CPI:" without false-matching "topic"
    h_cpi = parse_polygon_news_item({"title": "Hot CPI: inflation surprises markets"})
    h_topic = parse_polygon_news_item({"title": "Top topic for ETF investors"})
    assert h_cpi is not None and "cpi" in h_cpi.matched_caution
    assert h_topic is not None and not h_topic.matched_caution


def test_core_blend_kill_switch_vix_staleness_and_cache_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Active kill switch blocks Core Blend execution
    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    with pytest.raises(CoreBlendHaltedError, match="kill switch is ACTIVE"):
        run_core_blend_paper_step(data_dir=tmp_path, refresh=False, use_live_news=False)

    # 2. Unsorted VIX map picks most recent date <= target, and rejects stale (>7d) data
    unsorted_vix = {date(2026, 12, 10): 19.0, date(2026, 12, 15): 25.4, date(2026, 12, 12): 21.0}
    assert _resolve_latest_series_value(unsorted_vix, date(2026, 12, 16)) == pytest.approx(25.4)
    assert _resolve_latest_series_value(unsorted_vix, date(2026, 12, 30)) is None

    # 3. fetch_or_load_vix_series(refresh=True) falls back to cached Parquet on network failure
    cache_dir = tmp_path / "etf_daily"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"trade_date": "2026-12-15", "close": 24.75}]).to_parquet(
        cache_dir / "VIX_daily.parquet", index=False
    )

    class _BrokenClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, *args, **kwargs):
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "Client", _BrokenClient)
    recovered = fetch_or_load_vix_series("^VIX", cache_dir=cache_dir, refresh=True)
    assert recovered == {date(2026, 12, 15): 24.75}


def test_daily_cron_script_loads_dotenv_and_resets_core_blend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import importlib.util
    import os

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_etf_paper_daily.py"
    spec = importlib.util.spec_from_file_location("run_etf_paper_daily_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    env_file = tmp_path / ".env"
    env_file.write_text("POLYGON_API_KEY=cron_loaded_test_key\n", encoding="utf-8")
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    monkeypatch.delenv("SCHWAB_BOT_DISABLE_DOTENV", raising=False)
    monkeypatch.setenv("SCHWAB_BOT_ENV_FILE", str(env_file))

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "etf_paper_state.json",
        "core_blend_paper_state.json",
        "core_blend_rebalance_log.jsonl",
        "taa_crisis_paper_state.json",
        "taa_crisis_rebalance_log.jsonl",
    ):
        (data_dir / fname).write_text("{}", encoding="utf-8")

    invoked: list[tuple[list[str], str]] = []

    def _fake_bot_main(argv: list[str]) -> int:
        invoked.append((list(argv), os.environ.get("POLYGON_API_KEY", "")))
        return 0

    monkeypatch.setattr(mod, "bot_main", _fake_bot_main)
    monkeypatch.setattr(
        mod,
        "should_run_now",
        lambda now_et, slot, force=False: (True, "test run"),
    )
    rc = mod.main(["--slot", "regular", "--data-dir", str(data_dir), "--reset-paper"])
    assert rc == 0
    assert not (data_dir / "etf_paper_state.json").exists()
    assert not (data_dir / "core_blend_paper_state.json").exists()
    assert not (data_dir / "core_blend_rebalance_log.jsonl").exists()
    assert not (data_dir / "taa_crisis_paper_state.json").exists()
    assert not (data_dir / "taa_crisis_rebalance_log.jsonl").exists()
    assert len(invoked) == 4
    assert invoked[0][0][0] == "etf-swing"
    assert invoked[1][0][0] == "core-blend"
    assert invoked[1][1] == "cron_loaded_test_key"
    assert invoked[2][0][0] == "taa-paper"
    assert invoked[3][0][0] == "wheel-paper"


def test_core_blend_enforces_t1_settlement_and_weekly_macro_cadence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json
    from datetime import timedelta

    from schwab_bot.engine.etf_swing import DEFAULT_CASH_ETF, DEFAULT_ETF_UNIVERSE, DailyBar
    from schwab_bot.options import core_blend_runner as cbr
    from schwab_bot.options.macro_wheel import DEFAULT_MACRO_TREND_UNIVERSE

    # Build 215 weekday bars ending on Wed 2026-12-16 (clean ISO week)
    all_syms = sorted(set(DEFAULT_ETF_UNIVERSE) | set(DEFAULT_MACRO_TREND_UNIVERSE) | {DEFAULT_CASH_ETF})
    dates: list[date] = []
    cur = date(2026, 2, 16)
    while len(dates) < 215:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    bars_by_sym: dict[str, list[DailyBar]] = {}
    for sym in all_syms:
        px0 = 100.0 if sym == DEFAULT_CASH_ETF else (30.0 if sym == "UUP" else 50.0)
        bars_by_sym[sym] = [
            DailyBar(
                trade_date=d,
                open=px0,
                high=px0 + 0.5,
                low=px0 - 0.5,
                close=px0 + (0.05 * i if sym == "UUP" else 0.0),
                volume=1_000_000,
            )
            for i, d in enumerate(dates)
        ]

    # Seed existing state: holding 10 TLT ($500) + $20 settled cash, zero SGOV
    # Target weights force selling 10 TLT ($500 -> unsettled T+1) and trying to buy SGOV ($100/sh)
    (tmp_path / "core_blend_paper_state.json").write_text(
        json.dumps(
            {
                "starting_equity_usd": 2000.0,
                "cash_usd": 20.0,
                "settled_cash_usd": 20.0,
                "unsettled_cash_usd": 0.0,
                "positions": {"TLT": 10},
                "last_trade_date": dates[-2].isoformat(),
                "trading_days_completed": 1,
                "equity_curve": [],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(cbr.EtfDailyDataLoader, "load_symbol", lambda self, sym, **kw: bars_by_sym.get(sym, []))
    monkeypatch.setattr(cbr, "load_or_fetch_macro_daily_bars", lambda sym, **kw: bars_by_sym.get(sym, []))
    monkeypatch.setattr(cbr, "fetch_or_load_vix_series", lambda sym, **kw: {dates[-1]: 18.0 if sym == "^VIX" else 20.0})

    macro_calls: list[int] = []
    orig_macro = cbr.compute_macro_trend_weights

    def _spy_macro(*args, **kwargs):
        macro_calls.append(1)
        return orig_macro(*args, **kwargs)

    monkeypatch.setattr(cbr, "compute_macro_trend_weights", _spy_macro)

    # Day 1: Sells 10 TLT -> proceeds MUST stay unsettled (cannot buy SGOV same day with only $20 settled!)
    res = cbr.run_core_blend_paper_step(
        data_dir=tmp_path,
        refresh=False,
        use_live_news=False,
        auto_small_account_tier=False,
    )
    assert res.unsettled_cash_after_usd > 400.0
    assert res.settled_cash_after_usd == pytest.approx(20.0, abs=0.05)
    assert any(o["side"] == "SELL" and o["symbol"] == "TLT" and o["status"] == "FILLED" for o in res.orders)
    assert any(o["side"] == "BUY" and o["status"] == "DEFERRED_T1" for o in res.orders)
    assert (tmp_path / "core_blend_ledger.db").exists()
    assert len(macro_calls) == 1

    # Day 2 (next trading day in SAME ISO week): T+1 settles, buys execute, Macro Trend holds weekly weights!
    next_d = dates[-1] + timedelta(days=1)
    while next_d.weekday() >= 5:
        next_d += timedelta(days=1)
    # Only verify weekly reuse if next_d is in the same ISO week
    same_week = next_d.isocalendar()[:2] == dates[-1].isocalendar()[:2]
    for sym in all_syms:
        last_b = bars_by_sym[sym][-1]
        bars_by_sym[sym].append(
            DailyBar(
                trade_date=next_d,
                open=last_b.close,
                high=last_b.close + 0.5,
                low=last_b.close - 0.5,
                close=last_b.close,
                volume=1_000_000,
            )
        )
    monkeypatch.setattr(cbr, "fetch_or_load_vix_series", lambda sym, **kw: {next_d: 18.0 if sym == "^VIX" else 20.0})

    res2 = cbr.run_core_blend_paper_step(
        data_dir=tmp_path,
        refresh=False,
        use_live_news=False,
        auto_small_account_tier=False,
    )
    assert res2.unsettled_cash_after_usd == pytest.approx(0.0, abs=0.05)
    assert any(o["side"] == "BUY" and o["status"] == "FILLED" for o in res2.orders)
    if same_week:
        assert len(macro_calls) == 1

