"""Defensive verification suite for Superhero Programmer #1: IronVault.

Verifies every weld countering Red-Team Antagonist #4 (compromised AI provider,
supply chain, and compute/watchdog infrastructure):
1. Unified atomic fail-closed GlobalKillSwitch + CLI kill switch & live-reset guard
2. Synthetic paper graduation blocked from unlocking live execution
3. Hardened dead-man ops watchdog (corrupt JSON, news staleness, live token check,
   disk-free guard, follow_redirects=False, OPS_HEARTBEAT_URL, clock drift helper)
4. Crash-proof daily cron wrappers (uncaught BaseException CRITICAL alert & lock-contention WARNING)
5. Tightened AST pure-stdlib allowlist + banned dynamic calls + Cargo.toml/build.rs guard
6. Tightened BotConfig hard risk ceilings
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import time as py_time
import tomllib
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from schwab_bot.cli import (
    _active_halt_reason,
    _kill_switch_triggered_since,
    _write_json,
    clear_kill_switch,
    main as cli_main,
)
from schwab_bot.config import BotConfig
from schwab_bot.engine.portfolio_risk import (
    CrossAssetRiskAggregator,
    GlobalKillSwitch,
    PortfolioRiskLimits,
    TrackRiskSnapshot,
)
from schwab_bot.kalshi.paper_ledger import KalshiPaperHaltedError, assert_kalshi_not_killed
from schwab_bot.ops.alerts import (
    check_clock_drift_seconds,
    dispatch_ops_alert,
    evaluate_ops_health,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(script_name: str, module_name: str):
    script_path = _REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Weld 1A: Unified Atomic Fail-Closed GlobalKillSwitch & Kalshi Cap
# ---------------------------------------------------------------------------


def test_global_kill_switch_atomic_unified_schema_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ks_path = tmp_path / "kill_switch.json"
    ks = GlobalKillSwitch(ks_path)
    assert ks.is_tripped() is False

    fsync_calls: list[int] = []
    replace_calls: list[tuple[Path, Path]] = []
    orig_fsync = os.fsync
    orig_replace = os.replace

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        orig_fsync(fd)

    def _spy_replace(src, dst) -> None:
        replace_calls.append((Path(src), Path(dst)))
        orig_replace(src, dst)

    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(os, "replace", _spy_replace)

    payload = ks.trip("max_daily_loss", {"pnl": -500.0})
    assert payload["active"] is True
    assert payload["tripped"] is True
    assert len(fsync_calls) == 1
    assert len(replace_calls) == 1
    assert replace_calls[0][1] == ks_path

    on_disk = json.loads(ks_path.read_text(encoding="utf-8"))
    assert on_disk["active"] is True
    assert on_disk["tripped"] is True
    assert ks.is_tripped() is True

    # Compatibility with `bot kill --reset`: active=False AND tripped=False -> not tripped
    ks_path.write_text(json.dumps({"active": False, "tripped": False}), encoding="utf-8")
    assert ks.is_tripped() is False

    # Legacy `bot kill --reset` writing only active=False -> not tripped
    ks_path.write_text(json.dumps({"active": False}), encoding="utf-8")
    assert ks.is_tripped() is False

    # Either active=True OR tripped=True -> tripped
    ks_path.write_text(json.dumps({"active": False, "tripped": True}), encoding="utf-8")
    assert ks.is_tripped() is True
    ks_path.write_text(json.dumps({"active": True, "tripped": False}), encoding="utf-8")
    assert ks.is_tripped() is True

    # Fail-closed on corrupt, non-dict, or empty-object JSON
    for bad_content in ("{corrupt json", "[]", "null", "{}"):
        ks_path.write_text(bad_content, encoding="utf-8")
        assert ks.is_tripped() is True
    state = ks.read_state()
    assert state is not None
    assert state.get("active") is True or state.get("tripped") is True

    # Reset deletes cleanly
    ks.reset()
    assert not ks_path.exists()
    assert ks.is_tripped() is False


def test_portfolio_risk_limits_tightened_kalshi_total_cap(tmp_path: Path) -> None:
    limits = PortfolioRiskLimits()
    assert limits.max_kalshi_event_concentration_pct == pytest.approx(0.05)
    assert limits.max_kalshi_total_pct == pytest.approx(0.10)

    ks = GlobalKillSwitch(tmp_path / "kill_switch.json")
    agg = CrossAssetRiskAggregator(start_of_day_nav_usd=10_000.0, kill_switch=ks)
    # 12% Kalshi allocation ($1,200 on $10k) exceeds tightened 10% total cap & 5% single-event cap
    dec = agg.evaluate(
        proposed=TrackRiskSnapshot(
            bucket="kalshi_macro",
            reserved_collateral_usd=1_200.0,
            kalshi_max_single_event_usd=1_200.0,
        )
    )
    assert dec.allowed is False
    assert any("kalshi_total_cap_exceeded" in r for r in dec.reasons)
    assert any("kalshi_event_concentration_exceeded" in r for r in dec.reasons)

    # __post_init__ bounds validation rejects tampered limits
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_daily_loss_pct=0.06)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_daily_loss_pct=0.0)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_total_leverage=1.05)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(min_futures_margin_buffer_mult=1.5)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_kalshi_event_concentration_pct=0.15, max_kalshi_total_pct=0.10)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_kalshi_total_pct=0.26)
    with pytest.raises(ValueError):
        PortfolioRiskLimits(max_kalshi_total_pct=0.04)  # below default event cap 0.05

    # Legacy compatibility: specifying only event_concentration=0.15 stays <= 0.25
    legacy = PortfolioRiskLimits(max_kalshi_event_concentration_pct=0.15)
    assert legacy.max_kalshi_total_pct == pytest.approx(0.15)


def test_kalshi_assert_not_killed_delegates_to_global_kill_switch(tmp_path: Path) -> None:
    # Missing file -> allowed
    assert_kalshi_not_killed(tmp_path)

    ks_path = tmp_path / "kill_switch.json"
    # Explicitly cleared -> allowed
    ks_path.write_text(json.dumps({"active": False, "tripped": False}), encoding="utf-8")
    assert_kalshi_not_killed(tmp_path)

    # Corrupt JSON, empty {} ambiguous JSON, tripped=True, active=True -> ALL fail closed
    for payload in (
        "{corrupt json",
        "{}",
        json.dumps({"tripped": True, "reason": "global_loss"}),
        json.dumps({"active": True}),
    ):
        ks_path.write_text(payload, encoding="utf-8")
        with pytest.raises(KalshiPaperHaltedError, match="kill switch is ACTIVE"):
            assert_kalshi_not_killed(tmp_path)


# ---------------------------------------------------------------------------
# Weld 1B: CLI Fail-Closed Kill Switch, Atomic Write, Synthetic Gate, Live Reset Guard
# ---------------------------------------------------------------------------


def test_cli_write_json_atomic_and_halt_reason_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "state.json"
    fsync_seen: list[int] = []
    replace_seen: list[Path] = []
    orig_fsync = os.fsync
    orig_replace = os.replace

    monkeypatch.setattr(os, "fsync", lambda fd: (fsync_seen.append(fd), orig_fsync(fd)))
    monkeypatch.setattr(
        os, "replace", lambda src, dst: (replace_seen.append(Path(dst)), orig_replace(src, dst))
    )

    _write_json(target, {"ok": True})
    assert fsync_seen and replace_seen == [target]
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    assert list(tmp_path.glob("*.tmp")) == []

    # Corrupt kill_switch.json MUST fail closed in both _active_halt_reason & _kill_switch_triggered_since
    ks_file = tmp_path / "kill_switch.json"
    ks_file.write_text("{corrupt", encoding="utf-8")
    assert _active_halt_reason(tmp_path) is not None
    assert _kill_switch_triggered_since(tmp_path, datetime.now(timezone.utc)) is True

    # GlobalKillSwitch format (tripped=True, ts_utc) halts CLI and triggers since-check
    ks = GlobalKillSwitch(ks_file)
    before = datetime.now(timezone.utc) - timedelta(seconds=1)
    ks.trip("portfolio_breaker")
    assert _active_halt_reason(tmp_path) is not None
    assert _kill_switch_triggered_since(tmp_path, before) is True

    # Explicit clear_kill_switch clears BOTH active and tripped so both CLI & GlobalKillSwitch see cleared
    clear_kill_switch(tmp_path)
    cleared = json.loads(ks_file.read_text(encoding="utf-8"))
    assert cleared["active"] is False
    assert cleared["tripped"] is False
    assert _active_halt_reason(tmp_path) is None
    assert ks.is_tripped() is False

    # Corrupt paper_state.json fails closed when include_paper_state=True
    (tmp_path / "paper_state.json").write_text("{truncated", encoding="utf-8")
    assert _active_halt_reason(tmp_path, include_paper_state=True) is not None


def test_cli_synthetic_paper_cannot_graduate_live_and_live_reset_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Paper run with --source synthetic tags live_eligible=False
    rc_paper = cli_main(
        [
            "paper",
            "--strategy",
            "vwap_pullback",
            "--symbol",
            "XYZ",
            "--source",
            "synthetic",
            "--days",
            "1",
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert rc_paper == 0
    grad = json.loads((tmp_path / "paper_graduation.json").read_text(encoding="utf-8"))
    assert grad["source"] == "synthetic"
    assert grad["execution_mode"] == "offline_batch_replay"
    assert grad["live_eligible"] is False

    # 2. Even if passed=True, live_eligible=False OR offline source/mode MUST block `bot live --stage live`
    monkeypatch.setenv("LIVE_TRADING_CONFIRMED", "true")

    class _MockClient:
        def get_account_balances(self) -> dict[str, float]:
            return {"settled_cash": 2000.0, "equity": 2000.0}

        def get_open_orders(self) -> list[dict]:
            return []

        def get_positions(self) -> list[dict]:
            return []

    monkeypatch.setattr(
        "schwab_bot.cli.create_schwab_client_from_env",
        lambda env, token_path, account_hash=None, account_number=None: _MockClient(),
    )

    for blocked_grad in (
        {"passed": True, "live_eligible": False, "trading_days_completed": 5},
        {"passed": True, "source": "synthetic", "trading_days_completed": 5},
        {"passed": True, "source": "auto", "trading_days_completed": 5},
        {"passed": True, "source": "paper_sim", "trading_days_completed": 5},
        {"passed": True, "execution_mode": "offline_batch_replay", "trading_days_completed": 5},
    ):
        (tmp_path / "paper_graduation.json").write_text(json.dumps(blocked_grad), encoding="utf-8")
        assert cli_main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) != 0

    # Backward compatibility: legacy {"passed": True} without live_eligible key still allowed
    (tmp_path / "paper_graduation.json").write_text(
        json.dumps({"passed": True, "trading_days_completed": 5}),
        encoding="utf-8",
    )
    assert cli_main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) == 0

    # 3. Active LIVE kill switch CANNOT be cleared+launched in a single `live --reset-kill-switch`
    (tmp_path / "kill_switch.json").write_text(
        json.dumps({"active": True, "tripped": True, "target": "live"}),
        encoding="utf-8",
    )
    assert (
        cli_main(["live", "--stage", "live", "--reset-kill-switch", "--data-dir", str(tmp_path)])
        != 0
    )
    # Kill switch MUST remain active (not silently cleared!)
    assert json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))["active"] is True

    # GlobalKillSwitch trip (no target) also blocks one-shot `--reset-kill-switch` on live
    GlobalKillSwitch(tmp_path / "kill_switch.json").trip("global_loss")
    assert (
        cli_main(["live", "--stage", "live", "--reset-kill-switch", "--data-dir", str(tmp_path)])
        != 0
    )
    assert GlobalKillSwitch(tmp_path / "kill_switch.json").is_tripped() is True

    # Separate explicit `bot kill --reset` clears it and allows subsequent `bot live --stage live`
    assert cli_main(["kill", "--reset", "--data-dir", str(tmp_path)]) == 0
    assert cli_main(["live", "--stage", "live", "--data-dir", str(tmp_path)]) == 0


# ---------------------------------------------------------------------------
# Weld 2: Hardened Watchdog (ops/alerts.py)
# ---------------------------------------------------------------------------


def test_ops_watchdog_corrupt_json_stale_news_live_token_disk_and_heartbeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    et = ZoneInfo("America/New_York")
    post_close = datetime(2026, 12, 16, 16, 20, tzinfo=et)

    def _write_fresh_state(base: Path) -> None:
        (base / "etf_paper_state.json").write_text(
            json.dumps({"last_trade_date": "2026-12-16", "halted": False}), encoding="utf-8"
        )
        (base / "news_shield_latest.json").write_text(
            json.dumps(
                {
                    "status": "GREEN",
                    "vix": 18.0,
                    "vix3m": 20.0,
                    "error": None,
                    "evaluated_at_utc": post_close.astimezone(timezone.utc).isoformat(),
                }
            ),
            encoding="utf-8",
        )

    # 1. Corrupt state file -> CRITICAL (fail-closed, never silently skipped)
    d_corrupt = tmp_path / "corrupt"
    d_corrupt.mkdir()
    _write_fresh_state(d_corrupt)
    (d_corrupt / "core_blend_paper_state.json").write_text("{broken json", encoding="utf-8")
    rep_corrupt = evaluate_ops_health(d_corrupt, now_et=post_close, env={})
    assert rep_corrupt.overall_status == "CRITICAL"
    by_name = {c.name: c for c in rep_corrupt.checks}
    assert by_name["cron_core_blend"].severity == "CRITICAL"
    assert by_name["cron_core_blend"].ok is False

    # 2. Stale news_shield_latest.json (>24h old) -> WARNING
    d_stale = tmp_path / "stale_news"
    d_stale.mkdir()
    _write_fresh_state(d_stale)
    stale_ts = (post_close.astimezone(timezone.utc) - timedelta(hours=30)).isoformat()
    (d_stale / "news_shield_latest.json").write_text(
        json.dumps({"status": "GREEN", "vix": 18.0, "vix3m": 20.0, "evaluated_at_utc": stale_ts}),
        encoding="utf-8",
    )
    rep_stale = evaluate_ops_health(d_stale, now_et=post_close, env={})
    assert rep_stale.overall_status == "WARNING"
    assert {c.name: c for c in rep_stale.checks}["news_shield"].ok is False

    # 3. Missing schwab_token.json with LIVE_TRADING_CONFIRMED=true -> CRITICAL
    d_live = tmp_path / "live_missing_tok"
    d_live.mkdir()
    _write_fresh_state(d_live)
    rep_live_missing = evaluate_ops_health(
        d_live,
        now_et=post_close,
        env={"LIVE_TRADING_CONFIRMED": "true"},
    )
    assert rep_live_missing.overall_status == "CRITICAL"
    assert {c.name: c for c in rep_live_missing.checks}["schwab_oauth"].severity == "CRITICAL"

    # Non-live missing token stays OK/INFO
    rep_paper_ok = evaluate_ops_health(d_live, now_et=post_close, env={})
    assert rep_paper_ok.overall_status == "OK"

    # 4. Low disk free (< 500 MiB) -> CRITICAL
    usage_tuple = namedtuple("usage", ["total", "used", "free"])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: usage_tuple(10 * 1024**3, 9 * 1024**3, 100 * 1024 * 1024),
    )
    rep_disk = evaluate_ops_health(d_live, now_et=post_close, env={})
    assert rep_disk.overall_status == "CRITICAL"
    assert {c.name: c for c in rep_disk.checks}["disk_free"].severity == "CRITICAL"
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: usage_tuple(10 * 1024**3, 1 * 1024**3, 9 * 1024**3),
    )

    # 5. follow_redirects=False enforced on ALL httpx.Client calls + OPS_HEARTBEAT_URL only on notify=True & OK
    client_kwargs: list[dict] = []
    hb_gets: list[str] = []
    head_calls: list[str] = []
    head_mode = {"state": "ok"}

    class _FakeResp:
        def __init__(self, headers: dict[str, str] | None = None) -> None:
            self.headers = headers or {}

        def raise_for_status(self) -> None:
            return None

    class _SpyClient:
        def __init__(self, *args, **kwargs) -> None:
            client_kwargs.append(dict(kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            return _FakeResp()

        def get(self, url, **kwargs):
            hb_gets.append(url)
            return _FakeResp()

        def head(self, url, **kwargs):
            head_calls.append(url)
            if head_mode["state"] == "unreachable":
                raise httpx.ConnectError("dns_fail")
            if head_mode["state"] == "skewed":
                return _FakeResp({"Date": "Wed, 16 Dec 2026 21:20:15 GMT"})
            return _FakeResp({"Date": "Wed, 16 Dec 2026 21:20:01 GMT"})

    monkeypatch.setattr(httpx, "Client", _SpyClient)
    dispatch_ops_alert(
        "Redirect Test",
        "Check follow_redirects=False",
        severity="WARNING",
        data_dir=d_live,
        env={
            "OPS_ALERT_WEBHOOK_URL": "https://hooks.example.test/a",
            "OPS_ALERT_NTFY_URL": "https://ntfy.example.test/b",
            "OPS_TELEGRAM_BOT_TOKEN": "123:tok",
            "OPS_TELEGRAM_CHAT_ID": "456",
        },
    )
    assert len(client_kwargs) == 3
    assert all(kw.get("follow_redirects") is False for kw in client_kwargs)

    # Heartbeat MUST NOT fire when notify=False, even when overall_status == OK
    hb_url = "https://hc-ping.example.test/deadman-ok"
    rep_hb_nonotify = evaluate_ops_health(
        d_live,
        now_et=post_close,
        notify=False,
        env={"OPS_HEARTBEAT_URL": hb_url},
    )
    assert rep_hb_nonotify.overall_status == "OK"
    assert hb_gets == []

    # Heartbeat fires when notify=True AND overall_status == OK
    rep_hb_ok = evaluate_ops_health(
        d_live,
        now_et=post_close,
        notify=True,
        env={"OPS_HEARTBEAT_URL": hb_url},
    )
    assert rep_hb_ok.overall_status == "OK"
    assert "heartbeat" in rep_hb_ok.alerts_dispatched
    assert hb_gets == [hb_url]
    assert client_kwargs[-1].get("follow_redirects") is False

    # Heartbeat stays SILENT when status != OK (even with notify=True)
    hb_gets.clear()
    rep_hb_fail = evaluate_ops_health(
        d_stale,
        now_et=post_close,
        notify=True,
        env={"OPS_HEARTBEAT_URL": hb_url},
    )
    assert rep_hb_fail.overall_status == "WARNING"
    assert hb_gets == []

    # 6. OPS_CLOCK_REF_URL HEAD check (timeout=3.0, follow_redirects=False): OK, skewed -> CRITICAL, unreachable -> CRITICAL
    clk_url = "https://clock-ref.example.test/"
    head_mode["state"] = "ok"
    rep_clk_ok = evaluate_ops_health(d_live, now_et=post_close, env={"OPS_CLOCK_REF_URL": clk_url})
    assert rep_clk_ok.overall_status == "OK"
    assert head_calls[-1] == clk_url
    assert client_kwargs[-1].get("follow_redirects") is False
    assert client_kwargs[-1].get("timeout") == pytest.approx(3.0)

    head_mode["state"] = "skewed"
    rep_clk_skew = evaluate_ops_health(d_live, now_et=post_close, env={"OPS_CLOCK_REF_URL": clk_url})
    assert rep_clk_skew.overall_status == "CRITICAL"
    assert {c.name: c for c in rep_clk_skew.checks}["clock_drift"].severity == "CRITICAL"

    head_mode["state"] = "unreachable"
    rep_clk_down = evaluate_ops_health(d_live, now_et=post_close, env={"OPS_CLOCK_REF_URL": clk_url})
    assert rep_clk_down.overall_status == "CRITICAL"
    assert {c.name: c for c in rep_clk_down.checks}["clock_drift"].severity == "CRITICAL"

    # 7. required_tracks emits CRITICAL when a required track state file is missing/deleted
    d_empty = tmp_path / "missing_required"
    d_empty.mkdir()
    rep_missing_req = evaluate_ops_health(
        d_empty,
        now_et=post_close,
        env={},
        required_tracks=("track_a_etf",),
    )
    assert rep_missing_req.overall_status == "CRITICAL"
    assert {c.name: c for c in rep_missing_req.checks}["cron_track_a_etf"].severity == "CRITICAL"


def test_check_clock_drift_seconds_validates_and_fails_closed() -> None:
    ref_utc = datetime(2026, 12, 16, 21, 20, 0, tzinfo=timezone.utc)
    # Within 2.0s threshold
    ok_close, drift_close = check_clock_drift_seconds(
        "Wed, 16 Dec 2026 21:20:01 GMT",
        max_drift_sec=2.0,
        now_utc=ref_utc,
    )
    assert ok_close is True
    assert drift_close == pytest.approx(1.0)

    # Exceeds 2.0s threshold
    ok_skew, drift_skew = check_clock_drift_seconds(
        "Wed, 16 Dec 2026 21:20:07 GMT",
        max_drift_sec=2.0,
        now_utc=ref_utc,
    )
    assert ok_skew is False
    assert drift_skew == pytest.approx(7.0)

    # Malformed / empty dates fail closed
    for bad in ("", "not-a-date", "2026-99-99"):
        ok_bad, drift_bad = check_clock_drift_seconds(bad, max_drift_sec=2.0, now_utc=ref_utc)
        assert ok_bad is False
        assert drift_bad == float("inf")


# ---------------------------------------------------------------------------
# Weld 3: Crash-Proof Cron Wrappers (ETF & Futures)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script_name", "mod_name"),
    [
        ("run_etf_paper_daily.py", "ironvault_etf_cron"),
        ("run_futures_paper_daily.py", "ironvault_fut_cron"),
    ],
)
def test_cron_wrappers_alert_on_uncaught_crash_and_lock_contention(
    script_name: str,
    mod_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module(script_name, mod_name)
    monkeypatch.setenv("SCHWAB_BOT_DISABLE_DOTENV", "1")
    monkeypatch.setattr(mod, "should_run_now", lambda now_et, slot, force=False: (True, "forced"))

    # 1. Lock contention -> dispatches WARNING alert (cron_lock_contention)
    d_lock = tmp_path / f"{mod_name}_lock"
    d_lock.mkdir()

    @contextlib.contextmanager
    def _contended_lock(_path):
        yield False

    monkeypatch.setattr(mod, "_try_process_lock", _contended_lock)
    rc_lock = mod.main(["--slot", "regular", "--data-dir", str(d_lock)])
    assert rc_lock == 2
    alert_lines = (d_lock / "ops_alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(alert_lines) == 1
    rec = json.loads(alert_lines[0])
    assert rec["severity"] == "WARNING"
    assert "cron_lock_contention" in rec["title"]

    # 2. Unix SIGALRM timeout guard sets alarm(600) and always clears alarm(0) in finally
    alarm_calls: list[int] = []
    registered_handlers: list[object] = []
    monkeypatch.setattr(mod.signal, "SIGALRM", 14, raising=False)
    monkeypatch.setattr(mod.signal, "alarm", lambda sec: alarm_calls.append(sec) or 0, raising=False)
    monkeypatch.setattr(
        mod.signal,
        "signal",
        lambda sig, handler: (registered_handlers.append(handler), object())[1],
        raising=False,
    )

    d_ok = tmp_path / f"{mod_name}_ok"
    d_ok.mkdir()

    @contextlib.contextmanager
    def _acquired_lock(_path):
        yield True

    monkeypatch.setattr(mod, "_try_process_lock", _acquired_lock)
    monkeypatch.setattr(mod, "bot_main", lambda _argv: 0)
    assert mod.main(["--slot", "regular", "--data-dir", str(d_ok)]) == 0
    assert alarm_calls == [600, 0]
    assert len(registered_handlers) == 2

    # 3. Uncaught crash inside runner -> clears alarm(0), dispatches CRITICAL alert AND re-raises
    alarm_calls.clear()
    d_crash = tmp_path / f"{mod_name}_crash"
    d_crash.mkdir()

    def _boom(_argv):
        raise RuntimeError("simulated_oome_or_broker_crash")

    monkeypatch.setattr(mod, "bot_main", _boom)
    with pytest.raises(RuntimeError, match="simulated_oome_or_broker_crash"):
        mod.main(["--slot", "regular", "--data-dir", str(d_crash)])

    assert alarm_calls == [600, 0]
    crash_lines = (d_crash / "ops_alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(crash_lines) == 1
    crash_rec = json.loads(crash_lines[0])
    assert crash_rec["severity"] == "CRITICAL"
    assert "simulated_oome_or_broker_crash" in crash_rec["message"]


# ---------------------------------------------------------------------------
# Weld 4: Tightened AST Allowlist, Cargo/build.rs Supply-Chain Guard & BotConfig Ceilings
# ---------------------------------------------------------------------------


def test_ast_pure_stdlib_allowlist_and_banned_dynamic_calls() -> None:
    import sys

    rp_path = _REPO_ROOT / "tests" / "test_rust_portability.py"
    spec = importlib.util.spec_from_file_location("ironvault_rust_portability", rp_path)
    assert spec is not None and spec.loader is not None
    rp_mod = importlib.util.module_from_spec(spec)
    sys.modules["ironvault_rust_portability"] = rp_mod
    spec.loader.exec_module(rp_mod)
    _audit_pure_stdlib_source = rp_mod._audit_pure_stdlib_source

    # Safe math module passes
    bad_imp, bad_call = _audit_pure_stdlib_source("import math\nfrom dataclasses import dataclass\n")
    assert bad_imp == set()
    assert bad_call == set()

    # Dangerous stdlib modules blocked by strict allowlist
    for dangerous_mod in ("socket", "http", "ssl", "subprocess", "importlib", "urllib", "os"):
        bad_imp, _ = _audit_pure_stdlib_source(f"import {dangerous_mod}\n")
        assert dangerous_mod in bad_imp

    # Core forbidden set also blocks system/network/dynamic modules
    for dangerous_core in (
        "socket",
        "http",
        "ssl",
        "subprocess",
        "importlib",
        "os",
        "ctypes",
        "pickle",
        "builtins",
        "asyncio",
    ):
        assert dangerous_core in rp_mod._FORBIDDEN_CORE

    # Dynamic code execution / introspection / file-open bypass calls banned
    for expr, name in (
        ("__import__('os')", "__import__"),
        ("eval('1+1')", "eval"),
        ("exec('pass')", "exec"),
        ("compile('1', '<x>', 'eval')", "compile"),
        ("getattr(x, 'y')", "getattr"),
        ("open('/etc/passwd')", "open"),
        ("globals()", "globals"),
        ("locals()", "locals"),
        ("vars()", "vars"),
        ("breakpoint()", "breakpoint"),
    ):
        _, bad_call = _audit_pure_stdlib_source(f"x = {expr}\n")
        assert name in bad_call


def test_rust_manifest_tomllib_and_no_build_rs() -> None:
    manifest_path = _REPO_ROOT / "rust" / "schwab_core" / "Cargo.toml"
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    assert not manifest.get("dependencies", {})
    assert not manifest.get("dev-dependencies", {})
    assert not manifest.get("build-dependencies", {})
    for forbidden_top in ("patch", "replace", "workspace"):
        assert forbidden_top not in manifest
    assert not (manifest_path.parent / "build.rs").exists()
    assert not (manifest_path.parent / ".cargo").exists()
    assert "build" not in (manifest.get("package") or {})


def test_bot_config_hard_upper_bounds() -> None:
    # Boundary values accepted
    ok_cfg = BotConfig(
        daily_max_loss_pct=0.05,
        max_spread_pct=0.05,
        scanner_max_spread_pct=0.05,
        min_reward_to_cost_ratio=1.0,
        max_quote_age_ms=30_000,
        max_exit_slippage_pct=0.05,
        disaster_stop_pct=0.15,
    )
    assert ok_cfg.daily_max_loss_pct == pytest.approx(0.05)
    assert ok_cfg.scanner_max_spread_pct == pytest.approx(0.05)
    assert ok_cfg.min_reward_to_cost_ratio == pytest.approx(1.0)
    assert ok_cfg.max_quote_age_ms == 30_000
    assert ok_cfg.disaster_stop_pct == pytest.approx(0.15)

    # Excessively loose / tampered bounds rejected
    with pytest.raises(ValidationError):
        BotConfig(daily_max_loss_pct=0.051)
    with pytest.raises(ValidationError):
        BotConfig(max_spread_pct=0.051)
    with pytest.raises(ValidationError):
        BotConfig(scanner_max_spread_pct=0.051)
    with pytest.raises(ValidationError):
        BotConfig(min_reward_to_cost_ratio=0.99)
    with pytest.raises(ValidationError):
        BotConfig(max_quote_age_ms=30_001)
    with pytest.raises(ValidationError):
        BotConfig(max_exit_slippage_pct=0.051)
    with pytest.raises(ValidationError):
        BotConfig(disaster_stop_pct=0.151)
