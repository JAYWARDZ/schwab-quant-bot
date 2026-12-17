"""Unit tests for Ops Alerting, Dead-Man Health Watchdog, OAuth <48h warnings, and UI passcode lockdown."""

from __future__ import annotations

import json
import time as py_time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from schwab_bot.ops import dispatch_ops_alert, evaluate_ops_health, expected_latest_trading_date


def test_ops_health_detects_ok_oauth_48h_warning_expired_token_and_missed_cron(tmp_path: Path) -> None:
    et = ZoneInfo("America/New_York")
    post_close = datetime(2026, 12, 16, 16, 20, tzinfo=et)
    assert expected_latest_trading_date(post_close).isoformat() == "2026-12-16"

    # 1. All fresh -> OK
    (tmp_path / "etf_paper_state.json").write_text(
        json.dumps({"last_trade_date": "2026-12-16", "halted": False}), encoding="utf-8"
    )
    (tmp_path / "core_blend_paper_state.json").write_text(
        json.dumps({"last_trade_date": "2026-12-16"}), encoding="utf-8"
    )
    (tmp_path / "news_shield_latest.json").write_text(
        json.dumps({"status": "GREEN", "vix": 23.4, "vix3m": 24.3, "error": None}), encoding="utf-8"
    )
    rep_ok = evaluate_ops_health(tmp_path, now_et=post_close, token_warn_hours=48.0, notify=False)
    assert rep_ok.overall_status == "OK"
    assert (tmp_path / "ops_health_latest.json").exists()

    # 2. Schwab refresh token with ~30h left (<= 48h warn threshold) -> WARNING
    now_ep = py_time.time()
    (tmp_path / "schwab_token.json").write_text(
        json.dumps(
            {
                "creation_timestamp": now_ep - (7.0 * 24 - 30.0) * 3600.0,
                "token": {"expires_at": now_ep + 1000.0},
            }
        ),
        encoding="utf-8",
    )
    rep_warn = evaluate_ops_health(tmp_path, now_et=post_close, token_warn_hours=48.0, notify=True, env={})
    assert rep_warn.overall_status == "WARNING"
    assert "local_jsonl" in rep_warn.alerts_dispatched
    assert (tmp_path / "ops_alerts.jsonl").exists()

    # 3. Missed Track A cron (still on 2026-12-15 after 16:15 ET on 12/16) -> CRITICAL
    (tmp_path / "etf_paper_state.json").write_text(
        json.dumps({"last_trade_date": "2026-12-15", "halted": False}), encoding="utf-8"
    )
    rep_crit = evaluate_ops_health(tmp_path, now_et=post_close, token_warn_hours=48.0, notify=False)
    assert rep_crit.overall_status == "CRITICAL"
    by_name = {c.name: c for c in rep_crit.checks}
    assert by_name["cron_track_a_etf"].ok is False
    assert by_name["cron_track_a_etf"].severity == "CRITICAL"


def test_dispatch_ops_alert_pushes_channels_and_redacts_secrets_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

    class _MockClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, content=None, headers=None):
            calls.append({"url": url, "json": json, "content": content, "headers": headers})
            if "api.telegram.org" in url:
                raise httpx.HTTPError(f"failed posting to {url}")
            return _FakeResp()

    monkeypatch.setattr(httpx, "Client", _MockClient)
    tg_secret = "123456:ABC_SUPER_SECRET_BOT_TOKEN"
    channels = dispatch_ops_alert(
        "Test Alert",
        "OAuth token < 48h",
        severity="WARNING",
        data_dir=tmp_path,
        env={
            "OPS_ALERT_WEBHOOK_URL": "https://hooks.example.test/secret_wh",
            "OPS_ALERT_NTFY_URL": "https://ntfy.example.test/my_topic",
            "OPS_TELEGRAM_BOT_TOKEN": tg_secret,
            "OPS_TELEGRAM_CHAT_ID": "99999",
        },
    )
    assert "webhook" in channels
    assert "ntfy" in channels
    assert "local_jsonl" in channels
    assert "telegram" not in channels  # failed cleanly without crashing
    log_text = (tmp_path / "ops_alerts.jsonl").read_text(encoding="utf-8")
    assert tg_secret not in log_text
    assert "[REDACTED]" in log_text


def test_streamlit_ui_passcode_locks_kill_switch_and_require_login(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    (tmp_path / "kill_switch.json").write_text(json.dumps({"active": True}), encoding="utf-8")
    monkeypatch.setenv("SCHWAB_BOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCHWAB_UI_PASSCODE", "hunter2-sqb")
    monkeypatch.delenv("SCHWAB_UI_REQUIRE_LOGIN", raising=False)
    app_path = Path(__file__).resolve().parents[1] / "src" / "schwab_bot" / "ui" / "app.py"

    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run(timeout=20)
    assert list(at.exception) == []

    # Even with confirmation checked, Reset Kill Switch MUST fail without passcode
    at.checkbox(key="chk_confirm_kill_switch").set_value(True).run(timeout=20)
    next(b for b in at.button if b.key == "btn_reset_kill_switch").click().run(timeout=20)
    assert json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))["active"] is True

    # Entering correct operator passcode unlocks Reset Kill Switch
    at.text_input(key="ui_operator_passcode").set_value("hunter2-sqb").run(timeout=20)
    next(b for b in at.button if b.key == "btn_reset_kill_switch").click().run(timeout=20)
    assert json.loads((tmp_path / "kill_switch.json").read_text(encoding="utf-8"))["active"] is False

    # When SCHWAB_UI_REQUIRE_LOGIN=true, entire dashboard stops before rendering tabs
    monkeypatch.setenv("SCHWAB_UI_REQUIRE_LOGIN", "true")
    at_locked = AppTest.from_file(str(app_path), default_timeout=20)
    at_locked.run(timeout=20)
    assert list(at_locked.exception) == []
    assert len(list(at_locked.tabs)) == 0
