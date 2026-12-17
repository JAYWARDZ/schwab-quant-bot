"""Out-of-band Ops Alerting (Webhook / ntfy / Telegram) & Dead-Man Health Watchdog.

Monitors Mission Gate operational safety invariants:
1. Emergency Kill Switch / paper halt status.
2. Schwab 7-day OAuth refresh-token countdown (WARNING <48h, CRITICAL <=0h).
3. Dead-man cron freshness across Track A, Core Blend, Wheel, Track B, and Track C.
4. Defensive News/VIX Shield RED alerts or live fetch errors.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx

from schwab_bot.adapters.schwab_adapter import inspect_schwab_token
from schwab_bot.engine.ledger import UsMarketCalendar

AlertSeverity = Literal["INFO", "WARNING", "CRITICAL"]
_ET_TZ = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class OpsCheckItem:
    name: str
    severity: AlertSeverity
    ok: bool
    detail: str


@dataclass
class OpsHealthReport:
    checked_at_utc: str
    expected_trade_date: str
    overall_status: Literal["OK", "WARNING", "CRITICAL"]
    checks: list[OpsCheckItem] = field(default_factory=list)
    alerts_dispatched: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _redact(text: str, secrets: list[str]) -> str:
    out = text
    for sec in secrets:
        if sec:
            out = out.replace(sec, "[REDACTED]")
    out = re.sub(r"(bot)[0-9]+:[A-Za-z0-9_-]+", r"\1[REDACTED]", out)
    out = re.sub(r"(apiKey=)[^&\s'\"]+", r"\1[REDACTED]", out, flags=re.IGNORECASE)
    return out


def expected_latest_trading_date(now_et: datetime) -> date:
    """Return the latest NYSE trading date that should already have completed daily cron runs."""
    cal = UsMarketCalendar()
    cur_et = now_et.astimezone(_ET_TZ)
    today = cur_et.date()
    if cal.is_trading_day(today):
        cutoff = time(13, 15) if cal.is_early_close(today) else time(16, 15)
        if cur_et.time() >= cutoff:
            return today
    d = today - timedelta(days=1)
    for _ in range(10):
        if cal.is_trading_day(d):
            return d
        d -= timedelta(days=1)
    return today


def dispatch_ops_alert(
    title: str,
    message: str,
    *,
    severity: AlertSeverity = "WARNING",
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float = 10.0,
) -> list[str]:
    """Log an ops alert locally and push to any configured out-of-band channels."""
    env_map = os.environ if env is None else env
    now_iso = datetime.now(timezone.utc).isoformat()
    dispatched: list[str] = []
    errors: list[str] = []

    webhook_url = env_map.get("OPS_ALERT_WEBHOOK_URL", "").strip()
    ntfy_url = env_map.get("OPS_ALERT_NTFY_URL", "").strip()
    tg_token = env_map.get("OPS_TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = env_map.get("OPS_TELEGRAM_CHAT_ID", "").strip()
    secrets = [webhook_url, ntfy_url, tg_token]

    formatted = f"[{severity}] {title}\n{message}"

    if webhook_url:
        try:
            with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
                resp = client.post(
                    webhook_url,
                    json={
                        "severity": severity,
                        "title": title,
                        "message": message,
                        "text": formatted,     # Slack-compatible
                        "content": formatted,  # Discord-compatible
                        "ts_utc": now_iso,
                    },
                )
                resp.raise_for_status()
            dispatched.append("webhook")
        except Exception as exc:
            errors.append(f"webhook: {_redact(f'{type(exc).__name__}: {exc}', secrets)}")

    if ntfy_url:
        try:
            prio = "urgent" if severity == "CRITICAL" else ("high" if severity == "WARNING" else "default")
            with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
                resp = client.post(
                    ntfy_url,
                    content=message.encode("utf-8"),
                    headers={"Title": f"[{severity}] {title}", "Priority": prio},
                )
                resp.raise_for_status()
            dispatched.append("ntfy")
        except Exception as exc:
            errors.append(f"ntfy: {_redact(f'{type(exc).__name__}: {exc}', secrets)}")

    if tg_token and tg_chat:
        try:
            with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
                resp = client.post(
                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                    json={"chat_id": tg_chat, "text": formatted},
                )
                resp.raise_for_status()
            dispatched.append("telegram")
        except Exception as exc:
            errors.append(f"telegram: {_redact(f'{type(exc).__name__}: {exc}', secrets)}")

    if data_dir is not None:
        log_path = Path(data_dir) / "ops_alerts.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts_utc": now_iso,
            "severity": severity,
            "title": title,
            "message": message,
            "channels": dispatched,
            "errors": errors,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        dispatched.append("local_jsonl")

    return dispatched


def evaluate_ops_health(
    data_dir: Path,
    *,
    now_et: datetime | None = None,
    token_warn_hours: float = 48.0,
    notify: bool = False,
    env: Mapping[str, str] | None = None,
) -> OpsHealthReport:
    """Evaluate all Mission Gate operational health checks and optionally dispatch alerts."""
    data_dir = Path(data_dir)
    cur_et = (
        now_et.astimezone(_ET_TZ)
        if now_et is not None
        else datetime.now(timezone.utc).astimezone(_ET_TZ)
    )
    expected_td = expected_latest_trading_date(cur_et)
    expected_iso = expected_td.isoformat()
    checks: list[OpsCheckItem] = []

    # 1. Kill switch & halt state
    ks = _read_json(data_dir / "kill_switch.json")
    etf_state = _read_json(data_dir / "etf_paper_state.json")
    if (ks and ks.get("active") is True) or (etf_state and etf_state.get("halted") is True):
        checks.append(
            OpsCheckItem(
                name="kill_switch",
                severity="CRITICAL",
                ok=False,
                detail="Emergency kill switch or ETF paper halt is ACTIVE.",
            )
        )
    else:
        checks.append(
            OpsCheckItem(
                name="kill_switch",
                severity="INFO",
                ok=True,
                detail="Kill switch disarmed; runners unhalted.",
            )
        )

    # 2. Schwab 7-day OAuth refresh token countdown (<48h warning, <=0h critical)
    tok_path = data_dir / "schwab_token.json"
    if tok_path.exists():
        try:
            st = inspect_schwab_token(tok_path)
            rem_h = float(st.refresh_expires_in_hours)
            if rem_h <= 0.0:
                checks.append(
                    OpsCheckItem(
                        name="schwab_oauth",
                        severity="CRITICAL",
                        ok=False,
                        detail="Schwab OAuth refresh token EXPIRED — run `bot schwab-auth` immediately.",
                    )
                )
            elif rem_h <= float(token_warn_hours):
                checks.append(
                    OpsCheckItem(
                        name="schwab_oauth",
                        severity="WARNING",
                        ok=False,
                        detail=f"Schwab OAuth refresh token expires in {rem_h:.1f}h (<={token_warn_hours:.0f}h threshold).",
                    )
                )
            else:
                checks.append(
                    OpsCheckItem(
                        name="schwab_oauth",
                        severity="INFO",
                        ok=True,
                        detail=f"Schwab OAuth healthy ({rem_h:.1f}h refresh remaining).",
                    )
                )
        except Exception as exc:
            checks.append(
                OpsCheckItem(
                    name="schwab_oauth",
                    severity="CRITICAL",
                    ok=False,
                    detail=f"Schwab token file unreadable/corrupt: {exc}",
                )
            )
    else:
        checks.append(
            OpsCheckItem(
                name="schwab_oauth",
                severity="INFO",
                ok=True,
                detail="No schwab_token.json yet (Stage 2 paper mode / awaiting Schwab API approval).",
            )
        )

    # 3. Dead-man cron freshness across all scheduled paper tracks
    monitored_tracks: tuple[tuple[str, str, AlertSeverity], ...] = (
        ("track_a_etf", "etf_paper_state.json", "CRITICAL"),
        ("core_blend", "core_blend_paper_state.json", "WARNING"),
        ("wheel_paper", "wheel_paper_state.json", "WARNING"),
        ("track_c_futures", "futures_paper_state.json", "WARNING"),
        ("track_b_kalshi", "kalshi_paper_portfolio_state.json", "WARNING"),
    )
    for track_name, fname, miss_sev in monitored_tracks:
        st_obj = _read_json(data_dir / fname)
        if st_obj is None:
            continue
        last_td = str(st_obj.get("last_trade_date") or "")
        if not last_td or last_td < expected_iso:
            checks.append(
                OpsCheckItem(
                    name=f"cron_{track_name}",
                    severity=miss_sev,
                    ok=False,
                    detail=f"{track_name} stale: last_trade_date={last_td or 'none'} < expected {expected_iso}.",
                )
            )
        else:
            checks.append(
                OpsCheckItem(
                    name=f"cron_{track_name}",
                    severity="INFO",
                    ok=True,
                    detail=f"{track_name} fresh through {last_td}.",
                )
            )

    # 4. Live News/VIX Shield posture & error check
    ns = _read_json(data_dir / "news_shield_latest.json")
    if ns is not None:
        ns_status = str(ns.get("status", "GREEN")).upper()
        ns_err = ns.get("error")
        if ns_status == "RED" or ns_err:
            checks.append(
                OpsCheckItem(
                    name="news_shield",
                    severity="WARNING",
                    ok=False,
                    detail=f"News Shield {ns_status}" + (f" | error={ns_err}" if ns_err else ""),
                )
            )
        else:
            checks.append(
                OpsCheckItem(
                    name="news_shield",
                    severity="INFO",
                    ok=True,
                    detail=f"News Shield {ns_status} (VIX={ns.get('vix')}, VIX3M={ns.get('vix3m')}).",
                )
            )

    has_crit = any(not c.ok and c.severity == "CRITICAL" for c in checks)
    has_warn = any(not c.ok and c.severity == "WARNING" for c in checks)
    overall: Literal["OK", "WARNING", "CRITICAL"] = (
        "CRITICAL" if has_crit else ("WARNING" if has_warn else "OK")
    )

    dispatched: list[str] = []
    if notify and overall != "OK":
        failed_lines = [f"- [{c.severity}] {c.name}: {c.detail}" for c in checks if not c.ok]
        dispatched = dispatch_ops_alert(
            f"SQB Ops Health {overall} ({expected_iso})",
            "\n".join(failed_lines),
            severity=overall,
            data_dir=data_dir,
            env=env,
        )

    report = OpsHealthReport(
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        expected_trade_date=expected_iso,
        overall_status=overall,
        checks=checks,
        alerts_dispatched=dispatched,
    )
    _write_json(data_dir / "ops_health_latest.json", report.to_dict())
    return report
