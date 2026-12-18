"""Out-of-band Ops Alerting (Webhook / ntfy / Telegram) & Dead-Man Health Watchdog.

Monitors Mission Gate operational safety invariants:
1. Emergency Kill Switch / paper halt status.
2. Schwab 7-day OAuth refresh-token countdown (WARNING <48h, CRITICAL <=0h).
3. Dead-man cron freshness across Track A, Core Blend, Wheel, Track B, and Track C.
4. Defensive News/VIX Shield RED alerts or live fetch errors.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import time as py_time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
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


def _read_json_strict(path: Path) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Read a JSON object fail-closed, distinguishing missing files from corrupt ones."""
    if not path.exists():
        return False, None, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return True, None, f"{type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return True, None, f"expected JSON object, got {type(raw).__name__}"
    return True, raw, None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def check_clock_drift_seconds(
    server_http_date: str,
    max_drift_sec: float = 2.0,
    *,
    now_utc: datetime | None = None,
) -> tuple[bool, float]:
    """Validate local UTC clock against an authoritative HTTP Date header (fail-closed)."""
    if not isinstance(server_http_date, str) or not server_http_date.strip():
        return False, float("inf")
    if not isinstance(max_drift_sec, (int, float)) or isinstance(max_drift_sec, bool):
        return False, float("inf")
    if not math.isfinite(max_drift_sec) or max_drift_sec < 0.0:
        return False, float("inf")

    raw = server_http_date.strip()
    server_dt: datetime | None = None
    try:
        server_dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        server_dt = None
    if server_dt is None:
        try:
            server_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return False, float("inf")

    if server_dt.tzinfo is None:
        server_dt = server_dt.replace(tzinfo=timezone.utc)
    else:
        server_dt = server_dt.astimezone(timezone.utc)

    local_dt = (
        datetime.now(timezone.utc)
        if now_utc is None
        else (now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc))
    )
    drift_sec = abs((local_dt - server_dt).total_seconds())
    return (drift_sec <= float(max_drift_sec)), drift_sec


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
            with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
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
            with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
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
            with httpx.Client(timeout=timeout_sec, follow_redirects=False) as client:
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
    required_tracks: tuple[str, ...] = (),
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

    env_map = os.environ if env is None else env
    live_confirmed = env_map.get("LIVE_TRADING_CONFIRMED", "").strip().lower() == "true"

    # 1. Kill switch & halt state (fail-closed on corrupt/ambiguous JSON)
    ks_exists, ks, ks_err = _read_json_strict(data_dir / "kill_switch.json")
    etf_exists, etf_state, etf_err = _read_json_strict(data_dir / "etf_paper_state.json")
    ks_tripped = False
    if ks_exists:
        if ks_err is not None or ks is None:
            ks_tripped = True
        elif ks.get("active") is True or ks.get("tripped") is True:
            ks_tripped = True
        elif not (
            ("active" in ks or "tripped" in ks)
            and ks.get("active", False) is False
            and ks.get("tripped", False) is False
        ):
            ks_tripped = True
    etf_halted = bool(etf_exists and (etf_err is not None or etf_state is None or etf_state.get("halted") is True))
    if ks_tripped or etf_halted:
        detail_parts: list[str] = []
        if ks_exists and (ks_err is not None or ks is None):
            detail_parts.append(f"kill_switch.json unreadable/corrupt (fail-closed): {ks_err}")
        elif ks_tripped:
            detail_parts.append("Emergency kill switch is ACTIVE.")
        if etf_exists and (etf_err is not None or etf_state is None):
            detail_parts.append(f"etf_paper_state.json unreadable/corrupt (fail-closed): {etf_err}")
        elif etf_halted:
            detail_parts.append("ETF paper halt is ACTIVE.")
        checks.append(
            OpsCheckItem(
                name="kill_switch",
                severity="CRITICAL",
                ok=False,
                detail=" ".join(detail_parts),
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
    elif live_confirmed:
        checks.append(
            OpsCheckItem(
                name="schwab_oauth",
                severity="CRITICAL",
                ok=False,
                detail="LIVE_TRADING_CONFIRMED=true but schwab_token.json is MISSING — run `bot schwab-auth` immediately.",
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

    # 3. Dead-man cron freshness across all scheduled paper tracks (fail-closed on corrupt JSON)
    monitored_tracks: tuple[tuple[str, str, AlertSeverity], ...] = (
        ("track_a_etf", "etf_paper_state.json", "CRITICAL"),
        ("core_blend", "core_blend_paper_state.json", "WARNING"),
        ("wheel_paper", "wheel_paper_state.json", "WARNING"),
        ("track_c_futures", "futures_paper_state.json", "WARNING"),
        ("track_b_kalshi", "kalshi_paper_portfolio_state.json", "WARNING"),
    )
    required_set = {str(t).strip() for t in required_tracks if str(t).strip()}
    known_track_names = {t[0] for t in monitored_tracks}
    for unknown_req in sorted(required_set - known_track_names):
        checks.append(
            OpsCheckItem(
                name=f"cron_{unknown_req}",
                severity="CRITICAL",
                ok=False,
                detail=f"Unknown required track configured (fail-closed): {unknown_req}",
            )
        )
    for track_name, fname, miss_sev in monitored_tracks:
        exists, st_obj, read_err = _read_json_strict(data_dir / fname)
        if not exists:
            if track_name in required_set:
                checks.append(
                    OpsCheckItem(
                        name=f"cron_{track_name}",
                        severity="CRITICAL",
                        ok=False,
                        detail=f"Required track state file missing/deleted (fail-closed): {fname}",
                    )
                )
            continue
        if read_err is not None or st_obj is None:
            checks.append(
                OpsCheckItem(
                    name=f"cron_{track_name}",
                    severity="CRITICAL",
                    ok=False,
                    detail=f"{fname} unreadable/corrupt JSON (fail-closed): {read_err}",
                )
            )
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

    # 4. Live News/VIX Shield posture, corrupt JSON, error, and >24h staleness check
    ns_path = data_dir / "news_shield_latest.json"
    ns_exists, ns, ns_read_err = _read_json_strict(ns_path)
    if ns_exists:
        if ns_read_err is not None or ns is None:
            checks.append(
                OpsCheckItem(
                    name="news_shield",
                    severity="CRITICAL",
                    ok=False,
                    detail=f"news_shield_latest.json unreadable/corrupt JSON (fail-closed): {ns_read_err}",
                )
            )
        else:
            ns_status = str(ns.get("status", "GREEN")).upper()
            ns_err = ns.get("error")
            stale_detail: str | None = None
            raw_ts = ns.get("evaluated_at_utc") or ns.get("ts_utc") or ns.get("updated_at_utc")
            if raw_ts is not None:
                try:
                    parsed_ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                    if parsed_ts.tzinfo is None:
                        parsed_ts = parsed_ts.replace(tzinfo=timezone.utc)
                    age_sec = (cur_et.astimezone(timezone.utc) - parsed_ts.astimezone(timezone.utc)).total_seconds()
                    if age_sec > 24.0 * 3600.0:
                        stale_detail = f"stale ({age_sec / 3600.0:.1f}h old > 24.0h threshold)"
                except ValueError:
                    stale_detail = f"unparseable timestamp ({raw_ts!r})"
            else:
                try:
                    mtime_age_sec = py_time.time() - ns_path.stat().st_mtime
                    if mtime_age_sec > 24.0 * 3600.0:
                        stale_detail = f"stale file mtime ({mtime_age_sec / 3600.0:.1f}h old > 24.0h threshold)"
                except OSError:
                    pass

            if ns_status == "RED" or ns_err or stale_detail:
                parts = [f"News Shield {ns_status}"]
                if ns_err:
                    parts.append(f"error={ns_err}")
                if stale_detail:
                    parts.append(stale_detail)
                checks.append(
                    OpsCheckItem(
                        name="news_shield",
                        severity="WARNING",
                        ok=False,
                        detail=" | ".join(parts),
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

    # 5. Disk free space check (< 500 MiB -> CRITICAL)
    min_free_bytes = 500 * 1024 * 1024
    try:
        disk_target = data_dir if data_dir.exists() else (data_dir.parent if data_dir.parent.exists() else Path("."))
        free_bytes = int(shutil.disk_usage(disk_target).free)
        free_mib = free_bytes / (1024 * 1024)
        if free_bytes < min_free_bytes:
            checks.append(
                OpsCheckItem(
                    name="disk_free",
                    severity="CRITICAL",
                    ok=False,
                    detail=f"Low disk space on {disk_target}: {free_mib:.1f} MiB free (< 500.0 MiB threshold).",
                )
            )
        else:
            checks.append(
                OpsCheckItem(
                    name="disk_free",
                    severity="INFO",
                    ok=True,
                    detail=f"Disk space healthy ({free_mib:.1f} MiB free).",
                )
            )
    except OSError as exc:
        checks.append(
            OpsCheckItem(
                name="disk_free",
                severity="CRITICAL",
                ok=False,
                detail=f"Disk usage check failed (fail-closed): {exc}",
            )
        )

    # 6. Authoritative clock-drift validation when OPS_CLOCK_REF_URL is configured
    clock_ref_url = env_map.get("OPS_CLOCK_REF_URL", "").strip()
    if clock_ref_url:
        try:
            with httpx.Client(timeout=3.0, follow_redirects=False) as client:
                resp = client.head(clock_ref_url)
                resp.raise_for_status()
                server_date = resp.headers.get("Date") or resp.headers.get("date") or ""
            clk_ok, drift_sec = check_clock_drift_seconds(
                server_date,
                max_drift_sec=2.0,
                now_utc=cur_et.astimezone(timezone.utc),
            )
            if not clk_ok:
                drift_txt = f"{drift_sec:.2f}s" if math.isfinite(drift_sec) else "invalid/missing Date header"
                checks.append(
                    OpsCheckItem(
                        name="clock_drift",
                        severity="CRITICAL",
                        ok=False,
                        detail=f"Clock drift exceeded 2.0s threshold (fail-closed): {drift_txt}.",
                    )
                )
            else:
                checks.append(
                    OpsCheckItem(
                        name="clock_drift",
                        severity="INFO",
                        ok=True,
                        detail=f"Clock synchronized within {drift_sec:.2f}s (<= 2.0s threshold).",
                    )
                )
        except Exception as exc:
            checks.append(
                OpsCheckItem(
                    name="clock_drift",
                    severity="CRITICAL",
                    ok=False,
                    detail=f"Clock reference unreachable (fail-closed): {_redact(f'{type(exc).__name__}: {exc}', [clock_ref_url])}",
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
            env=env_map,
        )
    elif notify and overall == "OK":
        heartbeat_url = env_map.get("OPS_HEARTBEAT_URL", "").strip()
        if heartbeat_url:
            try:
                with httpx.Client(timeout=10.0, follow_redirects=False) as client:
                    resp = client.get(heartbeat_url)
                    resp.raise_for_status()
                dispatched.append("heartbeat")
            except Exception:
                # Never crash watchdog on transient heartbeat outage; dead-man receiver will alert if missed
                pass

    report = OpsHealthReport(
        checked_at_utc=datetime.now(timezone.utc).isoformat(),
        expected_trade_date=expected_iso,
        overall_status=overall,
        checks=checks,
        alerts_dispatched=dispatched,
    )
    _write_json(data_dir / "ops_health_latest.json", report.to_dict())
    return report
