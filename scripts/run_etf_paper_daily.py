#!/usr/bin/env python3
"""Holiday- and early-close-aware daily EOD ETF Swing Stage 2 paper runner.

Designed to be invoked by cron on weekdays at BOTH 12:50 ET (NYSE half-days) and
15:50 ET (standard NYSE sessions). Exits cleanly (code 0) when today is an NYSE
holiday or when the current trigger slot does not match today's close window.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from schwab_bot.cli import main as bot_main
from schwab_bot.config import load_dotenv_file
from schwab_bot.engine.ledger import UsMarketCalendar

_ET_TZ = ZoneInfo("America/New_York")


@contextlib.contextmanager
def _try_process_lock(lock_path: Path) -> Iterator[bool]:
    """Acquire a non-blocking cross-process file lock to prevent overlapping cron runs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = True
    try:
        try:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


@contextlib.contextmanager
def _execution_timeout(seconds: int = 600) -> Iterator[None]:
    """Enforce a Unix SIGALRM wall-clock timeout so wedged network calls cannot deadlock future crons."""
    if not (hasattr(signal, "SIGALRM") and hasattr(signal, "alarm")) or seconds <= 0:
        yield
        return

    def _on_alarm(_signum: int, _frame: object) -> None:
        raise TimeoutError(f"run_etf_paper_daily exceeded {seconds}s wall-clock timeout")

    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def should_run_now(now_et: datetime, *, slot: str, force: bool = False) -> tuple[bool, str]:
    """Return (should_run, reason) respecting NYSE holidays and 13:00 ET early closes."""
    cal = UsMarketCalendar()
    today = now_et.date()
    if force:
        return True, f"Forced run on {today.isoformat()}"
    if not cal.is_trading_day(today):
        return False, f"Skipped: {today.isoformat()} is not an NYSE trading day"
    is_half_day = cal.is_early_close(today)
    if slot == "early":
        if is_half_day:
            return True, f"Running early-close EOD paper step ({today.isoformat()}, 13:00 ET close)"
        return False, f"Skipped early slot: {today.isoformat()} is a regular 16:00 ET close"
    if slot == "regular":
        if is_half_day:
            return False, f"Skipped regular slot: {today.isoformat()} already closed early at 13:00 ET"
        return True, f"Running regular EOD paper step ({today.isoformat()}, 16:00 ET close)"
    return True, f"Running EOD paper step ({today.isoformat()}, slot={slot})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scheduled daily ETF EOD paper runner")
    parser.add_argument("--slot", choices=["early", "regular", "any"], default="any")
    parser.add_argument("--source", choices=["auto", "yahoo", "polygon", "stooq", "cache"], default="yahoo")
    parser.add_argument("--control", choices=["auto", "manual"], default="auto")
    parser.add_argument("--equity", type=float, default=2000.0)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reset-paper", action="store_true", help="Reset paper state & ledger before running")
    args = parser.parse_args(argv)

    if os.environ.get("SCHWAB_BOT_DISABLE_DOTENV") != "1":
        load_dotenv_file(os.environ.get("SCHWAB_BOT_ENV_FILE", ".env"))

    data_dir = Path(args.data_dir)
    now_et = datetime.now(timezone.utc).astimezone(_ET_TZ)
    ts_str = now_et.strftime("%Y-%m-%d %H:%M:%S %Z")
    try:
        ok, reason = should_run_now(now_et, slot=args.slot, force=args.force)
        print(f"[{ts_str}] {reason}")
        if not ok:
            return 0

        with _try_process_lock(data_dir / ".etf_daily_cron.lock") as locked:
            if not locked:
                msg = (
                    f"[{ts_str}] Skipped (cron_lock_contention): "
                    "another run_etf_paper_daily instance already holds the lock."
                )
                print(msg)
                from schwab_bot.ops import dispatch_ops_alert

                dispatch_ops_alert(
                    "cron_lock_contention: run_etf_paper_daily",
                    msg,
                    severity="WARNING",
                    data_dir=data_dir,
                )
                return 2
            if args.reset_paper:
                for fname in (
                    "etf_paper_state.json",
                    "etf_paper_graduation.json",
                    "etf_paper_ledger.db",
                    "etf_paper_ledger.db-wal",
                    "etf_paper_ledger.db-shm",
                    "core_blend_paper_state.json",
                    "core_blend_rebalance_log.jsonl",
                    "core_blend_ledger.db",
                    "core_blend_ledger.db-wal",
                    "core_blend_ledger.db-shm",
                    "taa_crisis_paper_state.json",
                    "taa_crisis_rebalance_log.jsonl",
                    "taa_crisis_ledger.db",
                    "taa_crisis_ledger.db-wal",
                    "taa_crisis_ledger.db-shm",
                    "news_shield_latest.json",
                    "wheel_paper_state.json",
                    "wheel_paper_log.jsonl",
                ):
                    target = data_dir / fname
                    if target.exists():
                        target.unlink()
                print(f"[{ts_str}] Reset ETF & Core Blend paper portfolios to fresh Day 0 (${args.equity:,.2f}).")

            with _execution_timeout(600):
                cli_args = [
                    "etf-swing",
                    "--control",
                    args.control,
                    "--equity",
                    str(args.equity),
                    "--data-dir",
                    str(data_dir),
                    "--refresh",
                    "--source",
                    args.source,
                    "--execute",
                    "paper",
                    "--auto-tier",
                ]
                if args.force:
                    cli_args.append("--force")
                rc = bot_main(cli_args)

                # Also advance the parallel Core Blend (50% Track A + 50% Macro Trend + Defensive News/VIX Shield)
                blend_args = [
                    "core-blend",
                    "--equity",
                    str(args.equity),
                    "--data-dir",
                    str(data_dir),
                    "--refresh",
                ]
                if args.force:
                    blend_args.append("--force")
                rc_blend = bot_main(blend_args)

                # Also advance parallel Monthly Multi-Asset TAA / Crisis Alpha ($2k Cash T+1)
                taa_args = [
                    "taa-paper",
                    "--equity",
                    str(args.equity),
                    "--data-dir",
                    str(data_dir),
                    "--refresh",
                ]
                if args.force:
                    taa_args.append("--force")
                rc_taa = bot_main(taa_args)

                # Also advance Method #4 Cash-Secured ETF Wheel paper lab (XLF, $5,500 cash-secured 1-ct budget)
                wheel_args = [
                    "wheel-paper",
                    "--symbol",
                    "XLF",
                    "--equity",
                    "5500",
                    "--data-dir",
                    str(data_dir),
                    "--refresh",
                ]
                if args.force:
                    wheel_args.append("--force")
                rc_wheel = bot_main(wheel_args)
            final_rc = next((code for code in (rc, rc_blend, rc_taa, rc_wheel) if code != 0), 0)
            if final_rc != 0:
                from schwab_bot.ops import dispatch_ops_alert

                dispatch_ops_alert(
                    "Daily ETF / Core Blend / TAA / Wheel Cron Failed",
                    f"run_etf_paper_daily exited non-zero: etf={rc}, core_blend={rc_blend}, taa={rc_taa}, wheel={rc_wheel} ({ts_str})",
                    severity="CRITICAL",
                    data_dir=data_dir,
                )
            return final_rc
    except BaseException as exc:
        if not (isinstance(exc, SystemExit) and exc.code in (0, None)):
            try:
                from schwab_bot.ops import dispatch_ops_alert

                dispatch_ops_alert(
                    "Daily ETF / Core Blend / Wheel Cron Crashed",
                    f"Uncaught {type(exc).__name__} in run_etf_paper_daily ({ts_str}): {exc}",
                    severity="CRITICAL",
                    data_dir=data_dir,
                )
            except Exception:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
