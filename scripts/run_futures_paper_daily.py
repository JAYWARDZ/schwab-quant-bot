#!/usr/bin/env python3
"""Holiday- and early-close-aware post-close daily Stage 2 paper runner for Track C (CME Micro Futures).

Designed to be invoked by cron on weekdays at BOTH 13:05 ET (NYSE/CME equity early-close days)
and 16:05 ET (standard 16:00 ET RTH close — 10 min after Track C's 15:55 ET hard-flat) so the
full 5m RTH session is finalized before advancing `futures_paper_state.json`. Also refreshes
Track B's cumulative `kalshi_paper_portfolio_state.json` from `training_catalog.db`.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from schwab_bot.cli import main as bot_main
from schwab_bot.config import load_dotenv_file
from schwab_bot.engine.ledger import UsMarketCalendar

_ET_TZ = ZoneInfo("America/New_York")


def should_run_now(now_et: datetime, *, slot: str, force: bool = False) -> tuple[bool, str]:
    """Return (should_run, reason) respecting NYSE holidays and 13:00 ET early closes."""
    cal = UsMarketCalendar()
    today = now_et.date()
    if force:
        return True, f"Forced Track C futures paper run on {today.isoformat()}"
    if not cal.is_trading_day(today):
        return False, f"Skipped: {today.isoformat()} is not an NYSE/CME equity RTH trading day"
    is_half_day = cal.is_early_close(today)
    if slot == "early":
        if is_half_day:
            return True, f"Running early-close Track C futures paper step ({today.isoformat()}, 13:00 ET close)"
        return False, f"Skipped early slot: {today.isoformat()} is a regular 16:00 ET close"
    if slot == "regular":
        if is_half_day:
            return False, f"Skipped regular slot: {today.isoformat()} already closed early at 13:00 ET"
        return True, f"Running post-close Track C futures paper step ({today.isoformat()}, 16:00 ET close)"
    return True, f"Running Track C futures paper step ({today.isoformat()}, slot={slot})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scheduled post-close Track C CME Micro Futures paper runner")
    parser.add_argument("--slot", choices=["early", "regular", "any"], default="any")
    parser.add_argument("--symbols", default="MES,MNQ")
    parser.add_argument("--strategies", default="orb,vwap_pullback,vwap_reversion")
    parser.add_argument("--equity", type=float, default=2000.0)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if os.environ.get("SCHWAB_BOT_DISABLE_DOTENV") != "1":
        load_dotenv_file(os.environ.get("SCHWAB_BOT_ENV_FILE", ".env"))

    now_et = datetime.now(timezone.utc).astimezone(_ET_TZ)
    ok, reason = should_run_now(now_et, slot=args.slot, force=args.force)
    ts_str = now_et.strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"[{ts_str}] {reason}")
    if not ok:
        return 0

    fut_args = [
        "futures-paper",
        "--symbols",
        args.symbols,
        "--strategies",
        args.strategies,
        "--equity",
        str(args.equity),
        "--data-dir",
        str(Path(args.data_dir)),
        "--refresh",
    ]
    if args.force:
        fut_args.append("--force")
    rc_fut = bot_main(fut_args)

    rc_kalshi = bot_main(["kalshi-paper-sync", "--equity", str(args.equity), "--data-dir", str(Path(args.data_dir))])
    return rc_fut if rc_fut != 0 else rc_kalshi


if __name__ == "__main__":
    raise SystemExit(main())
