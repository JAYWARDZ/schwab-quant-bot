"""Track B persistent multi-session paper portfolio ledger for Kalshi Traditional Financials.

Aggregates every recorded `kalshi_fv_shadow` session from `data/training_catalog.db`
into a cumulative equity curve and window breakdown persisted at
`data/kalshi_paper_portfolio_state.json` (idempotent by `session_id`, $0 live capital risk).
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from schwab_bot.engine.portfolio_risk import GlobalKillSwitch


class KalshiPaperHaltedError(RuntimeError):
    """Raised when Track B Kalshi shadow paper execution is blocked by an active kill switch."""


def assert_kalshi_not_killed(data_dir: Path) -> None:
    ks = GlobalKillSwitch(Path(data_dir) / "kill_switch.json")
    if ks.is_tripped():
        state = ks.read_state() or {}
        reason = state.get("reason")
        suffix = f" ({reason})" if reason else ""
        raise KalshiPaperHaltedError(
            f"Track B Kalshi paper blocked: emergency kill switch is ACTIVE{suffix} (run `bot kill --reset` to clear)."
        )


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


def sync_kalshi_paper_portfolio(
    data_dir: Path,
    *,
    starting_equity_usd: float = 2000.0,
) -> dict[str, Any]:
    """Rebuild and persist cumulative Track B Kalshi paper portfolio state from `training_catalog.db`."""
    data_dir = Path(data_dir)
    catalog_path = data_dir / "training_catalog.db"
    sessions: list[dict[str, Any]] = []

    if catalog_path.exists():
        con = sqlite3.connect(catalog_path)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                """
                SELECT session_id, trade_date, session_window, strategy,
                       started_at_utc, finished_at_utc, tickers_json, spot_symbols_json,
                       book_snapshots, spot_ticks, public_trades,
                       fills_count, volume_contracts,
                       net_pnl_0c_usd, net_pnl_parabolic_usd,
                       avg_markout_5s_cents, avg_markout_15s_cents, avg_markout_30s_cents,
                       file_path, file_size_bytes
                FROM sessions
                WHERE strategy = 'kalshi_fv_shadow'
                ORDER BY started_at_utc ASC, session_id ASC
                """
            ).fetchall()
            for r in rows:
                sessions.append(dict(r))
        except sqlite3.OperationalError:
            sessions = []
        finally:
            con.close()

    eq_0c = float(starting_equity_usd)
    eq_parab = float(starting_equity_usd)
    total_fills = 0
    total_contracts = 0
    total_books = 0
    total_trades = 0
    trade_dates: set[str] = set()
    by_window: dict[str, dict[str, Any]] = {}
    equity_curve: list[dict[str, Any]] = []

    mk5_num, mk5_den = 0.0, 0
    mk15_num, mk15_den = 0.0, 0
    mk30_num, mk30_den = 0.0, 0

    for s in sessions:
        td = str(s.get("trade_date") or "")
        win = str(s.get("session_window") or "ad_hoc")
        fills = int(s.get("fills_count") or 0)
        cts = int(s.get("volume_contracts") or 0)
        pnl_0c = float(s.get("net_pnl_0c_usd") or 0.0)
        pnl_p = float(s.get("net_pnl_parabolic_usd") or 0.0)

        if td:
            trade_dates.add(td)
        eq_0c += pnl_0c
        eq_parab += pnl_p
        total_fills += fills
        total_contracts += cts
        total_books += int(s.get("book_snapshots") or 0)
        total_trades += int(s.get("public_trades") or 0)

        w_stat = by_window.setdefault(
            win,
            {
                "sessions": 0,
                "fills": 0,
                "contracts": 0,
                "net_pnl_0c_usd": 0.0,
                "net_pnl_parabolic_usd": 0.0,
            },
        )
        w_stat["sessions"] += 1
        w_stat["fills"] += fills
        w_stat["contracts"] += cts
        w_stat["net_pnl_0c_usd"] = round(w_stat["net_pnl_0c_usd"] + pnl_0c, 4)
        w_stat["net_pnl_parabolic_usd"] = round(w_stat["net_pnl_parabolic_usd"] + pnl_p, 4)

        weight = max(1, fills) if fills > 0 else 0
        if weight > 0:
            if s.get("avg_markout_5s_cents") is not None:
                mk5_num += float(s["avg_markout_5s_cents"]) * weight
                mk5_den += weight
            if s.get("avg_markout_15s_cents") is not None:
                mk15_num += float(s["avg_markout_15s_cents"]) * weight
                mk15_den += weight
            if s.get("avg_markout_30s_cents") is not None:
                mk30_num += float(s["avg_markout_30s_cents"]) * weight
                mk30_den += weight

        equity_curve.append(
            {
                "session_id": s["session_id"],
                "trade_date": td,
                "window": win,
                "fills": fills,
                "contracts": cts,
                "session_pnl_0c_usd": round(pnl_0c, 4),
                "session_pnl_parabolic_usd": round(pnl_p, 4),
                "equity_0c_usd": round(eq_0c, 4),
                "equity_parabolic_usd": round(eq_parab, 4),
            }
        )

    payload: dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "starting_equity_usd": round(float(starting_equity_usd), 2),
        "current_equity_0c_usd": round(eq_0c, 4),
        "current_equity_parabolic_usd": round(eq_parab, 4),
        "cumulative_net_pnl_0c_usd": round(eq_0c - float(starting_equity_usd), 4),
        "cumulative_net_pnl_parabolic_usd": round(eq_parab - float(starting_equity_usd), 4),
        "total_sessions": len(sessions),
        "trading_days_completed": len(trade_dates),
        "last_trade_date": max(trade_dates) if trade_dates else None,
        "total_fills": total_fills,
        "total_contracts": total_contracts,
        "total_book_snapshots": total_books,
        "total_public_trades": total_trades,
        "avg_markout_5s_cents": round(mk5_num / mk5_den, 2) if mk5_den > 0 else None,
        "avg_markout_15s_cents": round(mk15_num / mk15_den, 2) if mk15_den > 0 else None,
        "avg_markout_30s_cents": round(mk30_num / mk30_den, 2) if mk30_den > 0 else None,
        "by_window": dict(sorted(by_window.items())),
        "equity_curve": equity_curve[-500:],
        "recent_sessions": equity_curve[-10:],
    }
    _write_json(data_dir / "kalshi_paper_portfolio_state.json", payload)
    return payload
