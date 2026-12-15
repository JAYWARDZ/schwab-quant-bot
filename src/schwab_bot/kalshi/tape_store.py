"""Compressed session-chunk tape recorder & SQLite WAL catalog for Kalshi financial training data.

Hybrid storage design optimized for low-overhead continuous capture (open / midday / close):
- Heavy tick / L2 order-book / trade payloads stream into gzip-compressed JSONL chunks under
  `data/training/kalshi/YYYY-MM-DD/<window>_<HHMMSS>Z.jsonl.gz` (~8-12x smaller than raw JSONL
  or SQLite row blobs, zero write contention during live capture).
- Lightweight session metadata, market-regime tags (`open`, `midday`, `close`, `ad_hoc`),
  summary stats, and file paths are indexed in a persistent WAL-mode SQLite catalog
  (`data/training_catalog.db`) for instant SQL filtering across dates and market regimes.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainingSessionSummary:
    """Catalog metadata row for one recorded session chunk."""

    session_id: str
    trade_date: str
    session_window: str
    strategy: str
    started_at_utc: str
    finished_at_utc: str
    tickers: list[str]
    spot_symbols: list[str]
    book_snapshots: int
    spot_ticks: int
    public_trades: int
    fills_count: int
    volume_contracts: int
    net_pnl_0c_usd: float
    net_pnl_parabolic_usd: float
    avg_markout_5s_cents: float | None
    avg_markout_15s_cents: float | None
    avg_markout_30s_cents: float | None
    file_path: str
    file_size_bytes: int


class KalshiTrainingTapeWriter:
    """Streams chronological spot ticks, L2 books, public trades, and model decisions to `.jsonl.gz`."""

    def __init__(
        self,
        *,
        data_dir: Path,
        session_window: str = "ad_hoc",
        started_at: datetime | None = None,
    ) -> None:
        ts = (started_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        clean_window = "".join(ch for ch in session_window.strip().lower() if ch.isalnum() or ch in ("_", "-")) or "ad_hoc"
        self.trade_date = ts.strftime("%Y-%m-%d")
        self.session_window = clean_window
        self.session_id = f"{self.trade_date}_{clean_window}_{ts.strftime('%H%M%SZ')}"
        self.path = (
            Path(data_dir)
            / "training"
            / "kalshi"
            / self.trade_date
            / f"{clean_window}_{ts.strftime('%H%M%SZ')}.jsonl.gz"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = gzip.open(self.path, mode="wt", encoding="utf-8", compresslevel=6)
        self.spot_ticks_written = 0
        self.book_snapshots_written = 0
        self.trades_written = 0
        self.decisions_written = 0

    def write_event(self, kind: str, payload: Mapping[str, Any]) -> None:
        rec = {"kind": kind, **payload}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        if kind == "spot":
            self.spot_ticks_written += 1
        elif kind == "book":
            self.book_snapshots_written += 1
        elif kind == "trade":
            self.trades_written += 1
        elif kind == "decision":
            self.decisions_written += 1

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> int:
        self._fh.flush()
        self._fh.close()
        return self.path.stat().st_size if self.path.exists() else 0

    def __enter__(self) -> KalshiTrainingTapeWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def iter_training_tape(path: Path) -> Iterator[dict[str, Any]]:
    """Stream events back from a `.jsonl.gz` or plain `.jsonl` training tape."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield json.loads(s)


class KalshiTrainingCatalog:
    """WAL-mode SQLite index over recorded session-chunk tapes (`open` / `midday` / `close`)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    trade_date TEXT NOT NULL,
                    session_window TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    started_at_utc TEXT NOT NULL,
                    finished_at_utc TEXT NOT NULL,
                    tickers_json TEXT NOT NULL,
                    spot_symbols_json TEXT NOT NULL,
                    book_snapshots INTEGER NOT NULL,
                    spot_ticks INTEGER NOT NULL,
                    public_trades INTEGER NOT NULL,
                    fills_count INTEGER NOT NULL,
                    volume_contracts INTEGER NOT NULL,
                    net_pnl_0c_usd REAL NOT NULL,
                    net_pnl_parabolic_usd REAL NOT NULL,
                    avg_markout_5s_cents REAL,
                    avg_markout_15s_cents REAL,
                    avg_markout_30s_cents REAL,
                    file_path TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_date_window ON sessions (trade_date, session_window)"
            )

    def record_session(self, summary: TrainingSessionSummary) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, trade_date, session_window, strategy,
                    started_at_utc, finished_at_utc, tickers_json, spot_symbols_json,
                    book_snapshots, spot_ticks, public_trades, fills_count, volume_contracts,
                    net_pnl_0c_usd, net_pnl_parabolic_usd,
                    avg_markout_5s_cents, avg_markout_15s_cents, avg_markout_30s_cents,
                    file_path, file_size_bytes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.session_id,
                    summary.trade_date,
                    summary.session_window,
                    summary.strategy,
                    summary.started_at_utc,
                    summary.finished_at_utc,
                    json.dumps(summary.tickers),
                    json.dumps(summary.spot_symbols),
                    int(summary.book_snapshots),
                    int(summary.spot_ticks),
                    int(summary.public_trades),
                    int(summary.fills_count),
                    int(summary.volume_contracts),
                    float(summary.net_pnl_0c_usd),
                    float(summary.net_pnl_parabolic_usd),
                    summary.avg_markout_5s_cents,
                    summary.avg_markout_15s_cents,
                    summary.avg_markout_30s_cents,
                    summary.file_path,
                    int(summary.file_size_bytes),
                ),
            )

    def list_sessions(
        self,
        *,
        session_window: str | None = None,
        limit: int = 50,
    ) -> list[TrainingSessionSummary]:
        query = "SELECT * FROM sessions"
        params: list[Any] = []
        if session_window:
            query += " WHERE session_window = ?"
            params.append(session_window.strip().lower())
        query += " ORDER BY started_at_utc DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            TrainingSessionSummary(
                session_id=str(r["session_id"]),
                trade_date=str(r["trade_date"]),
                session_window=str(r["session_window"]),
                strategy=str(r["strategy"]),
                started_at_utc=str(r["started_at_utc"]),
                finished_at_utc=str(r["finished_at_utc"]),
                tickers=list(json.loads(r["tickers_json"])),
                spot_symbols=list(json.loads(r["spot_symbols_json"])),
                book_snapshots=int(r["book_snapshots"]),
                spot_ticks=int(r["spot_ticks"]),
                public_trades=int(r["public_trades"]),
                fills_count=int(r["fills_count"]),
                volume_contracts=int(r["volume_contracts"]),
                net_pnl_0c_usd=float(r["net_pnl_0c_usd"]),
                net_pnl_parabolic_usd=float(r["net_pnl_parabolic_usd"]),
                avg_markout_5s_cents=r["avg_markout_5s_cents"],
                avg_markout_15s_cents=r["avg_markout_15s_cents"],
                avg_markout_30s_cents=r["avg_markout_30s_cents"],
                file_path=str(r["file_path"]),
                file_size_bytes=int(r["file_size_bytes"]),
            )
            for r in rows
        ]
