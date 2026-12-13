"""Plain-English trade decision models, narrator, and SQLite/JSONL store."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from schwab_bot.config import AccountMode


class DecisionEventType(StrEnum):
    """Typed lifecycle and gate-rejection decision events."""

    ENTRY_FILLED = "ENTRY_FILLED"
    EXIT_PROFIT = "EXIT_PROFIT"
    EXIT_STOP = "EXIT_STOP"
    EXIT_EOD = "EXIT_EOD"
    SKIPPED_COST_GATE = "SKIPPED_COST_GATE"
    SKIPPED_T1_CASH = "SKIPPED_T1_CASH"
    SKIPPED_RISK_LIMIT = "SKIPPED_RISK_LIMIT"
    SKIPPED_SYMBOL_LOCK = "SKIPPED_SYMBOL_LOCK"


_EVENT_HEADERS: dict[DecisionEventType, str] = {
    DecisionEventType.ENTRY_FILLED: "BUY",
    DecisionEventType.EXIT_PROFIT: "SELL (PROFIT TARGET)",
    DecisionEventType.EXIT_STOP: "SELL (STOP LOSS)",
    DecisionEventType.EXIT_EOD: "SELL (EOD FLATTEN)",
    DecisionEventType.SKIPPED_COST_GATE: "SKIPPED (COST GATE)",
    DecisionEventType.SKIPPED_T1_CASH: "SKIPPED (UNSETTLED T+1 CASH)",
    DecisionEventType.SKIPPED_RISK_LIMIT: "SKIPPED (RISK LIMIT)",
    DecisionEventType.SKIPPED_SYMBOL_LOCK: "SKIPPED (ACTIVE SYMBOL LOCK)",
}


class CostCheckSnapshot(BaseModel):
    """Pre-trade spread, commission, and reward-to-cost gate measurements."""

    bid: float
    ask: float
    spread_dollars: float
    spread_pct: float
    venue_commission: float
    round_trip_cost: float
    expected_gross_profit: float
    reward_to_cost_ratio: float
    passed: bool


class TradeExplanation(BaseModel):
    """Structured audit record with deterministic plain-English trade explanation."""

    ts_utc: datetime
    symbol: str
    venue: str
    strategy: str
    params_hash: str
    event_type: DecisionEventType
    shares: int
    limit_price: float
    reason_summary: str
    indicators: dict[str, float] = Field(default_factory=dict)
    cost_check: CostCheckSnapshot
    mode: AccountMode
    settled_cash: float
    slot_label: str
    weekly_net_pnl: float
    narrative: str = ""


def format_plain_english_narrative(event: TradeExplanation) -> str:
    """Format a deterministic, human-readable trade decision narrative."""
    action = _EVENT_HEADERS[event.event_type]
    cost = event.cost_check
    gate_status = "PASS" if cost.passed else "FAIL"
    return (
        f"{action} {event.shares} sh {event.symbol} @ ${event.limit_price:.2f} "
        f"on {event.venue} [{event.strategy}#{event.params_hash}]: "
        f"{event.reason_summary}. "
        f"Cost check {gate_status}: spread ${cost.spread_dollars:.2f} "
        f"({cost.spread_pct * 100:.2f}%), commission ${cost.venue_commission:.2f}, "
        f"round-trip ${cost.round_trip_cost:.2f}, "
        f"reward/cost {cost.reward_to_cost_ratio:.1f}x. "
        f"Slot {event.slot_label} | Mode {event.mode.value} | "
        f"Settled cash ${event.settled_cash:,.2f} | "
        f"Weekly net P&L ${event.weekly_net_pnl:+.2f}."
    )


class ExplanationStore:
    """Dual SQLite + append-only JSONL store for trade explanations."""

    def __init__(self, db_path: Path, jsonl_path: Path) -> None:
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._open_connection()
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def close(self) -> None:
        """Close the persistent SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def __enter__(self) -> ExplanationStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._conn = None

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._ensure_conn()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trade_explanations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts_utc TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        venue TEXT NOT NULL,
                        strategy TEXT NOT NULL,
                        params_hash TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        narrative TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_exp_symbol ON trade_explanations(symbol)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_exp_strategy ON trade_explanations(strategy)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_exp_ts ON trade_explanations(ts_utc)"
                )

    def record(self, event: TradeExplanation) -> TradeExplanation:
        """Auto-populate narrative if empty and persist event to SQLite and JSONL."""
        saved = (
            event
            if event.narrative
            else event.model_copy(update={"narrative": format_plain_english_narrative(event)})
        )
        payload_json = saved.model_dump_json()

        with self._lock:
            conn = self._ensure_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO trade_explanations (
                        ts_utc, symbol, venue, strategy, params_hash,
                        event_type, mode, narrative, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        saved.ts_utc.isoformat(),
                        saved.symbol,
                        saved.venue,
                        saved.strategy,
                        saved.params_hash,
                        saved.event_type.value,
                        saved.mode.value,
                        saved.narrative,
                        payload_json,
                    ),
                )
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(payload_json + "\n")

        return saved

    def query(
        self,
        symbol: str | None = None,
        strategy: str | None = None,
        limit: int = 200,
    ) -> list[TradeExplanation]:
        """Query persisted trade explanations ordered most-recent first."""
        clauses: list[str] = []
        params: list[object] = []
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(symbol)
        if strategy is not None:
            clauses.append("strategy = ?")
            params.append(strategy)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT payload_json FROM trade_explanations {where_sql} "
            "ORDER BY ts_utc DESC, id DESC LIMIT ?"
        )
        params.append(limit)

        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(sql, params).fetchall()

        return [TradeExplanation.model_validate_json(row[0]) for row in rows]
