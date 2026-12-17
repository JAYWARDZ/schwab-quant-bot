"""Post-Trade Transaction Cost Analysis (TCA) logger & DuckDB-ready institutional fill-quality analyzer.

Captures arrival mid-price, signed Implementation Shortfall (bps), effective-vs-quoted spread
ratio (`ES/QS`), commissions, and post-fill markouts (`+5s`, `+30s`, `+5m`) across equities,
ETFs, options, CME Micro Futures, and regulated macro contracts.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TcaSide = Literal["BUY", "SELL"]
AssetBucket = Literal["equities_etf", "options", "cme_futures", "kalshi_macro"]


def _signed_bps(side: TcaSide, reference_price: float, actual_price: float) -> float:
    """Return signed basis-point cost (positive = worse fill / slippage, negative = price improvement)."""
    if reference_price <= 0.0 or not math.isfinite(reference_price) or not math.isfinite(actual_price):
        return 0.0
    raw = (actual_price - reference_price) / reference_price * 10_000.0
    return raw if side == "BUY" else -raw


def _signed_markout_bps(side: TcaSide, fill_price: float, future_mid: float | None) -> float | None:
    """Return signed post-fill markout in bps (positive = favorable move, negative = adverse selection)."""
    if future_mid is None or fill_price <= 0.0 or not math.isfinite(fill_price) or not math.isfinite(future_mid):
        return None
    raw = (future_mid - fill_price) / fill_price * 10_000.0
    return raw if side == "BUY" else -raw


@dataclass(frozen=True)
class FillTcaRecord:
    """Immutable post-trade fill quality record for institutional audit and TCA."""

    order_id: str
    ts_utc: str
    venue: str
    asset_bucket: AssetBucket
    symbol: str
    side: TcaSide
    quantity: float
    arrival_bid: float
    arrival_ask: float
    fill_price: float
    commission_usd: float = 0.0
    mid_5s: float | None = None
    mid_30s: float | None = None
    mid_5m: float | None = None
    strategy: str = ""
    is_paper: bool = True

    @property
    def arrival_mid(self) -> float:
        return 0.5 * (self.arrival_bid + self.arrival_ask)

    @property
    def quoted_spread(self) -> float:
        return max(0.0, self.arrival_ask - self.arrival_bid)

    @property
    def implementation_shortfall_bps(self) -> float:
        """Signed slippage vs. arrival mid in basis points (+ = cost, - = price improvement)."""
        return _signed_bps(self.side, self.arrival_mid, self.fill_price)

    @property
    def es_qs_ratio(self) -> float | None:
        """Effective spread / quoted spread (`2 * |fill - mid| / (ask - bid)`). < 1.0 beats the touch."""
        qs = self.quoted_spread
        if qs <= 1e-12:
            return None
        eff = 2.0 * abs(self.fill_price - self.arrival_mid)
        return eff / qs

    @property
    def markout_5s_bps(self) -> float | None:
        return _signed_markout_bps(self.side, self.fill_price, self.mid_5s)

    @property
    def markout_30s_bps(self) -> float | None:
        return _signed_markout_bps(self.side, self.fill_price, self.mid_30s)

    @property
    def markout_5m_bps(self) -> float | None:
        return _signed_markout_bps(self.side, self.fill_price, self.mid_5m)

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["arrival_mid"] = self.arrival_mid
        row["quoted_spread"] = self.quoted_spread
        row["is_bps"] = self.implementation_shortfall_bps
        row["es_qs_ratio"] = self.es_qs_ratio
        row["markout_5s_bps"] = self.markout_5s_bps
        row["markout_30s_bps"] = self.markout_30s_bps
        row["markout_5m_bps"] = self.markout_5m_bps
        return row


@dataclass(frozen=True)
class TcaSummary:
    """Plain-English institutional fill-quality scorecard."""

    fill_count: int
    avg_is_bps: float
    avg_es_qs_ratio: float | None
    avg_markout_5s_bps: float | None
    avg_markout_30s_bps: float | None
    avg_markout_5m_bps: float | None
    total_commission_usd: float
    adverse_selection_alert: bool
    summary_note: str


class TcaStore:
    """Durable SQLite TCA store with optional DuckDB/Parquet institutional analytics."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fill_tca (
                    order_id TEXT PRIMARY KEY,
                    ts_utc TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    asset_bucket TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    arrival_bid REAL NOT NULL,
                    arrival_ask REAL NOT NULL,
                    arrival_mid REAL NOT NULL,
                    quoted_spread REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    commission_usd REAL NOT NULL,
                    is_bps REAL NOT NULL,
                    es_qs_ratio REAL,
                    mid_5s REAL,
                    mid_30s REAL,
                    mid_5m REAL,
                    markout_5s_bps REAL,
                    markout_30s_bps REAL,
                    markout_5m_bps REAL,
                    strategy TEXT NOT NULL,
                    is_paper INTEGER NOT NULL
                )
                """
            )

    def record_fill(self, record: FillTcaRecord) -> None:
        """Persist or update a post-trade TCA fill record deterministically."""
        row = record.to_row()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO fill_tca (
                    order_id, ts_utc, venue, asset_bucket, symbol, side, quantity,
                    arrival_bid, arrival_ask, arrival_mid, quoted_spread, fill_price,
                    commission_usd, is_bps, es_qs_ratio, mid_5s, mid_30s, mid_5m,
                    markout_5s_bps, markout_30s_bps, markout_5m_bps, strategy, is_paper
                ) VALUES (
                    :order_id, :ts_utc, :venue, :asset_bucket, :symbol, :side, :quantity,
                    :arrival_bid, :arrival_ask, :arrival_mid, :quoted_spread, :fill_price,
                    :commission_usd, :is_bps, :es_qs_ratio, :mid_5s, :mid_30s, :mid_5m,
                    :markout_5s_bps, :markout_30s_bps, :markout_5m_bps, :strategy, :is_paper
                )
                ON CONFLICT(order_id) DO UPDATE SET
                    mid_5s = COALESCE(excluded.mid_5s, fill_tca.mid_5s),
                    mid_30s = COALESCE(excluded.mid_30s, fill_tca.mid_30s),
                    mid_5m = COALESCE(excluded.mid_5m, fill_tca.mid_5m),
                    markout_5s_bps = COALESCE(excluded.markout_5s_bps, fill_tca.markout_5s_bps),
                    markout_30s_bps = COALESCE(excluded.markout_30s_bps, fill_tca.markout_30s_bps),
                    markout_5m_bps = COALESCE(excluded.markout_5m_bps, fill_tca.markout_5m_bps)
                """,
                {**row, "is_paper": 1 if record.is_paper else 0},
            )

    def update_markouts(
        self,
        order_id: str,
        *,
        mid_5s: float | None = None,
        mid_30s: float | None = None,
        mid_5m: float | None = None,
    ) -> bool:
        """Backfill post-fill markout mid-prices for an existing fill record."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT side, fill_price FROM fill_tca WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None:
                return False
            side: TcaSide = "BUY" if row["side"] == "BUY" else "SELL"
            fill_px = float(row["fill_price"])
            m5 = _signed_markout_bps(side, fill_px, mid_5s)
            m30 = _signed_markout_bps(side, fill_px, mid_30s)
            m300 = _signed_markout_bps(side, fill_px, mid_5m)
            conn.execute(
                """
                UPDATE fill_tca
                SET mid_5s = COALESCE(?, mid_5s),
                    mid_30s = COALESCE(?, mid_30s),
                    mid_5m = COALESCE(?, mid_5m),
                    markout_5s_bps = COALESCE(?, markout_5s_bps),
                    markout_30s_bps = COALESCE(?, markout_30s_bps),
                    markout_5m_bps = COALESCE(?, markout_5m_bps)
                WHERE order_id = ?
                """,
                (mid_5s, mid_30s, mid_5m, m5, m30, m300, order_id),
            )
            return True

    def summarize(
        self,
        *,
        venue: str | None = None,
        asset_bucket: AssetBucket | None = None,
        adverse_markout_threshold_bps: float = -5.0,
    ) -> TcaSummary:
        """Compute aggregate Implementation Shortfall, ES/QS, and markout scorecard."""
        clauses: list[str] = []
        params: list[Any] = []
        if venue is not None:
            clauses.append("venue = ?")
            params.append(venue)
        if asset_bucket is not None:
            clauses.append("asset_bucket = ?")
            params.append(asset_bucket)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS n,
                    AVG(is_bps) AS avg_is_bps,
                    AVG(es_qs_ratio) AS avg_es_qs,
                    AVG(markout_5s_bps) AS avg_m5s,
                    AVG(markout_30s_bps) AS avg_m30s,
                    AVG(markout_5m_bps) AS avg_m5m,
                    COALESCE(SUM(commission_usd), 0.0) AS total_comm
                FROM fill_tca
                {where_sql}
                """,
                params,
            ).fetchone()

        count = int(row["n"]) if row else 0
        if count == 0:
            return TcaSummary(
                fill_count=0,
                avg_is_bps=0.0,
                avg_es_qs_ratio=None,
                avg_markout_5s_bps=None,
                avg_markout_30s_bps=None,
                avg_markout_5m_bps=None,
                total_commission_usd=0.0,
                adverse_selection_alert=False,
                summary_note="No fills recorded yet.",
            )

        avg_is = float(row["avg_is_bps"] or 0.0)
        avg_es_qs = float(row["avg_es_qs"]) if row["avg_es_qs"] is not None else None
        m5s = float(row["avg_m5s"]) if row["avg_m5s"] is not None else None
        m30s = float(row["avg_m30s"]) if row["avg_m30s"] is not None else None
        m5m = float(row["avg_m5m"]) if row["avg_m5m"] is not None else None
        total_comm = float(row["total_comm"] or 0.0)

        adverse = any(
            val is not None and val <= adverse_markout_threshold_bps
            for val in (m5s, m30s)
        )
        note = (
            "ALERT: Negative short-term markouts indicate passive orders are getting picked off."
            if adverse
            else "Fill quality healthy: slippage and markouts within expected limits."
        )
        return TcaSummary(
            fill_count=count,
            avg_is_bps=avg_is,
            avg_es_qs_ratio=avg_es_qs,
            avg_markout_5s_bps=m5s,
            avg_markout_30s_bps=m30s,
            avg_markout_5m_bps=m5m,
            total_commission_usd=total_comm,
            adverse_selection_alert=adverse,
            summary_note=note,
        )

    def query_parquet_bars_with_duckdb(self, parquet_glob: str | Path, sql: str) -> list[dict[str, Any]]:
        """Optional zero-daemon DuckDB query helper over cached Parquet files (requires duckdb)."""
        try:
            import duckdb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("duckdb is not installed in this environment") from exc

        con = duckdb.connect(database=":memory:")
        try:
            rel = con.execute(sql.replace("{parquet}", f"'{Path(parquet_glob).as_posix()}'"))
            cols = [desc[0] for desc in (rel.description or [])]
            return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]
        finally:
            con.close()


def now_utc_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()
