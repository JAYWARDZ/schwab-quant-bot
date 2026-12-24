"""Stage 2 persistent T+1 paper executor & Stage 3 guarded Schwab LIMIT rebalancer for ETF Swing."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from schwab_bot.adapters.schwab_adapter import (
    SchwabClientProtocol,
    SchwabRateLimitError,
    SchwabTokenStatus,
    TokenBucketLimiter,
    _build_equity_order_payload,
    _round_equity_price,
    inspect_schwab_token,
)
from schwab_bot.analytics.tca import FillTcaRecord, TcaStore
from schwab_bot.config import (
    AccountMode,
    BotConfig,
    TradingStage,
    commission_for_venue,
)
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.etf_swing import (
    DailyBar,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
    EtfSwingSnapshot,
    RebalanceOrder,
)
from schwab_bot.engine.etf_tiers import execution_twin_symbols_for
from schwab_bot.engine.ledger import SettledCashLedger, UsMarketCalendar
from schwab_bot.engine.risk_guard import LiveStageLockedError

logger = logging.getLogger(__name__)


def _safe_record_tca(tca_store: TcaStore | None, record: FillTcaRecord) -> None:
    """Persist TCA telemetry best-effort; never abort execution or audit logging on SQLite errors."""
    if tca_store is None:
        return
    try:
        tca_store.record_fill(record)
    except Exception as exc:
        logger.warning(
            "TCA telemetry record_fill failed for %s (%s %s): %s",
            record.order_id,
            record.side,
            record.symbol,
            exc,
        )


class EtfExecutionHaltedError(RuntimeError):
    """Raised when ETF rebalance execution is blocked by an active kill switch or halt."""


class EtfOrderExecution(BaseModel):
    """Audit record for one ETF rebalance order (filled, capped, deferred, dry-run, or submitted)."""

    symbol: str
    side: Literal["BUY", "SELL"]
    requested_shares: int
    executed_shares: int
    limit_price: float
    fill_price: float | None = None
    commission: float = 0.0
    status: Literal[
        "FILLED",
        "PARTIALLY_FILLED",
        "PARTIAL_T1_CAPPED",
        "DEFERRED_T1",
        "SUBMITTED",
        "DRY_RUN_PREVIEW",
        "SKIPPED",
        "SKIPPED_OPEN_ORDER",
        "REJECTED_QUOTE_GUARD",
        "REJECTED_UNMANAGED_SYMBOL",
        "REJECTED",
    ]
    order_id: str | None = None
    sleeve: str = "ETF_SWING"
    reason: str = ""
    schwab_payload: dict[str, Any] | None = None


class EtfRebalanceReport(BaseModel):
    """Complete outcome of one daily-close ETF rebalance execution."""

    trade_date: str
    executed_at_utc: str
    stage: Literal["paper", "live"]
    dry_run: bool = False
    skipped_duplicate: bool = False
    account_mode: str
    regime: str
    control_mode: str
    equity_before: float
    equity_after: float
    settled_cash_after: float
    unsettled_cash_after: float
    positions_after: dict[str, int] = Field(default_factory=dict)
    orders: list[EtfOrderExecution] = Field(default_factory=list)
    token_warning: str | None = None
    notes: list[str] = Field(default_factory=list)


class EtfPaperGraduationReport(BaseModel):
    """Stage 2 -> Stage 3 graduation gate report for the Multi-Asset ETF Swing engine."""

    passed: bool
    trading_days_completed: int
    starting_equity: float
    current_equity: float
    net_pnl: float
    total_return_pct: float
    violation_count: int
    violations: list[str] = Field(default_factory=list)
    summary: str
    source: Literal["paper", "paper_sim"] = "paper"
    live_eligible: bool = True


def compute_marketable_limit_price(
    side: Literal["BUY", "SELL"],
    reference_price: float,
    *,
    bid: float | None = None,
    ask: float | None = None,
    slippage_bps: float = 5.0,
) -> float:
    """Compute a tick-rounded marketable LIMIT price (strictly zero MARKET orders)."""
    if not math.isfinite(reference_price) or reference_price <= 0.0:
        raise ValueError(f"reference_price must be positive and finite (got {reference_price})")
    bps = max(0.0, float(slippage_bps)) / 10_000.0
    if side == "BUY":
        anchor = float(ask) if ask is not None and math.isfinite(ask) and ask > 0.0 else float(reference_price)
        return _round_equity_price(anchor * (1.0 + bps))
    anchor = float(bid) if bid is not None and math.isfinite(bid) and bid > 0.0 else float(reference_price)
    return _round_equity_price(max(0.01, anchor * (1.0 - bps)))


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")


def _assert_not_killed(data_dir: Path) -> None:
    kill_path = data_dir / "kill_switch.json"
    if kill_path.exists():
        try:
            kill_state = json.loads(kill_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EtfExecutionHaltedError(
                f"Execution blocked (fail-closed): corrupt or unreadable kill_switch.json ({exc})."
            ) from exc
        if not isinstance(kill_state, dict):
            raise EtfExecutionHaltedError(
                "Execution blocked (fail-closed): kill_switch.json must be a JSON object."
            )
        if kill_state.get("active") is True or kill_state.get("tripped") is True:
            raise EtfExecutionHaltedError(
                "Execution blocked: emergency kill switch is ACTIVE (run `bot kill --reset` to clear)."
            )
    paper_path = data_dir / "etf_paper_state.json"
    if paper_path.exists():
        try:
            paper_state = json.loads(paper_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EtfExecutionHaltedError(
                f"Execution blocked (fail-closed): corrupt or unreadable etf_paper_state.json ({exc})."
            ) from exc
        if not isinstance(paper_state, dict):
            raise EtfExecutionHaltedError(
                "Execution blocked (fail-closed): etf_paper_state.json must be a JSON object."
            )
        if paper_state.get("halted") is True:
            raise EtfExecutionHaltedError(
                "Execution blocked: ETF paper portfolio is halted."
            )


def evaluate_etf_paper_graduation(
    *,
    starting_equity: float,
    current_equity: float,
    trading_days_completed: int,
    violation_count: int = 0,
    min_trading_days: int = 5,
    min_net_pnl: float = 0.0,
) -> EtfPaperGraduationReport:
    """Evaluate the 1-week (5 trading day) ETF paper graduation gate."""
    net_pnl = round(float(current_equity) - float(starting_equity), 2)
    ret_pct = ((current_equity / starting_equity) - 1.0) * 100.0 if starting_equity > 0.0 else 0.0
    violations: list[str] = []
    if trading_days_completed < min_trading_days:
        violations.append(
            f"Completed {trading_days_completed} trading days (< {min_trading_days} required)"
        )
    if violation_count > 0:
        violations.append(f"Recorded {violation_count} risk/settlement violations (0 allowed)")
    if net_pnl <= min_net_pnl:
        violations.append(
            f"Paper net P&L ${net_pnl:+.2f} is not strictly above ${min_net_pnl:.2f}"
        )
    passed = len(violations) == 0
    summary = (
        f"PASSED: {trading_days_completed}d completed, net P&L ${net_pnl:+.2f} ({ret_pct:+.2f}%), 0 violations"
        if passed
        else "FAILED: " + "; ".join(violations)
    )
    return EtfPaperGraduationReport(
        passed=passed,
        trading_days_completed=int(trading_days_completed),
        starting_equity=round(float(starting_equity), 2),
        current_equity=round(float(current_equity), 2),
        net_pnl=net_pnl,
        total_return_pct=round(ret_pct, 2),
        violation_count=int(violation_count),
        violations=violations,
        summary=summary,
    )


class EtfPaperExecutor:
    """Persistent Stage 2 daily-close ETF rebalance simulator with SQLite T+1 settled cash."""

    def __init__(
        self,
        data_dir: Path,
        *,
        starting_equity: float = 2000.0,
        account_mode: AccountMode = AccountMode.OPTION_A_CASH_T1,
        slippage_bps: float = 5.0,
        sgov_annual_yield: float = 0.045,
        cash_park_symbol: str = "SGOV",
        calendar: UsMarketCalendar | None = None,
        tca_store: TcaStore | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "etf_paper_state.json"
        self.ledger_path = self.data_dir / "etf_paper_ledger.db"
        self.log_path = self.data_dir / "etf_rebalance_log.jsonl"
        self.graduation_path = self.data_dir / "etf_paper_graduation.json"
        self.starting_equity = float(starting_equity)
        self.account_mode = account_mode
        self.slippage_bps = float(slippage_bps)
        self.sgov_annual_yield = float(sgov_annual_yield)
        self.cash_park_symbol = cash_park_symbol.strip().upper()
        self.calendar = calendar or UsMarketCalendar()
        self.tca_store = tca_store
        self.ledger = SettledCashLedger(
            self.ledger_path,
            initial_settled_cash=self.starting_equity,
            calendar=self.calendar,
        )
        self.state = self._load_or_init_state()

    def close(self) -> None:
        self.ledger.close()

    def _load_or_init_state(self) -> dict[str, Any]:
        existing = _read_json(self.state_path)
        if existing is not None:
            return existing
        state: dict[str, Any] = {
            "starting_equity": round(self.starting_equity, 2),
            "account_mode": self.account_mode.value,
            "positions": {},
            "avg_cost": {},
            "last_prices": {},
            "last_trade_date": None,
            "trading_days_completed": 0,
            "violation_count": 0,
            "halted": False,
            "equity_curve": [],
        }
        _write_json(self.state_path, state)
        return state

    def current_positions(self) -> dict[str, int]:
        return {k: int(v) for k, v in self.state.get("positions", {}).items() if int(v) > 0}

    def mark_to_market_equity(
        self,
        as_of: date,
        prices: Mapping[str, float],
    ) -> tuple[float, float, float]:
        """Return (total_equity, settled_cash, unsettled_cash) after T+1 settlement."""
        settled = self.ledger.available_settled_cash(as_of)
        unsettled = self.ledger.unsettled_cash(as_of)
        last_prices = self.state.get("last_prices", {})
        pos_mv = 0.0
        for sym, qty in self.current_positions().items():
            px = float(prices.get(sym, last_prices.get(sym, 0.0)))
            pos_mv += qty * px
        return (settled + unsettled + pos_mv, settled, unsettled)

    def _mark_prices(
        self,
        bars_by_symbol: Mapping[str, DailyBar],
        cash_etf_price: float,
    ) -> dict[str, float]:
        prices = {sym: float(bar.close) for sym, bar in bars_by_symbol.items()}
        if self.cash_park_symbol and self.cash_park_symbol not in prices:
            prices[self.cash_park_symbol] = float(cash_etf_price)
        return prices

    def step_day(
        self,
        trade_date: date,
        bars_by_symbol: Mapping[str, DailyBar],
        *,
        engine: EtfSwingPortfolioEngine,
        cash_etf_price: float = 100.0,
        execution_prices: Mapping[str, float] | None = None,
        force: bool = False,
    ) -> tuple[EtfSwingSnapshot, EtfRebalanceReport]:
        """Advance engine one day and execute paper LIMIT rebalance orders under T+1 rules."""
        _assert_not_killed(self.data_dir)
        prices = self._mark_prices(bars_by_symbol, cash_etf_price)
        if execution_prices:
            for k_sym, px_val in execution_prices.items():
                if float(px_val) > 0.0:
                    prices[k_sym.strip().upper()] = float(px_val)
        now_utc = datetime.now(timezone.utc)

        # Accrue 1 trading day of SGOV Treasury yield when holding SGOV on a new trade date
        prev_td = self.state.get("last_trade_date")
        is_duplicate = prev_td == trade_date.isoformat()
        if prev_td is not None and not is_duplicate and self.sgov_annual_yield > 0.0:
            sgov_qty = int(self.state.get("positions", {}).get(self.cash_park_symbol, 0))
            if sgov_qty > 0:
                daily_yield = sgov_qty * float(cash_etf_price) * (self.sgov_annual_yield / 252.0)
                if daily_yield > 0.0:
                    cur_settled = self.ledger.available_settled_cash(trade_date)
                    self.ledger.reconcile_broker_settled_cash(cur_settled + daily_yield, trade_date)

        eq_before, settled_before, unsettled_before = self.mark_to_market_equity(trade_date, prices)
        held_before = self.current_positions()

        snapshot = engine.step(
            trade_date,
            dict(bars_by_symbol),
            equity=eq_before,
            current_shares=held_before,
            cash_etf_price=cash_etf_price,
            execution_prices=dict(execution_prices) if execution_prices else None,
        )

        if is_duplicate and not force:
            report = EtfRebalanceReport(
                trade_date=trade_date.isoformat(),
                executed_at_utc=now_utc.isoformat(),
                stage="paper",
                skipped_duplicate=True,
                account_mode=self.account_mode.value,
                regime=snapshot.regime_decision.regime.value,
                control_mode=snapshot.regime_decision.control_mode.value,
                equity_before=round(eq_before, 2),
                equity_after=round(eq_before, 2),
                settled_cash_after=round(settled_before, 2),
                unsettled_cash_after=round(unsettled_before, 2),
                positions_after=held_before,
                orders=[],
                notes=[f"Skipped duplicate rebalance for {trade_date.isoformat()} (use force=True to override)."],
            )
            return snapshot, report

        positions = dict(held_before)
        avg_cost: dict[str, float] = {k: float(v) for k, v in self.state.get("avg_cost", {}).items()}
        executions: list[EtfOrderExecution] = []
        notes = list(snapshot.notes)
        same_day_proceeds = 0.0

        # Pass 1: SELL orders first (freeing cash / creating T+1 unsettled buckets)
        # Pass 2: BUY orders strictly constrained by settled cash (Option A) or 1.0x equity (Option B)
        for idx, order in enumerate(snapshot.orders, start=1):
            order_id = f"etf-paper-{trade_date.isoformat()}-{idx}-{order.side.lower()}-{order.symbol}"
            commission = commission_for_venue("ARCA")  # US national exchange ETF = $0.00
            limit_px = compute_marketable_limit_price(
                order.side,
                order.reference_price,
                slippage_bps=self.slippage_bps,
            )

            if order.side == "SELL":
                cur_qty = int(positions.get(order.symbol, 0))
                sell_qty = min(cur_qty, int(order.shares))
                if sell_qty <= 0:
                    executions.append(
                        EtfOrderExecution(
                            symbol=order.symbol,
                            side="SELL",
                            requested_shares=order.shares,
                            executed_shares=0,
                            limit_price=limit_px,
                            status="SKIPPED",
                            order_id=order_id,
                            sleeve=order.sleeve,
                            reason="No held shares to sell.",
                        )
                    )
                    continue
                proceeds = sell_qty * limit_px
                net_proceeds = max(0.0, proceeds - commission)
                if self.account_mode == AccountMode.OPTION_A_CASH_T1:
                    settle_date = self.ledger.on_sell_fill(order_id, proceeds, commission, trade_date)
                    settle_note = f"settles {settle_date.isoformat()}"
                else:
                    # Option B (margin 1.0x): proceeds immediately available as 1.0x buying power (no T+1 hold)
                    cur_settled = self.ledger.available_settled_cash(trade_date)
                    self.ledger.reconcile_broker_settled_cash(cur_settled + net_proceeds, trade_date)
                    settle_note = "1.0x margin recycled immediately"
                same_day_proceeds += net_proceeds
                remaining = cur_qty - sell_qty
                if remaining > 0:
                    positions[order.symbol] = remaining
                else:
                    positions.pop(order.symbol, None)
                    avg_cost.pop(order.symbol, None)
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side="SELL",
                        requested_shares=order.shares,
                        executed_shares=sell_qty,
                        limit_price=limit_px,
                        fill_price=limit_px,
                        commission=commission,
                        status="FILLED",
                        order_id=order_id,
                        sleeve=order.sleeve,
                        reason=f"{order.reason}; {settle_note}",
                    )
                )
                _safe_record_tca(
                    self.tca_store,
                    FillTcaRecord(
                        order_id=order_id,
                        ts_utc=now_utc.isoformat(),
                        venue="PAPER_ETF",
                        asset_bucket="equities_etf",
                        symbol=order.symbol,
                        side="SELL",
                        quantity=float(sell_qty),
                        arrival_bid=float(order.reference_price),
                        arrival_ask=float(order.reference_price),
                        fill_price=float(limit_px),
                        commission_usd=float(commission),
                        strategy=order.sleeve,
                        is_paper=True,
                    ),
                )
            else:
                # BUY order (both modes draw cleanly from available ledger buying power; zero leverage)
                avail = self.ledger.available_settled_cash(trade_date)
                max_shares = int(max(0.0, avail - commission) // limit_px) if limit_px > 0.0 else 0
                buy_qty = min(int(order.shares), max_shares)
                if buy_qty <= 0:
                    executions.append(
                        EtfOrderExecution(
                            symbol=order.symbol,
                            side="BUY",
                            requested_shares=order.shares,
                            executed_shares=0,
                            limit_price=limit_px,
                            status="DEFERRED_T1",
                            order_id=order_id,
                            sleeve=order.sleeve,
                            reason=(
                                f"Deferred BUY {order.shares} {order.symbol} @ ${limit_px:.2f}: "
                                f"only ${avail:.2f} available cash (zero GFV / zero leverage)."
                            ),
                        )
                    )
                    notes.append(f"Deferred BUY {order.shares} {order.symbol} awaiting T+1 settlement.")
                    continue

                notional = buy_qty * limit_px
                self.ledger.reserve_buy(order_id, notional, commission, trade_date)
                self.ledger.on_buy_fill(order_id, notional, commission, is_final=True)

                prev_qty = int(positions.get(order.symbol, 0))
                prev_avg = float(avg_cost.get(order.symbol, 0.0))
                new_qty = prev_qty + buy_qty
                avg_cost[order.symbol] = ((prev_qty * prev_avg) + (buy_qty * limit_px)) / new_qty
                positions[order.symbol] = new_qty

                status: Literal["FILLED", "PARTIAL_T1_CAPPED"] = (
                    "FILLED" if buy_qty == order.shares else "PARTIAL_T1_CAPPED"
                )
                reason = (
                    order.reason
                    if status == "FILLED"
                    else f"{order.reason}; T+1 capped to {buy_qty}/{order.shares} sh (${avail:.2f} available)"
                )
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side="BUY",
                        requested_shares=order.shares,
                        executed_shares=buy_qty,
                        limit_price=limit_px,
                        fill_price=limit_px,
                        commission=commission,
                        status=status,
                        order_id=order_id,
                        sleeve=order.sleeve,
                        reason=reason,
                    )
                )
                _safe_record_tca(
                    self.tca_store,
                    FillTcaRecord(
                        order_id=order_id,
                        ts_utc=now_utc.isoformat(),
                        venue="PAPER_ETF",
                        asset_bucket="equities_etf",
                        symbol=order.symbol,
                        side="BUY",
                        quantity=float(buy_qty),
                        arrival_bid=float(order.reference_price),
                        arrival_ask=float(order.reference_price),
                        fill_price=float(limit_px),
                        commission_usd=float(commission),
                        strategy=order.sleeve,
                        is_paper=True,
                    ),
                )

        # Persist updated state
        self.state["positions"] = dict(sorted(positions.items()))
        self.state["avg_cost"] = {k: round(v, 4) for k, v in sorted(avg_cost.items())}
        self.state["last_prices"] = {k: round(v, 4) for k, v in sorted(prices.items())}
        if not is_duplicate:
            self.state["trading_days_completed"] = int(self.state.get("trading_days_completed", 0)) + 1
        self.state["last_trade_date"] = trade_date.isoformat()

        eq_after, settled_after, unsettled_after = self.mark_to_market_equity(trade_date, prices)
        curve = list(self.state.get("equity_curve", []))
        curve.append(
            {
                "date": trade_date.isoformat(),
                "equity": round(eq_after, 2),
                "settled_cash": round(settled_after, 2),
                "unsettled_cash": round(unsettled_after, 2),
                "regime": snapshot.regime_decision.regime.value,
            }
        )
        self.state["equity_curve"] = curve[-252:]
        self.state["last_regime"] = snapshot.regime_decision.regime.value
        self.state["last_control_mode"] = snapshot.regime_decision.control_mode.value
        self.state["current_equity"] = round(eq_after, 2)
        self.state["settled_cash"] = round(settled_after, 2)
        self.state["unsettled_cash"] = round(unsettled_after, 2)
        _write_json(self.state_path, self.state)

        grad = evaluate_etf_paper_graduation(
            starting_equity=float(self.state["starting_equity"]),
            current_equity=eq_after,
            trading_days_completed=int(self.state["trading_days_completed"]),
            violation_count=int(self.state.get("violation_count", 0)),
        )
        _write_json(self.graduation_path, grad.model_dump())

        report = EtfRebalanceReport(
            trade_date=trade_date.isoformat(),
            executed_at_utc=now_utc.isoformat(),
            stage="paper",
            account_mode=self.account_mode.value,
            regime=snapshot.regime_decision.regime.value,
            control_mode=snapshot.regime_decision.control_mode.value,
            equity_before=round(eq_before, 2),
            equity_after=round(eq_after, 2),
            settled_cash_after=round(settled_after, 2),
            unsettled_cash_after=round(unsettled_after, 2),
            positions_after=dict(sorted(positions.items())),
            orders=executions,
            notes=notes,
        )
        _append_jsonl(self.log_path, report.model_dump())
        return snapshot, report

    def run_simulation(
        self,
        daily_frames: Mapping[str, list[DailyBar]],
        config: EtfSwingConfig,
        *,
        sim_days: int = 5,
        cash_etf_price: float = 100.0,
    ) -> tuple[list[EtfRebalanceReport], EtfPaperGraduationReport]:
        """Warm up signals through prior history, then run ``sim_days`` persistent T+1 paper days."""
        active_syms = [s for s in config.universe if s in daily_frames and daily_frames[s]]
        if not active_syms:
            raise ValueError("daily_frames must contain at least one symbol from config.universe")
        by_sym_date = {s: {b.trade_date: b for b in daily_frames[s]} for s in active_syms}
        common_dates = sorted(set.intersection(*(set(m.keys()) for m in by_sym_date.values())))
        if len(common_dates) <= config.sma_days + sim_days:
            raise ValueError(
                f"Need > {config.sma_days + sim_days} common trading days; got {len(common_dates)}"
            )

        warmup_dates = common_dates[:-sim_days]
        sim_window = common_dates[-sim_days:]
        engine = EtfSwingPortfolioEngine(config)
        for d in warmup_dates:
            bars_d = {s: by_sym_date[s][d] for s in active_syms}
            engine.step(d, bars_d, equity=self.starting_equity, cash_etf_price=cash_etf_price)

        reports: list[EtfRebalanceReport] = []
        for d in sim_window:
            bars_d = {s: by_sym_date[s][d] for s in active_syms}
            _, rep = self.step_day(
                d,
                bars_d,
                engine=engine,
                cash_etf_price=cash_etf_price,
            )
            reports.append(rep)

        grad_raw = _read_json(self.graduation_path) or {}
        grad_raw["source"] = "paper_sim"
        grad_raw["live_eligible"] = False
        _write_json(self.graduation_path, grad_raw)
        grad = EtfPaperGraduationReport.model_validate(grad_raw)
        return reports, grad


_MAPPING_TS_KEYS: tuple[str, ...] = (
    "ts_utc",
    "timestamp",
    "quoteTime",
    "quoteTimeInLong",
    "quote_time",
    "quote_time_ms",
)


def _parse_quote_timestamp_utc(raw_ts: Any) -> datetime | None:
    """Parse a datetime, epoch (sec/ms/ns), or ISO-8601 quote timestamp to UTC."""
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        val = float(raw_ts)
        if not math.isfinite(val) or val <= 0.0:
            return None
        if val > 1e14:
            val /= 1e9
        elif val > 1e11:
            val /= 1e3
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(raw_ts, str):
        text = raw_ts.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return None


def _validate_live_quote_nbbo(
    raw_quote: QuoteSnapshot | Mapping[str, Any] | None,
    *,
    max_spread_pct: float,
    max_quote_age_ms: int,
    now_utc: datetime,
    max_clock_skew_ms: float = 2000.0,
    require_timestamp: bool = False,
) -> tuple[float | None, float | None, str | None]:
    """Validate live L1 NBBO quote (never fall back silently to stale daily close)."""
    if raw_quote is None:
        return (None, None, "missing_live_quote")
    ts_aware: datetime | None = None
    if isinstance(raw_quote, QuoteSnapshot):
        bid = float(raw_quote.bid)
        ask = float(raw_quote.ask)
        if raw_quote.ts_utc is None:
            return (None, None, "missing_quote_timestamp")
        ts_aware = _parse_quote_timestamp_utc(raw_quote.ts_utc)
        if ts_aware is None:
            return (None, None, "invalid_quote_timestamp")
    elif isinstance(raw_quote, Mapping):
        raw_b = raw_quote.get("bid", raw_quote.get("bidPrice"))
        raw_a = raw_quote.get("ask", raw_quote.get("askPrice"))
        if raw_b is None or raw_a is None:
            return (None, None, "missing_bid_or_ask")
        try:
            bid = float(raw_b)
            ask = float(raw_a)
        except (TypeError, ValueError):
            return (None, None, "non_numeric_bid_or_ask")
        present_ts_keys = [key for key in _MAPPING_TS_KEYS if key in raw_quote]
        if present_ts_keys:
            parsed_any = False
            for key in present_ts_keys:
                raw_val = raw_quote[key]
                if raw_val is None:
                    continue
                ts_aware = _parse_quote_timestamp_utc(raw_val)
                if ts_aware is None:
                    return (None, None, f"invalid_quote_timestamp({key})")
                parsed_any = True
                break
            if not parsed_any:
                return (None, None, "missing_quote_timestamp")
        elif require_timestamp:
            return (None, None, "missing_quote_timestamp")
    else:
        return (None, None, "invalid_quote_type")

    if ts_aware is not None:
        now_aware = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
        age_ms = (now_aware - ts_aware).total_seconds() * 1000.0
        if age_ms < -abs(float(max_clock_skew_ms)):
            return (None, None, f"future_clock_skew_quote({age_ms:.0f}ms<-{abs(float(max_clock_skew_ms)):.0f}ms)")
        if age_ms > float(max_quote_age_ms):
            return (None, None, f"stale_quote({age_ms:.0f}ms>{max_quote_age_ms}ms)")

    if not (math.isfinite(bid) and math.isfinite(ask)) or bid <= 0.0 or ask <= 0.0:
        return (None, None, f"non_positive_or_non_finite_quote(bid={bid},ask={ask})")
    if ask < bid:
        return (None, None, f"crossed_quote(bid={bid},ask={ask})")
    mid = 0.5 * (bid + ask)
    spread_pct = (ask - bid) / mid
    if spread_pct > float(max_spread_pct):
        return (None, None, f"spread_too_wide({spread_pct*100:.2f}%>{max_spread_pct*100:.2f}%)")
    return (bid, ask, None)


class EtfSchwabLiveExecutor:
    """Guarded Stage 3 Charles Schwab LIMIT-only daily-close ETF rebalancer."""

    def __init__(
        self,
        client: SchwabClientProtocol,
        data_dir: Path,
        *,
        bot_config: BotConfig | None = None,
        slippage_bps: float = 5.0,
        token_path: Path | None = None,
        risk_reducing_exit_max_spread_pct: float = 0.05,
        tca_store: TcaStore | None = None,
    ) -> None:
        self.client = client
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bot_config = bot_config or BotConfig()
        self.slippage_bps = float(slippage_bps)
        self.token_path = token_path or (self.data_dir / "schwab_token.json")
        self.live_state_path = self.data_dir / "etf_live_state.json"
        self.log_path = self.data_dir / "etf_rebalance_log.jsonl"
        self.limiter = TokenBucketLimiter(max_per_minute=self.bot_config.schwab_max_req_per_min)
        self.risk_reducing_exit_max_spread_pct = max(0.0, float(risk_reducing_exit_max_spread_pct))
        self.tca_store = tca_store

    def _acquire_rate_slot(self) -> None:
        if not self.limiter.acquire():
            raise SchwabRateLimitError(
                f"Schwab API rate limit exceeded ({self.bot_config.schwab_max_req_per_min} req/min)"
            )

    def _assert_live_unlocked(
        self,
        env: Mapping[str, str],
        *,
        dry_run: bool,
    ) -> None:
        _assert_not_killed(self.data_dir)
        if dry_run:
            return
        if self.bot_config.stage != TradingStage.LIVE:
            raise LiveStageLockedError(
                f"Live ETF execution requires TradingStage.LIVE (got {self.bot_config.stage.value})"
            )
        if env.get("LIVE_TRADING_CONFIRMED", "").strip().lower() != "true":
            raise LiveStageLockedError(
                "Live ETF execution locked: set LIVE_TRADING_CONFIRMED=true in environment"
            )
        grad_data = _read_json(self.data_dir / "etf_paper_graduation.json")
        if not grad_data or grad_data.get("passed") is not True:
            detail = (grad_data or {}).get("summary", "No ETF paper graduation record found")
            raise LiveStageLockedError(
                f"Live ETF execution locked: Stage 2 ETF paper graduation gate not passed ({detail})"
            )
        if grad_data.get("live_eligible") is False or grad_data.get("source") == "paper_sim":
            raise LiveStageLockedError(
                "Live ETF execution locked: offline paper-sim graduation cannot unlock live trading."
            )
        if self.token_path.exists():
            try:
                status: SchwabTokenStatus = inspect_schwab_token(self.token_path)
            except Exception as exc:
                raise LiveStageLockedError(f"Live ETF execution locked: invalid Schwab token ({exc})") from exc
            if status.refresh_expires_in_hours <= 0.0:
                raise LiveStageLockedError(
                    "Live ETF execution locked: Schwab OAuth refresh token is EXPIRED — run `bot schwab-auth`."
                )

    def _check_token_warning(self) -> str | None:
        if not self.token_path.exists():
            return None
        try:
            status: SchwabTokenStatus = inspect_schwab_token(self.token_path)
            if status.refresh_warning:
                return (
                    f"Schwab OAuth refresh token expires in {status.refresh_expires_in_hours:.1f}h (<24h); "
                    "re-authenticate soon."
                )
        except Exception:
            return None
        return None

    def execute_rebalance(
        self,
        trade_date: date,
        bars_by_symbol: Mapping[str, DailyBar],
        *,
        engine: EtfSwingPortfolioEngine,
        cash_etf_price: float = 100.0,
        execution_prices: Mapping[str, float] | None = None,
        dry_run: bool = True,
        force: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> tuple[EtfSwingSnapshot, EtfRebalanceReport]:
        """Reconcile broker balances/positions and preview or submit Schwab LIMIT rebalance orders."""
        env_map = os.environ if env is None else env
        self._assert_live_unlocked(env_map, dry_run=dry_run)
        token_warning = self._check_token_warning()
        now_utc = datetime.now(timezone.utc)

        # 0. Strict same-day live idempotency guard (prevents double-submit on repeated cron triggers)
        if not dry_run and not force:
            prior_live = _read_json(self.live_state_path)
            if prior_live and prior_live.get("last_trade_date") == trade_date.isoformat():
                snap_dup = engine.step(
                    trade_date,
                    dict(bars_by_symbol),
                    equity=float(prior_live.get("equity_after", 0.0) or 1.0),
                    current_shares={},
                    cash_etf_price=cash_etf_price,
                    execution_prices=dict(execution_prices) if execution_prices else None,
                )
                return snap_dup, EtfRebalanceReport(
                    trade_date=trade_date.isoformat(),
                    executed_at_utc=now_utc.isoformat(),
                    stage="live",
                    dry_run=False,
                    skipped_duplicate=True,
                    account_mode=self.bot_config.mode.value,
                    regime=snap_dup.regime_decision.regime.value,
                    control_mode=snap_dup.regime_decision.control_mode.value,
                    equity_before=float(prior_live.get("equity_after", 0.0) or 0.0),
                    equity_after=float(prior_live.get("equity_after", 0.0) or 0.0),
                    settled_cash_after=float(prior_live.get("settled_cash_after", 0.0) or 0.0),
                    unsettled_cash_after=0.0,
                    positions_after={
                        str(k): int(v) for k, v in (prior_live.get("positions_after") or {}).items()
                    },
                    orders=[],
                    token_warning=token_warning,
                    notes=[f"Skipped duplicate live rebalance for {trade_date.isoformat()} (idempotent guard)."],
                )

        # Managed ETF universe isolation: NEVER read or liquidate unrelated holdings in a shared account
        managed_universe: set[str] = (
            {str(s).strip().upper() for s in engine.config.universe}
            | {str(s).strip().upper() for s in execution_twin_symbols_for(engine.config.universe)}
            | {str(engine.config.cash_park_symbol).strip().upper()}
        )

        # 1. Sync live broker positions & balances before computing deltas
        self._acquire_rate_slot()
        raw_positions = self.client.get_positions() or []
        broker_positions: dict[str, int] = {}
        ignored_external_positions: dict[str, int] = {}
        for item in raw_positions:
            sym = str(item.get("symbol", "")).strip().upper()
            qty = int(float(item.get("qty", item.get("quantity", 0)) or 0))
            if sym and qty > 0:
                if sym in managed_universe:
                    broker_positions[sym] = qty
                else:
                    ignored_external_positions[sym] = qty

        self._acquire_rate_slot()
        balances = self.client.get_account_balances() or {}
        broker_equity = float(balances.get("equity", 0.0) or 0.0)
        broker_settled_cash = float(balances.get("settled_cash", 0.0) or 0.0)
        if broker_equity <= 0.0:
            raise RuntimeError(f"Broker reported non-positive equity: {broker_equity}")

        if not dry_run and self.bot_config.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
            if broker_equity < self.bot_config.pdt_unlock_floor:
                raise LiveStageLockedError(
                    f"Option B live rebalance blocked: equity ${broker_equity:,.2f} < "
                    f"PDT unlock floor ${self.bot_config.pdt_unlock_floor:,.2f}."
                )
            margin_check = getattr(self.client, "is_margin_approved", None)
            if callable(margin_check) and not bool(margin_check()):
                raise LiveStageLockedError(
                    "Option B live rebalance blocked: Schwab account is not margin-approved."
                )

        # 1b. Check working open orders at broker to prevent duplicate rebalance submissions
        open_order_symbols: set[str] = set()
        if callable(getattr(self.client, "get_open_orders", None)):
            self._acquire_rate_slot()
            for oo in self.client.get_open_orders() or []:
                o_sym = str(oo.get("symbol", "")).strip().upper()
                if o_sym:
                    open_order_symbols.add(o_sym)

        # 2. Compute exact whole-share target deltas from live broker equity & managed holdings only
        snapshot = engine.step(
            trade_date,
            dict(bars_by_symbol),
            equity=broker_equity,
            current_shares=broker_positions,
            cash_etf_price=cash_etf_price,
            execution_prices=dict(execution_prices) if execution_prices else None,
        )

        # 3. Price each order with strict live L1 NBBO -> marketable LIMIT payload (zero MARKET orders)
        remaining_settled = broker_settled_cash
        executions: list[EtfOrderExecution] = []
        notes = list(snapshot.notes)
        if ignored_external_positions:
            notes.append(
                f"Isolated shared account: ignored {len(ignored_external_positions)} unmanaged broker position(s) "
                f"outside Track A universe ({', '.join(sorted(ignored_external_positions))})."
            )
        has_get_order = callable(getattr(self.client, "get_order", None))

        for order in snapshot.orders:
            if order.symbol.strip().upper() not in managed_universe:
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=0,
                        limit_price=order.reference_price,
                        status="REJECTED_UNMANAGED_SYMBOL",
                        sleeve=order.sleeve,
                        reason=f"Blocked {order.side} {order.symbol}: symbol outside managed ETF universe.",
                    )
                )
                continue
            if order.symbol in open_order_symbols:
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=0,
                        limit_price=order.reference_price,
                        status="SKIPPED_OPEN_ORDER",
                        sleeve=order.sleeve,
                        reason=f"Skipped {order.side} {order.symbol}: open working order already exists at broker.",
                    )
                )
                continue

            self._acquire_rate_slot()
            try:
                raw_quote = self.client.get_quote(order.symbol)
            except Exception as exc:
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=0,
                        limit_price=order.reference_price,
                        status="REJECTED_QUOTE_GUARD",
                        sleeve=order.sleeve,
                        reason=f"Blocked {order.side} {order.symbol}: live quote fetch failed ({exc}).",
                    )
                )
                continue

            effective_max_spread = (
                max(self.bot_config.max_spread_pct, self.risk_reducing_exit_max_spread_pct)
                if order.side == "SELL"
                else self.bot_config.max_spread_pct
            )
            bid, ask, quote_err = _validate_live_quote_nbbo(
                raw_quote,
                max_spread_pct=effective_max_spread,
                max_quote_age_ms=self.bot_config.max_quote_age_ms,
                now_utc=datetime.now(timezone.utc),
                require_timestamp=not dry_run,
            )
            if quote_err is not None or bid is None or ask is None:
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=0,
                        limit_price=order.reference_price,
                        status="REJECTED_QUOTE_GUARD",
                        sleeve=order.sleeve,
                        reason=f"Blocked {order.side} {order.symbol}: live NBBO failed guard ({quote_err}).",
                    )
                )
                continue

            limit_px = compute_marketable_limit_price(
                order.side,
                order.reference_price,
                bid=bid,
                ask=ask,
                slippage_bps=self.slippage_bps,
            )

            qty = int(order.shares)
            if order.side == "BUY" and self.bot_config.mode == AccountMode.OPTION_A_CASH_T1:
                max_afford = int(max(0.0, remaining_settled) // limit_px) if limit_px > 0.0 else 0
                qty = min(qty, max_afford)
                if qty <= 0:
                    executions.append(
                        EtfOrderExecution(
                            symbol=order.symbol,
                            side="BUY",
                            requested_shares=order.shares,
                            executed_shares=0,
                            limit_price=limit_px,
                            status="DEFERRED_T1",
                            sleeve=order.sleeve,
                            reason=(
                                f"Deferred BUY {order.shares} {order.symbol} @ ${limit_px:.2f}: "
                                f"only ${remaining_settled:.2f} broker settled cash available."
                            ),
                        )
                    )
                    continue

            payload = _build_equity_order_payload(
                symbol=order.symbol,
                instruction=order.side,
                quantity=qty,
                order_type="LIMIT",
                limit_price=limit_px,
                session="NORMAL",
            )

            if dry_run:
                if order.side == "BUY":
                    remaining_settled = max(0.0, remaining_settled - (qty * limit_px))
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=qty,
                        limit_price=limit_px,
                        status="DRY_RUN_PREVIEW",
                        sleeve=order.sleeve,
                        reason=f"DRY RUN: {order.reason}",
                        schwab_payload=payload,
                    )
                )
            else:
                self._acquire_rate_slot()
                ack = self.client.place_order(payload)
                oid = str(ack.get("order_id", ""))
                ack_status = str(ack.get("status", "SUBMITTED")).upper()
                exec_status: Literal["FILLED", "PARTIALLY_FILLED", "SUBMITTED", "REJECTED"] = "SUBMITTED"
                exec_shares = qty
                info: Mapping[str, Any] = {}

                if ack_status == "REJECTED":
                    exec_status = "REJECTED"
                    exec_shares = 0
                elif ack_status == "FILLED":
                    exec_status = "FILLED"
                elif has_get_order and oid:
                    self._acquire_rate_slot()
                    info = self.client.get_order(oid) or {}
                    st = str(info.get("status", ack_status)).upper()
                    raw_f = (
                        info.get("filled_qty")
                        if info.get("filled_qty") is not None
                        else info.get("filled_quantity")
                    )
                    f_qty = int(float(raw_f)) if raw_f is not None else 0
                    if st == "FILLED" or f_qty >= qty:
                        exec_status = "FILLED"
                        exec_shares = qty
                    elif st == "REJECTED":
                        exec_status = "REJECTED"
                        exec_shares = 0
                    elif f_qty > 0:
                        exec_status = "PARTIALLY_FILLED"
                        exec_shares = f_qty
                    else:
                        exec_status = "SUBMITTED"
                        exec_shares = 0

                if order.side == "BUY" and exec_status != "REJECTED":
                    remaining_settled = max(0.0, remaining_settled - (qty * limit_px))
                raw_fill_px = (
                    info.get("avg_fill_price")
                    or info.get("average_price")
                    or info.get("fill_price")
                    or ack.get("fill_price")
                )
                resolved_fill_px: float | None = None
                if exec_status in ("FILLED", "PARTIALLY_FILLED") and exec_shares > 0:
                    resolved_fill_px = (
                        float(raw_fill_px)
                        if raw_fill_px is not None and math.isfinite(float(raw_fill_px)) and float(raw_fill_px) > 0.0
                        else float(limit_px)
                    )
                    if self.tca_store is not None:
                        tca_oid = oid or f"etf-live-{trade_date.isoformat()}-{order.side.lower()}-{order.symbol}"
                        _safe_record_tca(
                            self.tca_store,
                            FillTcaRecord(
                                order_id=tca_oid,
                                ts_utc=datetime.now(timezone.utc).isoformat(),
                                venue="SCHWAB_LIVE",
                                asset_bucket="equities_etf",
                                symbol=order.symbol,
                                side=order.side,
                                quantity=float(exec_shares),
                                arrival_bid=float(bid),
                                arrival_ask=float(ask),
                                fill_price=resolved_fill_px,
                                commission_usd=commission_for_venue("ARCA"),
                                strategy=order.sleeve,
                                is_paper=False,
                            ),
                        )
                executions.append(
                    EtfOrderExecution(
                        symbol=order.symbol,
                        side=order.side,
                        requested_shares=order.shares,
                        executed_shares=exec_shares,
                        limit_price=limit_px,
                        fill_price=resolved_fill_px,
                        status=exec_status,
                        order_id=oid,
                        sleeve=order.sleeve,
                        reason=order.reason,
                        schwab_payload=payload,
                    )
                )

        report = EtfRebalanceReport(
            trade_date=trade_date.isoformat(),
            executed_at_utc=now_utc.isoformat(),
            stage="live",
            dry_run=dry_run,
            account_mode=self.bot_config.mode.value,
            regime=snapshot.regime_decision.regime.value,
            control_mode=snapshot.regime_decision.control_mode.value,
            equity_before=round(broker_equity, 2),
            equity_after=round(broker_equity, 2),
            settled_cash_after=round(remaining_settled, 2),
            unsettled_cash_after=0.0,
            positions_after=broker_positions,
            orders=executions,
            token_warning=token_warning,
            notes=notes,
        )
        if not dry_run:
            _write_json(
                self.live_state_path,
                {
                    "last_trade_date": trade_date.isoformat(),
                    "executed_at_utc": now_utc.isoformat(),
                    "equity_after": round(broker_equity, 2),
                    "settled_cash_after": round(remaining_settled, 2),
                    "positions_after": broker_positions,
                    "orders_count": len(executions),
                },
            )
        _append_jsonl(self.log_path, report.model_dump())
        return snapshot, report
