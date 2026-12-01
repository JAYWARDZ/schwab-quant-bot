# Microsecond-Scalable Long-Only Equities Trading Bot & Strategy Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a three-stage long-only US equities (`< $8.00`) strategy lab, real-time paper trader, and Charles Schwab live execution bot with built-in plain-English trade explanations, rolling 1-week net-return evaluation, a `T+1` Cash vs. `$25k+` 1.0x High-Turnover Mode Selector, and microsecond-scalable `NautilusTrader` Rust-core architecture.

**Architecture:** All strategies inherit a pure `NautilusTrader` `Strategy` base class isolated from broker/HTTP libraries, emitting deterministic plain-English `TradeExplanation` logs and nanosecond latency telemetry. Stage 1 pairs `Polygon.io` (full-market + OTC daily scanner, multi-month bars) and `Databento` (native `NautilusTrader` L1 tick history) with `VectorBT` for rapid rolling-1-week parameter sweeps and `NautilusTrader` `BacktestEngine` for zero-drift verification. Stage 2 simulates realistic L1 Bid/Ask limit fills live without waiting on Schwab approval, and Stage 3 plugs in `SchwabLiveAdapter` (`schwab-py`) behind the same adapter boundary ready for future colocated DMA/FIX swapping.

**Tech Stack:** Python `>=3.11`, `nautilus_trader` (Rust-backed core), `vectorbt`, `schwab-py`, `polygon-api-client`, `databento`, `pydantic>=2`, `pandas`, `numpy`, `sqlite3`, `pyarrow`, `streamlit`, `plotly`, `pytest`, `httpx`.

**Spec:** `/home/draw/Clown_Around/docs/superpowers/specs/2026-12-01-schwab-quant-trading-bot-design.md`

## Global Constraints

- All project code, tests, configs, and experiment-local `AGENTS.md` live inside `/home/draw/Clown_Around/experiments/schwab-quant-bot/`.
- Long-only US equities strictly under `$8.00` (`price < 8.00`); primary focus `$6.00–$8.00`; sub-`$6.00` (exchange-listed and OTC) permitted only when the pre-trade Spread & Cost Expectancy Gate passes.
- Exact Schwab commission schedule: `$0.00` per trade for US national exchanges (`NASDAQ`, `NYSE`, `ARCA`, `AMEX`, `IEX`, `BATS`, `TXSE`); `$6.95` per trade (`$13.90` round trip) for `OTC` and any unknown/unverified venue.
- Account modes: `OPTION_A_CASH_T1` (dedicated Cash Account, strict `T+1` settled-cash ledger, zero Good Faith Violations) and `OPTION_B_HIGH_TURNOVER_1X` (unlockable only at verified equity `>= $25,500`, hard PDT floor `$25,000`, hard exposure cap `max_leverage = 1.0x`, zero margin borrowing).
- Entries use Limit Orders only; Level 1 Top-of-Book quotes (`Bid/Ask` price + size) + trade prints only in Phase 1; Regular Trading Hours (`09:30–16:00 ET`) only for order placement; default EOD flat exit at `15:55 ET`.
- Dynamic balance-driven slot sizing (default `10` slots, configurable `min_slot_notional = $200.00`, whole-share integer quantities) and per-symbol exclusivity lock (at most one active strategy per ticker at a time).
- Default daily max loss circuit breaker `-2.0%`; Schwab REST client-side pacing `<= 100 req/min`; live trading disabled by default unless `--stage live` AND `LIVE_TRADING_CONFIRMED=true` AND Stage 2 1-week net-positive graduation gate passes.
- Strategy modules under `src/schwab_bot/strategies/` must never import `schwab`, `polygon`, `httpx`, or `requests`.
- Secrets (`.env`, API keys, OAuth tokens, `.db`, `.parquet`) must be git-ignored and never committed.

## Review Focus

1. **Weekend & US Market Holiday `T+1` Rollover:** Selling on Friday or the trading day before a US market holiday (e.g., July 3 before July 4) must keep proceeds unsettled until the next NYSE trading business day, never settling on a weekend or holiday *(pinned in Task 2)*.
2. **Stale, Zero, or Inverted Live L1 Quotes:** Quotes with `bid <= 0`, `ask <= 0`, `ask < bid`, or timestamp older than `max_quote_age_ms` (default `5000 ms`) must be rejected cleanly by the Cost Gate with a plain-English skip instead of dividing by zero or placing bad limit orders *(pinned in Task 2)*.
3. **Intraday Equity Drop Below `$25,000` in Option B:** If account equity falls below `$25,000` while `OPTION_B_HIGH_TURNOVER_1X` is active, `RiskGuard` must immediately block new high-turnover entries and log a PDT protection block *(pinned in Task 3)*.
4. **Partial Entry Fill Followed by Cancel / Disaster Stop Sizing:** If a 100-share buy fills 40 shares and cancels 60, the `T+1` ledger must release reserved cash for the 60 unfilled shares immediately, and the live broker-side Stop-Limit disaster stop must be sized for exactly 40 shares—never 100, which would accidentally open a short position *(pinned in Tasks 2 & 8)*.
5. **Unfilled Marketable-Limit Exit on Fast Drop & OTC Market-Order Prohibition:** When a stop-loss or Kill Switch marketable-limit sell goes unfilled as `Bid` drops, the exit manager must cancel and reprice down in bounded steps and must never fall back to a `MARKET` order on an `OTC` venue *(pinned in Task 8)*.

---

## File Structure Map

All paths below are relative to `/home/draw/Clown_Around/experiments/schwab-quant-bot/`:

- `AGENTS.md` — Experiment-local agent rules and quick test/run commands.
- `pyproject.toml`, `.gitignore`, `.env.example` — Package metadata, pinned dependencies, secret/artifact exclusions.
- `src/schwab_bot/__init__.py` — Package version & public exports.
- `src/schwab_bot/config.py` — `TradingStage`, `AccountMode`, `VenueClass`, `CommissionSchedule`, `BotConfig`.
- `src/schwab_bot/explainability/models.py` — `DecisionEventType`, `CostCheckSnapshot`, `TradeExplanation`, `format_plain_english_narrative`, `ExplanationStore` (SQLite + JSONL).
- `src/schwab_bot/engine/cost_gate.py` — `QuoteSnapshot`, `CostGateDecision`, `evaluate_cost_gate`.
- `src/schwab_bot/engine/ledger.py` — `UsMarketCalendar`, `SlotAllocation`, `SettledCashLedger` (SQLite-backed `T+1` accounting).
- `src/schwab_bot/engine/risk_guard.py` — `OrderIntent`, `RiskDecision`, `RiskGuard` (Mode A/B enforcement, per-symbol lock, RTH session window, `-2.0%` daily breaker, rate limiter, live opt-in gate).
- `src/schwab_bot/data/watchlist.py` — `ScannerCandidate`, `WatchlistEntry`, `WatchlistStore`, `DailyScanner` (Polygon full-market + OTC `< $8.00` scanner with offline fixture mode).
- `src/schwab_bot/data/feeds.py` — `BarRecord`, `HistoricalDataLoader` (Parquet cache, Databento L1 loader, Polygon 1m/quote loader, synthetic offline fixture generator).
- `src/schwab_bot/strategies/base.py` — `SignalDecision`, `StrategyConfig`, `BaseExplainableStrategy` (pure `NautilusTrader` `Strategy` subclass with explainability emitter, `15:55 ET` flat exit, and latency telemetry).
- `src/schwab_bot/strategies/vwap_pullback.py` — Strategy #1: VWAP Pullback (trend continuation).
- `src/schwab_bot/strategies/orb_breakout.py` — Strategy #2: Opening Range / Relative-Volume Breakout.
- `src/schwab_bot/strategies/rsi_bb_reversion.py` — Strategy #3: RSI + Bollinger Band Mean Reversion.
- `src/schwab_bot/strategies/micro_momentum.py` — Strategy #4: Micro-Momentum L1 Quote/Volume Burst.
- `src/schwab_bot/lab/weekly_metrics.py` — `WeeklyWindowResult`, `WeeklyScorecard`, `compute_weekly_scorecard`, `build_walk_forward_splits`.
- `src/schwab_bot/lab/sweeper.py` — `SweepCandidate`, `VectorBTSweeper`, `NautilusVerifier`.
- `src/schwab_bot/adapters/dma_contract.py` — `LatencyRecord`, `DmaAdapterProtocol`.
- `src/schwab_bot/adapters/paper_adapter.py` — `PaperOrder`, `GraduationReport`, `SimulatedPaperAdapter`, `evaluate_paper_graduation`.
- `src/schwab_bot/adapters/schwab_adapter.py` — `TokenBucketLimiter`, `SchwabTokenStatus`, `SchwabLiveAdapter`.
- `src/schwab_bot/cli.py` — CLI entry point (`scan`, `sweep`, `verify`, `paper`, `live`, `kill`, `ui`).
- `src/schwab_bot/ui/viewmodels.py` — Pure data-prep & chart-annotation builders for all 5 dashboard views (unit-testable without a browser).
- `src/schwab_bot/ui/app.py` — Local Streamlit + Plotly 5-view interactive dashboard.
- `tests/` — One focused pytest file per module (`test_config_explainability.py`, `test_cost_gate_ledger.py`, `test_risk_guard.py`, `test_data_watchlist.py`, `test_strategies.py`, `test_lab_weekly.py`, `test_paper_adapter.py`, `test_schwab_adapter.py`, `test_cli_ui.py`).

---

### Task 1: Project Sandbox, Typed Config, Commission Schedule & Plain-English Trade Explainer

**Files:**
- Create: `experiments/schwab-quant-bot/AGENTS.md`
- Create: `experiments/schwab-quant-bot/pyproject.toml`
- Create: `experiments/schwab-quant-bot/.gitignore`
- Create: `experiments/schwab-quant-bot/.env.example`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/config.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/explainability/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/explainability/models.py`
- Test: `experiments/schwab-quant-bot/tests/test_config_explainability.py`

**Interfaces:**
- Consumes: none (foundational task).
- Produces:
  - `TradingStage(StrEnum)`: `BACKTEST`, `PAPER`, `LIVE`
  - `AccountMode(StrEnum)`: `OPTION_A_CASH_T1`, `OPTION_B_HIGH_TURNOVER_1X`
  - `VenueClass(StrEnum)`: `NATIONAL_EXCHANGE`, `OTC`, `UNKNOWN`
  - `classify_venue(exchange: str | None) -> VenueClass`
  - `commission_for_venue(exchange: str | None) -> float`
  - `BotConfig(BaseModel)` with fields: `stage`, `mode`, `max_price=8.00`, `primary_min_price=6.00`, `target_slots=10`, `min_slot_notional=200.0`, `pdt_unlock_floor=25500.0`, `pdt_hard_floor=25000.0`, `max_leverage=1.0`, `daily_max_loss_pct=0.02`, `max_spread_pct=0.015`, `min_reward_to_cost_ratio=2.5`, `max_quote_age_ms=5000`, `max_active_symbols=50`, `eod_flat_et="15:55"`, `max_exit_slippage_pct=0.005`, `schwab_max_req_per_min=100`
  - `DecisionEventType(StrEnum)`: `ENTRY_FILLED`, `EXIT_PROFIT`, `EXIT_STOP`, `EXIT_EOD`, `SKIPPED_COST_GATE`, `SKIPPED_T1_CASH`, `SKIPPED_RISK_LIMIT`, `SKIPPED_SYMBOL_LOCK`
  - `CostCheckSnapshot(BaseModel)` & `TradeExplanation(BaseModel)` (with defaults `indicators: dict[str, float] = Field(default_factory=dict)` and `narrative: str = ""` auto-populated by `format_plain_english_narrative` when empty)
  - `format_plain_english_narrative(event: TradeExplanation) -> str`
  - `ExplanationStore(db_path: Path, jsonl_path: Path)` with `.record(event: TradeExplanation) -> TradeExplanation` and `.query(symbol: str | None = None, strategy: str | None = None, limit: int = 200) -> list[TradeExplanation]`

- [ ] **Step 1: Scaffold sandbox files (`AGENTS.md`, `pyproject.toml`, `.gitignore`, `.env.example`, package `__init__.py` files)**

  Create `pyproject.toml` with Python `>=3.11`, src-layout (`src/schwab_bot`), runtime dependencies (`nautilus_trader`, `vectorbt`, `schwab-py`, `polygon-api-client`, `databento`, `pydantic>=2.0`, `pandas`, `numpy`, `pyarrow`, `pyyaml`, `httpx`, `streamlit`, `plotly`), and dev dependency `pytest`. Create `.gitignore` excluding `.env`, `*.db`, `*.jsonl`, `*.parquet`, `tokens/`, `.venv/`, `__pycache__/`. Create `.env.example` listing `POLYGON_API_KEY`, `DATABENTO_API_KEY`, `SCHWAB_APP_KEY`, `SCHWAB_APP_SECRET`, `SCHWAB_CALLBACK_URL`, `LIVE_TRADING_CONFIRMED=false`.

- [ ] **Step 2: Write the failing tests in `tests/test_config_explainability.py`**

```python
from datetime import datetime, timezone
from pathlib import Path
from schwab_bot.config import (
    AccountMode,
    BotConfig,
    TradingStage,
    VenueClass,
    classify_venue,
    commission_for_venue,
)
from schwab_bot.explainability.models import (
    CostCheckSnapshot,
    DecisionEventType,
    ExplanationStore,
    TradeExplanation,
    format_plain_english_narrative,
)

def test_venue_classification_and_schwab_commissions():
    for exch in ("NASDAQ", "NYSE", "ARCA", "AMEX", "IEX", "BATS", "TXSE"):
        assert classify_venue(exch) == VenueClass.NATIONAL_EXCHANGE
        assert commission_for_venue(exch) == 0.0
    for otc in ("OTC", "OTCQX", "OTCQB", "PINK", None, ""):
        assert commission_for_venue(otc) == 6.95

def test_bot_config_spec_defaults_and_invariants():
    cfg = BotConfig()
    assert cfg.stage == TradingStage.BACKTEST
    assert cfg.mode == AccountMode.OPTION_A_CASH_T1
    assert cfg.max_price == 8.00
    assert cfg.pdt_unlock_floor == 25500.0
    assert cfg.max_leverage == 1.0
    assert cfg.daily_max_loss_pct == 0.02
    assert cfg.eod_flat_et == "15:55"
    assert cfg.schwab_max_req_per_min == 100

def test_plain_english_narrative_and_persistent_store(tmp_path: Path):
    store = ExplanationStore(tmp_path / "exp.db", tmp_path / "exp.jsonl")
    ev = TradeExplanation(
        ts_utc=datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc),
        symbol="XYZ",
        venue="NASDAQ",
        strategy="vwap_pullback",
        params_hash="abc123",
        event_type=DecisionEventType.ENTRY_FILLED,
        shares=30,
        limit_price=6.85,
        reason_summary="Price pulled back to VWAP ($6.84) with 2.4x RVOL and EMA9 > EMA21",
        indicators={"vwap": 6.84, "rvol": 2.4, "ema9": 6.91, "ema21": 6.80},
        cost_check=CostCheckSnapshot(
            bid=6.83, ask=6.85, spread_dollars=0.02, spread_pct=0.0029,
            venue_commission=0.0, round_trip_cost=0.60,
            expected_gross_profit=5.10, reward_to_cost_ratio=8.5, passed=True,
        ),
        mode=AccountMode.OPTION_A_CASH_T1,
        settled_cash=1794.50,
        slot_label="3/10",
        weekly_net_pnl=42.10,
    )
    saved = store.record(ev)
    assert "BUY 30 sh XYZ @ $6.85" in saved.narrative
    assert "NASDAQ" in saved.narrative and "8.5x" in saved.narrative and "Slot 3/10" in saved.narrative
    loaded = store.query(symbol="XYZ")
    assert len(loaded) == 1 and loaded[0].narrative == saved.narrative
    assert (tmp_path / "exp.jsonl").read_text().strip() != ""
```

- [ ] **Step 3: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_config_explainability.py -v`  
  Expected: FAIL (`ModuleNotFoundError: No module named 'schwab_bot'`).

- [ ] **Step 4: Implement `config.py` and `explainability/models.py`**

  Implement `classify_venue`, `commission_for_venue`, and `BotConfig` (Pydantic v2 validation rejecting `max_leverage > 1.0`, `pdt_unlock_floor < 25000.0`, or `schwab_max_req_per_min > 120`) in `src/schwab_bot/config.py`. Implement `TradeExplanation`, deterministic `format_plain_english_narrative` (distinct readable templates for `ENTRY_FILLED`, exits, and each `SKIPPED_*` type citing spread, commission, reward-to-cost, and slot/mode), and SQLite + JSONL `ExplanationStore` in `src/schwab_bot/explainability/models.py`.

- [ ] **Step 5: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_config_explainability.py -v`  
  Expected: PASS (3 passed).

- [ ] **Step 6: Commit**

```bash
git add experiments/schwab-quant-bot/
git commit -m "feat(schwab-bot): scaffold sandbox, typed config, Schwab fee schedule, and trade explainer"
```

---

### Task 2: Pre-Trade Spread & Cost Expectancy Gate + Dynamic `T+1` Settled Cash Ledger

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/engine/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/engine/cost_gate.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/engine/ledger.py`
- Test: `experiments/schwab-quant-bot/tests/test_cost_gate_ledger.py`

**Interfaces:**
- Consumes: `BotConfig`, `commission_for_venue`, `CostCheckSnapshot` from Task 1.
- Produces:
  - `QuoteSnapshot(BaseModel)`: `symbol: str`, `venue: str | None`, `bid: float`, `ask: float`, `bid_size: int`, `ask_size: int`, `ts_utc: datetime`
  - `CostGateDecision(BaseModel)`: `passed: bool`, `reason: str`, `snapshot: CostCheckSnapshot`
  - `evaluate_cost_gate(quote: QuoteSnapshot, shares: int, target_move_per_share: float, now_utc: datetime, config: BotConfig) -> CostGateDecision`
  - `UsMarketCalendar`: `.next_settlement_date(trade_date: date) -> date` (skips weekends and NYSE holidays)
  - `SlotAllocation(BaseModel)`: `active_slots: int`, `slot_budget: float`, `shares: int`
  - `SettledCashLedger(db_path: Path, initial_settled_cash: float, calendar: UsMarketCalendar | None = None)`:
    - `.available_settled_cash(as_of: date) -> float`
    - `.settle_due(as_of: date) -> float`
    - `.compute_slot_allocation(as_of: date, limit_price: float, config: BotConfig) -> SlotAllocation`
    - `.reserve_buy(order_id: str, notional: float, commission: float, as_of: date) -> None` (raises `InsufficientSettledCashError` if unfunded)
    - `.on_buy_fill(order_id: str, filled_notional: float, commission: float, is_final: bool) -> None`
    - `.on_buy_cancel(order_id: str) -> float` (returns released reserved cash)
    - `.on_sell_fill(order_id: str, gross_proceeds: float, commission: float, trade_date: date) -> date` (returns `settle_date`)
    - `.reconcile_broker_settled_cash(broker_settled_cash: float, as_of: date) -> float`

- [ ] **Step 1: Write the failing tests in `tests/test_cost_gate_ledger.py`**

```python
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pytest
from schwab_bot.config import BotConfig
from schwab_bot.engine.cost_gate import QuoteSnapshot, evaluate_cost_gate
from schwab_bot.engine.ledger import InsufficientSettledCashError, SettledCashLedger, UsMarketCalendar

def test_cost_gate_passes_liquid_nasdaq_and_rejects_fee_crushed_otc():
    cfg = BotConfig()
    now = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_nasdaq = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.83, ask=6.85, bid_size=500, ask_size=400, ts_utc=now)
    res = evaluate_cost_gate(q_nasdaq, shares=30, target_move_per_share=0.17, now_utc=now, config=cfg)
    assert res.passed is True and res.snapshot.venue_commission == 0.0

    q_otc = QuoteSnapshot(symbol="ABC", venue="OTC", bid=1.35, ask=1.40, bid_size=1000, ask_size=1000, ts_utc=now)
    res_otc = evaluate_cost_gate(q_otc, shares=100, target_move_per_share=0.08, now_utc=now, config=cfg)
    assert res_otc.passed is False and res_otc.snapshot.round_trip_cost == pytest.approx(18.90)

def test_cost_gate_rejects_stale_zero_and_inverted_quotes():  # Review Focus #2
    cfg = BotConfig(max_quote_age_ms=5000)
    now = datetime(2026, 11, 10, 15, 0, 10, tzinfo=timezone.utc)
    for bad in (
        QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=0.0, ask=6.50, bid_size=0, ask_size=100, ts_utc=now),
        QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.60, ask=6.50, bid_size=100, ask_size=100, ts_utc=now),
        QuoteSnapshot(symbol="Z", venue="NASDAQ", bid=6.50, ask=6.52, bid_size=100, ask_size=100, ts_utc=now - timedelta(seconds=6)),
    ):
        res = evaluate_cost_gate(bad, shares=30, target_move_per_share=0.20, now_utc=now, config=cfg)
        assert res.passed is False

def test_t1_settlement_respects_weekends_and_us_holidays(tmp_path: Path):  # Review Focus #1
    cal = UsMarketCalendar()
    assert cal.next_settlement_date(date(2026, 11, 13)) == date(2026, 11, 16)  # Fri -> Mon
    assert cal.next_settlement_date(date(2026, 7, 2)) == date(2026, 7, 6)     # Thu before Fri July 3 observed holiday -> Mon
    ledger = SettledCashLedger(tmp_path / "l.db", initial_settled_cash=1000.0, calendar=cal)
    ledger.reserve_buy("b1", notional=500.0, commission=0.0, as_of=date(2026, 11, 13))
    ledger.on_buy_fill("b1", filled_notional=500.0, commission=0.0, is_final=True)
    settle_dt = ledger.on_sell_fill("s1", gross_proceeds=520.0, commission=0.0, trade_date=date(2026, 11, 13))
    assert settle_dt == date(2026, 11, 16)
    assert ledger.available_settled_cash(date(2026, 11, 14)) == pytest.approx(500.0)
    assert ledger.available_settled_cash(date(2026, 11, 16)) == pytest.approx(1020.0)

def test_partial_fill_cancel_releases_unfilled_cash_and_dynamic_slots(tmp_path: Path):  # Review Focus #4
    cfg = BotConfig(target_slots=10, min_slot_notional=200.0)
    ledger = SettledCashLedger(tmp_path / "l2.db", initial_settled_cash=500.0)
    alloc = ledger.compute_slot_allocation(date(2026, 11, 10), limit_price=6.50, config=cfg)
    assert alloc.active_slots == 2 and alloc.slot_budget == pytest.approx(250.0) and alloc.shares == 38
    ledger.reserve_buy("b2", notional=500.0, commission=0.0, as_of=date(2026, 11, 10))
    with pytest.raises(InsufficientSettledCashError):
        ledger.reserve_buy("b3", notional=10.0, commission=0.0, as_of=date(2026, 11, 10))
    ledger.on_buy_fill("b2", filled_notional=200.0, commission=0.0, is_final=False)
    released = ledger.on_buy_cancel("b2")
    assert released == pytest.approx(300.0)
    assert ledger.available_settled_cash(date(2026, 11, 10)) == pytest.approx(300.0)
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_cost_gate_ledger.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `engine/cost_gate.py` and `engine/ledger.py`**

  In `cost_gate.py`, validate quote freshness (`age_ms <= config.max_quote_age_ms`), `bid > 0`, `ask >= bid`, `ask < config.max_price`, `spread_pct <= config.max_spread_pct`, and `expected_gross_profit >= round_trip_cost * config.min_reward_to_cost_ratio` (treating zero cost cleanly). In `ledger.py`, persist `settled_cash`, `unsettled_buckets`, and `open_reservations` in SQLite; implement US NYSE holiday table (New Year's, MLK, Presidents, Good Friday, Memorial, Juneteenth, Independence Day observed, Labor, Thanksgiving, Christmas observed); scale `active_slots = max(1, min(config.target_slots, int(avail // config.min_slot_notional)))` when `avail >= config.min_slot_notional`.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_cost_gate_ledger.py -v`  
  Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/engine/ experiments/schwab-quant-bot/tests/test_cost_gate_ledger.py
git commit -m "feat(schwab-bot): add pre-trade spread/cost gate and SQLite T+1 settled cash ledger"
```

---

### Task 3: Dual-Mode Risk Guard, Per-Symbol Exclusivity Lock, RTH Window & Circuit Breakers

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/engine/risk_guard.py`
- Test: `experiments/schwab-quant-bot/tests/test_risk_guard.py`

**Interfaces:**
- Consumes: `BotConfig`, `AccountMode`, `TradingStage`, `DecisionEventType` (Task 1); `QuoteSnapshot`, `evaluate_cost_gate`, `SettledCashLedger` (Task 2).
- Produces:
  - `OrderIntent(BaseModel)`: `order_id: str`, `symbol: str`, `strategy: str`, `side: Literal["BUY", "SELL"]`, `shares: int`, `limit_price: float`, `target_move_per_share: float`, `quote: QuoteSnapshot`, `now_utc: datetime`
  - `RiskDecision(BaseModel)`: `allowed: bool`, `event_type: DecisionEventType | None`, `reason: str`
  - `RiskGuard(config: BotConfig, ledger: SettledCashLedger, start_of_day_equity: float)`:
    - `.evaluate_entry(intent: OrderIntent, current_equity: float, open_long_market_value: float, open_buy_reserves: float) -> RiskDecision`
    - `.acquire_symbol_lock(symbol: str, strategy: str) -> bool` / `.release_symbol_lock(symbol: str, strategy: str) -> None`
    - `.set_mode(new_mode: AccountMode, verified_equity: float, is_margin_approved: bool) -> None` (raises `ModeSwitchDeniedError` if `OPTION_B_HIGH_TURNOVER_1X` lacks `>= pdt_unlock_floor` or margin approval)
    - `.assert_live_stage_allowed(env: Mapping[str, str], paper_graduated: bool) -> None` (raises `LiveStageLockedError`)

- [ ] **Step 1: Write the failing tests in `tests/test_risk_guard.py`**

```python
from datetime import datetime, timezone
from pathlib import Path
import pytest
from schwab_bot.config import AccountMode, BotConfig, TradingStage
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import (
    LiveStageLockedError,
    ModeSwitchDeniedError,
    OrderIntent,
    RiskGuard,
)
from schwab_bot.explainability.models import DecisionEventType

def _intent(symbol="XYZ", strategy="vwap", price=6.80, shares=30, hour_utc=15, minute=0):
    ts = datetime(2026, 11, 10, hour_utc, minute, tzinfo=timezone.utc)  # 10:00 ET
    return OrderIntent(
        order_id="o1", symbol=symbol, strategy=strategy, side="BUY",
        shares=shares, limit_price=price, target_move_per_share=0.20,
        quote=QuoteSnapshot(symbol=symbol, venue="NASDAQ", bid=price - 0.01, ask=price, bid_size=500, ask_size=500, ts_utc=ts),
        now_utc=ts,
    )

def test_price_ceiling_rth_window_symbol_lock_and_daily_loss_breaker(tmp_path: Path):
    cfg = BotConfig()
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l.db", 2000.0), start_of_day_equity=2000.0)
    assert guard.evaluate_entry(_intent(price=8.05), 2000.0, 0.0, 0.0).allowed is False
    assert guard.evaluate_entry(_intent(hour_utc=13, minute=0), 2000.0, 0.0, 0.0).allowed is False  # 08:00 ET pre-market
    assert guard.acquire_symbol_lock("XYZ", "vwap") is True
    res_lock = guard.evaluate_entry(_intent(strategy="orb"), 2000.0, 0.0, 0.0)
    assert res_lock.allowed is False and res_lock.event_type == DecisionEventType.SKIPPED_SYMBOL_LOCK
    res_loss = guard.evaluate_entry(_intent(symbol="AAA"), 1955.0, 0.0, 0.0)  # -2.25% > 2.0% breaker
    assert res_loss.allowed is False and res_loss.event_type == DecisionEventType.SKIPPED_RISK_LIMIT

def test_option_b_pdt_floor_1x_cap_and_intraday_dip_block(tmp_path: Path):  # Review Focus #3
    cfg = BotConfig()
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l2.db", 26000.0), start_of_day_equity=26000.0)
    with pytest.raises(ModeSwitchDeniedError):
        guard.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=25100.0, is_margin_approved=True)
    guard.set_mode(AccountMode.OPTION_B_HIGH_TURNOVER_1X, verified_equity=26000.0, is_margin_approved=True)
    # 1.0x leverage cap: 25900 open + 204 new > 26000 equity
    assert guard.evaluate_entry(_intent(shares=30, price=6.80), 26000.0, 25900.0, 0.0).allowed is False
    # Intraday dip below $25,000 hard PDT floor blocks Option B immediately
    res_pdt = guard.evaluate_entry(_intent(shares=10, price=6.80), 24950.0, 0.0, 0.0)
    assert res_pdt.allowed is False and "25,000" in res_pdt.reason

def test_live_stage_double_opt_in_gate(tmp_path: Path):
    cfg = BotConfig(stage=TradingStage.LIVE)
    guard = RiskGuard(cfg, SettledCashLedger(tmp_path / "l3.db", 2000.0), start_of_day_equity=2000.0)
    with pytest.raises(LiveStageLockedError):
        guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "false"}, paper_graduated=True)
    with pytest.raises(LiveStageLockedError):
        guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=False)
    guard.assert_live_stage_allowed({"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_risk_guard.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `engine/risk_guard.py`**

  Check rules in strict order: RTH (`09:30 <= et_time < 15:55` for new entries using `zoneinfo.ZoneInfo("America/New_York")`), `limit_price < config.max_price`, daily loss breaker (`(start_of_day_equity - current_equity) / start_of_day_equity >= config.daily_max_loss_pct`), per-symbol lock (another strategy owns symbol), per-symbol/minute runaway order cap, pre-trade `evaluate_cost_gate`, and mode-specific funding (`OPTION_A_CASH_T1` settled cash check vs. `OPTION_B_HIGH_TURNOVER_1X` `current_equity >= config.pdt_hard_floor` and `open_long_market_value + open_buy_reserves + notional <= current_equity * config.max_leverage`).

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_risk_guard.py -v`  
  Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/engine/risk_guard.py experiments/schwab-quant-bot/tests/test_risk_guard.py
git commit -m "feat(schwab-bot): add dual-mode RiskGuard, per-symbol lock, RTH gate, and PDT safety floor"
```

---

### Task 4: Automated Daily Scanner, Editable Watchlist & High-Accuracy Historical Data Loader

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/data/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/data/watchlist.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/data/feeds.py`
- Test: `experiments/schwab-quant-bot/tests/test_data_watchlist.py`

**Interfaces:**
- Consumes: `BotConfig`, `VenueClass`, `classify_venue`, `commission_for_venue` (Task 1); `QuoteSnapshot` (Task 2).
- Produces:
  - `ScannerCandidate(BaseModel)`: `symbol: str`, `venue: str`, `price: float`, `volume: int`, `rvol: float`, `spread_pct: float`, `tier: Literal["PRIMARY_6_8", "PENNY_UNDER_6"]`, `commission: float`
  - `WatchlistEntry(BaseModel)`: `symbol: str`, `venue: str`, `source: Literal["SCANNER", "MANUAL"]`, `pinned: bool`, `blacklisted: bool`, `last_price: float`
  - `WatchlistStore(db_path: Path, max_active: int = 50)`: `.apply_scan(candidates: list[ScannerCandidate]) -> list[WatchlistEntry]`, `.pin(symbol: str) -> None`, `.add_manual(symbol: str, venue: str, price: float) -> None`, `.remove(symbol: str) -> None`, `.blacklist(symbol: str) -> None`, `.active_symbols() -> list[WatchlistEntry]`
  - `DailyScanner(config: BotConfig, snapshot_provider: Callable[[], list[dict]] | None = None)`: `.scan() -> list[ScannerCandidate]` (filters `< $8.00`, volume/spread floors, tags `$6–$8` primary vs `< $6` opportunistic, defaults to Polygon full-market snapshot when `POLYGON_API_KEY` set)
  - `HistoricalDataLoader(cache_dir: Path)`:
    - `.load_bars(symbol: str, start: date, end: date, interval: str = "1m", source: Literal["auto", "polygon", "databento", "synthetic"] = "auto") -> pd.DataFrame` (columns: `ts_utc`, `open`, `high`, `low`, `close`, `volume`, `bid`, `ask`, `bid_size`, `ask_size`, `venue`)
    - `.load_l1_ticks(symbol: str, start: date, end: date, source: Literal["auto", "databento", "synthetic"] = "auto") -> pd.DataFrame`
    - `.generate_synthetic_fixture(symbol: str, venue: str, weeks: int = 6, seed: int = 42) -> pd.DataFrame` (deterministic RTH 1-min bars + realistic L1 Bid/Ask spreads for offline tests/demos)

- [ ] **Step 1: Write the failing tests in `tests/test_data_watchlist.py`**

```python
from datetime import date
from pathlib import Path
from schwab_bot.config import BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.data.watchlist import DailyScanner, WatchlistStore

def test_daily_scanner_filters_price_tiers_and_respects_watchlist_edits(tmp_path: Path):
    raw = [
        {"symbol": "GOOD", "venue": "NASDAQ", "price": 7.10, "volume": 1_200_000, "rvol": 2.3, "bid": 7.09, "ask": 7.11},
        {"symbol": "PENNY", "venue": "OTC", "price": 2.10, "volume": 900_000, "rvol": 4.5, "bid": 2.08, "ask": 2.12},
        {"symbol": "TOOHIGH", "venue": "NYSE", "price": 8.25, "volume": 5_000_000, "rvol": 3.0, "bid": 8.24, "ask": 8.26},
        {"symbol": "ILLIQ", "venue": "NASDAQ", "price": 6.50, "volume": 50_000, "rvol": 1.0, "bid": 6.40, "ask": 6.60},
    ]
    scanner = DailyScanner(BotConfig(), snapshot_provider=lambda: raw)
    candidates = scanner.scan()
    by_sym = {c.symbol: c for c in candidates}
    assert set(by_sym) == {"GOOD", "PENNY"}
    assert by_sym["GOOD"].tier == "PRIMARY_6_8" and by_sym["GOOD"].commission == 0.0
    assert by_sym["PENNY"].tier == "PENNY_UNDER_6" and by_sym["PENNY"].commission == 6.95

    store = WatchlistStore(tmp_path / "wl.db", max_active=2)
    store.blacklist("PENNY")
    store.add_manual("PINNED", "TXSE", 6.90)
    store.pin("PINNED")
    active = store.apply_scan(candidates)
    assert [e.symbol for e in active] == ["PINNED", "GOOD"]

def test_historical_loader_caches_parquet_and_generates_multiweek_l1_fixture(tmp_path: Path):
    loader = HistoricalDataLoader(tmp_path / "cache")
    df = loader.load_bars("XYZ", date(2026, 9, 1), date(2026, 10, 15), source="synthetic")
    assert {"ts_utc", "open", "high", "low", "close", "volume", "bid", "ask", "bid_size", "ask_size", "venue"} <= set(df.columns)
    assert (df["ask"] >= df["bid"]).all() and (df["close"] < 8.0).all()
    assert len(list((tmp_path / "cache").glob("*.parquet"))) >= 1
    df2 = loader.load_bars("XYZ", date(2026, 9, 1), date(2026, 10, 15), source="synthetic")
    assert len(df2) == len(df)
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_data_watchlist.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `data/watchlist.py` and `data/feeds.py`**

  In `watchlist.py`, filter `price < config.max_price`, primary tier `>= config.primary_min_price` (`volume >= 500_000`, `spread_pct <= config.max_spread_pct`), opportunistic penny tier `< config.primary_min_price` (`volume >= 500_000`, `rvol >= 2.0`, `spread_pct <= 0.03`), plus default Polygon REST snapshot fetcher when `snapshot_provider` is `None`. Keep `WatchlistStore` pinned symbols first, drop blacklisted symbols, cap to `max_active`. In `feeds.py`, implement Parquet disk caching keyed by `(symbol, interval, start, end, source)`, Polygon REST 1m/quote fetcher, Databento `Historical` L1 MBP-1/TBBO fetcher, and deterministic RTH synthetic fixture generator spanning `weeks` trading weeks.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_data_watchlist.py -v`  
  Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/data/ experiments/schwab-quant-bot/tests/test_data_watchlist.py
git commit -m "feat(schwab-bot): add automated daily scanner, editable watchlist, and Parquet/Databento/Polygon data loader"
```

---

### Task 5: Shared NautilusTrader Strategy Base & 4 Long-Only Explainable Strategies

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/base.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/vwap_pullback.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/orb_breakout.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/rsi_bb_reversion.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/strategies/micro_momentum.py`
- Test: `experiments/schwab-quant-bot/tests/test_strategies.py`

**Interfaces:**
- Consumes: `BotConfig`, `TradeExplanation`, `ExplanationStore` (Task 1); `QuoteSnapshot` (Task 2); `RiskGuard`, `OrderIntent` (Task 3).
- Produces:
  - `SignalDecision(BaseModel)`: `action: Literal["HOLD", "ENTER_LONG", "EXIT_PROFIT", "EXIT_STOP", "EXIT_EOD"]`, `limit_price: float | None`, `target_move_per_share: float`, `stop_price: float | None`, `reason_summary: str`, `indicators: dict[str, float]`
  - `StrategyMeta(BaseModel)`: `name: str`, `display_name: str`, `archetype: str`, `plain_english_guide: str`, `default_params: dict[str, float]`, `param_grid: dict[str, list[float]]`
  - `BaseExplainableStrategy` (subclasses `nautilus_trader.trading.strategy.Strategy` with shared `evaluate_signals_df(df: pd.DataFrame, params: dict) -> pd.DataFrame` vectorizable hook, `on_quote_tick`, `on_bar`, `15:55 ET` flat check, `RiskGuard` enforcement, `ExplanationStore` logging, and nanosecond `ts_quote_recv_ns -> ts_signal_ns -> ts_order_emit_ns` recording)
  - `STRATEGY_REGISTRY: dict[str, type[BaseExplainableStrategy]]` mapping `"vwap_pullback"`, `"orb_breakout"`, `"rsi_bb_reversion"`, `"micro_momentum"`

- [ ] **Step 1: Write the failing tests in `tests/test_strategies.py`**

```python
import ast
from pathlib import Path
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.strategies import STRATEGY_REGISTRY

FORBIDDEN_IMPORTS = {"schwab", "polygon", "httpx", "requests", "urllib"}

def test_all_four_strategies_registered_with_plain_english_guides_and_signals(tmp_path: Path):
    assert set(STRATEGY_REGISTRY) == {
        "vwap_pullback", "orb_breakout", "rsi_bb_reversion", "micro_momentum",
    }
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture("XYZ", "NASDAQ", weeks=2, seed=7)
    for name, cls in STRATEGY_REGISTRY.items():
        meta = cls.meta()
        assert len(meta.plain_english_guide) > 40 and len(meta.param_grid) >= 2
        sig_df = cls.evaluate_signals_df(df, meta.default_params)
        assert {"enter_long", "exit_long", "reason", "target_move_per_share", "stop_pct"} <= set(sig_df.columns)
        assert sig_df["enter_long"].dtype == bool and sig_df["exit_long"].dtype == bool

def test_strategy_modules_never_import_broker_or_http_libraries():
    strat_dir = Path("experiments/schwab-quant-bot/src/schwab_bot/strategies")
    for py_file in strat_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in FORBIDDEN_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in FORBIDDEN_IMPORTS
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_strategies.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `strategies/base.py` and all 4 strategy modules**

  Implement `BaseExplainableStrategy(Strategy)` in `base.py` using `nautilus_trader` domain objects (`QuoteTick`, `Bar`, `LimitOrder`, `OrderFilled`), delegating pre-trade checks to `RiskGuard`, enforcing `15:55 ET` flat exit, and emitting `TradeExplanation` on every fill or skip. Implement the 4 strategies with clear plain-English guides and deterministic indicator rules:
  1. `vwap_pullback.py`: intraday VWAP + `ema_fast > ema_slow` + pullback band + `rvol >= min_rvol`.
  2. `orb_breakout.py`: first `orb_minutes` high break + `rvol >= min_rvol` + trailing stop %.
  3. `rsi_bb_reversion.py`: close touches/crosses lower Bollinger Band (`bb_period`, `bb_std`) + RSI(`rsi_period`) recovering above `rsi_oversold` + hard stop and max-hold bars.
  4. `micro_momentum.py`: L1 quote imbalance `(bid_size - ask_size) / (bid_size + ask_size) >= min_imbalance` + short-window volume burst + tight scalp target/stop.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_strategies.py -v`  
  Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/strategies/ experiments/schwab-quant-bot/tests/test_strategies.py
git commit -m "feat(schwab-bot): implement NautilusTrader BaseExplainableStrategy and 4 long-only strategies"
```

---

### Task 6: Stage 1 Rolling 1-Week Metrics, VectorBT Parameter Sweeper & NautilusTrader Parity Verifier

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/lab/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/lab/weekly_metrics.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/lab/sweeper.py`
- Test: `experiments/schwab-quant-bot/tests/test_lab_weekly.py`

**Interfaces:**
- Consumes: `BotConfig`, `commission_for_venue`, `TradeExplanation`, `ExplanationStore` (Task 1); `SettledCashLedger` (Task 2); `RiskGuard` (Task 3); `HistoricalDataLoader` (Task 4); `STRATEGY_REGISTRY` (Task 5).
- Produces:
  - `WeeklyWindowResult(BaseModel)`: `week_start: date`, `week_end: date`, `trades: int`, `gross_pnl: float`, `spread_cost: float`, `commission_cost: float`, `net_pnl: float`, `net_return_pct: float`, `max_intraday_drawdown_pct: float`, `net_positive: bool`
  - `WeeklyScorecard(BaseModel)`: `weeks: list[WeeklyWindowResult]`, `total_net_pnl: float`, `weekly_win_rate: float`, `worst_week_return_pct: float`, `gross_pnl: float`, `total_spread_cost: float`, `total_commission_cost: float`
  - `compute_weekly_scorecard(trades_df: pd.DataFrame, starting_equity: float) -> WeeklyScorecard`
  - `build_walk_forward_splits(df: pd.DataFrame, train_weeks: int = 3, test_weeks: int = 1) -> list[tuple[pd.DataFrame, pd.DataFrame]]`
  - `SweepCandidate(BaseModel)`: `strategy: str`, `params: dict[str, float]`, `spread_multiplier: float`, `scorecard: WeeklyScorecard`, `out_of_sample_scorecard: WeeklyScorecard | None`
  - `VectorBTSweeper(config: BotConfig)`: `.sweep(strategy_name: str, bars_df: pd.DataFrame, starting_equity: float, spread_multipliers: tuple[float, ...] = (1.0, 2.0)) -> list[SweepCandidate]` (ranked by out-of-sample / weekly win rate & net return)
  - `NautilusVerifier(config: BotConfig)`: `.verify(strategy_name: str, params: dict[str, float], bars_df: pd.DataFrame, starting_equity: float, explanation_store: ExplanationStore) -> tuple[WeeklyScorecard, list[TradeExplanation]]` (runs `nautilus_trader.backtest.engine.BacktestEngine` with the real `BaseExplainableStrategy`, `RiskGuard`, and `SettledCashLedger`)

- [ ] **Step 1: Write the failing tests in `tests/test_lab_weekly.py`**

```python
from datetime import date, datetime, timezone
from pathlib import Path
import pandas as pd
import pytest
from schwab_bot.config import BotConfig
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.explainability.models import ExplanationStore
from schwab_bot.lab.sweeper import NautilusVerifier, VectorBTSweeper
from schwab_bot.lab.weekly_metrics import build_walk_forward_splits, compute_weekly_scorecard

def test_weekly_scorecard_gross_to_net_waterfall_and_weekly_win_rate():
    trades = pd.DataFrame([
        {"exit_ts": datetime(2026, 10, 6, 15, 0, tzinfo=timezone.utc), "gross_pnl": 50.0, "spread_cost": 4.0, "commission_cost": 0.0},
        {"exit_ts": datetime(2026, 10, 7, 15, 0, tzinfo=timezone.utc), "gross_pnl": -10.0, "spread_cost": 2.0, "commission_cost": 0.0},
        {"exit_ts": datetime(2026, 10, 14, 15, 0, tzinfo=timezone.utc), "gross_pnl": 5.0, "spread_cost": 3.0, "commission_cost": 13.90},
    ])
    card = compute_weekly_scorecard(trades, starting_equity=2000.0)
    assert len(card.weeks) == 2
    assert card.weeks[0].net_pnl == pytest.approx(34.0) and card.weeks[0].net_positive is True
    assert card.weeks[1].net_pnl == pytest.approx(-11.90) and card.weeks[1].net_positive is False
    assert card.weekly_win_rate == pytest.approx(0.5)
    assert card.gross_pnl - card.total_spread_cost - card.total_commission_cost == pytest.approx(card.total_net_pnl)

def test_vectorbt_sweep_walk_forward_and_nautilus_verifier_emit_explanations(tmp_path: Path):
    cfg = BotConfig()
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture("XYZ", "NASDAQ", weeks=5, seed=11)
    splits = build_walk_forward_splits(df, train_weeks=3, test_weeks=1)
    assert len(splits) >= 1
    sweeper = VectorBTSweeper(cfg)
    results = sweeper.sweep("vwap_pullback", df, starting_equity=2000.0, spread_multipliers=(1.0, 2.0))
    assert len(results) >= 2
    best = results[0]
    store = ExplanationStore(tmp_path / "v.db", tmp_path / "v.jsonl")
    card, explanations = NautilusVerifier(cfg).verify("vwap_pullback", best.params, df, 2000.0, store)
    assert len(card.weeks) >= 1
    assert all(isinstance(e.narrative, str) and len(e.narrative) > 10 for e in explanations)
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_lab_weekly.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `lab/weekly_metrics.py` and `lab/sweeper.py`**

  Group trades into ISO/rolling 5-trading-day calendar weeks in `weekly_metrics.py`, computing exact `gross_pnl - spread_cost - commission_cost == net_pnl` and `weekly_win_rate`. In `sweeper.py`, run `vectorbt.Portfolio.from_signals` (deducting half-spread slippage * `spread_multiplier` per side + venue fixed fees) across the strategy's `param_grid` and walk-forward splits; implement `NautilusVerifier.verify` using `nautilus_trader.backtest.engine.BacktestEngine` with `Equity` instrument, `Bar`/`QuoteTick` wranglers, and the exact `BaseExplainableStrategy` subclass so Stage 1 verification runs the same strategy class as Stage 2/3.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_lab_weekly.py -v`  
  Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/lab/ experiments/schwab-quant-bot/tests/test_lab_weekly.py
git commit -m "feat(schwab-bot): add rolling 1-week metrics, VectorBT sweeper, and NautilusTrader parity verifier"
```

---

### Task 7: Stage 2 Live L1 Simulated Paper Adapter, Latency Telemetry & Graduation Gate

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/adapters/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/adapters/dma_contract.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/adapters/paper_adapter.py`
- Test: `experiments/schwab-quant-bot/tests/test_paper_adapter.py`

**Interfaces:**
- Consumes: `BotConfig`, `commission_for_venue`, `ExplanationStore` (Task 1); `QuoteSnapshot`, `SettledCashLedger` (Task 2); `RiskGuard`, `OrderIntent` (Task 3); `WeeklyScorecard`, `compute_weekly_scorecard` (Task 6).
- Produces:
  - `LatencyRecord(BaseModel)`: `order_id: str`, `ts_quote_recv_ns: int`, `ts_signal_ns: int`, `ts_order_emit_ns: int`, `ts_broker_ack_ns: int`, properties `internal_engine_us: float`, `wire_ack_ms: float`
  - `DmaAdapterProtocol(Protocol)`: structural interface (`submit_limit_order`, `cancel_order`, `cancel_all_and_flatten`, `get_account_snapshot`) shared by `SimulatedPaperAdapter`, `SchwabLiveAdapter`, and future colocated DMA/FIX adapters
  - `SimulatedPaperAdapter`: enforces live Bid/Ask limit fill realism (`BUY` fills iff `quote.ask <= limit_price`; `SELL` fills iff `quote.bid >= limit_price`), charges exact Schwab commissions, updates `SettledCashLedger`, records `LatencyRecord`
  - `GraduationReport(BaseModel)`: `passed: bool`, `trading_days_completed: int`, `weekly_net_pnl: float`, `violations: list[str]`, `summary: str`
  - `evaluate_paper_graduation(scorecard: WeeklyScorecard, trading_days_completed: int, violation_count: int) -> GraduationReport` (passes iff `trading_days_completed >= 5`, `weekly_net_pnl > 0`, `violation_count == 0`)

- [ ] **Step 1: Write the failing tests in `tests/test_paper_adapter.py`**

```python
from datetime import datetime, timezone
from pathlib import Path
import pytest
from schwab_bot.adapters.dma_contract import DmaAdapterProtocol, LatencyRecord
from schwab_bot.adapters.paper_adapter import SimulatedPaperAdapter, evaluate_paper_graduation
from schwab_bot.config import BotConfig
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import OrderIntent, RiskGuard
from schwab_bot.lab.weekly_metrics import WeeklyScorecard, WeeklyWindowResult

def test_paper_adapter_enforces_strict_bid_ask_limit_fills_and_latency_telemetry(tmp_path: Path):
    cfg = BotConfig()
    ledger = SettledCashLedger(tmp_path / "p.db", 2000.0)
    guard = RiskGuard(cfg, ledger, start_of_day_equity=2000.0)
    adapter = SimulatedPaperAdapter(cfg, ledger, guard)
    assert isinstance(adapter, DmaAdapterProtocol)

    t0 = datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc)
    q_high = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.84, ask=6.86, bid_size=300, ask_size=300, ts_utc=t0)
    order = adapter.submit_limit_order(OrderIntent(
        order_id="p1", symbol="XYZ", strategy="vwap_pullback", side="BUY",
        shares=30, limit_price=6.85, target_move_per_share=0.20, quote=q_high, now_utc=t0,
    ))
    assert order.status == "WORKING"  # Ask 6.86 > Limit 6.85 -> must NOT fill
    q_fill = QuoteSnapshot(symbol="XYZ", venue="NASDAQ", bid=6.83, ask=6.85, bid_size=300, ask_size=300, ts_utc=t0)
    fills = adapter.on_quote(q_fill)
    assert len(fills) == 1 and fills[0].fill_price == 6.85
    lat = LatencyRecord(order_id="p1", ts_quote_recv_ns=1_000_000, ts_signal_ns=1_025_000, ts_order_emit_ns=1_040_000, ts_broker_ack_ns=2_040_000)
    assert lat.internal_engine_us == pytest.approx(40.0) and lat.wire_ack_ms == pytest.approx(1.0)

def test_paper_graduation_gate_requires_5_days_net_positive_and_zero_violations():
    pos_card = WeeklyScorecard(weeks=[], total_net_pnl=35.0, weekly_win_rate=1.0, worst_week_return_pct=1.75, gross_pnl=40.0, total_spread_cost=5.0, total_commission_cost=0.0)
    assert evaluate_paper_graduation(pos_card, trading_days_completed=4, violation_count=0).passed is False
    assert evaluate_paper_graduation(pos_card, trading_days_completed=5, violation_count=1).passed is False
    assert evaluate_paper_graduation(pos_card, trading_days_completed=5, violation_count=0).passed is True
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_paper_adapter.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `adapters/dma_contract.py` and `adapters/paper_adapter.py`**

  Mark `DmaAdapterProtocol` `@runtime_checkable` in `dma_contract.py` with nanosecond `LatencyRecord`. In `paper_adapter.py`, match resting buy limit orders only when `quote.ask <= limit_price` (fill at `quote.ask`) and sell limit orders only when `quote.bid >= limit_price` (fill at `quote.bid`), reserving/releasing settled cash via `SettledCashLedger` and recording completed round-trip trades for `evaluate_paper_graduation`.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_paper_adapter.py -v`  
  Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/adapters/ experiments/schwab-quant-bot/tests/test_paper_adapter.py
git commit -m "feat(schwab-bot): add Stage 2 live Bid/Ask SimulatedPaperAdapter, DMA protocol, and graduation gate"
```

---

### Task 8: Stage 3 Charles Schwab Live Adapter (`schwab-py`), Disaster Stops & Kill Switch

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/adapters/schwab_adapter.py`
- Test: `experiments/schwab-quant-bot/tests/test_schwab_adapter.py`

**Interfaces:**
- Consumes: `BotConfig`, `classify_venue`, `VenueClass` (Task 1); `SettledCashLedger` (Task 2); `RiskGuard`, `OrderIntent` (Task 3); `DmaAdapterProtocol` (Task 7).
- Produces:
  - `TokenBucketLimiter(max_per_minute: int = 100)`: `.acquire(now_monotonic: float | None = None) -> bool`
  - `SchwabTokenStatus(BaseModel)`: `access_expires_in_sec: float`, `refresh_expires_in_hours: float`, `refresh_warning: bool` (True when `< 24h` left on 7-day refresh token)
  - `SchwabLiveAdapter(config: BotConfig, ledger: SettledCashLedger, risk_guard: RiskGuard, client: Any, env: Mapping[str, str], paper_graduated: bool)`:
    - implements `DmaAdapterProtocol`
    - `.reconcile_account(as_of: date) -> dict[str, float]` (syncs dedicated account `settled_cash` & `equity`)
    - `.on_entry_partial_or_full_fill(order_id: str, symbol: str, venue: str, filled_qty: int, avg_price: float, disaster_stop_pct: float = 0.05) -> str | None` (places/updates broker-side `STOP_LIMIT` disaster stop for **exact `filled_qty` only** on national-exchange venues)
    - `.execute_exit_with_repricing(symbol: str, venue: str, qty: int, quote_fn: Callable[[], QuoteSnapshot], max_retries: int = 3) -> dict` (cancels & reprices marketable-limit sells down by `config.max_exit_slippage_pct` per retry; **never** emits `MARKET` order on `OTC`)
    - `.cancel_all_and_flatten(quote_map: Callable[[str], QuoteSnapshot]) -> dict` (Emergency Kill Switch)

- [ ] **Step 1: Write the failing tests in `tests/test_schwab_adapter.py`**

```python
from datetime import datetime, timezone
from pathlib import Path
from schwab_bot.adapters.dma_contract import DmaAdapterProtocol
from schwab_bot.adapters.schwab_adapter import SchwabLiveAdapter, TokenBucketLimiter
from schwab_bot.config import BotConfig, TradingStage
from schwab_bot.engine.cost_gate import QuoteSnapshot
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import RiskGuard

class FakeSchwabClient:
    def __init__(self, fill_on_attempt=3):
        self.placed = []
        self.canceled = []
        self._attempt = 0
        self._fill_on = fill_on_attempt
    def place_order(self, payload: dict) -> dict:
        self._attempt += 1
        oid = f"ord-{len(self.placed)+1}"
        self.placed.append({"order_id": oid, **payload})
        filled = self._attempt >= self._fill_on
        return {"order_id": oid, "status": "FILLED" if filled else "WORKING"}
    def cancel_order(self, order_id: str) -> None:
        self.canceled.append(order_id)
    def get_open_orders(self) -> list[dict]:
        return [{"order_id": "open-1", "symbol": "XYZ"}]
    def get_positions(self) -> list[dict]:
        return [{"symbol": "XYZ", "venue": "NASDAQ", "qty": 40}]
    def get_account_balances(self) -> dict:
        return {"settled_cash": 1800.0, "equity": 2050.0}

def test_partial_fill_disaster_stop_sized_strictly_to_filled_qty(tmp_path: Path):  # Review Focus #4
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "s.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)
    assert isinstance(adapter, DmaAdapterProtocol)
    stop_id = adapter.on_entry_partial_or_full_fill("b1", "XYZ", "NASDAQ", filled_qty=40, avg_price=6.80, disaster_stop_pct=0.05)
    assert stop_id is not None
    assert fake.placed[-1]["orderType"] == "STOP_LIMIT"
    assert fake.placed[-1]["quantity"] == 40  # Never original 100

def test_exit_repricing_on_fast_drop_never_uses_market_order_on_otc(tmp_path: Path):  # Review Focus #5
    cfg = BotConfig(stage=TradingStage.LIVE, max_exit_slippage_pct=0.005)
    ledger = SettledCashLedger(tmp_path / "s2.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=3)
    adapter = SchwabLiveAdapter(cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)
    bids = iter([2.00, 1.96, 1.92])
    now = datetime(2026, 11, 10, 15, 30, tzinfo=timezone.utc)
    res = adapter.execute_exit_with_repricing(
        "ABC", "OTC", qty=100,
        quote_fn=lambda: QuoteSnapshot(symbol="ABC", venue="OTC", bid=next(bids), ask=2.05, bid_size=500, ask_size=500, ts_utc=now),
        max_retries=3,
    )
    assert res["status"] == "FILLED"
    assert len(fake.canceled) == 2
    assert all(p["orderType"] == "LIMIT" for p in fake.placed)  # Zero MARKET orders on OTC

def test_rate_limiter_enforces_100_req_per_min_and_kill_switch_cancels_and_flattens(tmp_path: Path):
    limiter = TokenBucketLimiter(max_per_minute=3)
    assert [limiter.acquire(now_monotonic=10.0) for _ in range(4)] == [True, True, True, False]
    cfg = BotConfig(stage=TradingStage.LIVE)
    ledger = SettledCashLedger(tmp_path / "s3.db", 2000.0)
    guard = RiskGuard(cfg, ledger, 2000.0)
    fake = FakeSchwabClient(fill_on_attempt=1)
    adapter = SchwabLiveAdapter(cfg, ledger, guard, client=fake, env={"LIVE_TRADING_CONFIRMED": "true"}, paper_graduated=True)
    now = datetime(2026, 11, 10, 15, 45, tzinfo=timezone.utc)
    out = adapter.cancel_all_and_flatten(lambda s: QuoteSnapshot(symbol=s, venue="NASDAQ", bid=6.75, ask=6.77, bid_size=500, ask_size=500, ts_utc=now))
    assert "open-1" in fake.canceled and out["flattened_symbols"] == ["XYZ"]
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_schwab_adapter.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `adapters/schwab_adapter.py`**

  Call `risk_guard.assert_live_stage_allowed(env, paper_graduated)` in `__init__` so accidental live instantiation is impossible without opt-in and paper graduation. Wrap `schwab-py` client calls through `TokenBucketLimiter(config.schwab_max_req_per_min)` (default `100/min`). Implement `on_entry_partial_or_full_fill` to cancel any prior disaster stop for the symbol and place a new `STOP_LIMIT` sell sized strictly to `filled_qty` (skipping broker-side stop on OTC where unsupported, relying on bot-side repriced limit exits). Implement `execute_exit_with_repricing` using strictly `LIMIT` orders stepping down by `config.max_exit_slippage_pct` on each cancel/retry.

- [ ] **Step 4: Run test to verify it passes**

  Run: `pytest experiments/schwab-quant-bot/tests/test_schwab_adapter.py -v`  
  Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/adapters/schwab_adapter.py experiments/schwab-quant-bot/tests/test_schwab_adapter.py
git commit -m "feat(schwab-bot): add SchwabLiveAdapter with rate pacer, partial-fill-safe disaster stops, repriced exits, and kill switch"
```

---

### Task 9: Unified CLI & 5-View Local Interactive Explainer Dashboard

**Files:**
- Create: `experiments/schwab-quant-bot/src/schwab_bot/cli.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/ui/__init__.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/ui/viewmodels.py`
- Create: `experiments/schwab-quant-bot/src/schwab_bot/ui/app.py`
- Test: `experiments/schwab-quant-bot/tests/test_cli_ui.py`

**Interfaces:**
- Consumes: `BotConfig`, `ExplanationStore`, `TradeExplanation` (Task 1); `WatchlistStore`, `DailyScanner`, `HistoricalDataLoader` (Task 4); `STRATEGY_REGISTRY` (Task 5); `VectorBTSweeper`, `NautilusVerifier`, `WeeklyScorecard` (Task 6); `evaluate_paper_graduation` (Task 7); `SchwabLiveAdapter` (Task 8).
- Produces:
  - `build_parser() -> argparse.ArgumentParser` & `main(argv: list[str] | None = None) -> int` supporting subcommands: `scan`, `sweep`, `verify`, `paper`, `live`, `kill`, `ui` (also wired as `[project.scripts] bot = "schwab_bot.cli:main"` in `pyproject.toml`)
  - `build_strategy_chart_figure(bars_df: pd.DataFrame, explanations: list[TradeExplanation]) -> go.Figure` (Plotly candlestick chart with clickable/hoverable Buy, Sell, Stop, and Skip markers showing exact `narrative`)
  - `build_weekly_return_figure(scorecard: WeeklyScorecard) -> go.Figure` (green/red weekly net return bars + gross-to-net cost waterfall summary)
  - `build_graduation_checklist(stage1_ok: bool, paper_report: GraduationReport, schwab_token: SchwabTokenStatus | None) -> list[dict]`
  - `ui/app.py`: 5-tab Streamlit dashboard (`Daily Scanner & Watchlist`, `Strategy Explorer`, `Weekly Tuner & Comparison Lab`, `Paper & Live Operations Monitor`, `Graduation Gate & Kill Switch`)

- [ ] **Step 1: Write the failing tests in `tests/test_cli_ui.py`**

```python
from datetime import datetime, timezone
from pathlib import Path
from schwab_bot.adapters.paper_adapter import evaluate_paper_graduation
from schwab_bot.cli import main
from schwab_bot.config import AccountMode
from schwab_bot.data.feeds import HistoricalDataLoader
from schwab_bot.explainability.models import CostCheckSnapshot, DecisionEventType, TradeExplanation, format_plain_english_narrative
from schwab_bot.lab.weekly_metrics import WeeklyScorecard, WeeklyWindowResult
from schwab_bot.ui.viewmodels import (
    build_graduation_checklist,
    build_strategy_chart_figure,
    build_weekly_return_figure,
)

def test_viewmodels_build_annotated_candlestick_weekly_bars_and_checklist(tmp_path: Path):
    df = HistoricalDataLoader(tmp_path / "c").generate_synthetic_fixture("XYZ", "NASDAQ", weeks=2, seed=3)
    ev = TradeExplanation(
        ts_utc=df["ts_utc"].iloc[10].to_pydatetime(),
        symbol="XYZ", venue="NASDAQ", strategy="vwap_pullback", params_hash="h1",
        event_type=DecisionEventType.ENTRY_FILLED, shares=30, limit_price=6.80,
        reason_summary="VWAP bounce with 2.1x RVOL",
        cost_check=CostCheckSnapshot(
            bid=6.79, ask=6.80, spread_dollars=0.01, spread_pct=0.0015,
            venue_commission=0.0, round_trip_cost=0.30, expected_gross_profit=4.50,
            reward_to_cost_ratio=15.0, passed=True,
        ),
        mode=AccountMode.OPTION_A_CASH_T1, settled_cash=1796.0, slot_label="1/10", weekly_net_pnl=0.0,
    )
    ev.narrative = format_plain_english_narrative(ev)
    fig = build_strategy_chart_figure(df.iloc[:40], [ev])
    assert any(ev.narrative in str(t.hovertext) for t in fig.data if getattr(t, "hovertext", None) is not None)

    card = WeeklyScorecard(
        weeks=[WeeklyWindowResult(week_start=df["ts_utc"].iloc[0].date(), week_end=df["ts_utc"].iloc[-1].date(), trades=5, gross_pnl=40.0, spread_cost=4.0, commission_cost=0.0, net_pnl=36.0, net_return_pct=1.8, max_intraday_drawdown_pct=0.4, net_positive=True)],
        total_net_pnl=36.0, weekly_win_rate=1.0, worst_week_return_pct=1.8, gross_pnl=40.0, total_spread_cost=4.0, total_commission_cost=0.0,
    )
    wfig = build_weekly_return_figure(card)
    assert len(wfig.data) >= 1
    checklist = build_graduation_checklist(True, evaluate_paper_graduation(card, 5, 0), None)
    assert len(checklist) >= 3 and checklist[0]["passed"] is True

def test_cli_live_blocked_without_confirmation_and_sweep_runs_offline(tmp_path: Path):
    rc_live = main(["live", "--data-dir", str(tmp_path)])
    assert rc_live != 0  # Refuses live without LIVE_TRADING_CONFIRMED=true + graduation
    rc_sweep = main(["sweep", "--strategy", "vwap_pullback", "--symbol", "XYZ", "--source", "synthetic", "--weeks", "4", "--data-dir", str(tmp_path)])
    assert rc_sweep == 0
```

- [ ] **Step 2: Run test to verify it fails**

  Run: `pytest experiments/schwab-quant-bot/tests/test_cli_ui.py -v`  
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `cli.py`, `ui/viewmodels.py`, and `ui/app.py`**

  Keep all chart/table transformation logic inside pure `ui/viewmodels.py` functions (`build_strategy_chart_figure` attaching full `TradeExplanation.narrative` to Buy/Sell/Stop/Skip scatter traces on the Plotly candlestick chart; `build_weekly_return_figure` coloring profitable weeks green and losing weeks red). Wire all 5 interactive tabs in `ui/app.py` (calling `WatchlistStore`, `STRATEGY_REGISTRY`, `VectorBTSweeper`, `NautilusVerifier`, `ExplanationStore`, and Kill Switch). Implement `cli.py` subcommands with non-zero exit code when `live` fails safety checks.

- [ ] **Step 4: Run full test suite to verify everything passes**

  Run: `pytest experiments/schwab-quant-bot/tests -v`  
  Expected: PASS (all 9 test modules green, zero failures).

- [ ] **Step 5: Commit**

```bash
git add experiments/schwab-quant-bot/src/schwab_bot/cli.py experiments/schwab-quant-bot/src/schwab_bot/ui/ experiments/schwab-quant-bot/tests/test_cli_ui.py experiments/schwab-quant-bot/pyproject.toml
git commit -m "feat(schwab-bot): add unified CLI and 5-view local Streamlit/Plotly explainer dashboard"
```
