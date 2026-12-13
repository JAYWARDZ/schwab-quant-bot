# Deterministic Core, O(1) Incremental Signals, 1:1 Rust Twin & Pre-Production Harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the per-bar Pandas bottleneck, unify Stages 1/2/3 onto a single pure deterministic `StrategyCore` with fixed-point integer ticks and configurable 24/5-ready session windows, build a holstered zero-dependency 1:1 Rust twin crate (`rust/schwab_core/`), and lock everything down with a deterministic pre-production + cross-language conformance test harness.

**Architecture:** Extract pure stdlib integer-tick math (`ticks.py`), integer-clock session policy (`session.py`), and `O(1)` incremental signal engines (`incremental.py`), then build a synchronous broker-agnostic `StrategyCore` behind a 7-method `ExecutionPort` protocol. Mirror all four modules 1:1 in `rust/schwab_core/` (zero external crates) verified by shared language-neutral conformance fixtures, while Stages 1 (`NautilusExecutionPort`), 2 (`PaperExecutionPort` + `cli.py:_run_paper()`), and 3 (`SchwabExecutionPort`) become thin adapters over `StrategyCore`.

**Tech Stack:** Python 3.13 (`.venv`), `pytest`, `sqlite3` (WAL), `NautilusTrader`, `VectorBT`, `Streamlit`, Rust 1.100 (`rustc`/`cargo`, pure `std` only).

**Spec:** `docs/specs/2026-12-12-deterministic-core-design.md`

## Global Constraints

- Default trading stage is `BACKTEST`; live execution requires explicit `TradingStage.LIVE`, `LIVE_TRADING_CONFIRMED=true`, and 5-day paper graduation.
- Zero `MARKET` orders anywhere (backtest, paper, live, EOD flatten, kill switch).
- Preserve Schwab invariants in `BotConfig`: `max_leverage <= 1.0`, `pdt_unlock_floor >= 25000.0`, `schwab_max_req_per_min <= 120`, exact commissions (`$0.00` national incl. `TXSE`, `$6.95` OTC/unknown).
- AST import guards: `src/schwab_bot/strategies/*.py` never imports `{"schwab", "polygon", "httpx", "requests", "urllib"}`; `ticks.py`, `session.py`, and `incremental.py` use Python stdlib only (no `pandas`, `numpy`, `pydantic`, `nautilus_trader`, `sqlite3`, HTTP/broker); `execution_port.py` and `strategy_core.py` have zero `pandas`, `numpy`, `nautilus_trader`, HTTP/broker, or direct SQLite imports.
- `rust/schwab_core/Cargo.toml` has zero external dependencies (`cargo test --offline` must pass cleanly).
- Existing SQLite schemas (`settled_cash`, `unsettled_buckets`, `open_reservations`) and all 102 existing unit/UI tests remain backward-compatible and passing (including `test_cli_ui.py::test_streamlit_app_renders_all_five_tabs_isolates_demo_db_and_respects_ops_mode` well under 60s).
- Never commit `.env`, tokens, `data/`, `*.db`, `*.jsonl`, `*.parquet`, `.venv/`, or `rust/schwab_core/target/`.

## Review Focus

1. **Reg NMS Rule 612 boundary (`$0.9999` vs `$1.0000` vs `$1.0001`):** Buy limit ceil and sell limit floor must switch cleanly between `$0.0001` (`1` tick) below `$1.00` and `$0.01` (`100` ticks) at/above `$1.00` without floating-point drift; tested in Task 1 (`test_ticks.py` + `ticks.rs`).
2. **Midnight-wrapping extended/24-5 session windows & VWAP reset:** `CONTINUOUS_24_5` windows like `20:00 -> 04:00` ET must handle `start > end` and roll `IntradayVwap` at `vwap_reset_et` without breaking default `REGULAR_ONLY` `09:30–15:55` ET; tested in Tasks 1 & 3 (`test_ticks.py`, `test_incremental_signals.py`, Rust tests).
3. **Partial BUY fill followed by cancel:** Canceling a partially filled BUY must release only the *unspent* T+1 cash reservation, preserve the symbol lock and open position, and keep active stop/target covering filled shares; tested in Tasks 4 & 6.
4. **Overlapping multi-symbol strategy isolation:** If Strategy A holds `XYZ`, Strategy B on `XYZ` must see 0 open qty/orders and be blocked from liquidating Strategy A's position or double-reserving T+1 cash under concurrency; tested in Tasks 2, 4, & 6.
5. **Schwab Stage 3 disaster-stop race & rate budget:** Hot-path reads must make zero REST calls; normal exit must cancel active `STOP_LIMIT` disaster stop first, and if cancel discovers the stop already filled, route that fill synchronously back into `StrategyCore.on_order_filled()`; tested in Tasks 5 & 6.

---

### Task 1: Fixed-Point Integer Tick Math & Configurable Session Policy (Python + 1:1 Rust Twin)

**Files:**
- Create: `src/schwab_bot/engine/ticks.py`
- Create: `src/schwab_bot/engine/session.py`
- Create: `rust/schwab_core/Cargo.toml`
- Create: `rust/schwab_core/src/lib.rs`
- Create: `rust/schwab_core/src/ticks.rs`
- Create: `rust/schwab_core/src/session.rs`
- Modify: `src/schwab_bot/config.py`
- Modify: `src/schwab_bot/engine/cost_gate.py`
- Modify: `.gitignore` (ensure `rust/*/target/` ignored)
- Test: `tests/test_ticks.py`

**Interfaces:**
- Produces (`ticks.py` & `ticks.rs`): `TICKS_PER_DOLLAR = 10_000`, `DOLLAR_TICKS = 10_000`, `PENNY_TICKS = 100`, `SUBPENNY_TICKS = 1`, `price_to_ticks(price: float) -> int`, `ticks_to_price(ticks: int) -> float`, `tick_increment_for_ticks(price_ticks: int, min_increment_ticks: int | None = None) -> int`, `marketable_buy_limit_ticks(ask_ticks: int, min_increment_ticks: int | None = None) -> int`, `marketable_sell_limit_ticks(bid_ticks: int, slippage_pct: float, min_increment_ticks: int | None = None) -> int`, `stop_price_ticks(ref_ticks: int, stop_pct: float) -> int`, `target_price_ticks(entry_ticks: int, target_move_ticks: int) -> int`, `notional_ticks(shares: int, price_ticks: int) -> int`, `dollars_to_ticks(amount: float) -> int`.
- Produces (`session.py` & `session.rs`): `SessionMode` (`REGULAR_ONLY`, `EXTENDED_HOURS`, `CONTINUOUS_24_5`, `CONTINUOUS_24_7`), `SessionPolicy` frozen dataclass (`mode`, `entry_start_sec`, `entry_end_sec`, `flatten_sec: int | None`, `weekend_flatten_weekday: int | None`, `weekend_flatten_sec: int | None`, `vwap_reset_sec`, `order_session`), `parse_hhmm_to_sec(hh_mm: str) -> int`, `is_entry_allowed(et_sec: int, et_weekday: int, is_trading_day: bool) -> bool`, `should_flatten(et_sec: int, et_weekday: int) -> bool`, `effective_session_date(session_date_int: int, et_sec: int, prev_date_int: int) -> int`.
- Produces (`config.py`): `BotConfig` adds `disaster_stop_pct: float = 0.05`, `session_mode: SessionMode = SessionMode.REGULAR_ONLY`, `entry_start_et: str = "09:30"`, `entry_end_et: str = "15:55"`, `flatten_et: str | None = None` (resolves to `eod_flat_et` in `REGULAR_ONLY`/`EXTENDED_HOURS`), `weekend_flatten_et: str | None = None`, `vwap_reset_et: str = "09:30"`, `order_session: Literal["NORMAL", "AM", "PM", "SEAMLESS"] = "NORMAL"`, and `to_session_policy() -> SessionPolicy`.

- [ ] **Step 1: Write failing tests in `tests/test_ticks.py`** covering Rule 612 boundary (`$0.9999`, `$1.0000`, `$1.0001`), buy ceil / sell floor with slippage, stop/target/notional ticks, non-finite/negative rejection, `SessionPolicy` across all 4 modes including wrap-around overnight windows (`20:00 -> 04:00`), and `cost_gate` exact tick boundary checks.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_ticks.py -v`** and verify FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `ticks.py`, `session.py`, update `config.py` and `cost_gate.py`, and implement 1:1 Rust twin `rust/schwab_core/` (`Cargo.toml`, `lib.rs`, `ticks.rs`, `session.rs`) with unit tests.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_ticks.py tests/test_config_explainability.py tests/test_cost_gate_ledger.py -v` and `cargo test --manifest-path rust/schwab_core/Cargo.toml --offline`.** Expected: all PASS.
- [ ] **Step 5: Commit Task 1.**

---

### Task 2: Persistent WAL SQLite Connections & Thread-Safe Atomic Entry Gating

**Files:**
- Modify: `src/schwab_bot/engine/ledger.py`
- Modify: `src/schwab_bot/explainability/models.py`
- Modify: `src/schwab_bot/engine/risk_guard.py`
- Test: `tests/test_cost_gate_ledger.py`, `tests/test_risk_guard.py`

**Interfaces:**
- Produces (`ledger.py`): persistent WAL `sqlite3.Connection` guarded by `threading.RLock()`, `close()`, `__enter__`/`__exit__`, exact tick comparison in `reserve_buy` and `compute_slot_allocation`.
- Produces (`models.py`): `ExplanationStore` persistent WAL `sqlite3.Connection` guarded by `threading.RLock()`, `close()`, `__enter__`/`__exit__`.
- Produces (`risk_guard.py`): `threading.RLock()`, `symbol_lock_owner(symbol: str) -> str | None`, `try_acquire_and_reserve_entry(intent: OrderIntent, current_equity: float, open_long_market_value: float, open_buy_reserves: float, reserve_cash: bool) -> RiskDecision` (atomic lock + T+1 reservation with rollback on failure), and `SessionPolicy`-aware window check in `evaluate_entry()` (preserving exact `REGULAR_ONLY` `09:30–eod_flat_et` default).

- [ ] **Step 1: Write failing tests** in `tests/test_cost_gate_ledger.py` and `tests/test_risk_guard.py` verifying WAL journal mode, `close()`/context manager, `symbol_lock_owner()`, atomic `try_acquire_and_reserve_entry()` under multi-threaded contention (zero double-allocation of symbol lock or T+1 cash), and `EXTENDED_HOURS`/`CONTINUOUS_24_5` session gating.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_cost_gate_ledger.py tests/test_risk_guard.py -v`** and verify FAIL on new tests.
- [ ] **Step 3: Implement WAL persistent connections + `RLock` in `ledger.py` and `models.py`, and atomic gating + `SessionPolicy` in `risk_guard.py`.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_cost_gate_ledger.py tests/test_risk_guard.py tests/test_config_explainability.py -v`.** Expected: all PASS.
- [ ] **Step 5: Commit Task 2.**

---

### Task 3: `O(1)` Incremental Signal Engines Across All 4 Strategies (Python + 1:1 Rust Twin)

**Files:**
- Create: `src/schwab_bot/strategies/incremental.py`
- Create: `rust/schwab_core/src/incremental.rs`
- Modify: `rust/schwab_core/src/lib.rs`
- Modify: `src/schwab_bot/strategies/vwap_pullback.py`
- Modify: `src/schwab_bot/strategies/orb_breakout.py`
- Modify: `src/schwab_bot/strategies/rsi_bb_reversion.py`
- Modify: `src/schwab_bot/strategies/micro_momentum.py`
- Test: `tests/test_incremental_signals.py`

**Interfaces:**
- Produces (`incremental.py` & `incremental.rs`, pure stdlib): `BarEvent` (frozen dataclass with `ts_utc_ns: int`, `session_date_int: int`, `et_seconds_from_midnight: int`, `et_weekday: int`, `open`, `high`, `low`, `close`, `volume`, `bid`, `ask`, `bid_size`, `ask_size`, `venue` + `from_utc(...)` helper), `QuoteEvent` (frozen dataclass with `ts_utc_ns`, `bid_ticks`, `ask_ticks`, `bid_size`, `ask_size`, `venue`), `BarSignal` (`enter_long`, `exit_long`, `reason`, `target_move_per_share`, `stop_pct`, `indicators: dict[str, float]`), `QuoteEntrySignal` (`limit_price_ticks`, `target_move_ticks`, `stop_price_ticks`, `reason`, `indicators`), `SignalEngine` protocol (`on_bar(bar: BarEvent) -> BarSignal`, `evaluate_quote_entry(quote: QuoteEvent) -> QuoteEntrySignal | None`), `RollingRvol`, `IntradayVwap`, `Ema`, `WilderRsi`, `RollingBollinger`, `VwapPullbackSignalEngine`, `OrbBreakoutSignalEngine`, `RsiBbReversionSignalEngine`, `MicroMomentumSignalEngine`, `create_signal_engine(name: str, params: dict[str, float], session_policy: SessionPolicy | None = None) -> SignalEngine`.

- [ ] **Step 1: Write failing tests in `tests/test_incremental_signals.py`** asserting bar-for-bar parity (`<= 1e-10` indicators, exact booleans on `enter_long` and `exit_long` / `base_exit` for `rsi_bb_reversion`) across all 4 strategies on multi-week data, `< $1.00` sub-penny data, session rolls, zero-volume bars, `MicroMomentum` 60s quote-tick entry hook, and extended/24-5 session windows.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_incremental_signals.py -v`** and verify FAIL.
- [ ] **Step 3: Implement `src/schwab_bot/strategies/incremental.py`, wire `create_signal_engine()` on all 4 strategy classes, and implement 1:1 Rust twin `rust/schwab_core/src/incremental.rs` with unit tests.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_incremental_signals.py tests/test_strategies.py -v` and `cargo test --manifest-path rust/schwab_core/Cargo.toml --offline`.** Expected: all PASS.
- [ ] **Step 5: Commit Task 3.**

---

### Task 4: Unified Deterministic `StrategyCore` & `ExecutionPort` (Python + 1:1 Rust Twin)

**Files:**
- Create: `src/schwab_bot/engine/execution_port.py`
- Create: `src/schwab_bot/engine/strategy_core.py`
- Create: `rust/schwab_core/src/execution_port.rs`
- Create: `rust/schwab_core/src/strategy_core.rs`
- Modify: `rust/schwab_core/src/lib.rs`
- Test: `tests/test_strategy_core.py`

**Interfaces:**
- Produces (`execution_port.py` & `execution_port.rs`): `OrderSubmissionAck`, `OpenOrderView`, `AccountMetrics`, `FillEvent`, `ExecutionPort` protocol (7 methods: `submit_limit_order`, `cancel_order`, `get_open_position_qty`, `get_open_orders`, `get_account_metrics`, `min_price_increment_ticks`, `next_order_id`).
- Produces (`strategy_core.py` & `strategy_core.rs`): `StrategyCore` handling `on_quote_tick`, `on_bar`, `on_order_accepted`, `on_order_filled`, `on_order_canceled`, `on_order_expired`, `on_order_rejected`, `on_order_denied`, `on_stop` with injectable `clock_ns`, fixed-point ticks, trailing stops, partial-fill weighted avg & stop/target updates, downward marketable-limit exit repricing (up to `max_exit_reprices`), `SessionPolicy`-driven EOD/weekend flatten, strategy-scoped visibility, and atomic `RiskGuard.try_acquire_and_reserve_entry()`.

- [ ] **Step 1: Write failing tests in `tests/test_strategy_core.py`** covering entry gating, partial BUY fill + cancel (preserving active position & releasing unspent cash), trailing stop & tick-level stop/target exit, partial SELL + downward repricing, EOD flatten cancel-and-reprice, overlapping strategy symbol isolation, and injectable deterministic `clock_ns`.
- [ ] **Step 2: Run `.venv/bin/pytest tests/test_strategy_core.py -v`** and verify FAIL.
- [ ] **Step 3: Implement `execution_port.py`, `strategy_core.py`, and 1:1 Rust twin `execution_port.rs` + `strategy_core.rs` with unit tests.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_strategy_core.py -v` and `cargo test --manifest-path rust/schwab_core/Cargo.toml --offline`.** Expected: all PASS.
- [ ] **Step 5: Commit Task 4.**

---

### Task 5: Thin Stage 1 / 2 / 3 Execution Shells & CLI Unification

**Files:**
- Modify: `src/schwab_bot/strategies/base.py`
- Modify: `src/schwab_bot/adapters/paper_adapter.py`
- Modify: `src/schwab_bot/adapters/schwab_adapter.py`
- Modify: `src/schwab_bot/cli.py`
- Test: `tests/test_strategies.py`, `tests/test_paper_adapter.py`, `tests/test_schwab_adapter.py`, `tests/test_lab_weekly.py`, `tests/test_cli_ui.py`

**Interfaces:**
- Produces (`base.py`): `NautilusExecutionPort` + thin `BaseExplainableStrategy` delegating all lifecycle methods to `StrategyCore` (zero per-bar Pandas rebuilds; preserves `explanations`, `latency_records`, `params`, `params_hash`, `meta()`, `evaluate_signals_df()`).
- Produces (`paper_adapter.py`): `SimulatedPaperAdapter(..., managed_by_core: bool = False)` + `PaperExecutionPort` forwarding fills/statuses synchronously back into `StrategyCore`.
- Produces (`schwab_adapter.py`): `SchwabLiveAdapter(..., managed_by_core: bool = False)` + `SchwabExecutionPort` with zero-REST hot-path cached reads, disaster-stop exclusion from `get_open_orders`, automatic disaster-stop placement via `config.disaster_stop_pct`, `ingest_broker_fill()`, `poll_open_orders()`, and synchronous routing of immediate + reconciled disaster-stop fills into `StrategyCore.on_order_filled()`.
- Produces (`cli.py`): `_run_paper()` driven by `StrategyCore + PaperExecutionPort` (deleting ad-hoc bar loop).

- [ ] **Step 1: Add targeted tests** in `tests/test_paper_adapter.py` and `tests/test_schwab_adapter.py` for `managed_by_core=True` (`PaperExecutionPort` single-owner accounting, `SchwabExecutionPort` zero-REST hot-path reads, disaster-stop placement & reconciled stop-fill routing, and out-of-band `cancel_all_and_flatten()`).
- [ ] **Step 2: Run new tests to verify FAIL.**
- [ ] **Step 3: Refactor `base.py`, update `paper_adapter.py`, `schwab_adapter.py`, and `cli.py:_run_paper()`.**
- [ ] **Step 4: Run `.venv/bin/pytest tests/test_strategies.py tests/test_paper_adapter.py tests/test_schwab_adapter.py tests/test_lab_weekly.py tests/test_cli_ui.py -v`.** Expected: all PASS, including `btn_tune_run` well under 60s.
- [ ] **Step 5: Commit Task 5.**

---

### Task 6: Pre-Production Deterministic Test Harness & 1:1 Rust Conformance Suite

**Files:**
- Create: `tests/test_deterministic_harness.py`
- Create: `tests/test_rust_portability.py`
- Create: `tests/fixtures/conformance/ticks_and_session.json`
- Create: `tests/fixtures/conformance/signals_all_four.json`
- Create: `tests/fixtures/conformance/strategy_core_lifecycle.json`
- Create: `rust/schwab_core/tests/conformance.rs`

**Interfaces:**
- Exercises: Stage 1 vs Stage 2 parity, bit-for-bit golden replay digest, multi-symbol lock & concurrency (Option A & Option B), latency budgets (`p95 < 500 us`, 7,800-bar replay `< 2.0s`), full fault injection suite (partial BUY/SELL, downward repricing, stale/crossed/NaN quotes, halts, 15:55 ET EOD flatten, 24/5 overnight session windows, kill switch + recovery, Stage 3 mocked Schwab lifecycle), AST import-boundary enforcement, and cross-language JSON conformance (`pytest` + `cargo test --offline`).

- [ ] **Step 1: Write `tests/test_deterministic_harness.py` and `tests/test_rust_portability.py`**, generate canonical conformance fixtures under `tests/fixtures/conformance/`, and write `rust/schwab_core/tests/conformance.rs`.
- [ ] **Step 2: Run full Python test suite** (`.venv/bin/pytest tests -v`) and verify 0 failures and fast runtime.
- [ ] **Step 3: Run full Rust test + cross-language conformance suite** (`/home/draw/.cargo/bin/cargo test --manifest-path rust/schwab_core/Cargo.toml --offline -- --nocapture`) and verify 0 failures and 0 compiler warnings.
- [ ] **Step 4: Commit Task 6 and verify clean `git status`.**
