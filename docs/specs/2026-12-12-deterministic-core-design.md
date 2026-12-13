# Deterministic Core, O(1) Incremental Signals, and Pre-Production Harness — Design Spec

**Date:** 2026-12-12  
**Repo:** `/home/draw/schwab-quant-bot` (base commit `8d33128`)  
**Phase:** Approach A (offline-ready, pre-API-key hardening prior to real-market sweeps, 5-day paper graduation, and live Schwab runs)

---

## 1. Intent & Why

`schwab-quant-bot` already has four isolated long-only `< $8.00` strategies, Stage 1 VectorBT/Nautilus verification, a Stage 2 simulated paper adapter with a 5-day graduation gate, and a Stage 3 Schwab live adapter with OAuth tracking, rate limiting, disaster stops, and a kill switch. However, four architectural bottlenecks prevent it from being fast, deterministic, and trustworthy before real market data and live broker keys are connected:

1. **Per-bar `O(N)` Pandas hot path:** `BaseExplainableStrategy.on_bar()` currently rebuilds a 420-row `pd.DataFrame` and re-runs full vectorized `evaluate_signals_df()` on every bar. Over a 4-week (~7,800 bar) verification run, this burns ~60+ seconds — causing `test_cli_ui.py::test_streamlit_app_renders_all_five_tabs_isolates_demo_db_and_respects_ops_mode` to time out at 60s on `btn_tune_run` and making real-time tick/bar reaction far too slow.
2. **Stage 1 / Stage 2 / Stage 3 execution drift:** Stage 1 (`BaseExplainableStrategy`) implements quote-tick exits, downward exit repricing, partial-fill accounting, and EOD cancel-and-reprice logic tightly coupled to NautilusTrader's `Strategy` API. Stage 2 (`cli.py:_run_paper()`) runs a separate, stripped-down bar loop without tick exits, exit repricing, or L1 tick entry hooks. Stage 3 (`cli.py:_run_live()`) only reconciles balances and exits with no strategy loop wired in.
3. **Float rounding drift & SQLite hot-path overhead:** Prices, stops, targets, spreads, and notional checks use raw Python `float` with scattered `round(..., 4)` and `1e-9` tolerances. `SettledCashLedger` opens and closes a fresh SQLite connection on every balance/reservation call.
4. **Untested live failure modes:** Existing tests focus primarily on happy-path flows on synthetic `XYZ` data without bit-for-bit replay digests, latency budget gates, multi-symbol concurrency checks, or systematic fault injection.

Fixing all four offline now guarantees that the exact state machine validated in Stage 1 and graduated in Stage 2 is the exact state machine that executes in Stage 3.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Replace per-bar Pandas recomputation with `O(1)` incremental signal engines across all 4 strategies (`vwap_pullback`, `orb_breakout`, `rsi_bb_reversion`, `micro_momentum`), achieving bar-for-bar parity with `evaluate_signals_df()` and eliminating the 60s `btn_tune_run` UI test timeout.
- Unify Stages 1, 2, and 3 onto a single broker-agnostic, pure-Python deterministic execution state machine (`StrategyCore`) behind a thin `ExecutionPort` protocol.
- Perform all internal price, tick-rounding, spread, stop/target, and notional arithmetic in exact integer sub-penny ticks (`1 tick = $0.0001`, enforcing Reg NMS Rule 612 `$0.01` increments at `>= $1.00`) while keeping existing `float` Pydantic/API boundaries backward-compatible.
- Upgrade `SettledCashLedger` to a thread-safe persistent WAL SQLite connection (preserving the existing SQLite schema) so hot-path cash checks do not reopen database files on every event.
- Build a comprehensive offline pre-production test harness covering indicator parity, Stage 1 vs Stage 2 parity, bit-for-bit golden replays, multi-symbol lock/cash concurrency, latency budgets, and fault injection (partial fills, stale/crossed quotes, halts, EOD flatten reprices, kill-switch recovery, and Stage 3 mocked Schwab lifecycle).
- Build a **parallel holstered 1:1 Rust twin crate (`rust/schwab_core/`, zero external dependencies)** mirroring the deterministic Python core (`ticks`, `O(1)` incremental signal engines, `ExecutionPort` trait, and `StrategyCore`) and verified by shared language-neutral conformance fixtures (`pytest` + `cargo test`) so the Rust binary stays in verified 1:1 lockstep with Python until ready for future colocated Direct Market Access (DMA/FIX/ITCH) deployment.

### Non-Goals (Deferred to Subsequent Phases)
- Connecting live Polygon.io, Databento, or Charles Schwab credentials (`.env` stays offline).
- Running real-market historical sweeps or multi-symbol live WebSocket daemons (Phases 4–5).
- Converting `SchwabPyClientBridge` to async HTTP/WebSocket live streaming (Phase 6).
- Changing strategy alpha logic, parameter grids, or trading rules (signals must match existing strategies, not invent new trading rules).

### Anti-Goals (Unacceptable Outcomes)
- **Zero `MARKET` orders** anywhere in backtest, paper, live, EOD flatten, or kill-switch paths.
- **No double-gating / double-reserving / double-logging** when `StrategyCore` drives `SimulatedPaperAdapter` or `SchwabLiveAdapter`.
- **No broker or HTTP imports** (`schwab`, `polygon`, `httpx`, `requests`, `urllib`) inside `src/schwab_bot/strategies/` or `src/schwab_bot/engine/`.
- **No weakening of Schwab safety invariants** (`BACKTEST` default stage, `LIVE_TRADING_CONFIRMED=true` + 5-day paper graduation gate for live, `max_leverage <= 1.0`, `pdt_unlock_floor >= 25000.0`, `schwab_max_req_per_min <= 120`, `$0.00` national / `$6.95` OTC commissions).
- **No breaking existing CLI commands, UI tabs, or existing passing unit tests** (all 102 tests in `tests/` must pass, including the previously timing-out UI test).

---

## 3. Constraints

- Python 3.13 `.venv` at `/home/draw/schwab-quant-bot/.venv`; `src`-layout under `src/schwab_bot/`.
- Existing public interfaces (`BotConfig`, `QuoteSnapshot`, `OrderIntent`, `TradeExplanation`, `ExplanationStore`, `SettledCashLedger`, `RiskGuard`, `VectorBTSweeper`, `NautilusVerifier`, `SimulatedPaperAdapter`, `SchwabLiveAdapter`, `STRATEGY_REGISTRY`, `BaseExplainableStrategy`) remain backward-compatible for all existing callers and tests.
- Existing `data/paper_ledger.db` SQLite table definitions (`settled_cash`, `unsettled_buckets`, `open_reservations`) remain compatible without destructive migrations.
- Strategy modules under `src/schwab_bot/strategies/` must continue passing the AST forbidden-import test (`FORBIDDEN_IMPORTS = {"schwab", "polygon", "httpx", "requests", "urllib"}`).

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Verdict |
|---|---|---|---|
| **Option 1: Pure-Python Deterministic Core + Thin Stage Shells** | Extract `ticks.py`, `O(1)` incremental signal engines, and `StrategyCore` behind a thin `ExecutionPort`. Stage 1 (`BaseExplainableStrategy`), Stage 2 (`PaperExecutionPort` + `SimulatedPaperAdapter`), and Stage 3 (`SchwabExecutionPort` + `SchwabLiveAdapter`) all drive the exact same core. | More upfront refactoring of `base.py` (~1,500 lines), but delivers true Stage 1/2/3 parity, microsecond per-bar latency, zero Nautilus dependency in Stage 2/3 runtime, and clean deterministic/fault-injection testing. | **Selected** |
| **Option 2: NautilusTrader `TradingNode` for All 3 Stages** | Keep `BaseExplainableStrategy` as the unified runtime and wrap `SimulatedPaperAdapter` and `SchwabLiveAdapter` as custom Nautilus `ExecutionClient`/`DataClient` plugins. | Less refactoring of `base.py`, but forces paper, live Schwab, and fault tests through heavy Nautilus async/Cython/`MessageBus` plumbing and duplicates adapter logic already built. | Rejected |
| **Option 3: Fast-Path Indicators Only** | Replace `on_bar()` Pandas rebuild with `O(1)` indicators and small tick helpers while leaving Stage 1 and Stage 2 execution loops separate. | Fastest to ship, but leaves Stage 1/2/3 execution drift unresolved — passing paper would not validate the live reprice/partial-fill/EOD state machine. | Rejected |

**Decision:** Option 1 was selected by the user because achieving fast, deterministic, single-codepath execution across Stages 1–3 prior to live keys is the primary objective of this phase.

---

## 5. Architecture & Component Design

### 5.1 Fixed-Point Integer-Tick Math (`src/schwab_bot/engine/ticks.py`)
All internal price, tick-increment, spread, stop/target, and cash-requirement math uses exact integer **sub-penny ticks**:
- **Unit:** `1 tick = $0.0001` (`TICKS_PER_DOLLAR = 10_000`).
- **Reg NMS Rule 612 tick increments:**
  - Price `>= 10_000` ticks (`>= $1.00`): increment is `100` ticks (`$0.01`).
  - Price `< 10_000` ticks (`< $1.00`): increment is `1` tick (`$0.0001`).
  - If an instrument specifies a coarser `min_increment_ticks` (e.g., `100` for a 2dp instrument), honor `max(rule_612_tick, min_increment_ticks)`.
- **Core functions:**
  - `price_to_ticks(price: float) -> int`: validates finite `> 0` (or `>= 0` for non-negative helper), converts via `Decimal(str(price))` / exact rounding to nearest sub-penny tick without binary float drift.
  - `ticks_to_price(ticks: int) -> float`: returns `ticks / 10_000` rounded to 4dp (or 2dp when multiple of 100 and `>= 10_000`).
  - `marketable_buy_limit_ticks(ask_ticks: int, min_increment_ticks: int | None = None) -> int`: ceiling to valid tick increment.
  - `marketable_sell_limit_ticks(bid_ticks: int, slippage_pct: float, min_increment_ticks: int | None = None) -> int`: exact floor of `bid_ticks * (1 - slippage_pct)` to valid tick increment, clamped to `>= tick`.
  - `stop_price_ticks(ref_ticks: int, stop_pct: float) -> int` and `target_price_ticks(entry_ticks: int, target_move_ticks: int) -> int`.
  - `notional_ticks(shares: int, price_ticks: int) -> int`: exact `shares * price_ticks` in `$0.0001` units.
- **Integration points:**
  - `strategies/base.py` (`marketable_buy_limit`, `marketable_sell_limit`) delegates directly to `ticks.py`.
  - `engine/cost_gate.py` computes `spread_ticks = ask_ticks - bid_ticks`, `round_trip_cost_ticks`, and `expected_gross_ticks` using integer ticks (eliminating `1e-9` boundary drift while returning the same `CostGateDecision` / `CostCheckSnapshot` floats).
  - `engine/risk_guard.py`, `adapters/paper_adapter.py`, `adapters/schwab_adapter.py`, and `engine/strategy_core.py` share `ticks.py` for limit/stop rounding and notional checks.

### 5.2 O(1) Incremental Signal Engines (`src/schwab_bot/strategies/`)
Introduce lightweight, pure-Python bar/quote inputs and an incremental `SignalEngine` protocol so strategies never construct `pd.DataFrame`s on the live/backtest hot path:

- **Typed bar input (`BarEvent`, frozen dataclass / slots):**
  `ts_utc: datetime`, `ts_utc_ns: int`, `session_date_int: int` (`YYYYMMDD` in ET), `et_seconds_from_midnight: int` (e.g. `09:30:00 = 34_200`), `open: float`, `high: float`, `low: float`, `close: float`, `volume: float`, `bid: float`, `ask: float`, `bid_size: int`, `ask_size: int`, `venue: str` (with a lightweight constructor helper from `ts_utc` so callers don't compute ET fields manually while keeping the signal hot path free of timezone libraries).
- **Typed bar signal output (`BarSignal`, frozen dataclass / slots):**
  `enter_long: bool`, `exit_long: bool`, `reason: str`, `target_move_per_share: float`, `stop_pct: float`, `indicators: dict[str, float]`.
- **Shared O(1) indicator primitives** (pure Python, `collections.deque` + scalar accumulators, zero Pandas):
  - `RollingRvol(window, min_periods)`: fixed-size ring buffer + running volume sum; returns `1.0` while `count < min_periods`, else `volume / max(1.0, sum / count)`.
  - `IntradayVwap()`: tracks `session_date`, `cum_pv`, `cum_vol`; resets on new ET `session_date`; computes `typical = (H + L + C) / 3.0`, returns `cum_pv / max(1.0, cum_vol)`.
  - `Ema(span)`: `adjust=False`, `alpha = 2.0 / (span + 1.0)`; bar 0 initializes to `close`, subsequent bars update `alpha * close + (1.0 - alpha) * ema` (does not reset across sessions, matching Pandas `ewm`).
  - `WilderRsi(period)`: exact match to `rsi_bb_reversion._compute_rsi`: bar 0 feeds `gain=0.0, loss=0.0` into EWM (`alpha = 1.0 / n`, `adjust=False`), returns `50.0` while `count < n`, and handles `avg_loss == 0` identically (`100.0` if `avg_gain > 0` else `50.0`).
  - `RollingBollinger(period, std_mult)`: fixed `deque(maxlen=period)` with exact mean and `ddof=0` population standard deviation computed over the small window (avoids catastrophic cancellation while remaining O(1) for fixed small `period`, e.g., 20).
- **Per-strategy incremental engines** (each strategy class exposes `create_signal_engine(params: dict[str, float]) -> SignalEngine`):
  1. `VwapPullbackSignalEngine`: `IntradayVwap`, fast/slow `Ema`, `RollingRvol(20, 5)`, ET window `[09:35, 15:55)`.
  2. `OrbBreakoutSignalEngine`: per-session `orb_high` over `0 <= mins_from_open < orb_minutes`, per-session `prev_close`, `RollingRvol(20, 5)`.
  3. `RsiBbReversionSignalEngine`: `RollingBollinger(bb_period, bb_std)`, `WilderRsi(rsi_period)`, 4-bar `deque[bool]` for `touched_lower`, `prev_rsi`, ET window `[09:45, 15:55)`.
     - **Design call (Agent call):** `RsiBbReversionStrategy.evaluate_signals_df()` keeps its existing synthetic `hold_idx` loop unchanged so `VectorBTSweeper` (which lacks a native `max_hold_bars` parameter) behaves identically. `RsiBbReversionSignalEngine.exit_long` emits only `is_eod | (close >= bb_mid)` while `StrategyCore` enforces `max_hold_bars` on actual held bars (`_active_bars_held`), eliminating phantom early exits triggered by earlier skipped signals. The incremental parity test for `rsi_bb_reversion` asserts exact bar-for-bar equality on `enter_long`, `bb_mid`, `bb_lower`, `rsi`, and `base_exit = is_eod | (close >= bb_mid)`.
  4. `MicroMomentumSignalEngine`: L1 imbalance `(bid_size - ask_size) / (bid_size + ask_size)`, `RollingRvol(vol_window, 3)`, ET window `[09:35, 15:55)`, plus `evaluate_quote_entry(quote, now_utc)` reacting to L1 quote surges within 60s of the last bar (bringing L1 tick-entry parity to Stage 2 Paper and Stage 3 Live as well as Stage 1).
- **VectorBT compatibility:** Each strategy retains `evaluate_signals_df(df, params)` for `VectorBTSweeper` and existing tests. Parity tests verify bar-for-bar equivalence between `SignalEngine` and `evaluate_signals_df()` across all 4 strategies.

### 5.3 Unified Deterministic State Machine (`src/schwab_bot/engine/strategy_core.py`)
Extract the complete trade lifecycle currently embedded in `BaseExplainableStrategy` into a broker-agnostic, synchronous, deterministic `StrategyCore` class.

#### `ExecutionPort` Protocol (thin venue/broker bridge)
Defined in `src/schwab_bot/engine/execution_port.py`:
- `submit_limit_order(order_id: str, side: Literal["BUY", "SELL"], shares: int, limit_price_ticks: int, reduce_only: bool, intent_meta: dict[str, Any]) -> OrderSubmissionAck`
- `cancel_order(order_id: str) -> None`
- `get_open_position_qty(symbol: str, strategy: str) -> int`
- `get_open_orders(symbol: str, strategy: str) -> list[OpenOrderView]` (includes `order_id`, `side`, `leaves_qty`, `limit_price_ticks`, `is_pending_cancel`, `is_inflight`)
- `get_account_metrics(symbol: str, quote: QuoteSnapshot) -> AccountMetrics` (`current_equity`, `open_long_market_value`, `open_buy_reserves`)
- `min_price_increment_ticks(symbol: str) -> int | None`
- `next_order_id(side: Literal["BUY", "SELL"]) -> str`

#### Multi-Symbol Isolation & Thread Safety *(Agent call)*
- **Strategy-scoped position & order visibility:** `get_open_position_qty(symbol, strategy)` and `get_open_orders(symbol, strategy)` scope results to `(symbol, strategy)`, and `StrategyCore` also checks `risk_guard.symbol_lock_owner(symbol) in (None, self.strategy_name)` before managing positions or submitting exits. If Strategy A holds `XYZ`, Strategy B subscribed to `XYZ` sees 0 open position/orders and cannot liquidate Strategy A's position.
- **Thread-safe atomic entry gating:** Add a `threading.RLock()` to `RiskGuard` (alongside `SettledCashLedger` and `ExplanationStore`) and an atomic `RiskGuard.try_acquire_and_reserve_entry(...)` critical section executing `evaluate_entry() -> acquire_symbol_lock() -> ledger.reserve_buy()` under lock (rolling back lock/reservation on failure). This supports both deterministic single-threaded interleaved dispatch and safe multi-threaded concurrency tests with zero TOCTOU double-allocation of locks or T+1 cash.

#### Configurable Trading Session Windows (`SessionPolicy` — 24/5 & 24/7 Ready)
- Replace hardcoded `09:30`–`15:55` ET checks inside `StrategyCore` and `SignalEngine` with a typed `SessionPolicy` configured on `BotConfig` (mirrored 1:1 as a Rust struct):
  - `session_mode`: `REGULAR_ONLY` (default — preserves exact `09:30–16:00` ET & `15:55` ET flatten for all existing tests and safe default live operation), `EXTENDED_HOURS` (pre-market `04:00` + regular + after-hours `20:00` ET), `CONTINUOUS_24_5` (23/5 & 24/5 overnight sessions including midnight-wrapping windows), or `CONTINUOUS_24_7` (24/7 continuous trading with optional periodic/weekend flatten).
  - `entry_start_et: str` (default `"09:30"`), `entry_end_et: str` (default `"15:55"`), `flatten_et: str | None` (default `"15:55"`; `None` disables forced daily EOD flatten in `CONTINUOUS_24_5`/`CONTINUOUS_24_7`, with optional `weekend_flatten_et` e.g. Friday `"19:55"` ET), `vwap_reset_et: str` (default `"09:30"` — controls when intraday VWAP & session date roll over in 24/5 or 24/7 feeds), and `order_session: Literal["NORMAL", "AM", "PM", "SEAMLESS"]` forwarded cleanly through `ExecutionPort` for Schwab/DMA extended-hours Limit routing.
  - All session checks inside `StrategyCore` / `SignalEngine` operate on integer `et_seconds_from_midnight` (`0..86_399`) and `et_weekday` (`0=Mon..6=Sun`) — supporting wrap-around overnight windows (`start > end`) identically in Python and Rust with zero timezone lookups.
  - `REGULAR_ONLY` remains the default, and existing Limit-only + Cost Gate (`max_spread_pct`) + stale-quote rules automatically protect against thin overnight liquidity whenever extended/24-5/24-7 mode is enabled.

#### Deterministic Clock & Telemetry Injection
- `StrategyCore` accepts an injectable `clock_ns: Callable[[], int] = time.monotonic_ns` so latency records are deterministic in golden replay tests while recording true nanosecond timings in backtest, paper, and live runs.

#### `StrategyCore` Event Inputs (identical across Stages 1, 2, and 3)
1. `on_quote_tick(quote: QuoteSnapshot) -> None`
   - Tracks `_latest_raw_quote` and validates finite positive non-crossed quote (`ask >= bid > 0`).
   - Rolls ET session date (`risk_guard.reset_daily_equity(equity)`).
   - Enforces EOD flat at `>= eod_flat_et` (cancels open buys, cancels/reprices stale sells, submits marketable-limit EOD exit).
   - When holding a position: updates trailing stop (in ticks), reprices resting exit downward if `bid_ticks < active_exit_limit_ticks` (up to `max_exit_reprices`), or triggers tick-level stop/target exit.
   - When flat and idle inside RTH entry window: queries `signal_engine.evaluate_quote_entry(quote)` (e.g., `MicroMomentum`) and submits gated entry if triggered.
2. `on_bar(bar: BarEvent) -> None`
   - Advances `signal_engine.on_bar(bar)` in `O(1)` time — zero DataFrames.
   - Rolls ET session date; enforces `>= eod_flat_et` flat exit.
   - When holding a position: increments `active_bars_held`, updates trailing stop on `bar.high`, checks bar-level stop (`bar.low` or `bar.close <= stop`), profit target (`bar.close >= target`), `max_hold_bars`, and `bar_signal.exit_long`, or reprices resting exit.
   - When flat and idle inside RTH entry window and `bar_signal.enter_long`: computes entry shares (Option A T+1 slot allocation or Option B 1.0x equity sizing), runs `RiskGuard.evaluate_entry()`, acquires per-symbol lock, reserves T+1 cash (Option A), and emits marketable-limit BUY through `ExecutionPort`.
3. `on_order_accepted(order_id: str) -> None` — records ack timestamp for latency telemetry.
4. `on_order_filled(fill: FillEvent) -> None` (`order_id`, `side`, `fill_price_ticks`, `fill_qty`, `ts_utc`, `is_final`)
   - **BUY fill:** charges venue commission once per order, settles/updates T+1 buy reservation via `ledger.on_buy_fill(..., is_final=is_final)`, updates weighted average entry price (in ticks) and active stop/target levels across partial fills, logs `ENTRY_FILLED` explanation. Clears pending entry state only when `is_final=True`.
   - **SELL fill:** charges venue commission once per order, records T+1 unsettled sell proceeds via `ledger.on_sell_fill(...)` in Option A, tracks realized P&L across partial exits, logs `EXIT_PROFIT`/`EXIT_STOP`/`EXIT_EOD` explanation, releases symbol lock and resets position state when remaining position qty reaches 0.
5. `on_order_canceled / on_order_expired / on_order_rejected / on_order_denied(order_id, reason)`
   - **Entry terminal:** releases unspent T+1 buy reservation (`ledger.on_buy_cancel`), releases symbol lock if flat and no working orders (preserving open position if partially filled before cancel!), logs `SKIPPED_RISK_LIMIT` on reject/deny.
   - **Exit terminal:** clears pending exit order; if an EOD reprice or downward exit reprice was queued and remaining `open_qty > 0`, immediately submits the repriced marketable-limit SELL for the **remaining** open shares (partial-fill safe!).
6. `on_stop()` — clears queued reprices and releases dangling symbol lock if flat.

### 5.4 Stage 1 / 2 / 3 Wiring & Single-Owner Risk/Ledger Accounting
To guarantee **zero double-gating, zero double-reservation, and zero duplicate explanations**, `StrategyCore` is the single owner of `RiskGuard`, `SettledCashLedger`, and `ExplanationStore` whenever driving an adapter:

- **Stage 1 — NautilusTrader (`BaseExplainableStrategy` in `src/schwab_bot/strategies/base.py`):**
  - Becomes a thin Nautilus `Strategy` shell owning a `StrategyCore` and a `NautilusExecutionPort` (bridging `self.cache`, `self.portfolio`, `self.order_factory`, `self.submit_order`, `self.cancel_order`).
  - Delegates `on_bar`, `on_quote_tick`, `on_order_*`, and `on_stop` directly to `self._core`.
  - Preserves all existing public attributes (`explanations`, `latency_records`, `params`, `params_hash`, `meta()`, `evaluate_signals_df()`) so `NautilusVerifier` and all existing tests work seamlessly.

- **Stage 2 — Paper Trading (`PaperExecutionPort` + `cli.py:_run_paper()`):**
  - Add an opt-in `managed_by_core: bool = False` flag to `SimulatedPaperAdapter` (defaults to `False` so all standalone adapter tests in `tests/test_paper_adapter.py` remain 100% unchanged).
  - When `managed_by_core=True`, `SimulatedPaperAdapter` acts purely as the L1 simulated matching/fill/position/scorecard venue (tracking working orders, crossing fills against L1 Bid/Ask, `PaperPosition`s, `CompletedPaperTrade`s, and `WeeklyScorecard`) while `StrategyCore` owns `RiskGuard`, `SettledCashLedger`, symbol locks, and `ExplanationStore`.
  - `PaperExecutionPort` connects `StrategyCore` to `SimulatedPaperAdapter`, forwarding synchronous fills (`PaperFill`) and order status transitions immediately back into `StrategyCore.on_order_*` callbacks (including re-entrant fills and partial fills!).
  - `cli.py:_run_paper()` deletes its ad-hoc signal/stop/exit bar loop and feeds each quote + bar into `StrategyCore` via `PaperExecutionPort`, giving Stage 2 full parity with Stage 1 (quote-tick exits, L1 tick entries, downward repricing, EOD cancel/reprice, indicator-rich explanations, and kill-switch checking).

- **Stage 3 — Schwab Live (`SchwabExecutionPort`):**
  - Add an opt-in `managed_by_core: bool = False` flag to `SchwabLiveAdapter` (defaults to `False` so all standalone tests in `tests/test_schwab_adapter.py` remain 100% unchanged).
  - Add `disaster_stop_pct: float = Field(default=0.05, gt=0.0, lt=1.0)` to `BotConfig` *(Agent call)*, preserving the existing `0.05` default while making broker disaster-stop distance configurable.
  - When `managed_by_core=True`, `SchwabLiveAdapter` still enforces all broker safety invariants (`TradingStage.LIVE`, `LIVE_TRADING_CONFIRMED`, `for_kill_switch`, `TokenBucketLimiter` at `<= 100 req/min`, Rule 612 price formatting, zero `MARKET` orders, `STOP_LIMIT` disaster stop placement on entry fills and cancellation before exits, broker reconciliation, and `cancel_all_and_flatten`), while delegating pre-trade `RiskGuard` gating, T+1 `SettledCashLedger` reservations, and `TradeExplanation` logging to `StrategyCore`.
  - **`SchwabExecutionPort` contracts *(Agent call)*:**
    1. **Hot-path local state (zero REST polling on ticks/bars):** `get_open_position_qty()`, `get_open_orders()`, and `get_account_metrics()` serve strictly from cached local adapter state (refreshed on explicit `reconcile_account()` and on fills/cancels), never burning `TokenBucketLimiter` budget on per-bar/per-tick reads.
    2. **Adapter-internal disaster stops:** `get_open_orders()` excludes broker-side `STOP_LIMIT` disaster stops so `StrategyCore` continues running normal profit/stop/EOD exit logic; `SchwabLiveAdapter.submit_limit_order(SELL)` atomically cancels the active disaster stop immediately prior to placing the exit `LIMIT` order.
    3. **Disaster-stop placement & fill ingestion:** `SchwabExecutionPort` invokes `adapter.on_entry_partial_or_full_fill(..., disaster_stop_pct=config.disaster_stop_pct)` on every entry fill (including immediate `"FILLED"` acks and broker-polled/pushed fills). It exposes explicit `ingest_broker_fill(...)` and `poll_open_orders()` methods (used by Stage 3 tests now and Phase 6 live loop later) and synchronously routes both immediate `"FILLED"` acks and reconciled disaster-stop fills (when `_cancel_active_disaster_stop` discovers the stop already filled partially or fully at the broker) into `StrategyCore.on_order_filled()` so `StrategyCore` remains the sole updater of `SettledCashLedger`, symbol locks, and `TradeExplanation`.

- **Emergency Kill Switch Accounting Ownership *(Agent call)*:**
  - `cancel_all_and_flatten()` on both `SimulatedPaperAdapter` and `SchwabLiveAdapter` operates as an **out-of-band emergency override** (matching the fact that the Streamlit UI can trigger it from a separate process at any time). Even when `managed_by_core=True`, `cancel_all_and_flatten()` directly cancels working orders, updates `SettledCashLedger` (releasing open BUY reservations and crediting T+1 sell proceeds), releases `RiskGuard` locks, and logs `EXIT_EOD` explanations; any in-process `StrategyCore` instances are immediately halted/discarded after a kill switch fires.

### 5.5 Persistent WAL SQLite Connection in `SettledCashLedger`
- Keep a persistent `sqlite3.Connection` on `SettledCashLedger` guarded by a `threading.RLock()`.
- Configure pragmas on open: `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, `PRAGMA busy_timeout=5000;`.
- Provide explicit `close()` and context-manager (`__enter__`/`__exit__`) support (plus safe fallback/cleanup on GC) so temporary test databases clean up cleanly.
- Keep existing table schemas (`settled_cash`, `unsettled_buckets`, `open_reservations`) unchanged for backward compatibility with existing `.db` files; perform exact tick-level comparison checks in `reserve_buy` and `compute_slot_allocation`.
- Apply the same persistent WAL connection optimization to `ExplanationStore` (guarded by `threading.RLock()`), keeping SQLite + JSONL persistence intact without reopening connections on every trade explanation.

### 5.6 Deterministic Pre-Production Test Harness
Add dedicated offline verification suites under `tests/`:
1. **Indicator Parity (`tests/test_incremental_signals.py`):**
   - All 4 strategies verified bar-for-bar against `evaluate_signals_df()` on multi-week synthetic data, sub-penny (`< $1.00`) data, `>= $1.00` data, session-roll boundaries, and zero-volume edge bars.
   - Verify exact floating tolerance (`<= 1e-10`) on continuous indicators and exact boolean equality on `enter_long` and bar-level `exit_long` (for `rsi_bb_reversion`, comparing `exit_long` against `is_eod | (close >= bb_mid)` per Section 5.2).
2. **Fixed-Point Tick Math (`tests/test_ticks.py`):**
   - Rule 612 rounding boundary at `$0.9999` / `$1.0000` / `$1.0001`, marketable buy ceil / sell floor, stop/target tick math, integer notional/spread/reward-to-cost edge cases (including zero-spread, crossed, and non-finite inputs).
3. **Unified State Machine & Golden Replays (`tests/test_deterministic_harness.py`):**
   - **Stage 1 vs Stage 2 parity:** Identical bar+quote feed through `NautilusVerifier` (Stage 1) and `StrategyCore + PaperExecutionPort` (Stage 2) produces matching trades, entry/exit prices, EOD flatness, and zero violations.
   - **Bit-for-bit golden replay:** Fixed deterministic clock + fixed fixture run twice produces byte-for-byte identical canonical JSON event digests (orders, fills, stops, reprices, explanations, final cash/equity).
   - **Multi-symbol lock & concurrency:** 4 strategies across overlapping and distinct symbols sharing one `RiskGuard` + `SettledCashLedger` (both Option A T+1 and Option B 1.0x), verifying exclusive symbol locking, zero T+1 cash over-commitment under interleaved fills/cancels, and deterministic lock release.
   - **Latency budgets:** Assert `StrategyCore.on_bar()` / `on_quote_tick()` p95 internal processing latency `< 500 us` (with 4-week 7,800-bar replay completing in `< 2.0s`), and confirm existing `test_cli_ui.py::test_streamlit_app_renders_all_five_tabs_isolates_demo_db_and_respects_ops_mode` passes well within its 60s timeout.
   - **Fault injection suite:**
     - Partial BUY fills (40% + 60% full; and 40% fill followed by cancel -> position stays active, remaining cash reservation released, stop covers filled qty).
     - Partial SELL fills + downward marketable-limit repricing up to `max_exit_reprices` (strictly `LIMIT`, zero `MARKET`).
     - Stale quotes (`age > max_quote_age_ms`), inverted/crossed quotes (`ask < bid`), zero/NaN quotes.
     - Trading halts (multi-minute gap / invalid quotes while holding a position -> no bogus exits, orderly exit once valid quotes resume).
     - 15:55 ET EOD flatten with pending buy cancel, stale resting sell cancel-and-reprice, and guaranteed 0 open shares post-15:55.
     - Emergency kill switch mid-run (`cancel_all_and_flatten`, persisted halt state blocks restart until explicit `--reset-kill-switch`).
     - Stage 3 `StrategyCore` + `SchwabExecutionPort` + mocked `SchwabClientProtocol` lifecycle (entry fill -> `STOP_LIMIT` disaster stop -> partial exit / stop cancel -> kill switch, respecting token-bucket rate limiter and zero `MARKET` orders).
4. **Rust Twin & Cross-Language Conformance Suite (`tests/test_rust_portability.py` + `rust/schwab_core/` `cargo test`):**
   - AST import-boundary checks proving `ticks.py` and `incremental.py` use pure Python stdlib only (zero Pandas/NumPy/Nautilus/Pydantic/HTTP/SQLite) and `strategy_core.py` + `execution_port.py` contain zero Pandas/NumPy/Nautilus/HTTP/SQLite imports.
   - Shared language-neutral conformance fixture files (`tests/fixtures/conformance/*.json` or `*.jsonl`) generated/validated by Python and replayed directly by `rust/schwab_core/` under `cargo test --offline`, verifying **1:1 tick-for-tick, signal-for-signal, order-for-order** equivalence across `ticks`, all 4 `O(1)` signal engines, and `StrategyCore` (including partial fills, downward repricing, stops, targets, and 15:55 ET EOD flatten).

### 5.7 Parallel Holstered 1:1 Rust Twin (`rust/schwab_core/`)
To keep a production-grade Rust implementation ready in holster (updating 1:1 alongside Python without blocking Schwab live trading, VectorBT sweeps, or Streamlit UI), we build a standalone, zero-dependency Rust crate under `rust/schwab_core/`:

1. **Scope — Pure Hot-Path Core (1:1 Mirror, Zero External Crates):**
   - `rust/schwab_core/Cargo.toml`: pure Rust `std` only (`dependencies` empty) — zero external crate rot while holstered and instant offline compilation (`cargo test --offline`).
   - `src/ticks.rs` <-> `src/schwab_bot/engine/ticks.py`: `i64` sub-penny ticks (`1 tick = $0.0001`), Reg NMS Rule 612 rounding, marketable buy ceil / sell floor, stop/target/notional/cost-gate math.
   - `src/incremental.rs` <-> `src/schwab_bot/strategies/incremental.py`: `O(1)` primitives (`RollingRvol`, `IntradayVwap`, `Ema`, `WilderRsi`, `RollingBollinger`) and all 4 signal engines (`VwapPullback`, `OrbBreakout`, `RsiBbReversion`, `MicroMomentum` including L1 quote-tick entry).
   - `src/execution_port.rs` <-> `src/schwab_bot/engine/execution_port.py`: `trait ExecutionPort` + flat fixed-shape structs (`BarEvent`, `BarSignal`, `QuoteTick`, `FillEvent`, `OpenOrderView`, `AccountMetrics`, `OrderSubmissionAck`), ready to plug into a future colocated DMA/FIX/ITCH adapter.
   - `src/strategy_core.rs` <-> `src/schwab_bot/engine/strategy_core.py`: full deterministic execution state machine (`on_quote_tick`, `on_bar`, `on_order_accepted`, `on_order_filled`, `on_order_canceled/expired/rejected/denied`, `on_stop`, trailing stops, partial-fill accounting, downward exit repricing, 15:55 ET EOD flatten, Option A T+1 / Option B 1.0x risk & cost checks).
   - Python remains the driver for Schwab API (`schwab-py`), VectorBT sweeps, NautilusTrader Stage 1 verification, and the Streamlit UI; the Rust crate stays holstered as the verified 1:1 execution core.
2. **Strict Core Discipline (AST-Enforced in Python):**
   - `src/schwab_bot/engine/ticks.py` and `src/schwab_bot/strategies/incremental.py` use pure Python stdlib only (`dataclasses`, `collections`, `math`, `decimal`, `typing`) — zero `pandas`, `numpy`, `pydantic`, `nautilus_trader`, `sqlite3`, or HTTP/broker imports.
   - `src/schwab_bot/engine/execution_port.py` and `src/schwab_bot/engine/strategy_core.py` contain zero `pandas`, `numpy`, `nautilus_trader`, HTTP/broker, or direct SQLite/filesystem I/O.
   - Hot-path events carry integer UTC nanoseconds (`ts_utc_ns: i64`), integer ET session date (`session_date_int: i32`, `YYYYMMDD`), and integer ET seconds (`et_seconds_from_midnight: u32`) — zero timezone library lookups in Rust.
3. **1:1 Lockstep Verification (`pytest` + `cargo test`):**
   - Canonical conformance fixtures live under `tests/fixtures/conformance/` (checked into git, language-neutral format).
   - Both Python (`pytest`) and Rust (`cargo test`) run the exact same fixtures and assert identical tick math, identical bar/quote signals, identical emitted orders/cancels/reprices, and identical final balances/positions. Whenever Python core logic evolves, CI/local tests immediately flag any drift until the Rust twin is updated 1:1.
   - **Toolchain prerequisite:** Install `rustc`/`cargo` on the VM (via `rustup` or system package) so `cargo test` is verified directly alongside `pytest` (no uncompiled Rust code).

---

## 6. Left to the Builder

The builder may settle implementation details that do not alter the contracts or invariants above, including:
- Exact internal module layout under `src/schwab_bot/engine/` and `src/schwab_bot/strategies/` (as long as `strategies/` has zero forbidden imports and existing public imports keep working).
- Helper dataclass/TypedDict naming for internal port events (`FillEvent`, `OpenOrderView`, `AccountMetrics`, `BarEvent`, `BarSignal`).
- Whether `PaperExecutionPort` supports simulated partial fills directly via a configurable fill hook for fault-injection tests or via a lightweight test `ExecutionPort` double (both are fine as long as `SimulatedPaperAdapter` itself is also exercised in Stage 2 parity and kill-switch tests).
- Exact test file splitting (e.g., grouping tick, parity, and fault-injection tests across 2–4 clean `tests/test_*.py` modules).
