# Design Specification: Microsecond-Scalable Long-Only Equities Trading Bot & Strategy Lab

**Date:** 2026-12-01  
**Project Size:** Project (multi-stage quantitative research workbench, low-latency execution engine, market-data & broker adapters, risk/settlement guards, and interactive explainer dashboard)  
**Target Workspace Sandbox:** `/home/draw/Clown_Around/experiments/schwab-quant-bot/`  
**Status:** Ready for User Approval (Builder Check Completed)

---

## 1. Intent & The Why

The user wants to build a real-time algorithmic stock trading system grounded in reputable, battle-tested open-source quantitative trading repositories. Before risking real capital, the user wants to **deeply understand how each candidate trading strategy works**, measure how parameter tuning impacts returns, and verify profitability under realistic market friction.

The system follows a strict **three-stage progression**:
1. **Stage 1 — Learn, Explain, Backtest & Tune:** Explore classic long-only intraday stock strategies using high-accuracy historical market data, built-in **plain-English trade explanations** (why every buy, sell, exit, or skip happened), and fast parameter sweeps evaluated on **rolling 1-week net returns after real bid-ask spreads and commissions**.
2. **Stage 2 — Real-Time Paper Trading:** Forward-test the tuned strategies on live streaming Bid/Ask market quotes (without waiting on Charles Schwab account approval) using realistic simulated limit-order fills for at least **one full trading week (5 market days)** to confirm net-positive weekly performance and operational reliability.
3. **Stage 3 — Post-Paper Re-Tuning & Live Trading:** Re-tune parameters once real-world behavior is understood, then enable live execution on a **dedicated Charles Schwab account** via the official **Charles Schwab Trader API**—starting in Cash-Account Precision Mode under `$25,000` (`Option A`), with a built-in **Mode Selector** to unlock high-turnover scalping (`Option B`) once account equity passes `$25,000` and a pluggable adapter boundary to scale onto a colocated microsecond server later without rewriting strategies.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Long-only US equities under `$8.00`:** Primary focus on `$6.00–$8.00` exchange-listed stocks (NASDAQ/NYSE, `$0.00` commission on Schwab). Sub-`$6.00` penny stocks (both exchange-listed and OTC) are **not** blindly excluded—they are evaluated dynamically and traded only when their expected percentage price swing meaningfully exceeds the real bid-ask spread plus exact Schwab fees (`$0.00` exchange / `$6.95` per-trade OTC).
- **Automated Daily Scanner + Editable Watchlist:** Automatically scans the US equity market (including OTC where supported by the feed) for liquid `< $8.00` movers each day, populating a watchlist the user can interactively pin, add, edit, or blacklist before and during the session.
- **Built-in Plain-English Trade Explainability:** Every trade entry, exit, stop-loss, and pre-trade rejection emits a structured, human-readable explanation citing exact indicator values, spread/fee math, and account-slot status.
- **Rolling 1-Week Net Return Trust Metric:** Individual losing trades or red days are acceptable; strategies are judged primarily on finishing **rolling 1-week (5-trading-day) windows net positive after spreads and fees**.
- **Millisecond Today, Microsecond-Scalable Tomorrow:** Core execution runs on a Rust-compiled event engine (`NautilusTrader`) with nanosecond internal timestamps and a clean broker/data adapter boundary. High-accuracy paid market data feeds power Stage 1 and Stage 2 immediately; Schwab handles Stage 3 live orders; later, on a colocated server, the Schwab adapter can be swapped for a Direct Market Access (FIX / ITCH / Databento) adapter with zero strategy rewrites.
- **Dual-Mode Account Selector (Dynamic Capital Sizing):**
  - **Option A (`CASH_T1_PRECISION` — Starting Mode, `< $25,000`):** Dedicated Cash Account (zero margin, zero PDT restrictions). Enforces `T+1` settled-cash accounting split dynamically into capital slots based on live funded balance so the bot reacts at millisecond speed without ever reusing unsettled proceeds.
  - **Option B (`HIGH_TURNOVER_1X` — Unlockable at `>= $25,000`):** Dedicated Margin Account used **strictly for instant same-day cash recycling** with a hard software guardrail (`max_leverage = 1.0x`, zero borrowed money, zero margin interest).

### Non-Goals
- Options, futures, short selling, crypto, forex, or leveraged/inverse ETFs.
- Margin borrowing (`leverage > 1.0x`) under any mode.
- Shared-account coexistence with manual holdings (the bot runs exclusively in its own dedicated Schwab account).
- Building a live colocated FIX/ITCH exchange connection or full Level 2 order-book depth in the initial release (the adapter boundary and telemetry are built now; colocated DMA/L2 is a future drop-in).
- Unsupervised live trading without passing Stage 1 backtesting and Stage 2 1-week net-positive paper trading.

### Anti-Goals (Failure Conditions)
- Triggering a **Good Faith Violation (GFV)** or freeriding violation in Cash Account mode, or exceeding `1.0x` own-cash equity in High-Turnover mode.
- Black-box signals where the user cannot read in plain English why the bot bought, sold, or skipped a stock.
- Inflated backtests that ignore bid-ask spreads, limit-order fill rules, or Schwab's `$6.95` OTC fee.
- Tightly coupling strategy logic to `schwab-py` REST calls such that scaling to a microsecond DMA broker requires rewriting strategies.

---

## 3. Hard Domain Constraints

### 3.1 Brokerage & API Realities (Charles Schwab Trader API)
- **No Fidelity API:** Fidelity offers no official retail automated trading API; Charles Schwab was chosen by the user.
- **Dedicated Account Only [User Decision]:** The bot operates in its own dedicated Schwab account (user will open and apply for Schwab Developer API access once the build is approved). No manual positions share the account, allowing direct reconciliation of `T+1` settled cash, clean daily drawdown stops, and clean Kill Switch flattening.
- **Latency & Rate Limits:** Schwab's retail API uses OAuth2 REST for order placement (~50–300 ms round-trip, ~120 requests/min rate limit) and WebSocket for streaming quotes (~500 symbol cap). The adapter must pace requests conservatively (`<= 100 req/min` client-side token bucket) and automatically refresh 30-minute OAuth access tokens (with proactive expiry alerts ahead of the 7-day refresh token expiration).
- **No Native Retail Paper Endpoint & Decoupled Stage 2 Feed:** Schwab's retail Trader API does **not** offer a separate paper-trading server, and the user has not yet applied for Schwab credentials. Therefore, **Stage 2 Paper Trading** runs locally inside `NautilusTrader`'s simulated matching engine fed by our **live paid L1 Bid/Ask market-data adapter** (Polygon.io / Databento), strictly enforcing limit-order fill realism (`Buy Limit` fills only when live `Ask <= limit_price`; `Sell Limit` fills only when live `Bid >= limit_price`). Once Schwab is approved, Stage 2 can also verify against Schwab's WebSocket stream before going live in Stage 3.

### 3.2 Regulatory & Account Settlement Rules (Balance-Driven Sizing)
- **Dynamic Capital Sizing [User Decision + Agent Call]:** Because the user will decide the exact funding amount when funding the dedicated account, all slot and position sizing is **percentage- and balance-driven** (never hardcoded dollar amounts):
  - Configurable target slot count `N` (default `10`) paired with a configurable **`min_slot_notional`** floor (default `$200`, configurable) so smaller starting balances automatically scale down the number of active daily slots rather than placing tiny orders that get eroded by fees.
  - Whole-share integer sizing (`floor(slot_budget / limit_price)`), rejecting any entry with `< 1` share or failing the Cost Expectancy Gate.
- **Cash Account (`Option A — CASH_T1_PRECISION`):** US equities settle `T+1` (next business day). The engine maintains a persistent local **Settled Cash Ledger** reconciled directly against the dedicated Schwab account balances at startup and after every fill:
  - Tracks `settled_cash`, `unsettled_proceeds[settle_date]`, and `reserved_open_buys`.
  - Hard-blocks any buy order whose `notional + venue_commission` exceeds `available_settled_cash`.
- **High-Turnover Mode (`Option B — HIGH_TURNOVER_1X`):**
  - Requires FINRA Pattern Day Trader minimum equity (`>= $25,000`). **Agent Call:** enforce a default unlock floor of `$25,500` (configurable, hard minimum `$25,000`) so normal intraday noise does not trip a PDT violation.
  - Enforces `total_long_market_value + open_buy_reserves <= account_equity * 1.0` on every order check—never borrows margin dollars.

### 3.3 Microstructure, Limit Orders & Cost Model
- **Limit Orders Only for Entries:** All entries use **Limit Orders** anchored to the live `Ask` (or passive `Bid + offset`) with a hard price cap to eliminate uncontrolled market-order slippage.
- **Schwab Commission Schedule:**
  - Exchange-listed equities (`NASDAQ`, `NYSE`, `NYSE ARCA`, `AMEX`, `IEX`, `BATS`, `TXSE`): **`$0.00` per trade**.
  - Over-the-Counter (`OTC` / Pink Sheets / OTCQB / OTCQX): **`$6.95` per trade** (`$13.90` round trip).
  - Unknown exchange metadata defaults conservatively to OTC (`$6.95`) until verified.
- **Pre-Trade Spread & Cost Expectancy Gate:** Every candidate buy computes:
  - `spread_cost = (ask - bid) * shares`
  - `round_trip_cost = spread_cost + (2 * venue_commission)`
  - `expected_gross_profit = target_move_per_share * shares`
  - Trade is **rejected** (with a plain-English explanation logged) if `spread_pct > max_spread_pct` OR `expected_gross_profit < round_trip_cost * min_reward_to_cost_ratio`.

---

## 4. Approaches Considered & Selected

| Approach | Core Stack | Trade-Offs | Decision |
| :--- | :--- | :--- | :--- |
| **1. `NautilusTrader` + `VectorBT` + Custom Schwab Adapter** | Rust-compiled event engine (`nautechsystems/nautilus_trader`) + Python strategies + `polakowo/vectorbt` fast tuning lab + high-accuracy market data (`Polygon.io` / `Databento`) + `alexgolec/schwab-py` adapter + local explainer dashboard | Slightly more upfront plumbing to bridge `VectorBT` screening into `NautilusTrader` verification, **but** delivers fast interactive learning/tuning today, immediate Stage 2 paper trading without waiting on Schwab, and true microsecond scalability + zero-rewrite DMA adapter swapping later. | **Selected by User** |
| **2. Pure Python Async Bot** | Custom `asyncio` loop on `alexgolec/schwab-py` + `VectorBT` + Streamlit | Simplest codebase and fast enough for Schwab REST today, **but** Python cannot scale to microsecond colocated execution without a full core rewrite later. | Rejected |
| **3. `QuantConnect/Lean` + Schwab Plugin** | Self-hosted C#/.NET institutional engine + custom brokerage plugin | Mature built-in cash accounting, **but** heavy C# codebase slows custom plain-English teaching UX and is less suited to bare-metal microsecond scaling than Rust. | Rejected |

---

## 5. System Architecture

```mermaid
flowchart TB
    subgraph DATA["Market Data & Automated Daily Scanner"]
        SCAN["Automated Daily Scanner\n(Polygon Full-Market + OTC Snapshot, <$8.00)"]
        WL["Editable User Watchlist\n(Pin / Add / Remove / Blacklist in UI & Config)"]
        HIST["High-Accuracy Historical & Live Feeds\n(Databento Native L1 Tick/NBBO + Polygon 1m/Quotes + Local Parquet Cache)"]
    end

    subgraph S1["Stage 1: Learning, Backtesting & Parameter Tuning Lab"]
        VBT["VectorBT Fast Parameter Sweeper\n(Rolling 1-Week Net Return + Cost/Spread Model)"]
        NT_BT["NautilusTrader Backtest Verifier\n(L1 Tick/Bar Parity + Exact T+1 & Limit Fill Simulation)"]
    end

    subgraph CORE["Shared Strategy & Explainability Core (Python over Rust)"]
        STRATS["Long-Only Strategy Suite\n(VWAP Pullback, ORB/RVOL, RSI+BB, Micro-Momentum L1)"]
        EXP["Plain-English Trade Explainer\n(Structured JSON + Human-Readable Rationale)"]
        GUARD["Mode Selector & Risk Guard\n(Option A: Cash T+1 Slots | Option B: >=$25k 1.0x Cap | Per-Symbol Lock)"]
    end

    subgraph EXEC["Stage 2 & 3: Real-Time Execution (NautilusTrader Rust Core)"]
        NODE["Nautilus Live/Paper TradingNode\n(Nanosecond Latency Telemetry | RTH 09:30-16:00 ET)"]
        PAPER["SimulatedPaperAdapter\n(Live Bid/Ask L1 Limit Fill Engine)"]
        SCHWAB["SchwabLiveAdapter (schwab-py)\n(Dedicated Account OAuth2 REST + Disaster Stop-Limit + Rate Pacer)"]
        DMA["Future DMA/FIX Adapter Contract\n(Colocated Microsecond Drop-In + Optional L2)"]
    end

    UI["Local Interactive Dashboard\n(Watchlist Scanner | Strategy Guide | Weekly Tuner | Paper/Live Monitor | Kill Switch)"]

    SCAN --> WL --> HIST
    HIST --> VBT --> NT_BT
    STRATS --> EXP
    STRATS --> GUARD
    STRATS -. "Identical Strategy Code" .-> NT_BT
    STRATS -. "Identical Strategy Code" .-> NODE
    GUARD --> NT_BT
    GUARD --> NODE
    HIST --> NODE
    NODE --> PAPER
    NODE --> SCHWAB
    NODE -. "Swappable Interface" .-> DMA
    WL <--> UI
    VBT --> UI
    NT_BT --> UI
    EXP --> UI
    NODE --> UI
```

---

## 6. Component Specifications & Calls

Items explicitly decided by the user are marked **[User Decision]**. Technical choices settled to give the builder an unambiguous spec are marked **[Agent Call]** so the user can review or override them.

### 6.1 High-Accuracy Market Data & Automated Daily Scanner (`data/`)
- **Paid High-Accuracy Data Stack [User Decision + Agent Call]:** The user is open to paid subscriptions for maximum accuracy and does not yet have a Schwab account.
  - **Primary Exchange L1 Tick & Historical Feed (`Databento` — [Agent Call]):** `NautilusTrader` includes a **first-party native Rust `Databento` adapter**, providing nanosecond-precision historical & live Level 1 NBBO quotes (`Bid/Ask` price + size) and trade prints—making Stage 1 backtests (including Strategy #4) tick-accurate and immediately ready for future colocated scaling.
  - **Full-Market + OTC Scanner & Historical Bars (`Polygon.io` — [Agent Call]):** Provides single-call full-US-market snapshots (NASDAQ/NYSE + OTC tickers where covered by plan), reference exchange metadata (`NASDAQ`/`NYSE` vs `OTC` for exact `$0.00` vs `$6.95` fee classification), deep multi-month 1-minute bars, and live WebSocket L1 quotes for Stage 2 paper trading prior to Schwab approval.
  - **Offline Local Sample & Parquet Cache [Agent Call]:** All fetched historical data is cached locally in Parquet format, plus a tiny synthetic/sample fixture dataset is bundled so automated tests and offline UI demos work cleanly without live API keys.
- **Automated Daily Scanner + Editable Watchlist [User Decision]:**
  - Runs pre-market (and optionally on-demand intraday) to scan US equities with `price < $8.00`:
    - Primary tier: `$6.00 <= price < $8.00` exchange-listed with configurable minimum daily volume / relative volume / max spread filters (Agent Call default: `avg_daily_volume >= 500,000`, `spread <= 1.5%`).
    - Opportunistic penny tier: `price < $6.00` (exchange-listed & OTC) surfaced when high relative volume / large intraday % range suggests swings may exceed spread + commission.
  - Populates an **editable active Watchlist** (persisted locally and editable via the Dashboard UI): the user can **pin** favorites, **add** manual symbols, **remove/skip** noisy tickers, or **blacklist** tickers permanently. Active live stream subscriptions are capped at a configurable ceiling (Agent Call default: `<= 50` active symbols) to keep latency razor-low and stay well within Schwab's ~500-symbol limit.

### 6.2 Quote Granularity & Trading Session Scope
- **Level 1 Top-of-Book Only in Phase 1 [Agent Call]:** All adapters and Strategy #4 consume **Level 1 Top-of-Book quotes (`Bid/Ask` price + size) and Trade prints**. Full Level 2 order-book depth (`OrderBookDeltas`) is intentionally deferred to the future colocated DMA/ITCH adapter, avoiding retail L2 complexity that lacks consolidated NBBO and OTC coverage.
- **Regular Trading Hours (`09:30–16:00 ET`) Execution [Agent Call]:** Order placement is restricted strictly to Regular Trading Hours (`09:30–16:00 ET`), where spreads are tightest and OTC/stop protections behave reliably. Pre-market quotes/bars (`04:00–09:30 ET`) are ingested **read-only** to compute gap %, pre-market high/low, and relative volume context.
- **Default End-of-Day Flat Exit [Agent Call]:** Strategies default to closing all open positions at **`15:55 ET`** (5 minutes before regular close) to eliminate overnight gap risk on `< $8.00` stocks (configurable per strategy if multi-day holds are ever tested).

### 6.3 Strategy Suite (`strategies/`)
- **Starter Long-Only Strategy Suite [Agent Call]:** Four clean, transparent long-only strategies sharing a common base class so the user can learn and compare archetypes side-by-side:
  1. **VWAP Pullback (Trend Continuation):** Enters when price pulls back to intraday VWAP on elevated relative volume while short EMA > slow EMA.
  2. **Opening Range / Relative-Volume Breakout (Momentum):** Enters on high-volume break above the initial opening range with trailing stop exit.
  3. **RSI + Bollinger Band Mean Reversion (Oversold Snapback):** Enters controlled oversold intraday dips touching the lower Bollinger Band with RSI recovery confirmation and strict time/loss stop.
  4. **Micro-Momentum L1 Quote/Volume Burst (Fast-Reaction Scalper):** Reacts to short-window trade-volume bursts and L1 bid-ask size imbalance; backtested faithfully on real L1 Databento/Polygon ticks, serving as a fast-trigger strategy in Option A and the primary benchmark for Option B high-turnover scalping.
- **Zero-Drift Parity [Agent Call]:** `VectorBT` handles rapid wide-grid parameter sweeps across multi-week history; **every finalist parameter set must pass a `NautilusTrader` event-driven backtest** executing the exact same Python `Strategy` class that runs in Stage 2 Paper and Stage 3 Live modes.

### 6.4 Built-In Plain-English Trade Explainer (`explainability/`)
- **[User Decision]** Built-in plain-English explanation of trades is a core requirement.
- **Event Record Format [Agent Call]:** Every decision (`ENTRY_FILLED`, `EXIT_PROFIT`, `EXIT_STOP`, `EXIT_EOD`, `SKIPPED_COST_GATE`, `SKIPPED_T1_CASH`, `SKIPPED_RISK_LIMIT`, `SKIPPED_SYMBOL_LOCK`) writes an immutable structured record (JSONL / SQLite) containing:
  - Timestamp (UTC + ET), symbol, venue (`NASDAQ`/`NYSE`/`OTC`), strategy name, parameter set hash.
  - Snapshot of live `Bid`, `Ask`, `Spread ($ and %)`, `Commission ($)`, and `Reward-to-Cost Ratio`.
  - Indicator snapshot (e.g., `VWAP`, `RSI(14)`, `RVOL`, `EMA9/21`, `L1 Bid/Ask Imbalance`).
  - Account state (`Mode`, `Settled Cash`, `Slot #`, `Weekly Net P&L`).
  - **Deterministic Plain-English Narrative**, e.g.:
    > *"BUY 30 sh XYZ @ \$6.85 Limit (VWAP Pullback) — Price pulled back to VWAP (\$6.84) with 2.4x normal volume and uptrend intact (EMA9 \$6.91 > EMA21 \$6.80). Cost check PASSED: spread \$0.02 (0.29%) + \$0.00 NASDAQ fee; target +\$0.17/sh covers costs 8.5x. Reserved Slot 3/10 (\$205.50 settled cash)."*
    > *"SKIPPED ABC @ \$1.40 (OTC) — Signal fired, but spread (\$0.05 = 3.6%) + \$13.90 round-trip OTC commission requires a +13.5% move just to break even, exceeding target (+6.0%)."*

### 6.5 Rolling 1-Week Evaluation & Tuning Metrics (`lab/`)
- **[User Decision]** Primary trust metric is **net return over a 1-week trading window** (individual losing trades or red days are acceptable; the week as a whole must finish net positive).
- **Weekly Scorecard Metrics [Agent Call]:**
  - Calendar / rolling 5-trading-day **Net Return ($ and %)** after real Bid/Ask spread + Schwab commission.
  - **Weekly Win Rate** (`profitable weeks / total weeks` across multi-week backtest history, e.g., 8–26 weeks via Polygon/Databento history).
  - **Worst Week Return** & **Max Intraday Drawdown**.
  - **Gross vs. Net Waterfall** (Gross P&L minus Spread Slippage minus Commissions = Net P&L).
  - **Out-of-Sample Walk-Forward Split** (tune on prior weeks, test on unseen next week) + **1x / 2x spread stress test** to guard against overfitting.

### 6.6 Mode Selector, Concurrency Lock, Exit Execution & Safety Controls (`engine/risk_guard.py`)
- **Explicit Mode Selector [User Decision]:**
  - `OPTION_A_CASH_T1`: Dedicated Cash Account (`< $25,000`), `T+1` settled-cash ledger, dynamic balance-driven daily slots, hard rejection of any order using unsettled proceeds.
  - `OPTION_B_HIGH_TURNOVER_1X`: Unlockable only when verified account equity `>= $25,500` (hard floor `$25,000`), unlimited same-day cash recycling, hard exposure cap `<= 1.0x` own cash equity (zero borrowing).
- **Per-Symbol Exclusivity Lock [Agent Call]:** Multiple strategies may run simultaneously across *different* symbols in the watchlist, but **at most one strategy may hold an active position or working entry order in a given ticker at a time**. This maps 1:1 to Schwab's netted position model (`OmsType.NETTING`) and guarantees clean per-strategy P&L and plain-English trade attribution.
- **Stop-Loss & Exit Order Execution Model [Agent Call]:**
  - **Primary Exits (Profit Target, Trailing Stop, 15:55 ET Flat Exit):** Managed dynamically inside `NautilusTrader` using **marketable-limit sell orders** (priced at `Bid - max_exit_slippage_pct`, with automatic repricing/chase retries if unfilled—never Market orders on OTC tickers where Schwab rejects them).
  - **Crash-Safe Broker-Side Disaster Stop (Stage 3 Live):** Immediately upon live entry fill on exchange-listed stocks, `SchwabLiveAdapter` places a wide protective **broker-side Stop-Limit disaster stop** (canceled automatically when the bot closes the position normally) so a local machine crash or internet outage never leaves an unprotected open position.
  - **Emergency Kill Switch:** Single button in the Dashboard + CLI command (`bot kill`) immediately cancels all working orders (including disaster stops) and submits aggressive marketable-limit sells to flatten all positions in the dedicated account.
- **Global Circuit Breakers [Agent Call]:**
  - **Daily Max Loss Stop:** Default `-2.0%` of dedicated account equity (configurable) immediately halts new entries for the rest of the day.
  - **Duplicate / Runaway Order Limiter:** Max orders per symbol per minute + global per-minute rate cap (`<= 100 req/min` on Schwab).
  - **Stage Safety Lock:** Live Schwab order routing is disabled by default; requires explicit `--stage live` + `LIVE_TRADING_CONFIRMED=true` environment flag + passing the 1-week paper trading checklist.

### 6.7 Local Interactive Dashboard (`ui/`)
- **Technology [Agent Call]:** Local web app served on `localhost` requiring no cloud hosting.
- **Five Core Views [Agent Call]:**
  1. **Daily Scanner & Watchlist Manager:** Displays today's auto-scanned `< $8.00` candidates (price, venue, spread %, RVOL, OTC fee badge) with one-click pin, add, remove, and blacklist controls.
  2. **Strategy Explorer:** Side-by-side plain-English guide to each strategy + interactive candlestick chart where every Buy, Sell, Stop, and Cost-Gate Skip marker displays its full plain-English rationale on click/hover.
  3. **Weekly Tuner & Comparison Lab:** Parameter sliders, grid-sweep heatmaps, Gross-to-Net cost waterfall, and a **Weekly Return Bar Chart** (green profitable weeks vs. red losing weeks) with spread stress-test toggles.
  4. **Paper & Live Operations Monitor:** Live L1 quotes, open positions, active Mode (`Option A` daily `T+1` slot gauge vs. `Option B` `1.0x` cash utilization), rolling 5-day weekly net P&L tracker, live plain-English decision feed, and tick-to-order latency telemetry (`us` internal / `ms` wire).
  5. **Graduation Gate & Kill Switch Panel:** Live checklist tracking Stage 1 → Stage 2 → Stage 3 readiness, data-feed & Schwab OAuth token health status, and the Emergency Kill Switch.

### 6.8 Adapter Boundary & Microsecond Scalability (`adapters/`)
- **Clean `NautilusTrader` Adapter Contract:** All strategies interact strictly with `NautilusTrader` domain objects (`QuoteTick`, `TradeTick`, `Bar`, `LimitOrder`, `OrderFilled`). No strategy file may import `schwab`, `polygon`, or HTTP libraries.
- **Latency Instrumentation [Agent Call]:** Record nanosecond timestamps (`ts_quote_recv_ns`, `ts_signal_ns`, `ts_order_emit_ns`, `ts_broker_ack_ns`) on every event so internal Rust engine latency (`us`) is cleanly separated from broker/network wire latency (`ms`).
- **Future Colocation Upgrade Path:** Moving to microsecond colocated execution in Option B requires only swapping the `SchwabLiveAdapter` config entry for a native `NautilusTrader` DMA/FIX execution adapter alongside the existing native `Databento` feed—zero changes to strategy, explainability, or risk logic.

---

## 7. Staged Graduation Gates

| Transition | Required Evidence Before Advancing |
| :--- | :--- |
| **Stage 1 (Backtest/Tune) → Stage 2 (Paper)** | 1. Strategy passes `NautilusTrader` event-driven L1 verification (not just `VectorBT`).<br>2. Multi-week rolling 1-week net return is positive after real L1 spreads & Schwab fees.<br>3. User has reviewed plain-English trade logs and understands why winners won and losers lost. |
| **Stage 2 (Paper) → Stage 3 (Live Schwab)** | 1. Continuous real-time paper trading for **>= 1 full trading week (5 market days)** on live L1 Bid/Ask quotes.<br>2. Completed 1-week window finishes **net positive after simulated spreads & fees**.<br>3. Zero `T+1` settled-cash violations, zero runaway-order alerts, and post-paper re-tuning reviewed.<br>4. Dedicated Schwab Cash Account funded, Schwab Developer API approved, and user explicitly enables live trading. |
| **Option A (`Cash T+1`) → Option B (`High-Turnover 1.0x`)** | 1. Verified dedicated Schwab account equity `>= $25,500` (above `$25,000` FINRA PDT floor) on an approved Margin Account.<br>2. User explicitly switches Mode Selector to `HIGH_TURNOVER_1X` (still locked at `max_leverage = 1.0x`). |

---

## 8. Explicitly Left to the Builder

The implementation planner / builder may decide the following without escalating to the user:
- Python environment & dependency manager (`uv`, `poetry`, or `venv`) and exact module layout inside `/home/draw/Clown_Around/experiments/schwab-quant-bot/`.
- Choice of local dashboard framework (e.g., Streamlit + Plotly vs. FastAPI + lightweight HTML/JS charts), provided all five views and clickable plain-English trade markers work cleanly on `localhost`.
- Local persistence format (SQLite + Parquet) for cached historical data, editable watchlist, `T+1` settled-cash ledger state, and plain-English trade explanation logs.
- Specific encryption/storage mechanism for local API keys (`Databento`, `Polygon.io`) and Schwab OAuth2 tokens (must never be committed to git; `.gitignore` must exclude `.env`, tokens, and databases).
- Unit, integration, and replay test structure verifying `T+1` settlement edge cases (weekends, market holidays, partial fills, cancels), dynamic slot sizing across small and large balances, `1.0x` equity cap enforcement, per-symbol lock behavior, cost-gate math, and deterministic plain-English narrative generation.
