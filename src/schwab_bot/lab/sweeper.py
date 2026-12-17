"""Stage 1 VectorBT fast parameter sweeper and NautilusTrader parity verifier."""

from __future__ import annotations

import itertools
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import vectorbt as vbt
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.backtest.models import FixedFeeModel
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import Equity
from nautilus_trader.model.objects import Money, Price, Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler, QuoteTickDataWrangler
from pydantic import BaseModel

from schwab_bot.config import AccountMode, BotConfig, commission_for_venue
from schwab_bot.engine.ledger import SettledCashLedger
from schwab_bot.engine.risk_guard import RiskGuard
from schwab_bot.explainability.models import ExplanationStore, TradeExplanation
from schwab_bot.lab.weekly_metrics import (
    WeeklyScorecard,
    build_walk_forward_splits,
    compute_weekly_scorecard,
)
from schwab_bot.strategies import (
    STRATEGY_REGISTRY,
    BaseExplainableStrategy,
    ExplainableStrategyConfig,
    StrategyMeta,
)

_TRADE_COLS = ["exit_ts", "gross_pnl", "spread_cost", "commission_cost"]


class SweepCandidate(BaseModel):
    """Ranked Stage 1 parameter configuration with in-sample, walk-forward, holdout, and jitter metrics."""

    strategy: str
    params: dict[str, float]
    spread_multiplier: float
    scorecard: WeeklyScorecard
    out_of_sample_scorecard: WeeklyScorecard | None
    holdout_scorecard: WeeklyScorecard | None = None
    jitter_pass_rate: float | None = None
    jitter_stable: bool | None = None


def _build_jitter_neighbors(params: dict[str, float], jitter_pct: float) -> list[dict[str, float]]:
    """Generate ±jitter_pct one-at-a-time parameter neighbors for plateau stability testing."""
    if jitter_pct <= 0.0 or not params:
        return []
    neighbors: list[dict[str, float]] = []
    for key, val in params.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val == 0:
            continue
        for sign in (-1.0, 1.0):
            nudged = val * (1.0 + sign * jitter_pct)
            if isinstance(val, int):
                nudged_val: float | int = max(1, int(round(nudged)))
                if nudged_val == val:
                    nudged_val = max(1, val + (1 if sign > 0 else -1))
            else:
                nudged_val = max(1e-6, float(nudged))
            clone = dict(params)
            clone[key] = float(nudged_val)
            neighbors.append(clone)
    return neighbors


def _get_strategy_cls(strategy_name: str) -> type[BaseExplainableStrategy]:
    cls = STRATEGY_REGISTRY.get(strategy_name)
    if cls is None:
        raise ValueError(
            f"Unknown strategy {strategy_name!r}; available: {sorted(STRATEGY_REGISTRY)}"
        )
    return cls


def _expand_param_grid(meta: StrategyMeta) -> list[dict[str, float]]:
    if not meta.param_grid:
        return [dict(meta.default_params)]
    keys = list(meta.param_grid.keys())
    return [
        {**meta.default_params, **dict(zip(keys, values))}
        for values in itertools.product(*(meta.param_grid[k] for k in keys))
    ]


def _resolve_venue(bars_df: pd.DataFrame) -> str:
    if "venue" in bars_df.columns:
        non_empty = bars_df["venue"].dropna()
        if not non_empty.empty:
            cleaned = str(non_empty.iloc[0]).strip().upper()
            if cleaned:
                return cleaned
    return "NASDAQ"


def _resolve_symbol(bars_df: pd.DataFrame, symbol: str | None) -> str:
    if symbol is not None and symbol.strip():
        return symbol.strip().upper()
    if "symbol" in bars_df.columns:
        non_empty = bars_df["symbol"].dropna()
        if not non_empty.empty:
            cleaned = str(non_empty.iloc[0]).strip().upper()
            if cleaned:
                return cleaned
    return "XYZ"


def _prepare_market_frame(bars_df: pd.DataFrame) -> pd.DataFrame:
    work = bars_df.copy()
    work["ts_utc"] = pd.to_datetime(work["ts_utc"], utc=True)
    work = (
        work.sort_values("ts_utc", kind="mergesort")
        .drop_duplicates(subset=["ts_utc"], keep="last")
        .reset_index(drop=True)
    )
    for col in ("open", "high", "low", "close"):
        work[col] = work[col].astype("float64")
    work["volume"] = work["volume"].astype("float64")
    if "bid" not in work.columns:
        work["bid"] = np.maximum(1e-4, work["close"] - 0.01)
    else:
        work["bid"] = work["bid"].astype("float64")
    if "ask" not in work.columns:
        work["ask"] = np.maximum(work["bid"], work["close"] + 0.01)
    else:
        work["ask"] = work["ask"].astype("float64")
    if "bid_size" not in work.columns:
        work["bid_size"] = 100
    else:
        work["bid_size"] = np.maximum(1, work["bid_size"].astype("int64"))
    if "ask_size" not in work.columns:
        work["ask_size"] = 100
    else:
        work["ask_size"] = np.maximum(1, work["ask_size"].astype("int64"))
    return work


class VectorBTSweeper:
    """Fast vectorized Stage 1 parameter sweeper with spread stress and walk-forward tests."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def sweep(
        self,
        strategy_name: str,
        bars_df: pd.DataFrame,
        starting_equity: float,
        spread_multipliers: tuple[float, ...] = (1.0, 2.0),
        holdout_frac: float = 0.0,
        jitter_pct: float = 0.0,
        min_jitter_pass_rate: float = 0.60,
    ) -> list[SweepCandidate]:
        """Sweep a strategy's parameter grid across spread stress, walk-forward, untouched holdout, and jitter tests."""
        if starting_equity <= 0.0:
            raise ValueError("starting_equity must be positive")
        if not spread_multipliers or any(m < 0.0 for m in spread_multipliers):
            raise ValueError("spread_multipliers must be non-empty and non-negative")
        if not (0.0 <= holdout_frac < 0.5):
            raise ValueError("holdout_frac must be in [0.0, 0.5)")
        if jitter_pct < 0.0 or jitter_pct >= 0.5:
            raise ValueError("jitter_pct must be in [0.0, 0.5)")

        strategy_cls = _get_strategy_cls(strategy_name)
        meta = strategy_cls.meta()
        param_combos = _expand_param_grid(meta)

        if bars_df.empty:
            empty_card = compute_weekly_scorecard(pd.DataFrame(columns=_TRADE_COLS), starting_equity)
            return [
                SweepCandidate(
                    strategy=strategy_name,
                    params=params,
                    spread_multiplier=float(mult),
                    scorecard=empty_card,
                    out_of_sample_scorecard=None,
                    holdout_scorecard=None,
                    jitter_pass_rate=None,
                    jitter_stable=None,
                )
                for params in param_combos
                for mult in spread_multipliers
            ]

        work_df = _prepare_market_frame(bars_df)
        venue = _resolve_venue(work_df)
        per_side_comm = commission_for_venue(venue)

        # Optional untouched final holdout split (strictly excluded from in-sample/walk-forward selection)
        holdout_df: pd.DataFrame | None = None
        if holdout_frac > 0.0 and len(work_df) >= 20:
            cut_idx = max(1, int(round(len(work_df) * (1.0 - holdout_frac))))
            if cut_idx < len(work_df):
                holdout_df = work_df.iloc[cut_idx:].reset_index(drop=True)
                work_df = work_df.iloc[:cut_idx].reset_index(drop=True)

        splits = build_walk_forward_splits(work_df, train_weeks=3, test_weeks=1)
        oos_frames = [test_df for _, test_df in splits]

        grouped_candidates: list[list[SweepCandidate]] = []
        for params in param_combos:
            full_signals = strategy_cls.evaluate_signals_df(work_df, params)
            oos_signals = [
                strategy_cls.evaluate_signals_df(test_df, params)
                for test_df in oos_frames
            ]
            holdout_signals = (
                strategy_cls.evaluate_signals_df(holdout_df, params)
                if holdout_df is not None
                else None
            )
            jitter_neighbors = _build_jitter_neighbors(params, jitter_pct)
            jitter_signals = [
                strategy_cls.evaluate_signals_df(work_df, n_params)
                for n_params in jitter_neighbors
            ]

            group: list[SweepCandidate] = []
            for mult in spread_multipliers:
                mult_f = float(mult)
                full_trades = self._simulate_window(
                    strategy_cls=strategy_cls,
                    frame=work_df,
                    sig_df=full_signals,
                    starting_equity=starting_equity,
                    per_side_comm=per_side_comm,
                    spread_multiplier=mult_f,
                )
                full_scorecard = compute_weekly_scorecard(full_trades, starting_equity)

                if oos_frames:
                    oos_chunks = [
                        self._simulate_window(
                            strategy_cls=strategy_cls,
                            frame=test_df,
                            sig_df=test_sig,
                            starting_equity=starting_equity,
                            per_side_comm=per_side_comm,
                            spread_multiplier=mult_f,
                        )
                        for test_df, test_sig in zip(oos_frames, oos_signals)
                    ]
                    non_empty = [c for c in oos_chunks if not c.empty]
                    oos_trades = (
                        pd.concat(non_empty, ignore_index=True)
                        if non_empty
                        else pd.DataFrame(columns=_TRADE_COLS)
                    )
                    oos_scorecard: WeeklyScorecard | None = compute_weekly_scorecard(
                        oos_trades, starting_equity
                    )
                else:
                    oos_scorecard = None

                holdout_scorecard: WeeklyScorecard | None = None
                if holdout_df is not None and holdout_signals is not None:
                    ho_trades = self._simulate_window(
                        strategy_cls=strategy_cls,
                        frame=holdout_df,
                        sig_df=holdout_signals,
                        starting_equity=starting_equity,
                        per_side_comm=per_side_comm,
                        spread_multiplier=mult_f,
                    )
                    holdout_scorecard = compute_weekly_scorecard(ho_trades, starting_equity)

                jitter_pass_rate: float | None = None
                jitter_stable: bool | None = None
                if jitter_signals:
                    base_net = full_scorecard.total_net_pnl
                    passes = 0
                    for j_sig in jitter_signals:
                        j_trades = self._simulate_window(
                            strategy_cls=strategy_cls,
                            frame=work_df,
                            sig_df=j_sig,
                            starting_equity=starting_equity,
                            per_side_comm=per_side_comm,
                            spread_multiplier=mult_f,
                        )
                        j_card = compute_weekly_scorecard(j_trades, starting_equity)
                        if base_net > 0.0:
                            if j_card.total_net_pnl > 0.0:
                                passes += 1
                        elif j_card.total_net_pnl >= base_net:
                            passes += 1
                    jitter_pass_rate = passes / len(jitter_signals)
                    jitter_stable = jitter_pass_rate >= min_jitter_pass_rate

                group.append(
                    SweepCandidate(
                        strategy=strategy_name,
                        params=dict(params),
                        spread_multiplier=mult_f,
                        scorecard=full_scorecard,
                        out_of_sample_scorecard=oos_scorecard,
                        holdout_scorecard=holdout_scorecard,
                        jitter_pass_rate=jitter_pass_rate,
                        jitter_stable=jitter_stable,
                    )
                )
            group.sort(key=self._rank_key)
            grouped_candidates.append(group)

        grouped_candidates.sort(key=self._group_rank_key)
        return [cand for group in grouped_candidates for cand in group]

    def run_guarded_sweep(
        self,
        strategy_name: str,
        bars_df: pd.DataFrame,
        starting_equity: float,
        spread_multipliers: tuple[float, ...] = (1.0, 2.0),
    ) -> list[SweepCandidate]:
        """Tier 0 anti-overfitting sweep preset: 20% untouched holdout + ±15% parameter-jitter plateau."""
        return self.sweep(
            strategy_name=strategy_name,
            bars_df=bars_df,
            starting_equity=starting_equity,
            spread_multipliers=spread_multipliers,
            holdout_frac=0.20,
            jitter_pct=0.15,
            min_jitter_pass_rate=0.60,
        )

    def _simulate_window(
        self,
        strategy_cls: type[BaseExplainableStrategy],
        frame: pd.DataFrame,
        sig_df: pd.DataFrame,
        starting_equity: float,
        per_side_comm: float,
        spread_multiplier: float,
    ) -> pd.DataFrame:
        if frame.empty or starting_equity < self.config.min_slot_notional:
            return pd.DataFrame(columns=_TRADE_COLS)

        active_slots = max(
            1,
            min(self.config.target_slots, int(starting_equity // self.config.min_slot_notional)),
        )
        slot_budget = starting_equity / active_slots

        bid = frame["bid"].to_numpy(dtype="float64")
        ask = frame["ask"].to_numpy(dtype="float64")
        close = frame["close"].to_numpy(dtype="float64")
        mid = np.where((bid > 0.0) & (ask > 0.0), (bid + ask) * 0.5, close)
        half_spread = np.maximum(0.0, (ask - bid) * 0.5)
        spread_pct = np.where(ask > 0.0, (ask - bid) / ask, 1.0)

        target_move = sig_df["target_move_per_share"].to_numpy(dtype="float64")
        est_shares = np.where(ask > 0.0, np.floor(slot_budget / ask), 0.0)
        base_rt_cost = np.maximum(0.0, ask - bid) * est_shares + 2.0 * per_side_comm
        expected_gross = np.maximum(0.0, target_move) * est_shares
        cost_ok = (
            np.isfinite(bid)
            & np.isfinite(ask)
            & np.isfinite(target_move)
            & (bid > 0.0)
            & (ask >= bid)
            & (ask < self.config.max_price)
            & (spread_pct <= self.config.max_spread_pct)
            & (est_shares >= 1.0)
            & (expected_gross >= base_rt_cost * self.config.min_reward_to_cost_ratio)
        )
        entries_arr = sig_df["enter_long"].to_numpy(dtype=bool) & cost_ok
        if not entries_arr.any():
            return pd.DataFrame(columns=_TRADE_COLS)

        idx = pd.DatetimeIndex(frame["ts_utc"])
        slippage_arr = (half_spread * spread_multiplier) / np.maximum(mid, 1e-6)
        sl_raw = np.maximum(0.0, sig_df["stop_pct"].to_numpy(dtype="float64"))
        sl_arr = np.where(sl_raw > 0.0, sl_raw, np.nan)
        tp_arr = np.maximum(
            1e-4,
            sig_df["target_move_per_share"].to_numpy(dtype="float64") / np.maximum(close, 1e-6),
        )

        pf = vbt.Portfolio.from_signals(
            close=pd.Series(close, index=idx),
            entries=pd.Series(entries_arr, index=idx),
            exits=pd.Series(sig_df["exit_long"].to_numpy(dtype=bool), index=idx),
            high=pd.Series(frame["high"].to_numpy(dtype="float64"), index=idx),
            low=pd.Series(frame["low"].to_numpy(dtype="float64"), index=idx),
            price=pd.Series(mid, index=idx),
            sl_stop=pd.Series(sl_arr, index=idx),
            sl_trail=bool(strategy_cls.trailing_stop),
            tp_stop=pd.Series(tp_arr, index=idx),
            stop_exit_price="Price",
            init_cash=float(starting_equity),
            size=float(slot_budget),
            size_type="value",
            size_granularity=1,
            fees=0.0,
            fixed_fees=float(per_side_comm),
            slippage=pd.Series(slippage_arr, index=idx),
            direction="longonly",
            accumulate=False,
            freq="1min",
        )

        recs = pf.trades.records
        if recs.empty:
            return pd.DataFrame(columns=_TRADE_COLS)

        closed = recs[recs["status"] == 1]
        if closed.empty:
            return pd.DataFrame(columns=_TRADE_COLS)

        rows: list[dict[str, Any]] = []
        for rec in closed.itertuples(index=False):
            entry_idx = int(rec.entry_idx)
            exit_idx = int(rec.exit_idx)
            qty = float(rec.size)
            spread_cost = (
                float(half_spread[entry_idx]) + float(half_spread[exit_idx])
            ) * spread_multiplier * qty
            comm_cost = float(rec.entry_fees) + float(rec.exit_fees)
            net_pnl = float(rec.pnl)
            gross_pnl = net_pnl + spread_cost + comm_cost
            rows.append(
                {
                    "exit_ts": idx[exit_idx].to_pydatetime(),
                    "gross_pnl": gross_pnl,
                    "spread_cost": spread_cost,
                    "commission_cost": comm_cost,
                }
            )
        return pd.DataFrame(rows, columns=_TRADE_COLS)

    @staticmethod
    def _rank_key(cand: SweepCandidate) -> tuple[float, float, float, float, float]:
        primary = (
            cand.out_of_sample_scorecard
            if cand.out_of_sample_scorecard is not None
            else cand.scorecard
        )
        return (
            -primary.weekly_win_rate,
            -primary.total_net_pnl,
            -cand.scorecard.weekly_win_rate,
            -cand.scorecard.total_net_pnl,
            cand.spread_multiplier,
        )

    @staticmethod
    def _group_rank_key(
        group: list[SweepCandidate],
    ) -> tuple[bool, float, float, float, float, float, float, float, float]:
        if len(group) == 1:
            cand = group[0]
            primary = (
                cand.out_of_sample_scorecard
                if cand.out_of_sample_scorecard is not None
                else cand.scorecard
            )
            return (
                not (primary.total_net_pnl > 0.0),
                -primary.weekly_win_rate,
                -primary.total_net_pnl,
                -cand.scorecard.weekly_win_rate,
                -cand.scorecard.total_net_pnl,
                -primary.weekly_win_rate,
                -primary.total_net_pnl,
                -cand.scorecard.weekly_win_rate,
                -cand.scorecard.total_net_pnl,
            )

        base = min(group, key=lambda c: c.spread_multiplier)
        stress = max(group, key=lambda c: c.spread_multiplier)
        base_primary = (
            base.out_of_sample_scorecard
            if base.out_of_sample_scorecard is not None
            else base.scorecard
        )
        stress_primary = (
            stress.out_of_sample_scorecard
            if stress.out_of_sample_scorecard is not None
            else stress.scorecard
        )
        survives_stress = (
            stress_primary.total_net_pnl > 0.0
            and stress.scorecard.total_net_pnl > 0.0
        )
        return (
            not survives_stress,
            -stress_primary.weekly_win_rate,
            -stress_primary.total_net_pnl,
            -base_primary.weekly_win_rate,
            -base_primary.total_net_pnl,
            -stress.scorecard.weekly_win_rate,
            -stress.scorecard.total_net_pnl,
            -base.scorecard.weekly_win_rate,
            -base.scorecard.total_net_pnl,
        )


def _uses_subpenny_precision(frame: pd.DataFrame) -> bool:
    for col in ("open", "high", "low", "close", "bid", "ask"):
        if col not in frame.columns:
            continue
        vals = frame[col].to_numpy(dtype="float64")
        finite_pos = vals[np.isfinite(vals) & (vals > 0.0)]
        if finite_pos.size == 0:
            continue
        if bool((finite_pos < 1.0).any()):
            return True
        if bool((np.abs(finite_pos - np.round(finite_pos, 2)) > 1e-6).any()):
            return True
    return False


class NautilusVerifier:
    """Event-driven NautilusTrader BacktestEngine parity verifier using real Strategy classes."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config

    def verify(
        self,
        strategy_name: str,
        params: dict[str, float],
        bars_df: pd.DataFrame,
        starting_equity: float,
        explanation_store: ExplanationStore,
        symbol: str | None = None,
    ) -> tuple[WeeklyScorecard, list[TradeExplanation]]:
        """Run BacktestEngine with real RiskGuard, SettledCashLedger, and BaseExplainableStrategy."""
        if starting_equity <= 0.0:
            raise ValueError("starting_equity must be positive")
        strategy_cls = _get_strategy_cls(strategy_name)

        if bars_df.empty:
            return (
                compute_weekly_scorecard(pd.DataFrame(columns=_TRADE_COLS), starting_equity),
                [],
            )

        work_df = _prepare_market_frame(bars_df)
        clean_symbol = _resolve_symbol(work_df, symbol)
        clean_venue = _resolve_venue(work_df)

        inst_id = InstrumentId.from_str(f"{clean_symbol}.{clean_venue}")
        bar_type = BarType.from_str(f"{clean_symbol}.{clean_venue}-1-MINUTE-LAST-EXTERNAL")
        use_4dp = _uses_subpenny_precision(work_df)
        equity_inst = Equity(
            instrument_id=inst_id,
            raw_symbol=Symbol(clean_symbol),
            currency=USD,
            price_precision=4 if use_4dp else 2,
            price_increment=Price.from_str("0.0001" if use_4dp else "0.01"),
            lot_size=Quantity.from_int(1),
            ts_event=0,
            ts_init=0,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            ledger = SettledCashLedger(
                Path(tmp_dir) / "verify_ledger.db",
                initial_settled_cash=float(starting_equity),
            )
            guard = RiskGuard(
                self.config,
                ledger,
                start_of_day_equity=float(starting_equity),
            )
            if self.config.mode == AccountMode.OPTION_B_HIGH_TURNOVER_1X:
                guard.set_mode(
                    AccountMode.OPTION_B_HIGH_TURNOVER_1X,
                    verified_equity=float(starting_equity),
                    is_margin_approved=True,
                )
                account_type = AccountType.MARGIN
            else:
                account_type = AccountType.CASH

            engine = BacktestEngine(
                config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True))
            )
            venue_comm = commission_for_venue(clean_venue)
            fee_model = (
                FixedFeeModel(Money(venue_comm, USD), charge_commission_once=True)
                if venue_comm > 0.0
                else None
            )
            engine.add_venue(
                venue=Venue(clean_venue),
                oms_type=OmsType.NETTING,
                account_type=account_type,
                base_currency=USD,
                starting_balances=[Money(float(starting_equity), USD)],
                allow_cash_borrowing=False,
                bar_execution=False,
                fee_model=fee_model,
            )
            engine.add_instrument(equity_inst)

            ts_idx = pd.DatetimeIndex(work_df["ts_utc"])
            raw_bid = work_df["bid"].to_numpy(dtype="float64")
            raw_ask = work_df["ask"].to_numpy(dtype="float64")
            safe_bid = np.where(np.isfinite(raw_bid) & (raw_bid >= 0.0), raw_bid, 0.0)
            safe_ask = np.where(np.isfinite(raw_ask) & (raw_ask >= 0.0), raw_ask, 0.0)
            quote_df = pd.DataFrame(
                {
                    "bid_price": safe_bid,
                    "ask_price": safe_ask,
                    "bid_size": work_df["bid_size"].to_numpy(dtype="int64"),
                    "ask_size": work_df["ask_size"].to_numpy(dtype="int64"),
                },
                index=ts_idx - pd.Timedelta(milliseconds=1),
            )
            quote_df.index.name = "timestamp"

            bar_df = pd.DataFrame(
                {
                    "open": work_df["open"].to_numpy(dtype="float64"),
                    "high": work_df["high"].to_numpy(dtype="float64"),
                    "low": work_df["low"].to_numpy(dtype="float64"),
                    "close": work_df["close"].to_numpy(dtype="float64"),
                    "volume": work_df["volume"].to_numpy(dtype="int64"),
                },
                index=ts_idx,
            )
            bar_df.index.name = "timestamp"

            # NautilusTrader 1.231.0 QuoteTickDataWrangler internally calls DataFrame.rename(..., inplace=True) under pandas 3.x.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"The inplace keyword in DataFrame\.rename is deprecated",
                    category=Warning,
                )
                quote_ticks = QuoteTickDataWrangler(equity_inst).process(quote_df)
            bars = BarDataWrangler(bar_type, equity_inst).process(bar_df)

            strategy = strategy_cls(
                ExplainableStrategyConfig(
                    instrument_id=str(inst_id),
                    bar_type=str(bar_type),
                    venue=clean_venue,
                    params=dict(params),
                    eod_flat_et=self.config.eod_flat_et,
                    max_exit_slippage_pct=self.config.max_exit_slippage_pct,
                ),
                bot_config=self.config,
                risk_guard=guard,
                explanation_store=explanation_store,
            )
            engine.add_data(quote_ticks + bars)
            engine.add_strategy(strategy)

            # NautilusTrader 1.231.0 internally invokes pd.Timestamp.utcnow() inside BacktestEngine._run.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Timestamp\.utcnow is deprecated",
                    category=Warning,
                )
                engine.run()

            trades_df = self._extract_closed_trades(engine, work_df)
            scorecard = compute_weekly_scorecard(trades_df, starting_equity)
            return scorecard, list(strategy.explanations)

    @staticmethod
    def _extract_closed_trades(
        engine: BacktestEngine,
        work_df: pd.DataFrame,
    ) -> pd.DataFrame:
        raw_positions = [
            *engine.cache.position_snapshots(),
            *engine.cache.positions_closed(),
        ]
        seen: set[tuple[str, int, int]] = set()
        closed_positions = []
        for pos in raw_positions:
            if not pos.is_closed or pos.ts_closed is None or float(pos.peak_qty) <= 0.0:
                continue
            key = (str(pos.id), int(pos.ts_opened), int(pos.ts_closed))
            if key not in seen:
                seen.add(key)
                closed_positions.append(pos)

        if not closed_positions:
            return pd.DataFrame(columns=_TRADE_COLS)

        quote_ts_ns = (
            pd.to_datetime(work_df["ts_utc"], utc=True)
            .dt.as_unit("ns")
            .astype("int64")
            .to_numpy()
            - 1_000_000
        )
        half_spread = np.maximum(
            0.0,
            (work_df["ask"].to_numpy(dtype="float64") - work_df["bid"].to_numpy(dtype="float64"))
            * 0.5,
        )

        def _half_spread_at(ts_ns: int) -> float:
            idx = int(np.searchsorted(quote_ts_ns, ts_ns, side="right")) - 1
            idx = max(0, min(len(half_spread) - 1, idx))
            return float(half_spread[idx])

        rows: list[dict[str, Any]] = []
        for pos in closed_positions:
            qty = float(pos.peak_qty)
            spread_cost = (
                _half_spread_at(int(pos.ts_opened)) + _half_spread_at(int(pos.ts_closed))
            ) * qty
            comm_cost = sum(float(m) for m in pos.commissions())
            net_pnl = float(pos.realized_pnl)
            gross_pnl = net_pnl + spread_cost + comm_cost
            rows.append(
                {
                    "exit_ts": datetime.fromtimestamp(
                        int(pos.ts_closed) / 1_000_000_000, tz=timezone.utc
                    ),
                    "gross_pnl": gross_pnl,
                    "spread_cost": spread_cost,
                    "commission_cost": comm_cost,
                }
            )
        return pd.DataFrame(rows, columns=_TRADE_COLS).sort_values(
            "exit_ts", kind="mergesort"
        ).reset_index(drop=True)
