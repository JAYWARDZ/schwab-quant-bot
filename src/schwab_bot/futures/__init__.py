"""Track C: CME Micro Futures (MES / MNQ) Stage 1 intraday backtest lab & strict risk guardrails."""

from schwab_bot.futures.engine import (
    CME_MICRO_SPECS,
    FuturesBacktestReport,
    FuturesBar,
    FuturesContractSpec,
    FuturesRiskConfig,
    FuturesTradeRecord,
    fetch_yahoo_futures_bars,
    load_or_fetch_futures_bars,
    run_futures_backtest,
    run_futures_strategy_suite,
)

from schwab_bot.futures.paper_runner import (
    DEFAULT_TRACK_C_STRATEGIES,
    DEFAULT_TRACK_C_SYMBOLS,
    FuturesPaperHaltedError,
    FuturesPaperStepResult,
    run_futures_paper_step,
)

__all__ = [
    "CME_MICRO_SPECS",
    "DEFAULT_TRACK_C_STRATEGIES",
    "DEFAULT_TRACK_C_SYMBOLS",
    "FuturesBacktestReport",
    "FuturesBar",
    "FuturesContractSpec",
    "FuturesPaperHaltedError",
    "FuturesPaperStepResult",
    "FuturesRiskConfig",
    "FuturesTradeRecord",
    "fetch_yahoo_futures_bars",
    "load_or_fetch_futures_bars",
    "run_futures_backtest",
    "run_futures_paper_step",
    "run_futures_strategy_suite",
]
