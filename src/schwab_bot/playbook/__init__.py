"""10-Strategy Playbook & Concurrent Multi-Tier Arena (Stage 1 Backtest / Stage 2 Research)."""

from __future__ import annotations

from typing import Any

from schwab_bot.playbook.concurrent_arena import (
    build_standard_benchmarks,
    evaluate_strategy_curve,
    run_playbook_arena,
    simulate_concurrent_tier_portfolios,
)
from schwab_bot.playbook.models import (
    MissionVerdict,
    PlaybookStrategyMetrics,
    StrategyCurveResult,
    TaxRegime,
    load_cached_daily_bars,
    load_cached_scalar_series,
)

__all__ = [
    "MissionVerdict",
    "OptionsPlaybookConfig",
    "PlaybookStrategyMetrics",
    "PreDmaPlaybookConfig",
    "QuantPlaybookConfig",
    "StrategyCurveResult",
    "TaxRegime",
    "build_standard_benchmarks",
    "evaluate_strategy_curve",
    "load_cached_daily_bars",
    "load_cached_scalar_series",
    "run_all_options_playbooks",
    "run_all_predma_playbooks",
    "run_all_quant_playbooks",
    "run_playbook_arena",
    "simulate_concurrent_tier_portfolios",
]


def __getattr__(name: str) -> Any:
    if name in {"OptionsPlaybookConfig", "run_all_options_playbooks"}:
        from schwab_bot.playbook import options_strategies

        return getattr(options_strategies, name)
    if name in {"QuantPlaybookConfig", "run_all_quant_playbooks"}:
        from schwab_bot.playbook import quant_strategies

        return getattr(quant_strategies, name)
    if name in {"PreDmaPlaybookConfig", "run_all_predma_playbooks"}:
        from schwab_bot.playbook import predma_strategies

        return getattr(predma_strategies, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
