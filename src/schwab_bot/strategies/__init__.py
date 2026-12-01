"""Shared NautilusTrader strategy base and 4 long-only explainable strategies."""

from schwab_bot.strategies.base import (
    BaseExplainableStrategy,
    ExplainableStrategyConfig,
    SignalDecision,
    StrategyLatencyEvent,
    StrategyMeta,
)
from schwab_bot.strategies.micro_momentum import MicroMomentumStrategy
from schwab_bot.strategies.orb_breakout import OrbBreakoutStrategy
from schwab_bot.strategies.rsi_bb_reversion import RsiBbReversionStrategy
from schwab_bot.strategies.vwap_pullback import VwapPullbackStrategy

STRATEGY_REGISTRY: dict[str, type[BaseExplainableStrategy]] = {
    "vwap_pullback": VwapPullbackStrategy,
    "orb_breakout": OrbBreakoutStrategy,
    "rsi_bb_reversion": RsiBbReversionStrategy,
    "micro_momentum": MicroMomentumStrategy,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "BaseExplainableStrategy",
    "ExplainableStrategyConfig",
    "MicroMomentumStrategy",
    "OrbBreakoutStrategy",
    "RsiBbReversionStrategy",
    "SignalDecision",
    "StrategyLatencyEvent",
    "StrategyMeta",
    "VwapPullbackStrategy",
]
