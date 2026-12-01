"""Execution adapter contracts, Stage 2 paper simulator, and Stage 3 broker adapters."""

from schwab_bot.adapters.dma_contract import DmaAdapterProtocol, LatencyRecord
from schwab_bot.adapters.paper_adapter import (
    CompletedPaperTrade,
    GraduationReport,
    PaperFill,
    PaperOrder,
    PaperPosition,
    SimulatedPaperAdapter,
    evaluate_paper_graduation,
)

__all__ = [
    "CompletedPaperTrade",
    "DmaAdapterProtocol",
    "GraduationReport",
    "LatencyRecord",
    "PaperFill",
    "PaperOrder",
    "PaperPosition",
    "SimulatedPaperAdapter",
    "evaluate_paper_graduation",
]
