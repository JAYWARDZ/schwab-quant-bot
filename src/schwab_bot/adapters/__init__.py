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
from schwab_bot.adapters.schwab_adapter import (
    SchwabClientProtocol,
    SchwabLiveAdapter,
    SchwabPyClientBridge,
    SchwabRateLimitError,
    SchwabTokenStatus,
    TokenBucketLimiter,
    authorize_schwab_manual_from_env,
    create_schwab_client_from_env,
    inspect_schwab_token,
    verify_schwab_readonly,
)

__all__ = [
    "CompletedPaperTrade",
    "DmaAdapterProtocol",
    "GraduationReport",
    "LatencyRecord",
    "PaperFill",
    "PaperOrder",
    "PaperPosition",
    "SchwabClientProtocol",
    "SchwabLiveAdapter",
    "SchwabPyClientBridge",
    "SchwabRateLimitError",
    "SchwabTokenStatus",
    "SimulatedPaperAdapter",
    "TokenBucketLimiter",
    "authorize_schwab_manual_from_env",
    "create_schwab_client_from_env",
    "evaluate_paper_graduation",
    "inspect_schwab_token",
    "verify_schwab_readonly",
]
