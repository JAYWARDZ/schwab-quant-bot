"""Track B: Kalshi L2 binary order-book engine, passive MM, cross-bracket arb scanner, and WS parser."""

from schwab_bot.kalshi.engine import (
    KALSHI_MAKER_FEE_RATE_BPS,
    KALSHI_TAKER_FEE_RATE_BPS,
    BracketArbOpportunity,
    ContractSide,
    KalshiL2Book,
    KalshiPaperSimSummary,
    MmQuoteAction,
    PassiveMarketMaker,
    PassiveMmConfig,
    kalshi_fee_ticks,
    run_kalshi_paper_sim,
    scan_exhaustive_bracket_arb,
)
from schwab_bot.kalshi.scanner import (
    DEFAULT_KALSHI_DEMO_BASE_URL,
    DEFAULT_KALSHI_PUBLIC_BASE_URL,
    KalshiBracketEventScan,
    KalshiMmCandidate,
    KalshiPublicScanner,
    KalshiScanReport,
    evaluate_bracket_event_exact_fees,
    parse_rest_orderbook,
)
from schwab_bot.kalshi.ws_client import (
    KalshiWsConfig,
    apply_kalshi_ws_message,
    parse_kalshi_price_to_ticks,
)

__all__ = [
    "BracketArbOpportunity",
    "ContractSide",
    "DEFAULT_KALSHI_DEMO_BASE_URL",
    "DEFAULT_KALSHI_PUBLIC_BASE_URL",
    "KALSHI_MAKER_FEE_RATE_BPS",
    "KALSHI_TAKER_FEE_RATE_BPS",
    "KalshiBracketEventScan",
    "KalshiL2Book",
    "KalshiMmCandidate",
    "KalshiPaperSimSummary",
    "KalshiPublicScanner",
    "KalshiScanReport",
    "KalshiWsConfig",
    "MmQuoteAction",
    "PassiveMarketMaker",
    "PassiveMmConfig",
    "apply_kalshi_ws_message",
    "evaluate_bracket_event_exact_fees",
    "kalshi_fee_ticks",
    "parse_kalshi_price_to_ticks",
    "parse_rest_orderbook",
    "run_kalshi_paper_sim",
    "scan_exhaustive_bracket_arb",
]
