"""Auto-tier execution symbol mapping for small (<$15k) vs heavyweight (>=$15k) ETF accounts.

Design Principle (Mission Gate Aligned):
- Signals and 19-year historical benchmarks stay anchored to the primary heavyweight ETFs
  (`SPY`, `QQQ`, `GLD`, `IWM`, `SMH`).
- While account equity is below `$15,000`, executing $200-$350 slots in $340-$690 ETFs
  truncates whole-share orders to 0 shares (100% missed signal). Routing execution through
  ultra-liquid $30-$85 institutional twins (`SPYM`, `SCHG`, `IAU`, `SCHA`, `SOXQ`) keeps
  $0 Schwab commissions, lowers annual expense ratios, and eliminates truncation waste.
- Once account equity reaches `>= $15,000`, execution automatically graduates back to the
  heavyweight primary ETFs with zero configuration changes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

SMALL_ACCOUNT_TIER_THRESHOLD_USD: float = 15_000.0
SMALL_ACCOUNT_GRADUATE_UP_USD: float = 16_500.0
SMALL_ACCOUNT_STEP_DOWN_USD: float = 13_500.0

# Signal benchmark ETF -> liquid, lower-ER institutional twin ($30-$85/share)
SMALL_ACCOUNT_ETF_TWINS: dict[str, str] = {
    "SPY": "SPYM",  # State Street SPDR Portfolio S&P 500 (0.02% ER vs SPY 0.0945%, ~$82)
    "QQQ": "SCHG",  # Schwab U.S. Large-Cap Growth (0.04% ER vs QQQ 0.20%, ~$31)
    "GLD": "IAU",   # iShares Gold Trust (0.25% ER vs GLD 0.40%, ~$69)
    "IWM": "SCHA",  # Schwab U.S. Small-Cap (0.04% ER vs IWM 0.19%, ~$31)
    "SMH": "SOXQ",  # Invesco PHLX Semiconductor (0.19% ER vs SMH 0.35%, ~$74)
}


def is_small_account_tier(
    equity_usd: float,
    *,
    threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    enabled: bool = True,
) -> bool:
    """Return True when the account should route through low-price institutional ETF twins."""
    return bool(enabled) and float(equity_usd) < float(threshold_usd)


def resolve_tier_with_hysteresis(
    equity_usd: float,
    current_is_small: bool | None = None,
    graduate_up_usd: float = SMALL_ACCOUNT_GRADUATE_UP_USD,
    step_down_usd: float = SMALL_ACCOUNT_STEP_DOWN_USD,
    *,
    threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    enabled: bool = True,
) -> bool:
    """Resolve small-account tier using a hysteresis band to prevent 100% churn across $15k.

    - When ``enabled`` is False: always returns False (institutional primary tier).
    - When ``current_is_small`` is None (cold start): uses ``equity_usd < threshold_usd``.
    - When currently small (``True``): stays small until ``equity_usd >= graduate_up_usd`` ($16.5k).
    - When currently primary (``False``): stays primary until ``equity_usd < step_down_usd`` ($13.5k).
    """
    if not enabled:
        return False
    if float(step_down_usd) > float(graduate_up_usd):
        raise ValueError("step_down_usd must be <= graduate_up_usd")
    eq = float(equity_usd)
    if current_is_small is None:
        return eq < float(threshold_usd)
    if current_is_small:
        return eq < float(graduate_up_usd)
    return eq < float(step_down_usd)


def describe_execution_tier(
    equity_usd: float,
    *,
    threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    enabled: bool = True,
) -> str:
    """Return a concise human-readable label for the active execution tier."""
    if is_small_account_tier(equity_usd, threshold_usd=threshold_usd, enabled=enabled):
        return f"SMALL_ACCOUNT_TWINS(<${threshold_usd:,.0f})"
    return f"INSTITUTIONAL_PRIMARY(>=${threshold_usd:,.0f})"


def resolve_execution_symbol(
    signal_symbol: str,
    equity_usd: float,
    *,
    available_prices: Mapping[str, float] | None = None,
    threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    enabled: bool = True,
    current_is_small: bool | None = None,
    graduate_up_usd: float = SMALL_ACCOUNT_GRADUATE_UP_USD,
    step_down_usd: float = SMALL_ACCOUNT_STEP_DOWN_USD,
) -> str:
    """Resolve the execution ticker for `signal_symbol` based on current account equity.

    Only maps to the small-account twin when `available_prices` is None or contains a
    strictly positive price for the twin (safe fallback to `signal_symbol` otherwise).
    When ``current_is_small`` is provided, applies the hysteresis band to avoid churn.
    """
    sym = signal_symbol.strip().upper()
    use_small = (
        is_small_account_tier(equity_usd, threshold_usd=threshold_usd, enabled=enabled)
        if current_is_small is None
        else resolve_tier_with_hysteresis(
            equity_usd,
            current_is_small,
            graduate_up_usd=graduate_up_usd,
            step_down_usd=step_down_usd,
            threshold_usd=threshold_usd,
            enabled=enabled,
        )
    )
    if not use_small:
        return sym
    twin = SMALL_ACCOUNT_ETF_TWINS.get(sym)
    if not twin:
        return sym
    if available_prices is not None and float(available_prices.get(twin, 0.0) or 0.0) <= 0.0:
        return sym
    return twin


def map_target_weights_to_execution_tier(
    target_weights: Mapping[str, float],
    equity_usd: float,
    *,
    available_prices: Mapping[str, float] | None = None,
    threshold_usd: float = SMALL_ACCOUNT_TIER_THRESHOLD_USD,
    enabled: bool = True,
    current_is_small: bool | None = None,
    graduate_up_usd: float = SMALL_ACCOUNT_GRADUATE_UP_USD,
    step_down_usd: float = SMALL_ACCOUNT_STEP_DOWN_USD,
) -> dict[str, float]:
    """Remap signal-universe target weights into the active execution tier (preserving <=1.0x)."""
    mapped: dict[str, float] = {}
    for raw_sym, w in target_weights.items():
        if w <= 0.0:
            continue
        exec_sym = resolve_execution_symbol(
            raw_sym,
            equity_usd,
            available_prices=available_prices,
            threshold_usd=threshold_usd,
            enabled=enabled,
            current_is_small=current_is_small,
            graduate_up_usd=graduate_up_usd,
            step_down_usd=step_down_usd,
        )
        mapped[exec_sym] = round(mapped.get(exec_sym, 0.0) + float(w), 6)
    tot = sum(mapped.values())
    if tot > 1.0 + 1e-9:
        mapped = {s: round(v / tot, 6) for s, v in mapped.items()}
    return dict(sorted(mapped.items()))


def execution_twin_symbols_for(signal_symbols: Iterable[str]) -> tuple[str, ...]:
    """Return sorted unique small-account twin symbols corresponding to `signal_symbols`."""
    twins = {
        SMALL_ACCOUNT_ETF_TWINS[s.strip().upper()]
        for s in signal_symbols
        if s.strip().upper() in SMALL_ACCOUNT_ETF_TWINS
    }
    return tuple(sorted(twins))
