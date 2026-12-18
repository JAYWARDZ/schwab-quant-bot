"""Unified Cross-Asset Portfolio Risk Aggregator & Durable Global Kill Switch.

Governs all four regulated traditional-market tracks atomically:
1. Equities & ETFs (notional + T+1/1.0x equity ceiling)
2. Listed Options (100% cash-secured collateral + net delta shares + vanna shock cap)
3. CME Micro Futures (strict >= 2.5x maintenance margin cash buffer — zero forced liquidations)
4. Regulated Macro Contracts / Kalshi (100% max-loss collateral + per-event concentration cap)

One global daily max-loss circuit breaker and one durable kill-switch file halt ALL tracks
simultaneously when tripped.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TrackBucket = Literal["equities_etf", "options", "cme_futures", "kalshi_macro"]


@dataclass(frozen=True)
class PortfolioRiskLimits:
    """Global safety envelope across every active regulated trading track."""

    max_daily_loss_pct: float = 0.02            # -2.0% aggregate NAV circuit breaker
    max_total_leverage: float = 1.0             # Strict <= 1.0x total cash/collateral discipline
    min_futures_margin_buffer_mult: float = 2.5 # Require >= 2.5x CME maintenance margin in cash
    max_options_net_abs_vanna: float = 250.0    # Portfolio vanna shock ceiling for Wheel safety
    max_kalshi_event_concentration_pct: float = 0.05  # Max 5% of NAV in any single macro event
    max_kalshi_total_pct: float | None = None   # Default 10% of NAV across all binary macro contracts

    def __post_init__(self) -> None:
        if self.max_kalshi_total_pct is None:
            # Default total cap is 10%, preserving backward compatibility when legacy callers
            # explicitly pass only max_kalshi_event_concentration_pct in (0.10, 0.25].
            resolved_total = (
                float(self.max_kalshi_event_concentration_pct)
                if isinstance(self.max_kalshi_event_concentration_pct, (int, float))
                and not isinstance(self.max_kalshi_event_concentration_pct, bool)
                and math.isfinite(self.max_kalshi_event_concentration_pct)
                and 0.10 < float(self.max_kalshi_event_concentration_pct) <= 0.25
                else 0.10
            )
            object.__setattr__(self, "max_kalshi_total_pct", resolved_total)

        for field_name in (
            "max_daily_loss_pct",
            "max_total_leverage",
            "min_futures_margin_buffer_mult",
            "max_options_net_abs_vanna",
            "max_kalshi_event_concentration_pct",
            "max_kalshi_total_pct",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{field_name} must be a finite number (got {val!r})")

        if not (0.0 < float(self.max_daily_loss_pct) <= 0.05):
            raise ValueError(
                f"max_daily_loss_pct must be in (0.0, 0.05] (got {self.max_daily_loss_pct})"
            )
        if not (0.0 < float(self.max_total_leverage) <= 1.0):
            raise ValueError(
                f"max_total_leverage must be in (0.0, 1.0] (got {self.max_total_leverage})"
            )
        if float(self.min_futures_margin_buffer_mult) < 2.0:
            raise ValueError(
                f"min_futures_margin_buffer_mult must be >= 2.0 (got {self.min_futures_margin_buffer_mult})"
            )
        if float(self.max_options_net_abs_vanna) < 0.0:
            raise ValueError(
                f"max_options_net_abs_vanna must be >= 0.0 (got {self.max_options_net_abs_vanna})"
            )
        total_pct = float(self.max_kalshi_total_pct)  # type: ignore[arg-type]
        event_pct = float(self.max_kalshi_event_concentration_pct)
        if not (0.0 < total_pct <= 0.25):
            raise ValueError(f"max_kalshi_total_pct must be in (0.0, 0.25] (got {total_pct})")
        if not (0.0 < event_pct <= total_pct):
            raise ValueError(
                f"max_kalshi_event_concentration_pct ({event_pct}) must be in (0.0, max_kalshi_total_pct={total_pct}]"
            )


@dataclass(frozen=True)
class TrackRiskSnapshot:
    """Point-in-time risk exposure reported by an individual strategy track."""

    bucket: TrackBucket
    daily_pnl_usd: float = 0.0
    gross_notional_usd: float = 0.0
    reserved_collateral_usd: float = 0.0
    futures_maintenance_margin_usd: float = 0.0
    futures_allocated_cash_usd: float = 0.0
    options_net_delta_shares: float = 0.0
    options_net_vanna: float = 0.0
    kalshi_max_single_event_usd: float = 0.0


@dataclass(frozen=True)
class PortfolioRiskDecision:
    """Atomic allow/halt verdict across all regulated tracks."""

    allowed: bool
    kill_switch_tripped: bool
    aggregate_daily_pnl_usd: float
    aggregate_daily_loss_pct: float
    total_reserved_collateral_usd: float
    total_gross_notional_usd: float
    reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GlobalKillSwitch:
    """Durable file-backed kill switch shared across all tracks and cron runners."""

    def __init__(self, flag_path: str | Path) -> None:
        self.flag_path = Path(flag_path)

    def is_tripped(self) -> bool:
        if not self.flag_path.exists():
            return False
        try:
            data = json.loads(self.flag_path.read_text(encoding="utf-8"))
        except Exception:
            # Fail closed on unreadable or corrupt kill-switch state
            return True
        if not isinstance(data, dict):
            return True
        if data.get("active") is True or data.get("tripped") is True:
            return True
        if (
            ("active" in data or "tripped" in data)
            and data.get("active", False) is False
            and data.get("tripped", False) is False
        ):
            return False
        # Existing kill-switch file with ambiguous/missing flags fails closed
        return True

    def read_state(self) -> dict[str, Any] | None:
        if not self.flag_path.exists():
            return None
        try:
            data = json.loads(self.flag_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {
                    "active": True,
                    "tripped": True,
                    "reason": "corrupt_kill_switch_file_fail_closed",
                }
            if "active" not in data and "tripped" not in data:
                return {
                    **data,
                    "active": True,
                    "tripped": True,
                    "reason": data.get("reason") or "ambiguous_kill_switch_file_fail_closed",
                }
            return data
        except Exception:
            return {
                "active": True,
                "tripped": True,
                "reason": "corrupt_kill_switch_file_fail_closed",
            }

    def trip(self, reason: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        self.flag_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "active": True,
            "tripped": True,
            "reason": reason,
            "ts_utc": now_iso,
            "triggered_at": now_iso,
            "details": details or {},
        }
        serialized = json.dumps(payload, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.flag_path.parent,
                prefix=f".{self.flag_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.flag_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return payload

    def reset(self) -> None:
        if self.flag_path.exists():
            self.flag_path.unlink()


class CrossAssetRiskAggregator:
    """Evaluates unified portfolio risk across Equities/ETFs, Options, CME Futures, and Kalshi."""

    def __init__(
        self,
        start_of_day_nav_usd: float,
        kill_switch: GlobalKillSwitch,
        limits: PortfolioRiskLimits | None = None,
    ) -> None:
        if not math.isfinite(start_of_day_nav_usd) or start_of_day_nav_usd <= 0.0:
            raise ValueError("start_of_day_nav_usd must be finite and positive")
        self.start_of_day_nav_usd = float(start_of_day_nav_usd)
        self.kill_switch = kill_switch
        self.limits = limits or PortfolioRiskLimits()
        self._snapshots: dict[TrackBucket, TrackRiskSnapshot] = {}

    def update_track(self, snapshot: TrackRiskSnapshot) -> None:
        """Record the latest risk snapshot for a regulated track."""
        self._snapshots[snapshot.bucket] = snapshot

    def evaluate(
        self,
        proposed: TrackRiskSnapshot | None = None,
        *,
        auto_trip_on_daily_loss: bool = True,
    ) -> PortfolioRiskDecision:
        """Evaluate aggregate portfolio safety across all active tracks + optional proposed order."""
        reasons: list[str] = []

        if self.kill_switch.is_tripped():
            state = self.kill_switch.read_state() or {}
            reasons.append(f"global_kill_switch_active:{state.get('reason', 'unknown')}")

        snaps = dict(self._snapshots)
        if proposed is not None:
            prev = snaps.get(proposed.bucket)
            if prev is None:
                snaps[proposed.bucket] = proposed
            else:
                snaps[proposed.bucket] = TrackRiskSnapshot(
                    bucket=proposed.bucket,
                    daily_pnl_usd=prev.daily_pnl_usd + proposed.daily_pnl_usd,
                    gross_notional_usd=prev.gross_notional_usd + proposed.gross_notional_usd,
                    reserved_collateral_usd=prev.reserved_collateral_usd + proposed.reserved_collateral_usd,
                    futures_maintenance_margin_usd=prev.futures_maintenance_margin_usd
                    + proposed.futures_maintenance_margin_usd,
                    futures_allocated_cash_usd=max(
                        prev.futures_allocated_cash_usd, proposed.futures_allocated_cash_usd
                    ),
                    options_net_delta_shares=prev.options_net_delta_shares + proposed.options_net_delta_shares,
                    options_net_vanna=prev.options_net_vanna + proposed.options_net_vanna,
                    kalshi_max_single_event_usd=max(
                        prev.kalshi_max_single_event_usd, proposed.kalshi_max_single_event_usd
                    ),
                )

        # Fail closed on any non-finite input
        for s in snaps.values():
            vals = (
                s.daily_pnl_usd,
                s.gross_notional_usd,
                s.reserved_collateral_usd,
                s.futures_maintenance_margin_usd,
                s.futures_allocated_cash_usd,
                s.options_net_delta_shares,
                s.options_net_vanna,
                s.kalshi_max_single_event_usd,
            )
            if not all(math.isfinite(v) for v in vals):
                reasons.append(f"non_finite_risk_metric:{s.bucket}")

        agg_pnl = sum(s.daily_pnl_usd for s in snaps.values() if math.isfinite(s.daily_pnl_usd))
        agg_loss_pct = max(0.0, -agg_pnl / self.start_of_day_nav_usd)
        total_collateral = sum(
            max(0.0, s.reserved_collateral_usd) for s in snaps.values() if math.isfinite(s.reserved_collateral_usd)
        )
        total_notional = sum(
            max(0.0, s.gross_notional_usd) for s in snaps.values() if math.isfinite(s.gross_notional_usd)
        )

        # 1. Global daily max-loss circuit breaker
        if agg_loss_pct >= self.limits.max_daily_loss_pct:
            reasons.append(
                f"global_daily_max_loss_breached ({agg_loss_pct:.2%} >= {self.limits.max_daily_loss_pct:.2%})"
            )
            if auto_trip_on_daily_loss and not self.kill_switch.is_tripped():
                self.kill_switch.trip(
                    "global_daily_max_loss_breached",
                    {"agg_pnl_usd": agg_pnl, "agg_loss_pct": agg_loss_pct},
                )

        # 2. Aggregate collateral / leverage discipline (<= 1.0x NAV)
        max_allowed_collateral = self.start_of_day_nav_usd * self.limits.max_total_leverage
        if total_collateral > max_allowed_collateral + 1e-6:
            reasons.append(
                f"aggregate_collateral_exceeds_nav ({total_collateral:.2f} > {max_allowed_collateral:.2f})"
            )

        # 3. CME Micro Futures maintenance margin buffer (>= 2.5x)
        fut = snaps.get("cme_futures")
        if fut is not None and fut.futures_maintenance_margin_usd > 0.0:
            required_cash = fut.futures_maintenance_margin_usd * self.limits.min_futures_margin_buffer_mult
            if fut.futures_allocated_cash_usd + 1e-6 < required_cash:
                reasons.append(
                    f"futures_margin_buffer_too_low ({fut.futures_allocated_cash_usd:.2f} < {required_cash:.2f})"
                )

        # 4. Options Wheel Vanna crash-sensitivity ceiling
        opt = snaps.get("options")
        if opt is not None and self.limits.max_options_net_abs_vanna > 0.0:
            if abs(opt.options_net_vanna) > self.limits.max_options_net_abs_vanna:
                reasons.append(
                    f"options_vanna_limit_exceeded ({abs(opt.options_net_vanna):.2f} > {self.limits.max_options_net_abs_vanna:.2f})"
                )

        # 5. Kalshi macro concentration & total allocation caps
        kal = snaps.get("kalshi_macro")
        if kal is not None:
            max_event_usd = self.start_of_day_nav_usd * self.limits.max_kalshi_event_concentration_pct
            if kal.kalshi_max_single_event_usd > max_event_usd + 1e-6:
                reasons.append(
                    f"kalshi_event_concentration_exceeded ({kal.kalshi_max_single_event_usd:.2f} > {max_event_usd:.2f})"
                )
            max_kal_usd = self.start_of_day_nav_usd * self.limits.max_kalshi_total_pct
            if kal.reserved_collateral_usd > max_kal_usd + 1e-6:
                reasons.append(
                    f"kalshi_total_cap_exceeded ({kal.reserved_collateral_usd:.2f} > {max_kal_usd:.2f})"
                )

        return PortfolioRiskDecision(
            allowed=len(reasons) == 0,
            kill_switch_tripped=self.kill_switch.is_tripped(),
            aggregate_daily_pnl_usd=agg_pnl,
            aggregate_daily_loss_pct=agg_loss_pct,
            total_reserved_collateral_usd=total_collateral,
            total_gross_notional_usd=total_notional,
            reasons=tuple(reasons),
        )
