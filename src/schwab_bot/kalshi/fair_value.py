"""Black-Scholes digital-option fair-value quoter & live Coinbase->Kalshi shadow simulator.

1:1 Python twin of `rust/schwab_core/src/kalshi.rs` (`black_scholes_digital_prob`,
`black_scholes_digital_fair_ticks`, `implied_vol_digital`, and `FairValueMarketMaker`).
Streams real-time public underlying spot prices (Coinbase Exchange `BTC-USD` / `ETH-USD` /
`SOL-USD`, zero API key) to price Kalshi financial/crypto brackets continuously via N(d2),
calibrate implied volatility with an EWMA anchor, and quote passively around live fair value.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS
from schwab_bot.kalshi.engine import (
    KALSHI_MAKER_FEE_RATE_BPS,
    MAX_CONTRACT_TICKS,
    MIN_CONTRACT_TICKS,
    KalshiL2Book,
    MmQuoteAction,
    kalshi_fee_ticks,
)
from schwab_bot.kalshi.scanner import DEFAULT_KALSHI_PUBLIC_BASE_URL, parse_rest_orderbook
from schwab_bot.kalshi.shadow_sim import (
    KalshiPublicTrade,
    ShadowMmSimulator,
    extract_market_expiry_ms,
    parse_public_trade,
)

SECONDS_PER_YEAR: float = 31_557_600.0
DEFAULT_COINBASE_BASE_URL = "https://api.exchange.coinbase.com"


@dataclass(frozen=True)
class StrikeSpec:
    """Kalshi digital-option strike definition parsed from `/markets` metadata."""

    kind: Literal["greater", "less", "between"]
    floor_strike: float | None = None
    cap_strike: float | None = None

    @classmethod
    def from_kalshi_market(cls, market: Mapping[str, Any]) -> StrikeSpec | None:
        st = str(market.get("strike_type") or "").strip().lower()
        raw_lo = market.get("floor_strike")
        raw_hi = market.get("cap_strike")
        lo = float(raw_lo) if raw_lo is not None else None
        hi = float(raw_hi) if raw_hi is not None else None

        if st in ("greater", "greater_or_equal") and lo is not None and lo > 0:
            return cls(kind="greater", floor_strike=lo)
        if st in ("less", "less_or_equal") and hi is not None and hi > 0:
            return cls(kind="less", cap_strike=hi)
        if st == "between" and lo is not None and hi is not None and 0 < lo < hi:
            return cls(kind="between", floor_strike=lo, cap_strike=hi)
        return None


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) matching Rust `norm_cdf` to < 1.5e-7."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _digital_above_prob(spot: float, strike: float, sigma: float, t_years: float, rate: float) -> float:
    if spot <= 0.0 or strike <= 0.0:
        return 0.0
    if t_years <= 0.0 or sigma <= 0.0:
        return 1.0 if spot >= strike else 0.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    if vol_sqrt_t <= 1e-12:
        return 1.0 if spot >= strike else 0.0
    d2 = (math.log(spot / strike) + (rate - 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    return max(0.0, min(1.0, norm_cdf(d2)))


def black_scholes_digital_prob(
    spot: float,
    strike: StrikeSpec,
    sigma: float,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> float:
    """Black-Scholes cash-or-nothing digital option probability N(d2) (1:1 with Rust)."""
    t_years = max(0.0, float(seconds_to_expiry) / SECONDS_PER_YEAR)
    if strike.kind == "greater" and strike.floor_strike is not None:
        return _digital_above_prob(spot, strike.floor_strike, sigma, t_years, rate)
    if strike.kind == "less" and strike.cap_strike is not None:
        return max(0.0, min(1.0, 1.0 - _digital_above_prob(spot, strike.cap_strike, sigma, t_years, rate)))
    if strike.kind == "between" and strike.floor_strike is not None and strike.cap_strike is not None:
        if strike.cap_strike <= strike.floor_strike:
            return 0.0
        p_lo = _digital_above_prob(spot, strike.floor_strike, sigma, t_years, rate)
        p_hi = _digital_above_prob(spot, strike.cap_strike, sigma, t_years, rate)
        return max(0.0, min(1.0, p_lo - p_hi))
    return 0.0


def black_scholes_digital_fair_ticks(
    spot: float,
    strike: StrikeSpec,
    sigma: float,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> int:
    """Black-Scholes digital fair value snapped to 10,000-tick grid (1:1 with Rust)."""
    prob = black_scholes_digital_prob(spot, strike, sigma, seconds_to_expiry, rate)
    raw = int(round(prob * DOLLAR_TICKS))
    return max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, raw))


def implied_vol_digital(
    market_prob: float,
    spot: float,
    strike: StrikeSpec,
    seconds_to_expiry: float,
    rate: float = 0.0,
) -> float | None:
    """Invert single-strike digital market probability to annualized implied vol via bisection."""
    if not (0.02 <= market_prob <= 0.98) or spot <= 0.0 or seconds_to_expiry <= 1.0:
        return None
    if strike.kind == "greater" and strike.floor_strike is not None:
        k = strike.floor_strike
    elif strike.kind == "less" and strike.cap_strike is not None:
        k = strike.cap_strike
    else:
        return None
    if abs(math.log(spot / k)) < 1e-4:
        return None

    lo, hi = 0.05, 3.00
    f_lo = black_scholes_digital_prob(spot, strike, lo, seconds_to_expiry, rate) - market_prob
    f_hi = black_scholes_digital_prob(spot, strike, hi, seconds_to_expiry, rate) - market_prob
    if f_lo * f_hi > 0.0:
        return None
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        f_mid = black_scholes_digital_prob(spot, strike, mid, seconds_to_expiry, rate) - market_prob
        if abs(f_mid) < 1e-6:
            return mid
        if f_lo * f_mid <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


class EwmaImpliedVolAnchor:
    """Slowly adapts annualized sigma to live Kalshi market mid while tracking fast spot moves."""

    def __init__(
        self,
        initial_sigma: float = 0.55,
        *,
        alpha: float = 0.08,
        min_sigma: float = 0.15,
        max_sigma: float = 2.25,
    ) -> None:
        self.sigma = float(initial_sigma)
        self.alpha = float(alpha)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.updates = 0

    def update(
        self,
        *,
        market_mid_ticks: int,
        spot: float,
        strike: StrikeSpec,
        seconds_to_expiry: float,
        rate: float = 0.0,
    ) -> float:
        iv = implied_vol_digital(
            market_prob=market_mid_ticks / DOLLAR_TICKS,
            spot=spot,
            strike=strike,
            seconds_to_expiry=seconds_to_expiry,
            rate=rate,
        )
        if iv is not None:
            clamped = max(self.min_sigma, min(self.max_sigma, iv))
            if self.updates == 0:
                self.sigma = clamped
            else:
                self.sigma = (1.0 - self.alpha) * self.sigma + self.alpha * clamped
            self.updates += 1
        return self.sigma


@dataclass(frozen=True)
class FairValueMmConfig:
    """1:1 Python twin of Rust `FairValueMmConfig`."""

    half_edge_ticks: int = 150
    tick_step: int = 100
    quote_size: int = 2
    max_abs_inventory: int = 6
    skew_ticks_per_contract: int = 50
    max_fv_divergence_ticks: int = 1500


class FairValueMarketMaker:
    """1:1 Python twin of Rust `FairValueMarketMaker` centered on Black-Scholes fair value."""

    def __init__(self, config: FairValueMmConfig | None = None) -> None:
        self.config = config or FairValueMmConfig()

    def quote_around_fair_value(
        self,
        book: KalshiL2Book,
        fair_value_ticks: int,
        net_yes_inventory: int,
    ) -> MmQuoteAction:
        best_bid_pair = book.best_yes_bid()
        best_ask_pair = book.best_yes_ask()
        if best_bid_pair is None or best_ask_pair is None:
            return MmQuoteAction(action="CANCEL_ALL", reason="incomplete_two_sided_book")
        best_bid, _ = best_bid_pair
        best_ask, _ = best_ask_pair
        if best_ask <= best_bid:
            return MmQuoteAction(action="CANCEL_ALL", reason="crossed_or_locked_book")

        book_mid = (best_bid + best_ask) // 2
        if abs(fair_value_ticks - book_mid) > self.config.max_fv_divergence_ticks:
            return MmQuoteAction(
                action="CANCEL_ALL",
                reason=f"fv_divergence_guard (fv={fair_value_ticks} vs mid={book_mid})",
            )

        step = max(1, self.config.tick_step)
        skew = net_yes_inventory * self.config.skew_ticks_per_contract
        reservation = fair_value_ticks - skew

        target_yes_bid = min(best_ask - step, reservation - self.config.half_edge_ticks)
        snapped_yes_bid = max(
            MIN_CONTRACT_TICKS,
            min(max(MIN_CONTRACT_TICKS, best_ask - step), (target_yes_bid // step) * step),
        )

        target_yes_ask = max(best_bid + step, reservation + self.config.half_edge_ticks)
        snapped_yes_ask = min(
            MAX_CONTRACT_TICKS,
            max(
                min(MAX_CONTRACT_TICKS, best_bid + step),
                ((target_yes_ask + step - 1) // step) * step,
            ),
        )

        no_bid_ticks = max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, DOLLAR_TICKS - snapped_yes_ask))

        can_buy_yes = (
            net_yes_inventory < self.config.max_abs_inventory
            and snapped_yes_bid < best_ask
            and snapped_yes_bid < fair_value_ticks
        )
        can_buy_no = (
            net_yes_inventory > -self.config.max_abs_inventory
            and (DOLLAR_TICKS - no_bid_ticks) > best_bid
            and (DOLLAR_TICKS - no_bid_ticks) > fair_value_ticks
            and (snapped_yes_bid + no_bid_ticks) < DOLLAR_TICKS
        )
        if not can_buy_yes and not can_buy_no:
            return MmQuoteAction(action="CANCEL_ALL", reason="fv_edge_or_inventory_guard")

        return MmQuoteAction(
            action="QUOTE",
            yes_bid_ticks=snapped_yes_bid if can_buy_yes else None,
            yes_qty=self.config.quote_size if can_buy_yes else 0,
            no_bid_ticks=no_bid_ticks if can_buy_no else None,
            no_qty=self.config.quote_size if can_buy_no else 0,
        )


@dataclass(frozen=True)
class KalshiFairValueBracket:
    """Resolved Kalshi crypto/financial bracket ready for Black-Scholes quoting."""

    ticker: str
    series_ticker: str
    spot_product: str
    strike: StrikeSpec
    expiry_ms: int
    tick_step: int = 100


@dataclass(frozen=True)
class KalshiFvShadowConfig:
    """Configuration for live Coinbase-spot + Kalshi Black-Scholes shadow simulation."""

    series: tuple[str, ...] = ("KXBTCD", "KXBTC15M")
    spot_product: str = "BTC-USD"
    initial_sigma: float = 0.55
    half_edge_ticks: int = 100
    quote_size: int = 2
    max_abs_inventory: int = 6
    skew_ticks_per_contract: int = 50
    quote_latency_ms: int = 100
    min_seconds_to_expiry: int = 180
    max_tickers: int = 3
    duration_sec: float = 120.0
    poll_interval_sec: float = 1.0


@dataclass
class KalshiFvShadowReport:
    """Persisted summary of a live Black-Scholes Fair-Value shadow quoting run."""

    started_at_utc: str
    finished_at_utc: str
    spot_product: str
    spot_start_usd: float
    spot_end_usd: float
    tickers: list[str]
    calibrated_sigma_by_ticker: dict[str, float]
    last_fv_vs_mid_cents: dict[str, dict[str, float]]
    book_snapshots_processed: int
    public_trades_processed: int
    quote_decisions: int
    cancel_decisions: int
    expiry_cutoffs_triggered: int
    fills_count: int
    volume_contracts: int
    realized_pnl_usd: float
    unrealized_pnl_usd: float
    net_pnl_0c_maker_usd: float
    fees_parabolic_maker_usd: float
    net_pnl_parabolic_maker_usd: float
    avg_markout_cents: float | None
    avg_decision_latency_us: float
    net_yes_inventory: dict[str, int] = field(default_factory=dict)
    fills: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_live_crypto_brackets(
    *,
    series: tuple[str, ...] = ("KXBTCD", "KXBTC15M"),
    spot_product: str = "BTC-USD",
    max_tickers: int = 3,
    min_seconds_to_expiry: int = 180,
    kalshi_base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    timeout_sec: float = 10.0,
) -> list[KalshiFairValueBracket]:
    """Discover liquid, near-the-money, non-expiring Kalshi crypto brackets with numeric strikes."""
    now_ms = int(time.time() * 1000)
    min_exp_ms = max(60, int(min_seconds_to_expiry)) * 1000
    scored: list[tuple[float, KalshiFairValueBracket]] = []

    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for ser in series:
            try:
                resp = client.get(
                    f"{kalshi_base_url.rstrip('/')}/markets",
                    params={"series_ticker": ser.strip().upper(), "status": "open", "limit": 200},
                )
                resp.raise_for_status()
                markets = list((resp.json() or {}).get("markets") or [])
            except Exception:
                continue

            for m in markets:
                strike = StrikeSpec.from_kalshi_market(m)
                exp_ms = extract_market_expiry_ms(m)
                if strike is None or exp_ms is None:
                    continue
                if (exp_ms - now_ms) < min_exp_ms:
                    continue
                try:
                    yb = float(m.get("yes_bid_dollars") or 0.0)
                    ya = float(m.get("yes_ask_dollars") or 0.0)
                    vol = float(m.get("volume_24h_fp") or 0.0)
                except (TypeError, ValueError):
                    continue
                if not (0.08 <= yb < ya <= 0.92):
                    continue
                mid = 0.5 * (yb + ya)
                # Detect subpenny step (0.0010 -> 10 ticks) vs standard penny (0.0100 -> 100 ticks)
                tick_step = 100
                ranges = m.get("price_ranges")
                if isinstance(ranges, list) and ranges and isinstance(ranges[0], Mapping):
                    try:
                        step_d = float(ranges[0].get("step") or 0.01)
                        tick_step = max(1, int(round(step_d * DOLLAR_TICKS)))
                    except (TypeError, ValueError):
                        tick_step = 100
                # Prefer high-volume near-ATM contracts (mid close to 0.50)
                score = math.log1p(max(0.0, vol)) * 10.0 - abs(mid - 0.50) * 60.0
                scored.append(
                    (
                        score,
                        KalshiFairValueBracket(
                            ticker=str(m["ticker"]).strip(),
                            series_ticker=ser.strip().upper(),
                            spot_product=spot_product,
                            strike=strike,
                            expiry_ms=exp_ms,
                            tick_step=tick_step,
                        ),
                    )
                )

    scored.sort(key=lambda x: x[0], reverse=True)
    return [b for _, b in scored[: max(1, int(max_tickers))]]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


async def run_kalshi_fair_value_shadow_sim(
    *,
    data_dir: Path,
    config: KalshiFvShadowConfig | None = None,
    kalshi_base_url: str = DEFAULT_KALSHI_PUBLIC_BASE_URL,
    coinbase_base_url: str = DEFAULT_COINBASE_BASE_URL,
) -> KalshiFvShadowReport:
    """Run live Coinbase-spot -> Kalshi Black-Scholes N(d2) shadow quoting at $0 risk."""
    cfg = config or KalshiFvShadowConfig()
    started_at = datetime.now(timezone.utc)

    brackets = discover_live_crypto_brackets(
        series=cfg.series,
        spot_product=cfg.spot_product,
        max_tickers=cfg.max_tickers,
        min_seconds_to_expiry=cfg.min_seconds_to_expiry,
        kalshi_base_url=kalshi_base_url,
    )
    if not brackets:
        raise RuntimeError(
            f"No liquid near-ATM Kalshi brackets found for series={cfg.series} with >={cfg.min_seconds_to_expiry}s to expiry."
        )

    tickers = [b.ticker for b in brackets]
    by_ticker = {b.ticker: b for b in brackets}
    fv_makers = {
        b.ticker: FairValueMarketMaker(
            FairValueMmConfig(
                half_edge_ticks=cfg.half_edge_ticks,
                tick_step=b.tick_step,
                quote_size=cfg.quote_size,
                max_abs_inventory=cfg.max_abs_inventory,
                skew_ticks_per_contract=cfg.skew_ticks_per_contract,
            )
        )
        for b in brackets
    }
    iv_anchors = {b.ticker: EwmaImpliedVolAnchor(initial_sigma=cfg.initial_sigma) for b in brackets}

    # Reuse ShadowMmSimulator's exact queue-priority resting-order & fill accounting
    from schwab_bot.kalshi.shadow_sim import KalshiShadowSimConfig

    sim = ShadowMmSimulator(
        tickers,
        KalshiShadowSimConfig(
            quote_size=cfg.quote_size,
            max_abs_inventory=cfg.max_abs_inventory,
            quote_latency_ms=cfg.quote_latency_ms,
            min_seconds_to_expiry=cfg.min_seconds_to_expiry,
            penny_improve_min_spread_ticks=0,
        ),
        expiry_ms_by_ticker={b.ticker: b.expiry_ms for b in brackets},
    )

    k_base = kalshi_base_url.rstrip("/")
    cb_url = f"{coinbase_base_url.rstrip('/')}/products/{cfg.spot_product}/ticker"
    errors: list[str] = []
    spot_start = 0.0
    spot_last = 0.0
    last_fv_vs_mid: dict[str, dict[str, float]] = {}

    min_ts_sec = int(time.time())
    deadline = time.monotonic() + max(5.0, float(cfg.duration_sec))

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        while time.monotonic() < deadline:
            loop_start = time.monotonic()
            now_ms = int(time.time() * 1000)

            try:
                cb_resp = await client.get(cb_url)
                cb_resp.raise_for_status()
                cb_data = cb_resp.json() or {}
                s_bid = float(cb_data.get("bid") or cb_data.get("price") or 0.0)
                s_ask = float(cb_data.get("ask") or cb_data.get("price") or 0.0)
                spot = 0.5 * (s_bid + s_ask) if (s_bid > 0 and s_ask > 0) else float(cb_data.get("price") or 0.0)
            except Exception as exc:
                errors.append(f"coinbase_spot: {exc}")
                await asyncio.sleep(max(0.5, cfg.poll_interval_sec))
                continue

            if spot <= 0.0:
                await asyncio.sleep(max(0.5, cfg.poll_interval_sec))
                continue
            if spot_start <= 0.0:
                spot_start = spot
            spot_last = spot

            async def _fetch_one(t: str) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]], str | None]:
                try:
                    ob_r, tr_r = await asyncio.gather(
                        client.get(f"{k_base}/markets/{t}/orderbook"),
                        client.get(
                            f"{k_base}/markets/trades",
                            params={"ticker": t, "min_ts": max(0, min_ts_sec - 2), "limit": 100},
                        ),
                    )
                    ob_r.raise_for_status()
                    tr_r.raise_for_status()
                    return t, ob_r.json() or {}, list((tr_r.json() or {}).get("trades") or []), None
                except Exception as exc:
                    return t, None, [], f"{t}: {exc}"

            results = await asyncio.gather(*(_fetch_one(t) for t in tickers))
            hit_429 = False
            for t, ob_json, raw_trades, err in results:
                if err:
                    if "429" in err:
                        hit_429 = True
                    errors.append(err)
                    continue

                # 1. Zero-lookahead: process trades from BEFORE `now_ms` against resting quotes
                parsed_trades = [pt for pt in (parse_public_trade(r) for r in raw_trades) if pt is not None]
                parsed_trades.sort(key=lambda x: x.ts_ms)
                for pt in parsed_trades:
                    sim.on_public_trade(pt, re_evaluate_on_fill=False)

                # 2. Update L2 book, calibrate IV anchor, compute live Black-Scholes fair value, and quote
                if ob_json is None:
                    continue
                bk = parse_rest_orderbook(t, ob_json)
                sim.books[t] = bk
                sim.book_snapshots_processed += 1

                br = by_ticker[t]
                sec_left = (br.expiry_ms - now_ms) / 1000.0
                if sec_left <= cfg.min_seconds_to_expiry:
                    sim.cancel_decisions += 1
                    sim.expiry_cutoffs_triggered += 1
                    sim._cancel_side(t, "yes")
                    sim._cancel_side(t, "no")
                    continue

                bid = bk.best_yes_bid()
                ask = bk.best_yes_ask()
                if bid is not None and ask is not None:
                    mid_ticks = (bid[0] + ask[0]) // 2
                    sigma = iv_anchors[t].update(
                        market_mid_ticks=mid_ticks,
                        spot=spot,
                        strike=br.strike,
                        seconds_to_expiry=sec_left,
                    )
                    t0 = time.perf_counter_ns()
                    fv_ticks = black_scholes_digital_fair_ticks(spot, br.strike, sigma, sec_left, rate=0.0)
                    act = fv_makers[t].quote_around_fair_value(
                        bk,
                        fair_value_ticks=fv_ticks,
                        net_yes_inventory=sim.tracker.net_yes_inventory(t),
                    )
                    sim.total_decision_ns += time.perf_counter_ns() - t0
                    sim.decision_count += 1
                    last_fv_vs_mid[t] = {
                        "fv_cents": round(fv_ticks / PENNY_TICKS, 2),
                        "mid_cents": round(mid_ticks / PENNY_TICKS, 2),
                        "edge_cents": round((fv_ticks - mid_ticks) / PENNY_TICKS, 2),
                        "sigma": round(sigma, 4),
                    }
                    if act.action == "CANCEL_ALL":
                        sim.cancel_decisions += 1
                        sim._cancel_side(t, "yes")
                        sim._cancel_side(t, "no")
                    else:
                        sim.quote_decisions += 1
                        sim._reconcile_side(t, "yes", act.yes_bid_ticks, act.yes_qty, now_ms)
                        sim._reconcile_side(t, "no", act.no_bid_ticks, act.no_qty, now_ms)

            min_ts_sec = int(time.time())
            elapsed = time.monotonic() - loop_start
            wait_s = max(float(cfg.poll_interval_sec), 1.5) if hit_429 else float(cfg.poll_interval_sec)
            sleep_for = max(0.05, wait_s - elapsed)
            if time.monotonic() + sleep_for < deadline:
                await asyncio.sleep(sleep_for)
            else:
                break

    finished_at = datetime.now(timezone.utc)
    base_rep = sim.build_report(
        started_at=started_at,
        finished_at=finished_at,
        base_url=kalshi_base_url,
        mode="LIVE_PUBLIC_TAPE",
        tape_path=Path(data_dir) / "kalshi_fv_shadow_state.json",
        errors=errors,
    )
    report = KalshiFvShadowReport(
        started_at_utc=started_at.isoformat(),
        finished_at_utc=finished_at.isoformat(),
        spot_product=cfg.spot_product,
        spot_start_usd=round(spot_start, 2),
        spot_end_usd=round(spot_last, 2),
        tickers=tickers,
        calibrated_sigma_by_ticker={t: round(a.sigma, 4) for t, a in iv_anchors.items()},
        last_fv_vs_mid_cents=last_fv_vs_mid,
        book_snapshots_processed=base_rep.book_snapshots_processed,
        public_trades_processed=base_rep.public_trades_processed,
        quote_decisions=base_rep.quote_decisions,
        cancel_decisions=base_rep.cancel_decisions,
        expiry_cutoffs_triggered=base_rep.expiry_cutoffs_triggered,
        fills_count=base_rep.fills_count,
        volume_contracts=base_rep.volume_contracts,
        realized_pnl_usd=base_rep.realized_pnl_usd,
        unrealized_pnl_usd=base_rep.unrealized_pnl_usd,
        net_pnl_0c_maker_usd=base_rep.net_pnl_0c_maker_usd,
        fees_parabolic_maker_usd=base_rep.fees_parabolic_maker_usd,
        net_pnl_parabolic_maker_usd=base_rep.net_pnl_parabolic_maker_usd,
        avg_markout_cents=base_rep.avg_markout_cents,
        avg_decision_latency_us=base_rep.avg_decision_latency_us,
        net_yes_inventory=base_rep.net_yes_inventory,
        fills=base_rep.fills,
        errors=errors[-20:],
    )
    _write_json(Path(data_dir) / "kalshi_fv_shadow_state.json", report.to_dict())
    return report
