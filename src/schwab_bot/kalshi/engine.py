"""1:1 Python twin of `rust/schwab_core/src/kalshi.rs` plus offline L2 paper simulator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from schwab_bot.engine.ticks import DOLLAR_TICKS, PENNY_TICKS

MIN_CONTRACT_TICKS = 1
MAX_CONTRACT_TICKS = DOLLAR_TICKS - 1
KALSHI_TAKER_FEE_RATE_BPS = 700  # 7.00% parabolic taker fee coefficient
KALSHI_MAKER_FEE_RATE_BPS = 175  # 1.75% on maker-fee series (0 on standard series)


def kalshi_fee_ticks(contracts: int, price_ticks: int, rate_bps: int = KALSHI_TAKER_FEE_RATE_BPS) -> int:
    """Exact integer Kalshi parabolic fee in 10,000-tick units (`ceil_cent(rate * C * P * (1 - P))`)."""
    if contracts <= 0 or rate_bps <= 0 or price_ticks <= 0 or price_ticks >= DOLLAR_TICKS:
        return 0
    num = int(rate_bps) * int(contracts) * int(price_ticks) * (DOLLAR_TICKS - int(price_ticks))
    den = 10_000_000_000
    cents = (num + den - 1) // den
    return cents * PENNY_TICKS


class ContractSide(StrEnum):
    """Binary contract side on Kalshi."""

    YES = "yes"
    NO = "no"


@dataclass(frozen=True)
class TopOfBook:
    """Best YES/NO bids and implied YES/NO asks in 10,000-tick ($0.0001) integer units."""

    best_yes_bid: tuple[int, int] | None
    best_yes_ask: tuple[int, int] | None
    best_no_bid: tuple[int, int] | None
    best_no_ask: tuple[int, int] | None


class KalshiL2Book:
    """Deterministic L2 binary order book (1:1 twin of Rust `KalshiL2Book`)."""

    def __init__(self, market_ticker: str) -> None:
        self.market_ticker = market_ticker
        self.yes_bids: dict[int, int] = {}
        self.no_bids: dict[int, int] = {}
        self.last_seq: int = 0

    def apply_snapshot(
        self,
        yes_bids: list[tuple[int, int]],
        no_bids: list[tuple[int, int]],
        seq: int,
    ) -> None:
        self.yes_bids.clear()
        self.no_bids.clear()
        for px, qty in yes_bids:
            if MIN_CONTRACT_TICKS <= px <= MAX_CONTRACT_TICKS and qty > 0:
                self.yes_bids[int(px)] = int(qty)
        for px, qty in no_bids:
            if MIN_CONTRACT_TICKS <= px <= MAX_CONTRACT_TICKS and qty > 0:
                self.no_bids[int(px)] = int(qty)
        self.last_seq = int(seq)

    def apply_delta(
        self,
        side: ContractSide,
        price_ticks: int,
        delta_qty: int,
        seq: int,
    ) -> None:
        if not (MIN_CONTRACT_TICKS <= price_ticks <= MAX_CONTRACT_TICKS):
            raise ValueError(f"price_ticks {price_ticks} out of binary bounds [1, 9999]")
        book = self.yes_bids if side == ContractSide.YES else self.no_bids
        next_qty = book.get(int(price_ticks), 0) + int(delta_qty)
        if next_qty <= 0:
            book.pop(int(price_ticks), None)
        else:
            book[int(price_ticks)] = next_qty
        self.last_seq = int(seq)

    def apply_delta_strict(
        self,
        side: ContractSide,
        price_ticks: int,
        delta_qty: int,
        seq: int,
    ) -> None:
        """Apply delta only if sequence is strictly contiguous (`seq == last_seq + 1` when `last_seq > 0`).

        Raises ValueError on any sequence gap or stale/duplicate sequence so WS callers
        can immediately trigger CANCEL_ALL and request a fresh L2 snapshot.
        """
        seq_int = int(seq)
        if self.last_seq > 0 and seq_int != self.last_seq + 1:
            raise ValueError(
                f"kalshi_seq_gap on {self.market_ticker}: expected {self.last_seq + 1}, got {seq_int}"
            )
        self.apply_delta(side, price_ticks, delta_qty, seq_int)

    def best_yes_bid(self) -> tuple[int, int] | None:
        if not self.yes_bids:
            return None
        px = max(self.yes_bids)
        return (px, self.yes_bids[px])

    def best_no_bid(self) -> tuple[int, int] | None:
        if not self.no_bids:
            return None
        px = max(self.no_bids)
        return (px, self.no_bids[px])

    def best_yes_ask(self) -> tuple[int, int] | None:
        best_no = self.best_no_bid()
        if best_no is None:
            return None
        return (DOLLAR_TICKS - best_no[0], best_no[1])

    def best_no_ask(self) -> tuple[int, int] | None:
        best_yes = self.best_yes_bid()
        if best_yes is None:
            return None
        return (DOLLAR_TICKS - best_yes[0], best_yes[1])

    def top_of_book(self) -> TopOfBook:
        return TopOfBook(
            best_yes_bid=self.best_yes_bid(),
            best_yes_ask=self.best_yes_ask(),
            best_no_bid=self.best_no_bid(),
            best_no_ask=self.best_no_ask(),
        )

    def yes_mid_ticks(self) -> int | None:
        bid = self.best_yes_bid()
        ask = self.best_yes_ask()
        if bid is None or ask is None or ask[0] < bid[0]:
            return None
        return (bid[0] + ask[0]) // 2

    def yes_spread_ticks(self) -> int | None:
        bid = self.best_yes_bid()
        ask = self.best_yes_ask()
        if bid is None or ask is None:
            return None
        return ask[0] - bid[0]

    def imbalance(self, levels: int = 3) -> float:
        top_yes = sorted(self.yes_bids.items(), reverse=True)[:levels]
        top_no = sorted(self.no_bids.items(), reverse=True)[:levels]
        yes_vol = sum(q for _, q in top_yes)
        no_vol = sum(q for _, q in top_no)
        total = yes_vol + no_vol
        if total == 0:
            return 0.0
        return (yes_vol - no_vol) / total


@dataclass(frozen=True)
class PassiveMmConfig:
    """Configuration for inventory-skewed passive Kalshi market making."""

    min_spread_ticks: int = 200
    edge_inside_ticks: int = 100
    tick_step: int = 100
    quote_size: int = 10
    max_abs_inventory: int = 50
    skew_ticks_per_contract: int = 5
    cancel_jump_ticks: int = 300
    adverse_window_ms: int = 500


@dataclass(frozen=True)
class MmQuoteAction:
    """Output action from PassiveMarketMaker (either QUOTE or CANCEL_ALL)."""

    action: Literal["QUOTE", "CANCEL_ALL"]
    yes_bid_ticks: int | None = None
    yes_qty: int = 0
    no_bid_ticks: int | None = None
    no_qty: int = 0
    reason: str = ""


class PassiveMarketMaker:
    """1:1 Python twin of Rust `PassiveMarketMaker` with sub-second cancel-on-news protection."""

    def __init__(self, config: PassiveMmConfig | None = None) -> None:
        self.config = config or PassiveMmConfig()
        self._last_mid_ticks: int | None = None
        self._last_ts_ms: int | None = None

    def on_book_update(
        self,
        book: KalshiL2Book,
        net_yes_inventory: int,
        now_ms: int,
        *,
        ms_to_next_release: int | None = None,
    ) -> MmQuoteAction:
        return self.on_book_update_with_news_window(
            book, net_yes_inventory, now_ms, ms_to_next_release
        )

    def on_book_update_with_news_window(
        self,
        book: KalshiL2Book,
        net_yes_inventory: int,
        now_ms: int,
        ms_to_next_release: int | None = None,
    ) -> MmQuoteAction:
        """1:1 Python twin of Rust `on_book_update_with_news_window` (T-5m..T+2m pull, T-15m..T-5m widen)."""
        pre_news_pull_ms = 300_000
        post_news_cooldown_ms = 120_000
        pre_news_warn_ms = 900_000
        pre_news_widen_ticks = 200

        extra_widen_ticks = 0
        if ms_to_next_release is not None:
            if -post_news_cooldown_ms <= ms_to_next_release <= pre_news_pull_ms:
                return MmQuoteAction(
                    action="CANCEL_ALL",
                    reason=f"macro_release_blackout_window (ms_to_release={ms_to_next_release})",
                )
            if pre_news_pull_ms < ms_to_next_release <= pre_news_warn_ms:
                extra_widen_ticks = pre_news_widen_ticks

        best_bid_pair = book.best_yes_bid()
        best_ask_pair = book.best_yes_ask()
        if best_bid_pair is None or best_ask_pair is None:
            return MmQuoteAction(action="CANCEL_ALL", reason="incomplete_two_sided_book")

        best_bid, _ = best_bid_pair
        best_ask, _ = best_ask_pair
        spread = best_ask - best_bid
        if spread <= 0:
            return MmQuoteAction(action="CANCEL_ALL", reason=f"crossed_or_locked_book (spread={spread})")

        mid = (best_bid + best_ask) // 2
        if self._last_mid_ticks is not None and self._last_ts_ms is not None:
            dt = now_ms - self._last_ts_ms
            jump = abs(mid - self._last_mid_ticks)
            if 0 <= dt <= self.config.adverse_window_ms and jump >= self.config.cancel_jump_ticks:
                self._last_mid_ticks = mid
                self._last_ts_ms = now_ms
                return MmQuoteAction(
                    action="CANCEL_ALL",
                    reason=f"adverse_selection_jump ({jump} ticks in {dt}ms)",
                )
        self._last_mid_ticks = mid
        self._last_ts_ms = now_ms

        if spread < self.config.min_spread_ticks:
            return MmQuoteAction(
                action="CANCEL_ALL",
                reason=f"spread_too_tight ({spread} < {self.config.min_spread_ticks})",
            )

        step = max(1, self.config.tick_step)
        skew = net_yes_inventory * self.config.skew_ticks_per_contract
        reservation = mid - skew
        half_edge = max(spread // 2, self.config.edge_inside_ticks) + extra_widen_ticks

        raw_yes_bid = max(step, min(best_ask - step, reservation - half_edge))
        snapped_yes_bid = max(
            MIN_CONTRACT_TICKS,
            min(max(MIN_CONTRACT_TICKS, best_ask - step), (raw_yes_bid // step) * step),
        )

        raw_yes_ask = min(MAX_CONTRACT_TICKS, max(best_bid + step, reservation + half_edge))
        snapped_yes_ask = min(
            MAX_CONTRACT_TICKS,
            max(
                min(MAX_CONTRACT_TICKS, best_bid + step),
                ((raw_yes_ask + step - 1) // step) * step,
            ),
        )

        no_bid_ticks = max(MIN_CONTRACT_TICKS, min(MAX_CONTRACT_TICKS, DOLLAR_TICKS - snapped_yes_ask))

        can_buy_yes = net_yes_inventory < self.config.max_abs_inventory and snapped_yes_bid < best_ask
        can_buy_no = (
            net_yes_inventory > -self.config.max_abs_inventory
            and (DOLLAR_TICKS - no_bid_ticks) > best_bid
            and (snapped_yes_bid + no_bid_ticks) < DOLLAR_TICKS
        )
        if not can_buy_yes and not can_buy_no:
            return MmQuoteAction(action="CANCEL_ALL", reason="inventory_or_crossing_guard")

        return MmQuoteAction(
            action="QUOTE",
            yes_bid_ticks=snapped_yes_bid if can_buy_yes else None,
            yes_qty=self.config.quote_size if can_buy_yes else 0,
            no_bid_ticks=no_bid_ticks if can_buy_no else None,
            no_qty=self.config.quote_size if can_buy_no else 0,
        )


@dataclass(frozen=True)
class BracketArbOpportunity:
    """Detected riskless sum-to-$1.00 cross-bracket arbitrage set."""

    kind: Literal["BUY_ALL_YES_UNDERROUND", "BUY_ALL_NO_OVERROUND"]
    total_cost_ticks: int
    edge_ticks_per_set: int
    max_sets: int
    legs: tuple[tuple[str, ContractSide, int], ...]


def scan_exhaustive_bracket_arb(
    books: list[KalshiL2Book],
    fee_buffer_ticks_per_leg: int = 50,
) -> BracketArbOpportunity | None:
    """Scan an exhaustive mutually exclusive Kalshi bracket group for sum-to-$1.00 arbitrage."""
    if len(books) < 2:
        return None
    total_fee = max(0, int(fee_buffer_ticks_per_leg)) * len(books)

    # 1. Underround: sum(YES asks) + fees < $1.00
    yes_legs: list[tuple[str, ContractSide, int]] = []
    sum_yes_asks = 0
    min_yes_qty = 10**12
    all_yes = True
    for book in books:
        ask = book.best_yes_ask()
        if ask is None:
            all_yes = False
            break
        sum_yes_asks += ask[0]
        min_yes_qty = min(min_yes_qty, ask[1])
        yes_legs.append((book.market_ticker, ContractSide.YES, ask[0]))

    if all_yes and min_yes_qty > 0 and (sum_yes_asks + total_fee) < DOLLAR_TICKS:
        return BracketArbOpportunity(
            kind="BUY_ALL_YES_UNDERROUND",
            total_cost_ticks=sum_yes_asks + total_fee,
            edge_ticks_per_set=DOLLAR_TICKS - (sum_yes_asks + total_fee),
            max_sets=min_yes_qty,
            legs=tuple(yes_legs),
        )

    # 2. Overround: sum(NO asks) + fees < (N - 1) * $1.00
    no_legs: list[tuple[str, ContractSide, int]] = []
    sum_no_asks = 0
    min_no_qty = 10**12
    all_no = True
    for book in books:
        no_ask = book.best_no_ask()
        if no_ask is None:
            all_no = False
            break
        sum_no_asks += no_ask[0]
        min_no_qty = min(min_no_qty, no_ask[1])
        no_legs.append((book.market_ticker, ContractSide.NO, no_ask[0]))

    guaranteed_no_payout = (len(books) - 1) * DOLLAR_TICKS
    if all_no and min_no_qty > 0 and (sum_no_asks + total_fee) < guaranteed_no_payout:
        return BracketArbOpportunity(
            kind="BUY_ALL_NO_OVERROUND",
            total_cost_ticks=sum_no_asks + total_fee,
            edge_ticks_per_set=guaranteed_no_payout - (sum_no_asks + total_fee),
            max_sets=min_no_qty,
            legs=tuple(no_legs),
        )
    return None


def scan_exhaustive_bracket_arb_exact_fees(
    books: list[KalshiL2Book],
    *,
    eval_sets: int = 1,
    rate_bps: int = KALSHI_TAKER_FEE_RATE_BPS,
) -> BracketArbOpportunity | None:
    """Scan an exhaustive Kalshi bracket group using exact parabolic `kalshi_fee_ticks()` fees.

    1:1 Python twin of Rust `scan_exhaustive_bracket_arb_exact_fees`: prevents flat 50-tick
    fee estimates from falsely flagging money-losing mid-price cross-bracket trades as arbs.
    """
    if len(books) < 2:
        return None
    req_sets = max(1, int(eval_sets))
    eff_rate_bps = max(0, int(rate_bps))

    # 1. Underround: buy YES across all N brackets (payout = $1.00/set)
    yes_legs: list[tuple[str, ContractSide, int]] = []
    sum_yes_asks = 0
    min_yes_qty = 10**12
    all_yes = True
    for book in books:
        ask = book.best_yes_ask()
        if ask is None:
            all_yes = False
            break
        sum_yes_asks += ask[0]
        min_yes_qty = min(min_yes_qty, ask[1])
        yes_legs.append((book.market_ticker, ContractSide.YES, ask[0]))

    if all_yes and min_yes_qty > 0:
        sets = min(req_sets, min_yes_qty)
        total_fee_for_sets = sum(
            kalshi_fee_ticks(sets, px, eff_rate_bps) for _, _, px in yes_legs
        )
        total_cost_for_sets = sets * sum_yes_asks + total_fee_for_sets
        payout_for_sets = sets * DOLLAR_TICKS
        if total_cost_for_sets < payout_for_sets:
            fee_per_set = (total_fee_for_sets + sets - 1) // sets
            total_cost_per_set = sum_yes_asks + fee_per_set
            edge_per_set = DOLLAR_TICKS - total_cost_per_set
            if edge_per_set > 0:
                return BracketArbOpportunity(
                    kind="BUY_ALL_YES_UNDERROUND",
                    total_cost_ticks=total_cost_per_set,
                    edge_ticks_per_set=edge_per_set,
                    max_sets=min_yes_qty,
                    legs=tuple(yes_legs),
                )

    # 2. Overround: buy NO across all N brackets (payout = (N - 1) * $1.00/set)
    no_legs: list[tuple[str, ContractSide, int]] = []
    sum_no_asks = 0
    min_no_qty = 10**12
    all_no = True
    for book in books:
        no_ask = book.best_no_ask()
        if no_ask is None:
            all_no = False
            break
        sum_no_asks += no_ask[0]
        min_no_qty = min(min_no_qty, no_ask[1])
        no_legs.append((book.market_ticker, ContractSide.NO, no_ask[0]))

    if all_no and min_no_qty > 0:
        sets = min(req_sets, min_no_qty)
        total_fee_for_sets = sum(
            kalshi_fee_ticks(sets, px, eff_rate_bps) for _, _, px in no_legs
        )
        guaranteed_no_payout = (len(books) - 1) * DOLLAR_TICKS
        total_cost_for_sets = sets * sum_no_asks + total_fee_for_sets
        payout_for_sets = sets * guaranteed_no_payout
        if total_cost_for_sets < payout_for_sets:
            fee_per_set = (total_fee_for_sets + sets - 1) // sets
            total_cost_per_set = sum_no_asks + fee_per_set
            edge_per_set = guaranteed_no_payout - total_cost_per_set
            if edge_per_set > 0:
                return BracketArbOpportunity(
                    kind="BUY_ALL_NO_OVERROUND",
                    total_cost_ticks=total_cost_per_set,
                    edge_ticks_per_set=edge_per_set,
                    max_sets=min_no_qty,
                    legs=tuple(no_legs),
                )
    return None


@dataclass(frozen=True)
class KalshiPaperSimSummary:
    """Summary metrics from an offline Kalshi L2 passive MM + cross-bracket arb simulation."""

    ticks_processed: int
    mm_quote_updates: int
    mm_cancel_on_news_triggers: int
    mm_passive_fills: int
    mm_realized_pnl_usd: float
    arb_opportunities_detected: int
    arb_locked_profit_usd: float
    avg_decision_latency_us: float
    notes: list[str] = field(default_factory=list)


def run_kalshi_paper_sim(
    steps: int = 200,
    *,
    mm_config: PassiveMmConfig | None = None,
    arb_fee_ticks_per_leg: int = 50,
    use_exact_taker_fees: bool = True,
) -> KalshiPaperSimSummary:
    """Deterministic offline L2 benchmark for passive MM + cancel-on-news + 3-bracket arb."""
    cfg = mm_config or PassiveMmConfig()
    mm = PassiveMarketMaker(cfg)
    mm_book = KalshiL2Book("KXSPX-DEMO-T6000")

    b1 = KalshiL2Book("KXFED-DEMO-CUT50")
    b2 = KalshiL2Book("KXFED-DEMO-CUT25")
    b3 = KalshiL2Book("KXFED-DEMO-HOLD")

    inventory = 0
    cash_ticks = 0
    mm_quotes = 0
    mm_cancels = 0
    mm_fills = 0
    arb_hits = 0
    arb_profit_ticks = 0
    total_ns = 0

    for i in range(steps):
        now_ms = 1_000_000 + i * 250
        # Inject periodic news jumps every 50 ticks, otherwise mean-reverting 4c spread
        if i > 0 and i % 50 == 0:
            mid = 5_600 if (i // 50) % 2 == 1 else 4_800
        else:
            wave = ((i % 10) - 5) * 20  # gentle +/- 1c oscillation
            mid = 5_000 + wave

        bid = max(200, ((mid - 200) // 100) * 100)
        ask = min(9_800, bid + 400)
        no_bid = DOLLAR_TICKS - ask

        t0 = time.perf_counter_ns()
        mm_book.apply_snapshot([(bid, 40), (bid - 100, 80)], [(no_bid, 40), (no_bid - 100, 80)], seq=i + 1)
        act = mm.on_book_update(mm_book, inventory, now_ms)
        total_ns += time.perf_counter_ns() - t0

        if act.action == "CANCEL_ALL":
            mm_cancels += 1
        else:
            mm_quotes += 1
            # Simulate realistic passive fills when market oscillates across our resting maker quotes
            if i % 4 == 1 and act.yes_bid_ticks is not None and inventory < cfg.max_abs_inventory:
                fill_qty = min(cfg.quote_size, cfg.max_abs_inventory - inventory)
                inventory += fill_qty
                cash_ticks -= fill_qty * act.yes_bid_ticks
                mm_fills += 1
            elif i % 4 == 3 and act.no_bid_ticks is not None and inventory > -cfg.max_abs_inventory:
                fill_qty = min(cfg.quote_size, cfg.max_abs_inventory + inventory)
                # Buying NO at no_bid == selling YES at (10_000 - no_bid)
                yes_sell_px = DOLLAR_TICKS - act.no_bid_ticks
                inventory -= fill_qty
                cash_ticks += fill_qty * yes_sell_px
                mm_fills += 1

        # Every 25 ticks, inject a transient 3-bracket underround ($0.92 sum of YES asks)
        # that genuinely clears Kalshi's exact parabolic 7% taker fee schedule (~4.6c/set).
        if i > 0 and i % 25 == 0:
            b1.apply_snapshot([(1_600, 20)], [(8_200, 10)], seq=i)  # ask 18c
            b2.apply_snapshot([(4_200, 20)], [(5_600, 12)], seq=i)  # ask 44c
            b3.apply_snapshot([(2_800, 20)], [(7_000, 15)], seq=i)  # ask 30c -> sum 92c
        else:
            b1.apply_snapshot([(1_900, 20)], [(7_900, 10)], seq=i)  # ask 21c
            b2.apply_snapshot([(4_700, 20)], [(5_100, 12)], seq=i)  # ask 49c
            b3.apply_snapshot([(2_900, 20)], [(6_900, 15)], seq=i)  # ask 31c -> sum 101c

        t1 = time.perf_counter_ns()
        if use_exact_taker_fees:
            opp = scan_exhaustive_bracket_arb_exact_fees(
                [b1, b2, b3],
                eval_sets=5,
                rate_bps=KALSHI_TAKER_FEE_RATE_BPS,
            )
        else:
            opp = scan_exhaustive_bracket_arb([b1, b2, b3], fee_buffer_ticks_per_leg=arb_fee_ticks_per_leg)
        total_ns += time.perf_counter_ns() - t1
        if opp is not None:
            arb_hits += 1
            arb_profit_ticks += opp.edge_ticks_per_set * min(5, opp.max_sets)

    # Mark final remaining inventory to current mid
    final_mid = mm_book.yes_mid_ticks() or 5_000
    mtm_ticks = cash_ticks + inventory * final_mid
    avg_us = (total_ns / max(1, steps * 2)) / 1_000.0

    return KalshiPaperSimSummary(
        ticks_processed=steps,
        mm_quote_updates=mm_quotes,
        mm_cancel_on_news_triggers=mm_cancels,
        mm_passive_fills=mm_fills,
        mm_realized_pnl_usd=round(mtm_ticks / DOLLAR_TICKS, 4),
        arb_opportunities_detected=arb_hits,
        arb_locked_profit_usd=round(arb_profit_ticks / DOLLAR_TICKS, 4),
        avg_decision_latency_us=round(avg_us, 2),
        notes=[
            f"Final net YES inventory={inventory} marked @ ${final_mid / DOLLAR_TICKS:.4f}",
            "Zero taker fees modeled for passive maker fills (0c Kalshi maker schedule).",
        ],
    )
