//! Track B: Kalshi L2 binary order book, passive inventory-skewed market maker,
//! and exhaustive cross-bracket sum-to-$1.00 arbitrage scanner.
//!
//! Uses the exact `10_000 ticks/$` (`$0.0001`) fixed-point grid from `crate::ticks`:
//! - `$0.01 = 100 ticks`
//! - `$1.00 = 10_000 ticks` (`DOLLAR_TICKS`)
//! - Binary contract identity: `YES ask = 10_000 - NO bid`, `NO ask = 10_000 - YES bid`.

use std::collections::BTreeMap;

use crate::ticks::{DOLLAR_TICKS, PENNY_TICKS};

pub const MIN_CONTRACT_TICKS: i64 = 1;
pub const MAX_CONTRACT_TICKS: i64 = DOLLAR_TICKS - 1;
pub const KALSHI_TAKER_FEE_RATE_BPS: i64 = 700; // 7.00% parabolic taker coefficient
pub const KALSHI_MAKER_FEE_RATE_BPS: i64 = 175; // 1.75% on maker-fee series (0 on standard series)

/// Exact integer Kalshi parabolic fee in 10,000-tick units (`ceil_to_cent(rate * C * P * (1 - P))`).
/// Zero floating-point drift; matches Kalshi's official cent-rounded fee schedule 1:1.
pub fn kalshi_fee_ticks(contracts: i64, price_ticks: i64, rate_bps: i64) -> i64 {
    if contracts <= 0 || rate_bps <= 0 || price_ticks <= 0 || price_ticks >= DOLLAR_TICKS {
        return 0;
    }
    let c = contracts as i128;
    let p = price_ticks as i128;
    let q = (DOLLAR_TICKS - price_ticks) as i128;
    let r = rate_bps as i128;
    let num = r * c * p * q;
    let den: i128 = 10_000_000_000; // 10_000 (bps) * 10_000 (P) * 100 (to cents)
    let cents = (num + den - 1) / den;
    (cents as i64) * PENNY_TICKS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractSide {
    Yes,
    No,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopOfBook {
    pub best_yes_bid: Option<(i64, i64)>,
    pub best_yes_ask: Option<(i64, i64)>,
    pub best_no_bid: Option<(i64, i64)>,
    pub best_no_ask: Option<(i64, i64)>,
}

/// Deterministic L2 binary order book storing resting YES bids and resting NO bids.
#[derive(Debug, Clone, Default)]
pub struct KalshiL2Book {
    pub market_ticker: String,
    yes_bids: BTreeMap<i64, i64>,
    no_bids: BTreeMap<i64, i64>,
    pub last_seq: u64,
}

impl KalshiL2Book {
    pub fn new(market_ticker: impl Into<String>) -> Self {
        Self {
            market_ticker: market_ticker.into(),
            yes_bids: BTreeMap::new(),
            no_bids: BTreeMap::new(),
            last_seq: 0,
        }
    }

    pub fn apply_snapshot(
        &mut self,
        yes_bids: &[(i64, i64)],
        no_bids: &[(i64, i64)],
        seq: u64,
    ) {
        self.yes_bids.clear();
        self.no_bids.clear();
        for &(px, qty) in yes_bids {
            if (MIN_CONTRACT_TICKS..=MAX_CONTRACT_TICKS).contains(&px) && qty > 0 {
                self.yes_bids.insert(px, qty);
            }
        }
        for &(px, qty) in no_bids {
            if (MIN_CONTRACT_TICKS..=MAX_CONTRACT_TICKS).contains(&px) && qty > 0 {
                self.no_bids.insert(px, qty);
            }
        }
        self.last_seq = seq;
    }

    pub fn apply_delta(
        &mut self,
        side: ContractSide,
        price_ticks: i64,
        delta_qty: i64,
        seq: u64,
    ) -> Result<(), String> {
        if !(MIN_CONTRACT_TICKS..=MAX_CONTRACT_TICKS).contains(&price_ticks) {
            return Err(format!(
                "price_ticks {price_ticks} out of binary bounds [1, 9999]"
            ));
        }
        let book = match side {
            ContractSide::Yes => &mut self.yes_bids,
            ContractSide::No => &mut self.no_bids,
        };
        let next_qty = book.get(&price_ticks).copied().unwrap_or(0) + delta_qty;
        if next_qty <= 0 {
            book.remove(&price_ticks);
        } else {
            book.insert(price_ticks, next_qty);
        }
        self.last_seq = seq;
        Ok(())
    }

    pub fn best_yes_bid(&self) -> Option<(i64, i64)> {
        self.yes_bids.iter().next_back().map(|(&p, &q)| (p, q))
    }

    pub fn best_no_bid(&self) -> Option<(i64, i64)> {
        self.no_bids.iter().next_back().map(|(&p, &q)| (p, q))
    }

    /// Implied YES ask derived from the highest resting NO bid (`10_000 - no_bid`).
    pub fn best_yes_ask(&self) -> Option<(i64, i64)> {
        self.best_no_bid().map(|(no_px, q)| (DOLLAR_TICKS - no_px, q))
    }

    /// Implied NO ask derived from the highest resting YES bid (`10_000 - yes_bid`).
    pub fn best_no_ask(&self) -> Option<(i64, i64)> {
        self.best_yes_bid()
            .map(|(yes_px, q)| (DOLLAR_TICKS - yes_px, q))
    }

    pub fn top_of_book(&self) -> TopOfBook {
        TopOfBook {
            best_yes_bid: self.best_yes_bid(),
            best_yes_ask: self.best_yes_ask(),
            best_no_bid: self.best_no_bid(),
            best_no_ask: self.best_no_ask(),
        }
    }

    pub fn yes_mid_ticks(&self) -> Option<i64> {
        let (bid, _) = self.best_yes_bid()?;
        let (ask, _) = self.best_yes_ask()?;
        if ask < bid {
            return None;
        }
        Some((bid + ask) / 2)
    }

    pub fn yes_spread_ticks(&self) -> Option<i64> {
        let (bid, _) = self.best_yes_bid()?;
        let (ask, _) = self.best_yes_ask()?;
        Some(ask - bid)
    }

    /// Top-N level order book imbalance in `[-1.0, +1.0]`: `(yes_bid_vol - no_bid_vol) / total`.
    pub fn imbalance(&self, levels: usize) -> f64 {
        let yes_vol: i64 = self.yes_bids.iter().rev().take(levels).map(|(_, &q)| q).sum();
        let no_vol: i64 = self.no_bids.iter().rev().take(levels).map(|(_, &q)| q).sum();
        let total = yes_vol + no_vol;
        if total == 0 {
            return 0.0;
        }
        (yes_vol - no_vol) as f64 / total as f64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassiveMmConfig {
    pub min_spread_ticks: i64,
    pub edge_inside_ticks: i64,
    pub tick_step: i64,
    pub quote_size: i64,
    pub max_abs_inventory: i64,
    pub skew_ticks_per_contract: i64,
    pub cancel_jump_ticks: i64,
    pub adverse_window_ms: i64,
}

impl Default for PassiveMmConfig {
    fn default() -> Self {
        Self {
            min_spread_ticks: 200,      // 2c minimum market spread
            edge_inside_ticks: 100,     // 1c passive join/improve buffer
            tick_step: 100,             // 1c Kalshi standard tick grid
            quote_size: 10,             // 10 contracts per side
            max_abs_inventory: 50,      // cap net YES inventory at +/- 50 contracts
            skew_ticks_per_contract: 5, // 0.05c reservation skew per contract
            cancel_jump_ticks: 300,     // 3c mid jump -> cancel immediately (news sniper shield)
            adverse_window_ms: 500,     // 500ms jump detection window
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmQuoteAction {
    /// Post strictly passive (non-crossing) two-sided maker quotes (0c maker fee).
    Quote {
        yes_bid_ticks: Option<i64>,
        yes_qty: i64,
        no_bid_ticks: Option<i64>,
        no_qty: i64,
    },
    /// Pull all resting quotes immediately (crossed book, tight spread, or news jump).
    CancelAll { reason: String },
}

/// Inventory-skewed passive Kalshi market maker with sub-second cancel-on-news protection.
#[derive(Debug, Clone)]
pub struct PassiveMarketMaker {
    pub config: PassiveMmConfig,
    last_mid_ticks: Option<i64>,
    last_ts_ms: Option<i64>,
}

impl PassiveMarketMaker {
    pub fn new(config: PassiveMmConfig) -> Self {
        Self {
            config,
            last_mid_ticks: None,
            last_ts_ms: None,
        }
    }

    pub fn on_book_update(
        &mut self,
        book: &KalshiL2Book,
        net_yes_inventory: i64,
        now_ms: i64,
    ) -> MmQuoteAction {
        let (Some((best_bid, _)), Some((best_ask, _))) =
            (book.best_yes_bid(), book.best_yes_ask())
        else {
            return MmQuoteAction::CancelAll {
                reason: "incomplete_two_sided_book".to_string(),
            };
        };

        let spread = best_ask - best_bid;
        if spread <= 0 {
            return MmQuoteAction::CancelAll {
                reason: format!("crossed_or_locked_book (spread={spread})"),
            };
        }

        let mid = (best_bid + best_ask) / 2;
        if let (Some(prev_mid), Some(prev_ts)) = (self.last_mid_ticks, self.last_ts_ms) {
            let dt = now_ms - prev_ts;
            let jump = (mid - prev_mid).abs();
            if dt >= 0 && dt <= self.config.adverse_window_ms && jump >= self.config.cancel_jump_ticks
            {
                self.last_mid_ticks = Some(mid);
                self.last_ts_ms = Some(now_ms);
                return MmQuoteAction::CancelAll {
                    reason: format!("adverse_selection_jump ({jump} ticks in {dt}ms)"),
                };
            }
        }
        self.last_mid_ticks = Some(mid);
        self.last_ts_ms = Some(now_ms);

        if spread < self.config.min_spread_ticks {
            return MmQuoteAction::CancelAll {
                reason: format!(
                    "spread_too_tight ({spread} < {})",
                    self.config.min_spread_ticks
                ),
            };
        }

        let step = self.config.tick_step.max(1);
        let skew = net_yes_inventory * self.config.skew_ticks_per_contract;
        let reservation = mid - skew;
        let half_edge = (spread / 2).max(self.config.edge_inside_ticks);

        // Snap strictly passive inside [1, best_ask - step] and [best_bid + step, 9999]
        let raw_yes_bid = (reservation - half_edge).min(best_ask - step).max(step);
        let snapped_yes_bid = ((raw_yes_bid / step) * step)
            .clamp(MIN_CONTRACT_TICKS, (best_ask - step).max(MIN_CONTRACT_TICKS));

        let raw_yes_ask = (reservation + half_edge)
            .max(best_bid + step)
            .min(MAX_CONTRACT_TICKS);
        let snapped_yes_ask = (((raw_yes_ask + step - 1) / step) * step)
            .clamp((best_bid + step).min(MAX_CONTRACT_TICKS), MAX_CONTRACT_TICKS);

        // Convert YES ask into resting NO bid (`no_bid = 10_000 - yes_ask`), strictly non-crossing.
        let no_bid_ticks = (DOLLAR_TICKS - snapped_yes_ask).clamp(MIN_CONTRACT_TICKS, MAX_CONTRACT_TICKS);

        let can_buy_yes = net_yes_inventory < self.config.max_abs_inventory
            && snapped_yes_bid < best_ask;
        let can_buy_no = net_yes_inventory > -self.config.max_abs_inventory
            && (DOLLAR_TICKS - no_bid_ticks) > best_bid
            && snapped_yes_bid + no_bid_ticks < DOLLAR_TICKS;

        if !can_buy_yes && !can_buy_no {
            return MmQuoteAction::CancelAll {
                reason: "inventory_or_crossing_guard".to_string(),
            };
        }

        MmQuoteAction::Quote {
            yes_bid_ticks: if can_buy_yes { Some(snapped_yes_bid) } else { None },
            yes_qty: if can_buy_yes { self.config.quote_size } else { 0 },
            no_bid_ticks: if can_buy_no { Some(no_bid_ticks) } else { 0.into() }.filter(|_| can_buy_no),
            no_qty: if can_buy_no { self.config.quote_size } else { 0 },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BracketArbOpportunity {
    pub kind: &'static str,
    pub total_cost_ticks: i64,
    pub edge_ticks_per_set: i64,
    pub max_sets: i64,
    pub legs: Vec<(String, ContractSide, i64)>,
}

/// Scans an exhaustive set of mutually exclusive binary brackets whose payoffs sum to $1.00.
pub fn scan_exhaustive_bracket_arb(
    books: &[&KalshiL2Book],
    fee_buffer_ticks_per_leg: i64,
) -> Option<BracketArbOpportunity> {
    if books.len() < 2 {
        return None;
    }

    // Strategy 1: Buy YES across every bracket if sum(YES asks) + fees < $1.00 (10_000 ticks)
    let mut sum_yes_asks: i64 = 0;
    let mut min_yes_qty: i64 = i64::MAX;
    let mut yes_legs: Vec<(String, ContractSide, i64)> = Vec::with_capacity(books.len());
    let mut all_yes_valid = true;

    for book in books {
        if let Some((ask_px, ask_qty)) = book.best_yes_ask() {
            sum_yes_asks += ask_px;
            min_yes_qty = min_yes_qty.min(ask_qty);
            yes_legs.push((book.market_ticker.clone(), ContractSide::Yes, ask_px));
        } else {
            all_yes_valid = false;
            break;
        }
    }

    let total_fee = fee_buffer_ticks_per_leg.max(0) * books.len() as i64;
    if all_yes_valid && min_yes_qty > 0 && sum_yes_asks + total_fee < DOLLAR_TICKS {
        return Some(BracketArbOpportunity {
            kind: "BUY_ALL_YES_UNDERROUND",
            total_cost_ticks: sum_yes_asks + total_fee,
            edge_ticks_per_set: DOLLAR_TICKS - (sum_yes_asks + total_fee),
            max_sets: min_yes_qty,
            legs: yes_legs,
        });
    }

    // Strategy 2: Buy NO across every bracket if sum(NO asks) + fees < (N - 1) * $1.00
    // (Equivalently, sum(YES bids) > $1.00 + fees: guaranteed (N-1) NO legs pay $1.00 each!)
    let mut sum_no_asks: i64 = 0;
    let mut min_no_qty: i64 = i64::MAX;
    let mut no_legs: Vec<(String, ContractSide, i64)> = Vec::with_capacity(books.len());
    let mut all_no_valid = true;

    for book in books {
        if let Some((no_ask_px, no_ask_qty)) = book.best_no_ask() {
            sum_no_asks += no_ask_px;
            min_no_qty = min_no_qty.min(no_ask_qty);
            no_legs.push((book.market_ticker.clone(), ContractSide::No, no_ask_px));
        } else {
            all_no_valid = false;
            break;
        }
    }

    let guaranteed_no_payout = (books.len() as i64 - 1) * DOLLAR_TICKS;
    if all_no_valid && min_no_qty > 0 && sum_no_asks + total_fee < guaranteed_no_payout {
        return Some(BracketArbOpportunity {
            kind: "BUY_ALL_NO_OVERROUND",
            total_cost_ticks: sum_no_asks + total_fee,
            edge_ticks_per_set: guaranteed_no_payout - (sum_no_asks + total_fee),
            max_sets: min_no_qty,
            legs: no_legs,
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kalshi_l2_book_symmetry_and_deltas() {
        let mut book = KalshiL2Book::new("KXSPX-26DEC14-T6000");
        book.apply_snapshot(&[(4_800, 25), (4_700, 40)], &[(4_900, 30)], 1);
        assert_eq!(book.best_yes_bid(), Some((4_800, 25)));
        assert_eq!(book.best_yes_ask(), Some((5_100, 30))); // 10_000 - 4_900
        assert_eq!(book.yes_spread_ticks(), Some(300));
        assert_eq!(book.yes_mid_ticks(), Some(4_950));

        // Remove top NO bid -> YES ask disappears
        book.apply_delta(ContractSide::No, 4_900, -30, 2).unwrap();
        assert_eq!(book.best_yes_ask(), None);

        // Add tighter NO bid at 5_000 -> YES ask becomes 5_000
        book.apply_delta(ContractSide::No, 5_000, 15, 3).unwrap();
        assert_eq!(book.best_yes_ask(), Some((5_000, 15)));
        assert_eq!(book.yes_spread_ticks(), Some(200));
    }

    #[test]
    fn test_passive_mm_quotes_and_cancel_on_news_jump() {
        let mut book = KalshiL2Book::new("KXBTC-26DEC14-T100K");
        book.apply_snapshot(&[(4_600, 50)], &[(5_000, 50)], 1); // YES 46c / 50c (4c spread)
        let mut mm = PassiveMarketMaker::new(PassiveMmConfig::default());

        let act = mm.on_book_update(&book, 0, 1_000);
        match act {
            MmQuoteAction::Quote {
                yes_bid_ticks: Some(yb),
                no_bid_ticks: Some(nb),
                ..
            } => {
                assert!(yb < 5_000, "YES bid must be strictly passive (< best YES ask)");
                assert!(yb + nb < DOLLAR_TICKS, "YES+NO maker bids must not self-cross");
            }
            other => panic!("Expected passive two-sided quote, got {other:?}"),
        }

        // Sudden 5c news jump 150ms later -> must cancel immediately
        book.apply_snapshot(&[(5_100, 50)], &[(4_500, 50)], 2); // mid jumps 48c -> 53c (+500 ticks)
        let jump_act = mm.on_book_update(&book, 0, 1_150);
        assert!(matches!(jump_act, MmQuoteAction::CancelAll { .. }));
    }

    #[test]
    fn test_exhaustive_cross_bracket_arbitrage_underround_and_overround() {
        let mut b1 = KalshiL2Book::new("KXFED-CUT50");
        let mut b2 = KalshiL2Book::new("KXFED-CUT25");
        let mut b3 = KalshiL2Book::new("KXFED-HOLD");
        // YES asks = 20c + 45c + 30c = 95c (< $1.00 -> 5c gross edge, minus 3*50 = 1.5c fee = 3.5c net)
        b1.apply_snapshot(&[(1_800, 40)], &[(8_000, 20)], 1);
        b2.apply_snapshot(&[(4_300, 40)], &[(5_500, 15)], 1);
        b3.apply_snapshot(&[(2_800, 40)], &[(7_000, 30)], 1);

        let opp = scan_exhaustive_bracket_arb(&[&b1, &b2, &b3], 50).expect("expected underround arb");
        assert_eq!(opp.kind, "BUY_ALL_YES_UNDERROUND");
        assert_eq!(opp.max_sets, 15);
        assert_eq!(opp.edge_ticks_per_set, 350); // 10_000 - (9_500 + 150)

        // Now test overround (YES bids sum to 105c -> buy NO across all 3 brackets for 195c vs $2.00 payout)
        b1.apply_snapshot(&[(2_500, 25)], &[(7_200, 20)], 2);
        b2.apply_snapshot(&[(4_800, 12)], &[(5_000, 20)], 2);
        b3.apply_snapshot(&[(3_200, 18)], &[(6_600, 20)], 2);
        let opp2 = scan_exhaustive_bracket_arb(&[&b1, &b2, &b3], 50).expect("expected overround arb");
        assert_eq!(opp2.kind, "BUY_ALL_NO_OVERROUND");
        assert_eq!(opp2.max_sets, 12);
        assert_eq!(opp2.edge_ticks_per_set, 350); // 20_000 - (19_500 + 150)
    }

    #[test]
    fn test_kalshi_exact_parabolic_fee_math() {
        // 100 contracts @ 50c -> 0.07 * 100 * 0.5 * 0.5 = $1.75 (17_500 ticks)
        assert_eq!(kalshi_fee_ticks(100, 5_000, KALSHI_TAKER_FEE_RATE_BPS), 17_500);
        // 1 contract @ 50c -> $0.0175 -> rounds up to $0.02 (200 ticks)
        assert_eq!(kalshi_fee_ticks(1, 5_000, KALSHI_TAKER_FEE_RATE_BPS), 200);
        // 10 contracts @ 10c -> 0.07 * 10 * 0.1 * 0.9 = $0.063 -> rounds up to $0.07 (700 ticks)
        assert_eq!(kalshi_fee_ticks(10, 1_000, KALSHI_TAKER_FEE_RATE_BPS), 700);
        // Free passive maker (0 bps) -> 0 ticks
        assert_eq!(kalshi_fee_ticks(100, 5_000, 0), 0);
        // Select maker-fee series (1.75%): 100 contracts @ 50c -> $0.4375 -> $0.44 (4_400 ticks)
        assert_eq!(kalshi_fee_ticks(100, 5_000, KALSHI_MAKER_FEE_RATE_BPS), 4_400);
    }
}
