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

    /// Strict sequence-contiguous delta application. Returns Err on any sequence gap or
    /// stale/out-of-order seq (`last_seq > 0 && seq != last_seq + 1`) so WS callers can
    /// immediately trigger CANCEL_ALL + snapshot resync.
    pub fn apply_delta_strict(
        &mut self,
        side: ContractSide,
        price_ticks: i64,
        delta_qty: i64,
        seq: u64,
    ) -> Result<(), String> {
        if self.last_seq > 0 && seq != self.last_seq + 1 {
            return Err(format!(
                "kalshi_seq_gap on {}: expected {}, got {}",
                self.market_ticker,
                self.last_seq + 1,
                seq
            ));
        }
        self.apply_delta(side, price_ticks, delta_qty, seq)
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
        self.on_book_update_with_news_window(book, net_yes_inventory, now_ms, None)
    }

    /// Evaluates L2 book with scheduled macro-release safety window (`ms_to_next_release`):
    /// - Blackout `[T-5m, T+2m]` (`-120_000..=300_000 ms`): pulls all resting quotes immediately.
    /// - Warning `(T-15m, T-5m)` (`300_001..=900_000 ms`): widens passive edge by `+200 ticks` (2c).
    pub fn on_book_update_with_news_window(
        &mut self,
        book: &KalshiL2Book,
        net_yes_inventory: i64,
        now_ms: i64,
        ms_to_next_release: Option<i64>,
    ) -> MmQuoteAction {
        const PRE_NEWS_PULL_MS: i64 = 300_000;      // 5 minutes before CPI/NFP/FOMC
        const POST_NEWS_COOLDOWN_MS: i64 = 120_000; // 2 minutes after release
        const PRE_NEWS_WARN_MS: i64 = 900_000;      // 15 minutes before release
        const PRE_NEWS_WIDEN_TICKS: i64 = 200;      // +2c extra passive cushion

        let mut extra_widen_ticks: i64 = 0;
        if let Some(ms_to_rel) = ms_to_next_release {
            if ms_to_rel >= -POST_NEWS_COOLDOWN_MS && ms_to_rel <= PRE_NEWS_PULL_MS {
                return MmQuoteAction::CancelAll {
                    reason: format!("macro_release_blackout_window (ms_to_release={ms_to_rel})"),
                };
            }
            if ms_to_rel > PRE_NEWS_PULL_MS && ms_to_rel <= PRE_NEWS_WARN_MS {
                extra_widen_ticks = PRE_NEWS_WIDEN_TICKS;
            }
        }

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
        let half_edge = (spread / 2).max(self.config.edge_inside_ticks) + extra_widen_ticks;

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

/// Scans an exhaustive mutually exclusive bracket group using exact integer parabolic
/// Kalshi fees (`kalshi_fee_ticks`), preventing underpriced flat-fee buffers from flagging
/// unprofitable mid-price trades as arbs (1:1 twin of Python `scan_exhaustive_bracket_arb_exact_fees`).
pub fn scan_exhaustive_bracket_arb_exact_fees(
    books: &[&KalshiL2Book],
    eval_sets: i64,
    rate_bps: i64,
) -> Option<BracketArbOpportunity> {
    if books.len() < 2 {
        return None;
    }
    let req_sets = eval_sets.max(1);
    let eff_rate_bps = rate_bps.max(0);

    // Strategy 1: Buy YES across every bracket (payout = $1.00 per set)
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

    if all_yes_valid && min_yes_qty > 0 {
        let sets = req_sets.min(min_yes_qty);
        let total_fee_for_sets: i64 = yes_legs
            .iter()
            .map(|(_, _, px)| kalshi_fee_ticks(sets, *px, eff_rate_bps))
            .sum();
        let total_cost_for_sets = sets * sum_yes_asks + total_fee_for_sets;
        let payout_for_sets = sets * DOLLAR_TICKS;
        if total_cost_for_sets < payout_for_sets {
            let fee_per_set = (total_fee_for_sets + sets - 1) / sets;
            let total_cost_per_set = sum_yes_asks + fee_per_set;
            let edge_per_set = DOLLAR_TICKS - total_cost_per_set;
            if edge_per_set > 0 {
                return Some(BracketArbOpportunity {
                    kind: "BUY_ALL_YES_UNDERROUND",
                    total_cost_ticks: total_cost_per_set,
                    edge_ticks_per_set: edge_per_set,
                    max_sets: min_yes_qty,
                    legs: yes_legs,
                });
            }
        }
    }

    // Strategy 2: Buy NO across every bracket (payout = (N - 1) * $1.00 per set)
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

    if all_no_valid && min_no_qty > 0 {
        let sets = req_sets.min(min_no_qty);
        let total_fee_for_sets: i64 = no_legs
            .iter()
            .map(|(_, _, px)| kalshi_fee_ticks(sets, *px, eff_rate_bps))
            .sum();
        let guaranteed_no_payout = (books.len() as i64 - 1) * DOLLAR_TICKS;
        let total_cost_for_sets = sets * sum_no_asks + total_fee_for_sets;
        let payout_for_sets = sets * guaranteed_no_payout;
        if total_cost_for_sets < payout_for_sets {
            let fee_per_set = (total_fee_for_sets + sets - 1) / sets;
            let total_cost_per_set = sum_no_asks + fee_per_set;
            let edge_per_set = guaranteed_no_payout - total_cost_per_set;
            if edge_per_set > 0 {
                return Some(BracketArbOpportunity {
                    kind: "BUY_ALL_NO_OVERROUND",
                    total_cost_ticks: total_cost_per_set,
                    edge_ticks_per_set: edge_per_set,
                    max_sets: min_no_qty,
                    legs: no_legs,
                });
            }
        }
    }

    None
}

pub const SECONDS_PER_YEAR: f64 = 31_557_600.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StrikeKind {
    Greater(f64),
    Less(f64),
    Between { floor: f64, cap: f64 },
}

/// Pure-std Abramowitz & Stegun 7.1.26 approximation to erf(x) (max error < 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x / std::f64::consts::SQRT_2))
}

#[inline]
fn digital_above_prob(spot: f64, strike: f64, sigma: f64, t_years: f64, rate: f64) -> f64 {
    if spot <= 0.0 || strike <= 0.0 {
        return 0.0;
    }
    if t_years <= 0.0 || sigma <= 0.0 {
        return if spot >= strike { 1.0 } else { 0.0 };
    }
    let vol_sqrt_t = sigma * t_years.sqrt();
    if vol_sqrt_t <= 1e-12 {
        return if spot >= strike { 1.0 } else { 0.0 };
    }
    let d2 = ((spot / strike).ln() + (rate - 0.5 * sigma * sigma) * t_years) / vol_sqrt_t;
    norm_cdf(d2).clamp(0.0, 1.0)
}

/// Black-Scholes cash-or-nothing digital option probability for Greater / Less / Between brackets.
pub fn black_scholes_digital_prob(
    spot: f64,
    strike: StrikeKind,
    sigma: f64,
    seconds_to_expiry: f64,
    rate: f64,
) -> f64 {
    let t_years = (seconds_to_expiry / SECONDS_PER_YEAR).max(0.0);
    match strike {
        StrikeKind::Greater(k) => digital_above_prob(spot, k, sigma, t_years, rate),
        StrikeKind::Less(k) => (1.0 - digital_above_prob(spot, k, sigma, t_years, rate)).clamp(0.0, 1.0),
        StrikeKind::Between { floor, cap } => {
            if cap <= floor {
                return 0.0;
            }
            let p_lo = digital_above_prob(spot, floor, sigma, t_years, rate);
            let p_hi = digital_above_prob(spot, cap, sigma, t_years, rate);
            (p_lo - p_hi).clamp(0.0, 1.0)
        }
    }
}

/// Black-Scholes digital fair value snapped to Kalshi's 10,000-tick grid [MIN_CONTRACT_TICKS, MAX_CONTRACT_TICKS].
pub fn black_scholes_digital_fair_ticks(
    spot: f64,
    strike: StrikeKind,
    sigma: f64,
    seconds_to_expiry: f64,
    rate: f64,
) -> i64 {
    let prob = black_scholes_digital_prob(spot, strike, sigma, seconds_to_expiry, rate);
    let raw = (prob * DOLLAR_TICKS as f64).round() as i64;
    raw.clamp(MIN_CONTRACT_TICKS, MAX_CONTRACT_TICKS)
}

/// Solve single-strike digital implied volatility via bisection (returns None if out of range / insensitive).
pub fn implied_vol_digital(
    market_prob: f64,
    spot: f64,
    strike: StrikeKind,
    seconds_to_expiry: f64,
    rate: f64,
) -> Option<f64> {
    if !(0.02..=0.98).contains(&market_prob) || spot <= 0.0 || seconds_to_expiry <= 1.0 {
        return None;
    }
    let k = match strike {
        StrikeKind::Greater(k) | StrikeKind::Less(k) => k,
        StrikeKind::Between { .. } => return None,
    };
    // Near ATM (|ln(S/K)| tiny), N(d2) is weakly sensitive to vol; skip noisy inversions
    if (spot / k).ln().abs() < 1e-4 {
        return None;
    }
    let mut lo = 0.03_f64;
    let mut hi = 3.00_f64;
    let f_lo = black_scholes_digital_prob(spot, strike, lo, seconds_to_expiry, rate) - market_prob;
    let f_hi = black_scholes_digital_prob(spot, strike, hi, seconds_to_expiry, rate) - market_prob;
    if f_lo * f_hi > 0.0 {
        return None;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let f_mid = black_scholes_digital_prob(spot, strike, mid, seconds_to_expiry, rate) - market_prob;
        if f_mid.abs() < 1e-6 {
            return Some(mid);
        }
        if f_lo * f_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// 1:1 Rust twin of Python `EwmaBasisAnchor`: tracks slow EWMA tick offset between
/// Kalshi's settlement-index mid and raw Black-Scholes N(d2) fair value so live underlying
/// spot deltas pass cleanly into quotes without fighting futures-vs-cash basis.
#[derive(Debug, Clone, Copy)]
pub struct EwmaBasisAnchor {
    pub alpha: f64,
    pub max_abs_bias_ticks: i64,
    pub bias_ticks: f64,
    pub updates: usize,
}

impl EwmaBasisAnchor {
    pub fn new(alpha: f64, max_abs_bias_ticks: i64) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 1.0),
            max_abs_bias_ticks: max_abs_bias_ticks.max(0),
            bias_ticks: 0.0,
            updates: 0,
        }
    }

    pub fn update(&mut self, raw_fv_ticks: i64, market_mid_ticks: i64) -> f64 {
        let err = (market_mid_ticks - raw_fv_ticks)
            .clamp(-self.max_abs_bias_ticks, self.max_abs_bias_ticks) as f64;
        if self.updates == 0 {
            self.bias_ticks = err;
        } else {
            self.bias_ticks = (1.0 - self.alpha) * self.bias_ticks + self.alpha * err;
        }
        self.updates += 1;
        self.bias_ticks
    }

    pub fn adjusted_fair_ticks(&self, raw_fv_ticks: i64) -> i64 {
        (raw_fv_ticks + self.bias_ticks.round() as i64)
            .clamp(MIN_CONTRACT_TICKS, MAX_CONTRACT_TICKS)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FairValueMmConfig {
    pub half_edge_ticks: i64,
    pub tick_step: i64,
    pub quote_size: i64,
    pub max_abs_inventory: i64,
    pub skew_ticks_per_contract: i64,
    pub max_fv_divergence_ticks: i64,
    pub gamma_widen_horizon_sec: f64,
    pub max_gamma_extra_edge_ticks: i64,
    pub quadratic_skew_ticks: i64,
}

impl Default for FairValueMmConfig {
    fn default() -> Self {
        Self {
            half_edge_ticks: 150,            // 1.5c minimum edge around Black-Scholes fair value
            tick_step: 100,                  // 1c standard Kalshi tick step (use 10 for 0.1c subpenny)
            quote_size: 2,
            max_abs_inventory: 6,
            skew_ticks_per_contract: 50,     // 0.5c linear skew per open contract
            max_fv_divergence_ticks: 1500,   // 15c sanity circuit breaker (stale spot / bad strike guard)
            gamma_widen_horizon_sec: 1800.0, // Widen half-edge inside 30 min of settlement
            max_gamma_extra_edge_ticks: 150, // Up to +1.5c extra half-edge near expiry
            quadratic_skew_ticks: 15,        // Extra sign(inv)*inv^2*15 ticks to flatten near cap
        }
    }
}

/// Informed passive maker centered on live Black-Scholes fair value instead of stale book mid.
pub struct FairValueMarketMaker {
    pub config: FairValueMmConfig,
}

impl FairValueMarketMaker {
    pub fn new(config: FairValueMmConfig) -> Self {
        Self { config }
    }

    pub fn effective_half_edge_ticks(&self, seconds_to_expiry: Option<f64>) -> i64 {
        let base = self.config.half_edge_ticks.max(0);
        let Some(sec_raw) = seconds_to_expiry else {
            return base;
        };
        if self.config.gamma_widen_horizon_sec <= 0.0 || self.config.max_gamma_extra_edge_ticks <= 0 {
            return base;
        }
        let sec = sec_raw.max(0.0);
        if sec >= self.config.gamma_widen_horizon_sec {
            return base;
        }
        let frac = 1.0 - (sec / self.config.gamma_widen_horizon_sec);
        let extra = (frac * self.config.max_gamma_extra_edge_ticks as f64).round() as i64;
        base + extra.max(0)
    }

    pub fn effective_skew_ticks(&self, net_yes_inventory: i64) -> i64 {
        let linear = net_yes_inventory * self.config.skew_ticks_per_contract;
        let quad_mag =
            net_yes_inventory.abs() * net_yes_inventory.abs() * self.config.quadratic_skew_ticks.max(0);
        let quad = if net_yes_inventory > 0 {
            quad_mag
        } else if net_yes_inventory < 0 {
            -quad_mag
        } else {
            0
        };
        linear + quad
    }

    pub fn quote_around_fair_value(
        &self,
        book: &KalshiL2Book,
        fair_value_ticks: i64,
        net_yes_inventory: i64,
    ) -> MmQuoteAction {
        self.quote_around_fair_value_with_expiry(book, fair_value_ticks, net_yes_inventory, None)
    }

    pub fn quote_around_fair_value_with_expiry(
        &self,
        book: &KalshiL2Book,
        fair_value_ticks: i64,
        net_yes_inventory: i64,
        seconds_to_expiry: Option<f64>,
    ) -> MmQuoteAction {
        let (Some((best_bid, _)), Some((best_ask, _))) = (book.best_yes_bid(), book.best_yes_ask()) else {
            return MmQuoteAction::CancelAll {
                reason: "incomplete_two_sided_book".to_string(),
            };
        };
        if best_ask <= best_bid {
            return MmQuoteAction::CancelAll {
                reason: "crossed_or_locked_book".to_string(),
            };
        }
        let book_mid = (best_bid + best_ask) / 2;
        if (fair_value_ticks - book_mid).abs() > self.config.max_fv_divergence_ticks {
            return MmQuoteAction::CancelAll {
                reason: format!(
                    "fv_divergence_guard (fv={} vs mid={})",
                    fair_value_ticks, book_mid
                ),
            };
        }

        let step = self.config.tick_step.max(1);
        let half_edge = self.effective_half_edge_ticks(seconds_to_expiry);
        let skew = self.effective_skew_ticks(net_yes_inventory);
        let reservation = fair_value_ticks - skew;

        // Strictly passive YES bid: <= reservation - half_edge AND < best_ask (never crosses)
        let target_yes_bid = (reservation - half_edge).min(best_ask - step);
        let snapped_yes_bid = ((target_yes_bid / step) * step)
            .clamp(MIN_CONTRACT_TICKS, (best_ask - step).max(MIN_CONTRACT_TICKS));

        // Strictly passive YES ask: >= reservation + half_edge AND > best_bid (never crosses)
        let target_yes_ask = (reservation + half_edge).max(best_bid + step);
        let snapped_yes_ask = (((target_yes_ask + step - 1) / step) * step)
            .clamp((best_bid + step).min(MAX_CONTRACT_TICKS), MAX_CONTRACT_TICKS);

        let no_bid_ticks = (DOLLAR_TICKS - snapped_yes_ask).clamp(MIN_CONTRACT_TICKS, MAX_CONTRACT_TICKS);

        let can_buy_yes = net_yes_inventory < self.config.max_abs_inventory
            && snapped_yes_bid < best_ask
            && (snapped_yes_bid < fair_value_ticks
                || (net_yes_inventory < 0 && snapped_yes_bid <= reservation));
        let yes_ask_from_no = DOLLAR_TICKS - no_bid_ticks;
        let can_buy_no = net_yes_inventory > -self.config.max_abs_inventory
            && yes_ask_from_no > best_bid
            && (yes_ask_from_no > fair_value_ticks
                || (net_yes_inventory > 0 && yes_ask_from_no >= reservation))
            && (!can_buy_yes || (snapped_yes_bid + no_bid_ticks) < DOLLAR_TICKS);

        if !can_buy_yes && !can_buy_no {
            return MmQuoteAction::CancelAll {
                reason: "fv_edge_or_inventory_guard".to_string(),
            };
        }

        MmQuoteAction::Quote {
            yes_bid_ticks: if can_buy_yes { Some(snapped_yes_bid) } else { None },
            yes_qty: if can_buy_yes { self.config.quote_size } else { 0 },
            no_bid_ticks: if can_buy_no { Some(no_bid_ticks) } else { None },
            no_qty: if can_buy_no { self.config.quote_size } else { 0 },
        }
    }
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

    #[test]
    fn test_black_scholes_digital_pricing_iv_and_fair_value_mm() {
        // 1. BTC spot=45_000, strike=45_000, sigma=0.55, 18h=64_800s -> P slightly below 0.50 due to -0.5*sigma^2*T
        let p_atm = black_scholes_digital_prob(45_000.0, StrikeKind::Greater(45_000.0), 0.55, 64_800.0, 0.0);
        assert!(p_atm > 0.48 && p_atm < 0.50, "ATM digital prob expected ~0.495, got {p_atm}");

        // 2. Partition identity: P(S < 44_000) + P(44_000 <= S < 46_000) + P(S >= 46_000) == 1.0
        let p_lo = black_scholes_digital_prob(45_000.0, StrikeKind::Less(44_000.0), 0.55, 64_800.0, 0.0);
        let p_mid = black_scholes_digital_prob(
            45_000.0,
            StrikeKind::Between {
                floor: 44_000.0,
                cap: 46_000.0,
            },
            0.55,
            64_800.0,
            0.0,
        );
        let p_hi = black_scholes_digital_prob(45_000.0, StrikeKind::Greater(46_000.0), 0.55, 64_800.0, 0.0);
        assert!(((p_lo + p_mid + p_hi) - 1.0).abs() < 1e-6);

        // 3. Implied volatility bisection recovers sigma cleanly on OTM strike
        let strike_otm = StrikeKind::Greater(46_500.0);
        let p_otm = black_scholes_digital_prob(45_000.0, strike_otm, 0.62, 64_800.0, 0.0);
        let iv = implied_vol_digital(p_otm, 45_000.0, strike_otm, 64_800.0, 0.0).expect("expected IV");
        assert!((iv - 0.62).abs() < 1e-3, "expected IV ~0.62, got {iv}");

        // 4. FairValueMarketMaker pulls stale ask up when spot jumps BEFORE Kalshi book catches up!
        let mut book = KalshiL2Book::new("KXBTCD-TEST");
        book.apply_snapshot(&[(4_600, 20)], &[(5_000, 20)], 1); // Stale Kalshi book: 46c / 50c (mid 48c)
        let mm = FairValueMarketMaker::new(FairValueMmConfig::default());
        // Spot jumped -> live Black-Scholes FV is now 52c (5200 ticks), 4c above stale mid!
        let act = mm.quote_around_fair_value(&book, 5_200, 0);
        match act {
            MmQuoteAction::Quote {
                yes_bid_ticks: Some(yb),
                no_bid_ticks: Some(nb),
                ..
            } => {
                // Bid steps up strictly passive to 49c (< best_ask 50c), ask jumps to 54c (NO bid 46c) -> protects against sniper!
                assert_eq!(yb, 4_900);
                assert!(DOLLAR_TICKS - nb >= 5_300);
            }
            other => panic!("Expected informed FV quote, got {other:?}"),
        }

        // 5. EwmaBasisAnchor removes static futures-vs-cash basis while passing live spot jumps through
        let mut basis = EwmaBasisAnchor::new(0.15, 600);
        basis.update(4_800, 5_050); // +2.5c basis between ES=F BS model and SPX settlement mid
        assert_eq!(basis.adjusted_fair_ticks(4_800), 5_050);
        // Spot jumps +3c -> adjusted FV jumps +3c immediately to 53.5c
        assert_eq!(basis.adjusted_fair_ticks(5_100), 5_350);

        // 6. Gamma-aware half-edge widening & quadratic inventory flattening at max short (-6)
        assert_eq!(mm.effective_half_edge_ticks(Some(3_600.0)), 150);
        assert_eq!(mm.effective_half_edge_ticks(Some(900.0)), 225); // halfway into 30-min horizon
        assert_eq!(mm.effective_skew_ticks(-6), -840); // -300 linear + -540 quadratic
        let mut book_flat = KalshiL2Book::new("KXINXU-26DEC15H1600-T7000");
        book_flat.apply_snapshot(&[(5_700, 20)], &[(4_100, 20)], 1); // 57c / 59c
        let flat_act = mm.quote_around_fair_value_with_expiry(&book_flat, 5_800, -6, Some(900.0));
        match flat_act {
            MmQuoteAction::Quote {
                yes_bid_ticks: Some(yb),
                no_bid_ticks: None,
                ..
            } => {
                // At max short (-6), must actively bid 58c (<= reservation, < best_ask 59c) to flatten, no NO bid
                assert_eq!(yb, 5_800);
            }
            other => panic!("Expected inventory-flattening YES bid only, got {other:?}"),
        }
    }

    #[test]
    fn test_apply_delta_strict_rejects_seq_gap_and_exact_fee_arb_blocks_false_arbs() {
        // 1. Strict sequence-gap check: contiguous ok, gap or duplicate rejected without mutating book
        let mut book = KalshiL2Book::new("KXSPX-SEQ");
        book.apply_snapshot(&[(4_800, 25)], &[(5_000, 30)], 10);
        assert!(book.apply_delta_strict(ContractSide::Yes, 4_800, 5, 11).is_ok());
        assert_eq!(book.best_yes_bid(), Some((4_800, 30)));
        assert_eq!(book.last_seq, 11);

        // Sequence gap (11 -> 13) MUST return Err and leave book untouched
        let gap_err = book.apply_delta_strict(ContractSide::Yes, 4_800, -30, 13);
        assert!(gap_err.is_err());
        assert_eq!(book.best_yes_bid(), Some((4_800, 30)));
        assert_eq!(book.last_seq, 11);

        // Duplicate/stale sequence (11 -> 11) MUST also return Err
        assert!(book.apply_delta_strict(ContractSide::No, 5_000, -10, 11).is_err());
        assert_eq!(book.best_no_bid(), Some((5_000, 30)));

        // 2. Exact parabolic taker fees reject false 98c underround that 50-tick flat fee accepted
        let mut b1 = KalshiL2Book::new("KXFED-A");
        let mut b2 = KalshiL2Book::new("KXFED-B");
        let mut b3 = KalshiL2Book::new("KXFED-C");
        // YES asks = 30c + 35c + 33c = 98c (200 ticks gross edge)
        b1.apply_snapshot(&[(2_800, 20)], &[(7_000, 20)], 1);
        b2.apply_snapshot(&[(3_300, 20)], &[(6_500, 20)], 1);
        b3.apply_snapshot(&[(3_100, 20)], &[(6_700, 20)], 1);
        // Flat 50 ticks/leg (= 150 ticks) falsely sees +50 tick arb:
        assert!(scan_exhaustive_bracket_arb(&[&b1, &b2, &b3], 50).is_some());
        // Exact parabolic taker fees (700 bps): 10 sets cost ~4.7c/set in fees -> NO arb!
        assert!(scan_exhaustive_bracket_arb_exact_fees(&[&b1, &b2, &b3], 10, KALSHI_TAKER_FEE_RATE_BPS).is_none());

        // True deep underround (20c + 40c + 30c = 90c -> 10c gross > ~4.5c taker fees) STILL triggers!
        b1.apply_snapshot(&[(1_800, 20)], &[(8_000, 20)], 2);
        b2.apply_snapshot(&[(3_800, 20)], &[(6_000, 15)], 2);
        b3.apply_snapshot(&[(2_800, 20)], &[(7_000, 25)], 2);
        let real_arb = scan_exhaustive_bracket_arb_exact_fees(&[&b1, &b2, &b3], 10, KALSHI_TAKER_FEE_RATE_BPS)
            .expect("expected real arb after exact taker fees");
        assert_eq!(real_arb.kind, "BUY_ALL_YES_UNDERROUND");
        assert_eq!(real_arb.max_sets, 15);
        assert!(real_arb.edge_ticks_per_set > 0 && real_arb.edge_ticks_per_set < 1_000);
    }
}
