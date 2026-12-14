//! Unified broker-agnostic deterministic execution state machine
//! (1:1 mirror of `src/schwab_bot/engine/strategy_core.py`).
//! Zero external crates (`std` only) — ready for colocated DMA/FIX deployment.

use std::collections::{BTreeMap, BTreeSet};

use crate::execution_port::{
    ExecutionPort, FillEvent, OpenOrderView, OrderSide, OrderSubmitMeta,
};
use crate::incremental::{BarEvent, BarSignal, QuoteEvent, SignalEngine};
use crate::session::SessionPolicy;
use crate::ticks::{
    dollars_to_ticks, marketable_buy_limit_ticks, marketable_sell_limit_ticks, notional_ticks,
    price_to_ticks, stop_price_ticks, target_price_ticks,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountMode {
    OptionACashT1,
    OptionBHighTurnover1x,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitEventType {
    ExitProfit,
    ExitStop,
    ExitEod,
}

#[derive(Debug, Clone)]
pub struct CoreConfig {
    pub mode: AccountMode,
    pub max_price_ticks: i64,
    pub target_slots: i64,
    pub min_slot_notional_ticks: i64,
    pub max_spread_pct: f64,
    pub min_reward_to_cost_ratio: f64,
    pub max_quote_age_ms: i64,
    pub max_exit_slippage_pct: f64,
    pub commission_ticks: i64,
    pub max_hold_bars: usize,
    pub stop_pct: f64,
    pub trailing_stop: bool,
    pub max_exit_reprices: usize,
    pub session_policy: SessionPolicy,
}

impl Default for CoreConfig {
    fn default() -> Self {
        Self {
            mode: AccountMode::OptionACashT1,
            max_price_ticks: 80_000, // $8.00
            target_slots: 10,
            min_slot_notional_ticks: 2_000_000, // $200.00
            max_spread_pct: 0.015,
            min_reward_to_cost_ratio: 2.5,
            max_quote_age_ms: 5_000,
            max_exit_slippage_pct: 0.005,
            commission_ticks: 0, // $0.00 national exchange
            max_hold_bars: 0,
            stop_pct: 0.01,
            trailing_stop: false,
            max_exit_reprices: 3,
            session_policy: SessionPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreAuditEvent {
    pub event_type: String,
    pub order_id: String,
    pub shares: i64,
    pub price_ticks: i64,
    pub reason: String,
}

#[derive(Debug, Clone)]
struct PendingExitDecision {
    event_type: ExitEventType,
    limit_price_ticks: i64,
    reason: String,
}

#[derive(Debug, Clone)]
struct PendingEntryDecision {
    target_move_ticks: i64,
    stop_price_ticks: Option<i64>,
    reason: String,
}

/// Deterministic Rust execution state machine matching Python `StrategyCore` 1:1.
pub struct StrategyCore {
    pub symbol: String,
    pub venue: String,
    pub strategy_name: String,
    pub config: CoreConfig,
    signal_engine: Box<dyn SignalEngine>,

    // Cash T+1 tracking (in $0.0001 ticks)
    pub available_settled_cash_ticks: i64,
    reserved_by_order: BTreeMap<String, i64>,
    unsettled_proceeds_ticks: i64,
    pub realized_pnl_ticks: i64,
    pub symbol_locked: bool,

    last_quote: Option<QuoteEvent>,
    pending_entry_order_id: Option<String>,
    pending_entry_decision: Option<PendingEntryDecision>,
    pending_exit_order_id: Option<String>,
    pending_exit_event_type: Option<ExitEventType>,
    pending_exit_reason: String,
    active_exit_limit_ticks: Option<i64>,
    exit_reprice_attempts: usize,
    pending_exit_reprice: Option<(PendingExitDecision, QuoteEvent)>,
    eod_reprice_quote: Option<QuoteEvent>,

    entry_commission_charged: bool,
    exit_commission_charged: bool,
    active_entry_price_ticks: Option<i64>,
    active_entry_qty: i64,
    active_entry_cost_ticks: i64,
    active_target_ticks: Option<i64>,
    active_stop_ticks: Option<i64>,
    active_highest_ticks: Option<i64>,
    active_bars_held: usize,

    pub audit_events: Vec<CoreAuditEvent>,
    pub reserved_orders: BTreeSet<String>,
}

impl StrategyCore {
    pub fn new(
        symbol: &str,
        venue: &str,
        strategy_name: &str,
        config: CoreConfig,
        signal_engine: Box<dyn SignalEngine>,
        initial_settled_cash_ticks: i64,
    ) -> Self {
        Self {
            symbol: symbol.trim().to_uppercase(),
            venue: venue.trim().to_uppercase(),
            strategy_name: strategy_name.to_string(),
            config,
            signal_engine,
            available_settled_cash_ticks: initial_settled_cash_ticks,
            reserved_by_order: BTreeMap::new(),
            unsettled_proceeds_ticks: 0,
            realized_pnl_ticks: 0,
            symbol_locked: false,
            last_quote: None,
            pending_entry_order_id: None,
            pending_entry_decision: None,
            pending_exit_order_id: None,
            pending_exit_event_type: None,
            pending_exit_reason: String::new(),
            active_exit_limit_ticks: None,
            exit_reprice_attempts: 0,
            pending_exit_reprice: None,
            eod_reprice_quote: None,
            entry_commission_charged: false,
            exit_commission_charged: false,
            active_entry_price_ticks: None,
            active_entry_qty: 0,
            active_entry_cost_ticks: 0,
            active_target_ticks: None,
            active_stop_ticks: None,
            active_highest_ticks: None,
            active_bars_held: 0,
            audit_events: Vec::new(),
            reserved_orders: BTreeSet::new(),
        }
    }

    pub fn settle_unsettled_cash(&mut self) {
        self.available_settled_cash_ticks += self.unsettled_proceeds_ticks;
        self.unsettled_proceeds_ticks = 0;
    }

    pub fn on_quote_tick<P: ExecutionPort>(
        &mut self,
        quote: &QuoteEvent,
        et_sec: u32,
        et_weekday: u8,
        is_trading_day: bool,
        port: &mut P,
    ) {
        if quote.bid_ticks <= 0 || quote.ask_ticks <= 0 || quote.ask_ticks < quote.bid_ticks {
            return;
        }
        self.last_quote = Some(quote.clone());

        if self.config.session_policy.should_flatten(et_sec, et_weekday) {
            self.enforce_eod_flat(quote, port);
            return;
        }

        let open_qty = port.get_open_position_qty(&self.symbol, &self.strategy_name);
        if open_qty > 0 {
            self.update_trailing_stop_ticks(quote.bid_ticks);
            let open_orders = port.get_open_orders(&self.symbol, &self.strategy_name);
            if self.pending_exit_order_id.is_some() || !open_orders.is_empty() {
                self.maybe_reprice_active_exit(quote, &open_orders, port);
                return;
            }
            if let Some(stop_t) = self.active_stop_ticks {
                if quote.bid_ticks <= stop_t {
                    if let Ok(lim) = self.marketable_exit_ticks(quote.bid_ticks, port) {
                        self.submit_exit(
                            ExitEventType::ExitStop,
                            lim,
                            "Quote bid hit stop".to_string(),
                            open_qty,
                            port,
                            false,
                        );
                    }
                    return;
                }
            }
            if let Some(target_t) = self.active_target_ticks {
                if quote.bid_ticks >= target_t {
                    if let Ok(lim) = self.marketable_exit_ticks(quote.bid_ticks, port) {
                        self.submit_exit(
                            ExitEventType::ExitProfit,
                            lim,
                            "Quote bid reached target".to_string(),
                            open_qty,
                            port,
                            false,
                        );
                    }
                }
            }
            return;
        }

        if !self.is_flat_and_idle(port)
            || !self
                .config
                .session_policy
                .is_entry_allowed(et_sec, et_weekday, is_trading_day)
        {
            return;
        }

        let min_inc = port.min_price_increment_ticks(&self.symbol);
        if let Some(q_sig) = self.signal_engine.evaluate_quote_entry(quote, min_inc) {
            self.try_submit_entry(
                q_sig.limit_price_ticks,
                q_sig.target_move_ticks,
                Some(q_sig.stop_price_ticks),
                q_sig.reason,
                quote,
                port,
            );
        }
    }

    pub fn on_bar<P: ExecutionPort>(
        &mut self,
        bar: &BarEvent,
        is_trading_day: bool,
        port: &mut P,
    ) {
        let quote = self.quote_for_bar(bar);
        let sig: BarSignal = self.signal_engine.on_bar(bar);

        if self
            .config
            .session_policy
            .should_flatten(bar.et_seconds_from_midnight, bar.et_weekday)
        {
            self.enforce_eod_flat(&quote, port);
            return;
        }

        let open_qty = port.get_open_position_qty(&self.symbol, &self.strategy_name);
        if open_qty > 0 {
            self.active_bars_held += 1;
            if let Ok(high_t) = price_to_ticks(bar.high) {
                self.update_trailing_stop_ticks(high_t);
            }
            let open_orders = port.get_open_orders(&self.symbol, &self.strategy_name);
            if self.pending_exit_order_id.is_none() && open_orders.is_empty() {
                if let Some(exit_dec) = self.check_bar_exit(bar, &quote, &sig, port) {
                    self.submit_exit(
                        exit_dec.event_type,
                        exit_dec.limit_price_ticks,
                        exit_dec.reason,
                        open_qty,
                        port,
                        false,
                    );
                }
            } else {
                self.maybe_reprice_active_exit(&quote, &open_orders, port);
            }
            return;
        }

        if !self.is_flat_and_idle(port)
            || !self.config.session_policy.is_entry_allowed(
                bar.et_seconds_from_midnight,
                bar.et_weekday,
                is_trading_day,
            )
        {
            return;
        }

        if sig.enter_long {
            let min_inc = port.min_price_increment_ticks(&self.symbol);
            let limit_ticks = match marketable_buy_limit_ticks(quote.ask_ticks, min_inc) {
                Ok(t) => t,
                Err(_) => return,
            };
            let target_ticks = dollars_to_ticks(sig.target_move_per_share).unwrap_or(0).max(0);
            let stop_ticks = if sig.stop_pct > 0.0 {
                stop_price_ticks(limit_ticks, sig.stop_pct).ok()
            } else {
                None
            };
            self.try_submit_entry(
                limit_ticks,
                target_ticks,
                stop_ticks,
                sig.reason,
                &quote,
                port,
            );
        }
    }

    pub fn on_order_filled<P: ExecutionPort>(&mut self, fill: &FillEvent, port: &mut P) {
        match fill.side {
            OrderSide::Buy => self.handle_buy_fill(fill),
            OrderSide::Sell => self.handle_sell_fill(fill, port),
        }
    }

    pub fn on_order_canceled<P: ExecutionPort>(&mut self, order_id: &str, port: &mut P) {
        self.handle_order_terminal(order_id, None, port);
    }

    pub fn on_order_rejected<P: ExecutionPort>(
        &mut self,
        order_id: &str,
        reason: &str,
        port: &mut P,
    ) {
        self.handle_order_terminal(order_id, Some(reason), port);
    }

    fn handle_buy_fill(&mut self, fill: &FillEvent) {
        let comm = if !self.entry_commission_charged {
            self.entry_commission_charged = true;
            self.config.commission_ticks
        } else {
            0
        };
        let fill_cost = notional_ticks(fill.fill_qty, fill.fill_price_ticks).unwrap_or(0) + comm;
        if let Some(rem) = self.reserved_by_order.get_mut(&fill.order_id) {
            let spent = fill_cost;
            if fill.is_final {
                let reserved_left = *rem;
                self.available_settled_cash_ticks += (reserved_left - spent).max(0);
                self.reserved_by_order.remove(&fill.order_id);
                self.reserved_orders.remove(&fill.order_id);
            } else {
                *rem = (*rem - spent).max(0);
            }
        }

        let prev_qty = self.active_entry_qty;
        let new_qty = prev_qty + fill.fill_qty;
        self.active_entry_cost_ticks += fill_cost;
        self.active_entry_qty = new_qty;
        self.active_entry_price_ticks = Some(match self.active_entry_price_ticks {
            None if prev_qty == 0 => fill.fill_price_ticks,
            Some(avg) if new_qty > 0 => {
                ((avg * prev_qty + fill.fill_price_ticks * fill.fill_qty) / new_qty).max(1)
            }
            _ => fill.fill_price_ticks,
        });
        let avg_entry_ticks = self.active_entry_price_ticks.unwrap_or(fill.fill_price_ticks);
        self.active_highest_ticks = Some(
            self.active_highest_ticks
                .unwrap_or(avg_entry_ticks)
                .max(fill.fill_price_ticks),
        );

        if let Some(dec) = &self.pending_entry_decision {
            self.active_target_ticks =
                target_price_ticks(avg_entry_ticks, dec.target_move_ticks).ok();
            if dec.stop_price_ticks.is_some() {
                self.active_stop_ticks = if self.config.stop_pct > 0.0 {
                    stop_price_ticks(avg_entry_ticks, self.config.stop_pct).ok()
                } else {
                    dec.stop_price_ticks
                };
            }
        }
        if prev_qty == 0 {
            self.active_bars_held = 0;
        }

        self.audit_events.push(CoreAuditEvent {
            event_type: "ENTRY_FILLED".to_string(),
            order_id: fill.order_id.clone(),
            shares: fill.fill_qty,
            price_ticks: fill.fill_price_ticks,
            reason: self
                .pending_entry_decision
                .as_ref()
                .map(|d| d.reason.clone())
                .unwrap_or_else(|| "entry filled".to_string()),
        });

        if fill.is_final {
            self.pending_entry_order_id = None;
            self.pending_entry_decision = None;
        }
    }

    fn handle_sell_fill<P: ExecutionPort>(&mut self, fill: &FillEvent, port: &P) {
        let comm = if !self.exit_commission_charged {
            self.exit_commission_charged = true;
            self.config.commission_ticks
        } else {
            0
        };
        let gross = notional_ticks(fill.fill_qty, fill.fill_price_ticks).unwrap_or(0);
        let net_proceeds = gross - comm;
        if self.config.mode == AccountMode::OptionACashT1 {
            if net_proceeds >= 0 {
                self.unsettled_proceeds_ticks += net_proceeds;
            } else {
                self.available_settled_cash_ticks += net_proceeds;
            }
        } else {
            self.available_settled_cash_ticks += net_proceeds;
        }

        let entry_portion = if self.active_entry_qty > 0 {
            (self.active_entry_cost_ticks * fill.fill_qty) / self.active_entry_qty
        } else {
            gross
        };
        self.active_entry_cost_ticks = (self.active_entry_cost_ticks - entry_portion).max(0);
        self.active_entry_qty = (self.active_entry_qty - fill.fill_qty).max(0);
        self.realized_pnl_ticks += net_proceeds - entry_portion;

        let ev_name = match self.pending_exit_event_type {
            Some(ExitEventType::ExitProfit) => "EXIT_PROFIT",
            Some(ExitEventType::ExitStop) => "EXIT_STOP",
            Some(ExitEventType::ExitEod) => "EXIT_EOD",
            None => {
                if fill.fill_price_ticks >= self.active_entry_price_ticks.unwrap_or(fill.fill_price_ticks) {
                    "EXIT_PROFIT"
                } else {
                    "EXIT_STOP"
                }
            }
        };
        self.audit_events.push(CoreAuditEvent {
            event_type: ev_name.to_string(),
            order_id: fill.order_id.clone(),
            shares: fill.fill_qty,
            price_ticks: fill.fill_price_ticks,
            reason: self.pending_exit_reason.clone(),
        });

        if fill.is_final {
            self.pending_exit_order_id = None;
            self.pending_exit_event_type = None;
            self.pending_exit_reason.clear();
            self.active_exit_limit_ticks = None;
        }
        if port.get_open_position_qty(&self.symbol, &self.strategy_name) == 0 {
            self.reset_active_position_state();
            if port.get_open_orders(&self.symbol, &self.strategy_name).is_empty() {
                self.symbol_locked = false;
            }
        }
    }

    fn handle_order_terminal<P: ExecutionPort>(
        &mut self,
        order_id: &str,
        rejected_reason: Option<&str>,
        port: &mut P,
    ) {
        if self.pending_entry_order_id.as_deref() == Some(order_id) {
            if let Some(released) = self.reserved_by_order.remove(order_id) {
                self.available_settled_cash_ticks += released;
                self.reserved_orders.remove(order_id);
            }
            if port.get_open_position_qty(&self.symbol, &self.strategy_name) == 0
                && port.get_open_orders(&self.symbol, &self.strategy_name).is_empty()
            {
                self.symbol_locked = false;
            }
            if let Some(rej) = rejected_reason {
                self.audit_events.push(CoreAuditEvent {
                    event_type: "SKIPPED_RISK_LIMIT".to_string(),
                    order_id: order_id.to_string(),
                    shares: 0,
                    price_ticks: 0,
                    reason: rej.to_string(),
                });
            }
            self.pending_entry_order_id = None;
            self.pending_entry_decision = None;
            return;
        }

        if self.pending_exit_order_id.as_deref() == Some(order_id)
            || self.eod_reprice_quote.is_some()
            || self.pending_exit_reprice.is_some()
        {
            if self.pending_exit_order_id.as_deref() == Some(order_id) {
                self.pending_exit_order_id = None;
                self.pending_exit_event_type = None;
                self.pending_exit_reason.clear();
                self.active_exit_limit_ticks = None;
            }
            if rejected_reason.is_some() {
                self.eod_reprice_quote = None;
                self.pending_exit_reprice = None;
                return;
            }
            let has_sell = port
                .get_open_orders(&self.symbol, &self.strategy_name)
                .iter()
                .any(|o| o.side == OrderSide::Sell);
            let open_qty = port.get_open_position_qty(&self.symbol, &self.strategy_name);
            if let Some(q) = self.eod_reprice_quote.take() {
                self.pending_exit_reprice = None;
                if !has_sell && open_qty > 0 {
                    if let Ok(lim) = self.marketable_exit_ticks(q.bid_ticks, port) {
                        self.submit_exit(
                            ExitEventType::ExitEod,
                            lim,
                            "EOD flat exit".to_string(),
                            open_qty,
                            port,
                            false,
                        );
                    }
                }
            } else if let Some((dec, _q)) = self.pending_exit_reprice.take() {
                if !has_sell && open_qty > 0 {
                    self.submit_exit(
                        dec.event_type,
                        dec.limit_price_ticks,
                        dec.reason,
                        open_qty,
                        port,
                        true,
                    );
                }
            }
        }
    }

    fn try_submit_entry<P: ExecutionPort>(
        &mut self,
        limit_ticks: i64,
        target_move_ticks: i64,
        stop_ticks: Option<i64>,
        reason: String,
        quote: &QuoteEvent,
        port: &mut P,
    ) {
        if quote.bid_ticks <= 0 || quote.ask_ticks <= 0 || quote.ask_ticks < quote.bid_ticks {
            return;
        }
        if limit_ticks <= 0 || limit_ticks >= self.config.max_price_ticks {
            return;
        }
        let avail_ticks = match self.config.mode {
            AccountMode::OptionACashT1 => self.available_settled_cash_ticks,
            AccountMode::OptionBHighTurnover1x => {
                let m = port.get_account_metrics(&self.symbol, quote.bid_ticks, quote.ask_ticks);
                (m.current_equity_ticks - m.open_long_market_value_ticks - m.open_buy_reserves_ticks)
                    .max(0)
            }
        };
        if avail_ticks < self.config.min_slot_notional_ticks {
            return;
        }
        let active_slots = (avail_ticks / self.config.min_slot_notional_ticks)
            .min(self.config.target_slots)
            .max(1);
        let slot_budget_ticks = avail_ticks / active_slots;
        let shares = slot_budget_ticks / limit_ticks;
        if shares <= 0 {
            return;
        }

        // Integer-tick cost gate
        let spread_ticks = (quote.ask_ticks - quote.bid_ticks).max(0);
        let spread_pct = spread_ticks as f64 / quote.ask_ticks as f64;
        if quote.ask_ticks >= self.config.max_price_ticks
            || spread_pct > self.config.max_spread_pct + 1e-12
            || target_move_ticks <= 0
        {
            self.audit_events.push(CoreAuditEvent {
                event_type: "SKIPPED_COST_GATE".to_string(),
                order_id: String::new(),
                shares,
                price_ticks: limit_ticks,
                reason: "cost gate failed".to_string(),
            });
            return;
        }
        let rt_cost_ticks =
            notional_ticks(shares, spread_ticks).unwrap_or(0) + 2 * self.config.commission_ticks;
        let gross_ticks = notional_ticks(shares, target_move_ticks).unwrap_or(0);
        if (gross_ticks as f64) + 1e-9 < (rt_cost_ticks as f64) * self.config.min_reward_to_cost_ratio
        {
            self.audit_events.push(CoreAuditEvent {
                event_type: "SKIPPED_COST_GATE".to_string(),
                order_id: String::new(),
                shares,
                price_ticks: limit_ticks,
                reason: "reward/cost ratio below min".to_string(),
            });
            return;
        }

        let required_ticks =
            notional_ticks(shares, limit_ticks).unwrap_or(0) + self.config.commission_ticks;
        if self.config.mode == AccountMode::OptionACashT1
            && self.available_settled_cash_ticks < required_ticks
        {
            self.audit_events.push(CoreAuditEvent {
                event_type: "SKIPPED_T1_CASH".to_string(),
                order_id: String::new(),
                shares,
                price_ticks: limit_ticks,
                reason: "insufficient T+1 settled cash".to_string(),
            });
            return;
        }

        let order_id = port.next_order_id(OrderSide::Buy);
        self.symbol_locked = true;
        if self.config.mode == AccountMode::OptionACashT1 {
            self.available_settled_cash_ticks -= required_ticks;
            self.reserved_by_order
                .insert(order_id.clone(), required_ticks);
            self.reserved_orders.insert(order_id.clone());
        }
        self.entry_commission_charged = false;
        self.pending_entry_order_id = Some(order_id.clone());
        self.pending_entry_decision = Some(PendingEntryDecision {
            target_move_ticks,
            stop_price_ticks: stop_ticks,
            reason,
        });

        let meta = OrderSubmitMeta {
            symbol: self.symbol.clone(),
            venue: self.venue.clone(),
            strategy: self.strategy_name.clone(),
            target_move_ticks,
            order_session: self.config.session_policy.order_session,
        };
        let ack = port.submit_limit_order(&order_id, OrderSide::Buy, shares, limit_ticks, false, &meta);
        if !ack.accepted {
            let rej = ack.reject_reason.as_deref().unwrap_or("rejected");
            self.handle_order_terminal(&order_id, Some(rej), port);
        }
    }

    fn submit_exit<P: ExecutionPort>(
        &mut self,
        event_type: ExitEventType,
        limit_ticks: i64,
        reason: String,
        shares: i64,
        port: &mut P,
        is_reprice: bool,
    ) {
        let order_id = port.next_order_id(OrderSide::Sell);
        self.exit_commission_charged = false;
        self.pending_exit_order_id = Some(order_id.clone());
        self.pending_exit_event_type = Some(event_type);
        self.pending_exit_reason = reason;
        self.active_exit_limit_ticks = Some(limit_ticks);
        if !is_reprice {
            self.exit_reprice_attempts = 0;
        }
        let meta = OrderSubmitMeta {
            symbol: self.symbol.clone(),
            venue: self.venue.clone(),
            strategy: self.strategy_name.clone(),
            target_move_ticks: 0,
            order_session: self.config.session_policy.order_session,
        };
        let ack =
            port.submit_limit_order(&order_id, OrderSide::Sell, shares, limit_ticks, true, &meta);
        if !ack.accepted {
            let rej = ack.reject_reason.as_deref().unwrap_or("rejected");
            self.handle_order_terminal(&order_id, Some(rej), port);
        }
    }

    fn maybe_reprice_active_exit<P: ExecutionPort>(
        &mut self,
        quote: &QuoteEvent,
        open_orders: &[OpenOrderView],
        port: &mut P,
    ) {
        let active_lim = match self.active_exit_limit_ticks {
            Some(l) => l,
            None => return,
        };
        let ev_type = match self.pending_exit_event_type {
            Some(t @ (ExitEventType::ExitStop | ExitEventType::ExitProfit)) => t,
            _ => return,
        };
        if self.exit_reprice_attempts >= self.config.max_exit_reprices
            || self.pending_exit_reprice.is_some()
            || self.eod_reprice_quote.is_some()
            || quote.bid_ticks >= active_lim
        {
            return;
        }
        if open_orders
            .iter()
            .any(|o| o.side == OrderSide::Sell && o.is_inflight)
        {
            return;
        }
        let sell_ids: Vec<String> = open_orders
            .iter()
            .filter(|o| o.side == OrderSide::Sell && !o.is_pending_cancel)
            .map(|o| o.order_id.clone())
            .collect();
        if sell_ids.is_empty() {
            return;
        }
        let new_lim = match self.marketable_exit_ticks(quote.bid_ticks, port) {
            Ok(l) if l < active_lim => l,
            _ => return,
        };
        self.exit_reprice_attempts += 1;
        let dec = PendingExitDecision {
            event_type: ev_type,
            limit_price_ticks: new_lim,
            reason: format!("{} [Reprice #{}]", self.pending_exit_reason, self.exit_reprice_attempts),
        };
        self.pending_exit_reprice = Some((dec, quote.clone()));
        for oid in sell_ids {
            port.cancel_order(&oid);
        }
    }

    fn check_bar_exit<P: ExecutionPort>(
        &self,
        bar: &BarEvent,
        quote: &QuoteEvent,
        sig: &BarSignal,
        port: &P,
    ) -> Option<PendingExitDecision> {
        let lim = self.marketable_exit_ticks(quote.bid_ticks, port).ok()?;
        let low_t = price_to_ticks(bar.low).unwrap_or(quote.bid_ticks);
        let close_t = price_to_ticks(bar.close).unwrap_or(quote.bid_ticks);
        if let Some(stop_t) = self.active_stop_ticks {
            if low_t <= stop_t || close_t <= stop_t {
                return Some(PendingExitDecision {
                    event_type: ExitEventType::ExitStop,
                    limit_price_ticks: lim,
                    reason: "Stop triggered".to_string(),
                });
            }
        }
        if let Some(target_t) = self.active_target_ticks {
            if close_t >= target_t {
                return Some(PendingExitDecision {
                    event_type: ExitEventType::ExitProfit,
                    limit_price_ticks: lim,
                    reason: "Profit target reached".to_string(),
                });
            }
        }
        if self.config.max_hold_bars > 0 && self.active_bars_held >= self.config.max_hold_bars {
            let ev = if close_t >= self.active_entry_price_ticks.unwrap_or(close_t) {
                ExitEventType::ExitProfit
            } else {
                ExitEventType::ExitStop
            };
            return Some(PendingExitDecision {
                event_type: ev,
                limit_price_ticks: lim,
                reason: format!("Max hold {} bars reached", self.config.max_hold_bars),
            });
        }
        if sig.exit_long {
            let ev = if close_t >= self.active_entry_price_ticks.unwrap_or(close_t) {
                ExitEventType::ExitProfit
            } else {
                ExitEventType::ExitStop
            };
            return Some(PendingExitDecision {
                event_type: ev,
                limit_price_ticks: lim,
                reason: sig.reason.clone(),
            });
        }
        None
    }

    fn enforce_eod_flat<P: ExecutionPort>(&mut self, quote: &QuoteEvent, port: &mut P) {
        self.pending_exit_reprice = None;
        let open_orders = port.get_open_orders(&self.symbol, &self.strategy_name);
        if let Some(ref entry_id) = self.pending_entry_order_id {
            for o in &open_orders {
                if o.order_id == *entry_id && !o.is_pending_cancel {
                    port.cancel_order(&o.order_id);
                }
            }
        }
        let open_qty = port.get_open_position_qty(&self.symbol, &self.strategy_name);
        if open_qty <= 0 {
            return;
        }
        let eod_lim = match self.marketable_exit_ticks(quote.bid_ticks, port) {
            Ok(l) => l,
            Err(_) => return,
        };
        let open_sells: Vec<&OpenOrderView> = open_orders
            .iter()
            .filter(|o| o.side == OrderSide::Sell && !o.is_inflight)
            .collect();
        if !open_sells.is_empty() {
            let stale: Vec<String> = open_sells
                .iter()
                .filter(|o| {
                    !o.is_pending_cancel
                        && (self.pending_exit_event_type != Some(ExitEventType::ExitEod)
                            || o.limit_price_ticks > eod_lim)
                })
                .map(|o| o.order_id.clone())
                .collect();
            if !stale.is_empty() {
                self.eod_reprice_quote = Some(quote.clone());
                for oid in stale {
                    port.cancel_order(&oid);
                }
            }
            return;
        }
        if open_orders
            .iter()
            .any(|o| o.side == OrderSide::Sell && o.is_inflight)
        {
            return;
        }
        self.submit_exit(
            ExitEventType::ExitEod,
            eod_lim,
            "EOD flat exit".to_string(),
            open_qty,
            port,
            false,
        );
    }

    fn marketable_exit_ticks<P: ExecutionPort>(&self, bid_ticks: i64, port: &P) -> Result<i64, String> {
        marketable_sell_limit_ticks(
            bid_ticks,
            self.config.max_exit_slippage_pct,
            port.min_price_increment_ticks(&self.symbol),
        )
    }

    fn update_trailing_stop_ticks(&mut self, high_ticks: i64) {
        if !self.config.trailing_stop || self.config.stop_pct <= 0.0 {
            return;
        }
        let hi = self.active_highest_ticks.unwrap_or(high_ticks).max(high_ticks);
        self.active_highest_ticks = Some(hi);
        if let Ok(trail) = stop_price_ticks(hi, self.config.stop_pct) {
            self.active_stop_ticks = Some(self.active_stop_ticks.unwrap_or(0).max(trail));
        }
    }

    fn is_flat_and_idle<P: ExecutionPort>(&self, port: &P) -> bool {
        port.get_open_position_qty(&self.symbol, &self.strategy_name) == 0
            && self.pending_entry_order_id.is_none()
            && port.get_open_orders(&self.symbol, &self.strategy_name).is_empty()
    }

    fn quote_for_bar(&self, bar: &BarEvent) -> QuoteEvent {
        if let Some(q) = &self.last_quote {
            return q.clone();
        }
        let bid_t = price_to_ticks(bar.bid).unwrap_or_else(|_| {
            price_to_ticks((bar.close - 0.01).max(0.0001)).unwrap_or(1)
        });
        let ask_t = price_to_ticks(bar.ask).unwrap_or(bid_t).max(bid_t);
        QuoteEvent {
            ts_utc_ns: bar.ts_utc_ns,
            bid_ticks: bid_t,
            ask_ticks: ask_t,
            bid_size: bar.bid_size.max(1),
            ask_size: bar.ask_size.max(1),
            venue: bar.venue.clone(),
        }
    }

    fn reset_active_position_state(&mut self) {
        self.active_entry_price_ticks = None;
        self.active_entry_qty = 0;
        self.active_entry_cost_ticks = 0;
        self.active_target_ticks = None;
        self.active_stop_ticks = None;
        self.active_highest_ticks = None;
        self.active_bars_held = 0;
        self.active_exit_limit_ticks = None;
        self.exit_reprice_attempts = 0;
        self.pending_exit_reprice = None;
        self.eod_reprice_quote = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_port::{AccountMetrics, OrderSubmissionAck};
    use crate::incremental::create_signal_engine;

    struct FakePort {
        seq: u64,
        pos_qty: i64,
        orders: BTreeMap<String, OpenOrderView>,
        submitted: Vec<(String, OrderSide, i64, i64)>,
        canceled: Vec<String>,
    }

    impl FakePort {
        fn new() -> Self {
            Self {
                seq: 0,
                pos_qty: 0,
                orders: BTreeMap::new(),
                submitted: Vec::new(),
                canceled: Vec::new(),
            }
        }
    }

    impl ExecutionPort for FakePort {
        fn next_order_id(&mut self, side: OrderSide) -> String {
            self.seq += 1;
            let tag = match side {
                OrderSide::Buy => "BUY",
                OrderSide::Sell => "SELL",
            };
            format!("ORD-{tag}-{:04}", self.seq)
        }
        fn min_price_increment_ticks(&self, _symbol: &str) -> Option<i64> {
            None
        }
        fn submit_limit_order(
            &mut self,
            order_id: &str,
            side: OrderSide,
            shares: i64,
            limit_price_ticks: i64,
            _reduce_only: bool,
            _meta: &OrderSubmitMeta,
        ) -> OrderSubmissionAck {
            self.orders.insert(
                order_id.to_string(),
                OpenOrderView {
                    order_id: order_id.to_string(),
                    side,
                    leaves_qty: shares,
                    limit_price_ticks,
                    is_pending_cancel: false,
                    is_inflight: false,
                },
            );
            self.submitted
                .push((order_id.to_string(), side, shares, limit_price_ticks));
            OrderSubmissionAck {
                order_id: order_id.to_string(),
                accepted: true,
                exec_limit_price_ticks: limit_price_ticks,
                reject_reason: None,
            }
        }
        fn cancel_order(&mut self, order_id: &str) {
            self.canceled.push(order_id.to_string());
            if let Some(o) = self.orders.get_mut(order_id) {
                o.is_pending_cancel = true;
            }
        }
        fn get_open_position_qty(&self, _symbol: &str, _strategy: &str) -> i64 {
            self.pos_qty
        }
        fn get_open_orders(&self, _symbol: &str, _strategy: &str) -> Vec<OpenOrderView> {
            self.orders.values().cloned().collect()
        }
        fn get_account_metrics(&self, _symbol: &str, _bid: i64, _ask: i64) -> AccountMetrics {
            AccountMetrics {
                current_equity_ticks: 20_000_000,
                open_long_market_value_ticks: 0,
                open_buy_reserves_ticks: 0,
            }
        }
    }

    #[test]
    fn test_rust_strategy_core_partial_buy_cancel_and_eod_flatten() {
        let mut params = BTreeMap::new();
        params.insert("target_pct".to_string(), 0.02);
        params.insert("stop_pct".to_string(), 0.01);
        let eng = create_signal_engine("micro_momentum", &params, None).unwrap();
        let mut core = StrategyCore::new(
            "XYZ",
            "NASDAQ",
            "micro_momentum",
            CoreConfig::default(),
            eng,
            20_000_000, // $2,000.00
        );
        let mut port = FakePort::new();
        let base_ns: i64 = 1_767_623_700_000_000_000;
        for i in 0..4 {
            let bar = BarEvent {
                ts_utc_ns: base_ns + i * 60_000_000_000,
                session_date_int: 20260105,
                et_seconds_from_midnight: 34_500 + (i as u32) * 60,
                et_weekday: 0,
                open: 5.00,
                high: 5.02,
                low: 4.99,
                close: 5.01,
                volume: if i == 3 { 5000.0 } else { 1000.0 },
                bid: 5.00,
                ask: 5.01,
                bid_size: if i == 3 { 800 } else { 100 },
                ask_size: 100,
                venue: "NASDAQ".to_string(),
            };
            core.on_bar(&bar, true, &mut port);
        }
        assert_eq!(port.submitted.len(), 1);
        let (buy_id, _, total_shares, lim_ticks) = port.submitted[0].clone();
        assert_eq!(lim_ticks, 50_100);

        // Partial fill 40% then cancel remainder
        let partial = (total_shares * 40) / 100;
        port.pos_qty += partial;
        core.on_order_filled(
            &FillEvent {
                order_id: buy_id.clone(),
                side: OrderSide::Buy,
                fill_price_ticks: 50_100,
                fill_qty: partial,
                ts_utc_ns: base_ns + 185_000_000_000,
                is_final: false,
            },
            &mut port,
        );
        port.orders.remove(&buy_id);
        core.on_order_canceled(&buy_id, &mut port);
        assert!(core.symbol_locked);
        assert_eq!(core.available_settled_cash_ticks, 20_000_000 - partial * 50_100);

        // EOD bar flattens remaining shares
        let eod_bar = BarEvent {
            ts_utc_ns: base_ns + 22_800_000_000_000,
            session_date_int: 20260105,
            et_seconds_from_midnight: 57_300, // 15:55 ET
            et_weekday: 0,
            open: 5.05,
            high: 5.06,
            low: 5.04,
            close: 5.05,
            volume: 1000.0,
            bid: 5.04,
            ask: 5.05,
            bid_size: 100,
            ask_size: 100,
            venue: "NASDAQ".to_string(),
        };
        core.on_bar(&eod_bar, true, &mut port);
        assert_eq!(port.submitted.len(), 2);
        assert_eq!(port.submitted[1].1, OrderSide::Sell);
        assert_eq!(port.submitted[1].2, partial);
    }
}
