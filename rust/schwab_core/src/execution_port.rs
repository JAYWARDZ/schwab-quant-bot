//! Broker-agnostic ExecutionPort trait and flat structs
//! (1:1 mirror of `src/schwab_bot/engine/execution_port.py`).

use crate::session::OrderSession;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderSide {
    Buy,
    Sell,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderSubmissionAck {
    pub order_id: String,
    pub accepted: bool,
    pub exec_limit_price_ticks: i64,
    pub reject_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenOrderView {
    pub order_id: String,
    pub side: OrderSide,
    pub leaves_qty: i64,
    pub limit_price_ticks: i64,
    pub is_pending_cancel: bool,
    pub is_inflight: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AccountMetrics {
    pub current_equity_ticks: i64,
    pub open_long_market_value_ticks: i64,
    pub open_buy_reserves_ticks: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FillEvent {
    pub order_id: String,
    pub side: OrderSide,
    pub fill_price_ticks: i64,
    pub fill_qty: i64,
    pub ts_utc_ns: i64,
    pub is_final: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderSubmitMeta {
    pub symbol: String,
    pub venue: String,
    pub strategy: String,
    pub target_move_ticks: i64,
    pub order_session: OrderSession,
}

/// Thin 7-method venue/broker bridge ready for colocated DMA/FIX/ITCH drop-in.
pub trait ExecutionPort {
    fn next_order_id(&mut self, side: OrderSide) -> String;
    fn min_price_increment_ticks(&self, symbol: &str) -> Option<i64>;
    fn submit_limit_order(
        &mut self,
        order_id: &str,
        side: OrderSide,
        shares: i64,
        limit_price_ticks: i64,
        reduce_only: bool,
        meta: &OrderSubmitMeta,
    ) -> OrderSubmissionAck;
    fn cancel_order(&mut self, order_id: &str);
    fn get_open_position_qty(&self, symbol: &str, strategy: &str) -> i64;
    fn get_open_orders(&self, symbol: &str, strategy: &str) -> Vec<OpenOrderView>;
    fn get_account_metrics(&self, symbol: &str, bid_ticks: i64, ask_ticks: i64) -> AccountMetrics;
}
