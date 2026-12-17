//! Cross-language 1:1 conformance tests replaying Python-generated JSON fixtures
//! against `rust/schwab_core` with zero external crates (`std` only).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use schwab_core::execution_port::{
    AccountMetrics, ExecutionPort, FillEvent, OpenOrderView, OrderSide, OrderSubmissionAck,
    OrderSubmitMeta,
};
use schwab_core::incremental::{create_signal_engine, BarEvent, QuoteEvent};
use schwab_core::options::{
    bsm_price_and_greeks, evaluate_option_quote, find_strike_for_delta, implied_volatility_bsm,
    OptionQuoteGateConfig, OptionType, OptionValuation,
};
use schwab_core::session::{parse_hhmm_to_sec, OrderSession, SessionMode, SessionPolicy};
use schwab_core::strategy_core::{CoreConfig, StrategyCore};
use schwab_core::ticks::{
    marketable_buy_limit_ticks, marketable_sell_limit_ticks, stop_price_ticks,
    tick_increment_for_ticks,
};

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser (`std` only) for conformance fixtures
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            JsonVal::Obj(m) => m,
            _ => panic!("expected JSON object, got {self:?}"),
        }
    }
    fn as_arr(&self) -> &[JsonVal] {
        match self {
            JsonVal::Arr(a) => a,
            _ => panic!("expected JSON array, got {self:?}"),
        }
    }
    fn as_f64(&self) -> f64 {
        match self {
            JsonVal::Num(n) => *n,
            _ => panic!("expected JSON number, got {self:?}"),
        }
    }
    fn as_i64(&self) -> i64 {
        self.as_f64().round() as i64
    }
    fn as_bool(&self) -> bool {
        match self {
            JsonVal::Bool(b) => *b,
            _ => panic!("expected JSON bool, got {self:?}"),
        }
    }
    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s,
            _ => panic!("expected JSON string, got {self:?}"),
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> u8 {
        self.skip_ws();
        self.bytes[self.pos]
    }
    fn parse_val(&mut self) -> JsonVal {
        match self.peek() {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                self.pos += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Bool(false)
            }
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            _ => JsonVal::Num(self.parse_num()),
        }
    }
    fn parse_str(&mut self) -> String {
        self.skip_ws();
        assert_eq!(self.bytes[self.pos], b'"');
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                break;
            }
            if b == b'\\' {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            } else {
                out.push(b as char);
            }
        }
        out
    }
    fn parse_num(&mut self) -> f64 {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .unwrap()
            .parse::<f64>()
            .unwrap()
    }
    fn parse_arr(&mut self) -> JsonVal {
        self.skip_ws();
        assert_eq!(self.bytes[self.pos], b'[');
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == b']' {
            self.pos += 1;
            return JsonVal::Arr(items);
        }
        loop {
            items.push(self.parse_val());
            match self.peek() {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    break;
                }
                other => panic!("unexpected byte in array: {}", other as char),
            }
        }
        JsonVal::Arr(items)
    }
    fn parse_obj(&mut self) -> JsonVal {
        self.skip_ws();
        assert_eq!(self.bytes[self.pos], b'{');
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == b'}' {
            self.pos += 1;
            return JsonVal::Obj(map);
        }
        loop {
            let k = self.parse_str();
            assert_eq!(self.peek(), b':');
            self.pos += 1;
            let v = self.parse_val();
            map.insert(k, v);
            match self.peek() {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    break;
                }
                other => panic!("unexpected byte in object: {}", other as char),
            }
        }
        JsonVal::Obj(map)
    }
}

fn load_fixture(name: &str) -> JsonVal {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop(); // rust/
    p.pop(); // repo root
    p.push("tests");
    p.push("fixtures");
    p.push("conformance");
    p.push(name);
    let raw = fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed reading {p:?}: {e}"));
    Parser::new(&raw).parse_val()
}

fn parse_bar(obj: &BTreeMap<String, JsonVal>) -> BarEvent {
    BarEvent {
        ts_utc_ns: obj["ts_utc_ns"].as_i64(),
        session_date_int: obj["session_date_int"].as_i64() as i32,
        et_seconds_from_midnight: obj["et_seconds_from_midnight"].as_i64() as u32,
        et_weekday: obj["et_weekday"].as_i64() as u8,
        open: obj["open"].as_f64(),
        high: obj["high"].as_f64(),
        low: obj["low"].as_f64(),
        close: obj["close"].as_f64(),
        volume: obj["volume"].as_f64(),
        bid: obj["bid"].as_f64(),
        ask: obj["ask"].as_f64(),
        bid_size: obj["bid_size"].as_i64(),
        ask_size: obj["ask_size"].as_i64(),
        venue: obj
            .get("venue")
            .map(|v| v.as_str().to_string())
            .unwrap_or_else(|| "NASDAQ".to_string()),
    }
}

#[test]
fn conformance_ticks_and_session_policy_1to1() {
    let data = load_fixture("ticks_and_session.json");
    let root = data.as_obj();

    for c in root["buy_cases"].as_arr() {
        let o = c.as_obj();
        let ask_t = o["ask_ticks"].as_i64();
        let min_inc = match o["min_inc"].as_i64() {
            0 => None,
            v => Some(v),
        };
        assert_eq!(tick_increment_for_ticks(ask_t, min_inc), o["inc"].as_i64());
        assert_eq!(
            marketable_buy_limit_ticks(ask_t, min_inc).unwrap(),
            o["buy_limit_ticks"].as_i64()
        );
    }

    for c in root["sell_cases"].as_arr() {
        let o = c.as_obj();
        let bid_t = o["bid_ticks"].as_i64();
        let slip = o["slippage_pct"].as_f64();
        let min_inc = match o["min_inc"].as_i64() {
            0 => None,
            v => Some(v),
        };
        assert_eq!(
            marketable_sell_limit_ticks(bid_t, slip, min_inc).unwrap(),
            o["sell_limit_ticks"].as_i64()
        );
        assert_eq!(
            stop_price_ticks(bid_t, 0.01).unwrap(),
            o["stop_ticks"].as_i64()
        );
    }

    let overnight = SessionPolicy {
        mode: SessionMode::Continuous24x5,
        entry_start_sec: parse_hhmm_to_sec("20:00").unwrap(),
        entry_end_sec: parse_hhmm_to_sec("04:00").unwrap(),
        flatten_sec: None,
        weekend_flatten_weekday: Some(4),
        weekend_flatten_sec: Some(parse_hhmm_to_sec("19:55").unwrap()),
        vwap_reset_sec: parse_hhmm_to_sec("09:30").unwrap(),
        order_session: OrderSession::Seamless,
    };
    for c in root["overnight_session_cases"].as_arr() {
        let o = c.as_obj();
        let sec = o["et_sec"].as_i64() as u32;
        let wday = o["et_weekday"].as_i64() as u8;
        assert_eq!(
            overnight.is_entry_allowed(sec, wday, true),
            o["entry_allowed"].as_bool()
        );
        assert_eq!(
            overnight.should_flatten(sec, wday),
            o["should_flatten"].as_bool()
        );
    }
}

#[test]
fn conformance_all_four_incremental_signal_engines_1to1() {
    let data = load_fixture("signals_all_four.json");
    let root = data.as_obj();
    let bars: Vec<BarEvent> = root["bars"]
        .as_arr()
        .iter()
        .map(|v| parse_bar(v.as_obj()))
        .collect();

    for (name, exp_arr) in root["expected"].as_obj() {
        let params = BTreeMap::new();
        let mut eng = create_signal_engine(name, &params, None).unwrap();
        let expected = exp_arr.as_arr();
        assert_eq!(bars.len(), expected.len());
        for (idx, (bar, exp_v)) in bars.iter().zip(expected.iter()).enumerate() {
            let out = eng.on_bar(bar);
            let exp = exp_v.as_obj();
            assert_eq!(
                out.enter_long,
                exp["enter_long"].as_bool(),
                "{name} enter_long mismatch at bar {idx}"
            );
            assert_eq!(
                out.exit_long,
                exp["exit_long"].as_bool(),
                "{name} exit_long mismatch at bar {idx}"
            );
            assert!(
                (out.target_move_per_share - exp["target_move_per_share"].as_f64()).abs() < 1e-9,
                "{name} target_move mismatch at bar {idx}"
            );
            assert!(
                (out.stop_pct - exp["stop_pct"].as_f64()).abs() < 1e-12,
                "{name} stop_pct mismatch at bar {idx}"
            );
        }
    }
}

struct RecPort {
    seq: u64,
    pos: i64,
    orders: BTreeMap<String, OpenOrderView>,
    submitted: Vec<(String, String, i64, i64)>,
    canceled: Vec<String>,
}

impl RecPort {
    fn new() -> Self {
        Self {
            seq: 0,
            pos: 0,
            orders: BTreeMap::new(),
            submitted: Vec::new(),
            canceled: Vec::new(),
        }
    }
}

impl ExecutionPort for RecPort {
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
        let side_s = match side {
            OrderSide::Buy => "BUY",
            OrderSide::Sell => "SELL",
        };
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
            .push((order_id.to_string(), side_s.to_string(), shares, limit_price_ticks));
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
        self.pos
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
fn conformance_strategy_core_full_lifecycle_1to1() {
    let data = load_fixture("strategy_core_lifecycle.json");
    let root = data.as_obj();

    let mut params = BTreeMap::new();
    params.insert("min_imbalance".to_string(), 0.25);
    params.insert("min_vol_burst".to_string(), 1.6);
    params.insert("vol_window".to_string(), 10.0);
    params.insert("target_pct".to_string(), 0.10);
    params.insert("stop_pct".to_string(), 0.01);
    params.insert("max_hold_bars".to_string(), 8.0);

    let cfg = CoreConfig {
        trailing_stop: true,
        max_exit_reprices: 2,
        stop_pct: 0.01,
        max_hold_bars: 8,
        ..CoreConfig::default()
    };
    let eng = create_signal_engine("micro_momentum", &params, Some(cfg.session_policy)).unwrap();
    let mut core = StrategyCore::new(
        "XYZ",
        "NASDAQ",
        "micro_momentum",
        cfg,
        eng,
        root["initial_settled_cash_ticks"].as_i64(),
    );
    let mut port = RecPort::new();

    let bars: Vec<BarEvent> = root["bars"]
        .as_arr()
        .iter()
        .map(|v| parse_bar(v.as_obj()))
        .collect();
    for bar in &bars {
        core.on_bar(bar, true, &mut port);
    }

    let buy_id = port.submitted[0].0.clone();
    let partial_buy = root["partial_buy_qty"].as_i64();
    let partial_sell = root["partial_sell_qty"].as_i64();

    port.pos += partial_buy;
    core.on_order_filled(
        &FillEvent {
            order_id: buy_id.clone(),
            side: OrderSide::Buy,
            fill_price_ticks: 50_100,
            fill_qty: partial_buy,
            ts_utc_ns: bars[3].ts_utc_ns + 5_000_000_000,
            is_final: false,
        },
        &mut port,
    );
    port.orders.remove(&buy_id);
    core.on_order_canceled(&buy_id, &mut port);

    // Rally then stop trigger
    core.on_quote_tick(
        &QuoteEvent {
            ts_utc_ns: bars[3].ts_utc_ns + 60_000_000_000,
            bid_ticks: 52_000,
            ask_ticks: 52_100,
            bid_size: 100,
            ask_size: 100,
            venue: "NASDAQ".to_string(),
        },
        bars[3].et_seconds_from_midnight + 60,
        0,
        true,
        &mut port,
    );
    core.on_quote_tick(
        &QuoteEvent {
            ts_utc_ns: bars[3].ts_utc_ns + 120_000_000_000,
            bid_ticks: 50_500,
            ask_ticks: 50_600,
            bid_size: 100,
            ask_size: 100,
            venue: "NASDAQ".to_string(),
        },
        bars[3].et_seconds_from_midnight + 120,
        0,
        true,
        &mut port,
    );

    let (sell1_id, _, _, sell1_lim) = port.submitted[1].clone();
    port.pos -= partial_sell;
    core.on_order_filled(
        &FillEvent {
            order_id: sell1_id.clone(),
            side: OrderSide::Sell,
            fill_price_ticks: sell1_lim,
            fill_qty: partial_sell,
            ts_utc_ns: bars[3].ts_utc_ns + 122_000_000_000,
            is_final: false,
        },
        &mut port,
    );
    core.on_quote_tick(
        &QuoteEvent {
            ts_utc_ns: bars[3].ts_utc_ns + 125_000_000_000,
            bid_ticks: 49_500,
            ask_ticks: 49_600,
            bid_size: 100,
            ask_size: 100,
            venue: "NASDAQ".to_string(),
        },
        bars[3].et_seconds_from_midnight + 125,
        0,
        true,
        &mut port,
    );
    port.orders.remove(&sell1_id);
    core.on_order_canceled(&sell1_id, &mut port);

    let (sell2_id, _, sell2_qty, sell2_lim) = port.submitted[2].clone();
    port.pos -= sell2_qty;
    port.orders.remove(&sell2_id);
    core.on_order_filled(
        &FillEvent {
            order_id: sell2_id,
            side: OrderSide::Sell,
            fill_price_ticks: sell2_lim,
            fill_qty: sell2_qty,
            ts_utc_ns: bars[3].ts_utc_ns + 130_000_000_000,
            is_final: true,
        },
        &mut port,
    );

    // Exact 1:1 assertions against Python golden fixture!
    let exp_sub = root["expected_submitted"].as_arr();
    assert_eq!(port.submitted.len(), exp_sub.len());
    for ((oid, side, sh, lim), ev) in port.submitted.iter().zip(exp_sub.iter()) {
        let eo = ev.as_obj();
        assert_eq!(oid, eo["order_id"].as_str());
        assert_eq!(side, eo["side"].as_str());
        assert_eq!(*sh, eo["shares"].as_i64());
        assert_eq!(*lim, eo["limit_price_ticks"].as_i64());
    }
    let exp_can: Vec<String> = root["expected_canceled"]
        .as_arr()
        .iter()
        .map(|v| v.as_str().to_string())
        .collect();
    assert_eq!(port.canceled, exp_can);
    assert_eq!(
        core.available_settled_cash_ticks,
        root["expected_final_settled_cash_ticks"].as_i64()
    );
    assert!(!core.symbol_locked);
}

#[test]
fn conformance_bsm_options_1to1() {
    let data = load_fixture("bsm_options.json");
    let root = data.as_obj();

    let parse_ot = |s: &str| match s {
        "call" => OptionType::Call,
        "put" => OptionType::Put,
        other => panic!("unexpected option_type: {other}"),
    };

    for c in root["pricing_cases"].as_arr() {
        let o = c.as_obj();
        let got = bsm_price_and_greeks(
            parse_ot(o["option_type"].as_str()),
            o["spot"].as_f64(),
            o["strike"].as_f64(),
            o["t_years"].as_f64(),
            o["rate"].as_f64(),
            o["dividend_yield"].as_f64(),
            o["sigma"].as_f64(),
        );
        let exp = o["expected"].as_obj();
        assert!((got.price - exp["price"].as_f64()).abs() < 1e-4, "price mismatch");
        assert!((got.delta - exp["delta"].as_f64()).abs() < 1e-5, "delta mismatch");
        assert!((got.gamma - exp["gamma"].as_f64()).abs() < 1e-6, "gamma mismatch");
        assert!(
            (got.theta_per_day - exp["theta_per_day"].as_f64()).abs() < 1e-5,
            "theta mismatch"
        );
        assert!(
            (got.vega_per_1pct - exp["vega_per_1pct"].as_f64()).abs() < 1e-5,
            "vega mismatch"
        );
        assert!(
            (got.rho_per_1pct - exp["rho_per_1pct"].as_f64()).abs() < 1e-5,
            "rho mismatch"
        );
    }

    for c in root["iv_cases"].as_arr() {
        let o = c.as_obj();
        let got = implied_volatility_bsm(
            parse_ot(o["option_type"].as_str()),
            o["market_price"].as_f64(),
            o["spot"].as_f64(),
            o["strike"].as_f64(),
            o["t_years"].as_f64(),
            o["rate"].as_f64(),
            o["dividend_yield"].as_f64(),
        );
        match &o["expected_iv"] {
            JsonVal::Null => assert!(got.is_none(), "expected None IV"),
            JsonVal::Num(exp_iv) => {
                let solved = got.expect("expected converged IV");
                assert!((solved - exp_iv).abs() < 1e-4, "IV mismatch: {solved} vs {exp_iv}");
            }
            other => panic!("unexpected expected_iv: {other:?}"),
        }
    }

    for c in root["strike_cases"].as_arr() {
        let o = c.as_obj();
        let got = find_strike_for_delta(
            parse_ot(o["option_type"].as_str()),
            o["spot"].as_f64(),
            o["target_abs_delta"].as_f64(),
            o["t_years"].as_f64(),
            o["rate"].as_f64(),
            o["dividend_yield"].as_f64(),
            o["sigma"].as_f64(),
            o["step"].as_f64(),
        );
        assert!(
            (got - o["expected_strike"].as_f64()).abs() < 1e-9,
            "strike mismatch: {got} vs {}",
            o["expected_strike"].as_f64()
        );
    }

    for c in root["quote_cases"].as_arr() {
        let o = c.as_obj();
        let name = o["name"].as_str();
        let vo = o["val"].as_obj();
        let val = OptionValuation {
            option_type: parse_ot(vo["option_type"].as_str()),
            price: vo["price"].as_f64(),
            delta: vo["delta"].as_f64(),
            gamma: vo["gamma"].as_f64(),
            theta_per_day: vo["theta_per_day"].as_f64(),
            vega_per_1pct: vo["vega_per_1pct"].as_f64(),
            rho_per_1pct: vo["rho_per_1pct"].as_f64(),
            vanna: vo.get("vanna").map(|v| v.as_f64()).unwrap_or(0.0),
            charm_per_day: vo.get("charm_per_day").map(|v| v.as_f64()).unwrap_or(0.0),
            vomma: vo.get("vomma").map(|v| v.as_f64()).unwrap_or(0.0),
            intrinsic: vo["intrinsic"].as_f64(),
            extrinsic: vo["extrinsic"].as_f64(),
        };
        let co = o["cfg"].as_obj();
        let cfg = OptionQuoteGateConfig {
            min_net_edge_usd_per_share: co["min_net_edge_usd_per_share"].as_f64(),
            max_spread_pct: co["max_spread_pct"].as_f64(),
            min_dte_days: co["min_dte_days"].as_f64(),
            max_dte_days: co["max_dte_days"].as_f64(),
            min_abs_delta: co["min_abs_delta"].as_f64(),
            max_abs_delta: co["max_abs_delta"].as_f64(),
            commission_per_contract_usd: co["commission_per_contract_usd"].as_f64(),
            cash_collateral_budget_usd: co["cash_collateral_budget_usd"].as_f64(),
            contracts: co["contracts"].as_i64(),
            owned_underlying_shares: co["owned_underlying_shares"].as_i64(),
            max_abs_vanna: co.get("max_abs_vanna").map(|v| v.as_f64()).unwrap_or(0.0),
            upcoming_dividend_usd: co.get("upcoming_dividend_usd").map(|v| v.as_f64()).unwrap_or(0.0),
            days_to_ex_div: co.get("days_to_ex_div").map(|v| v.as_f64()).unwrap_or(0.0),
        };
        let got = evaluate_option_quote(
            val,
            o["strike"].as_f64(),
            o["dte_days"].as_f64(),
            o["bid"].as_f64(),
            o["ask"].as_f64(),
            cfg,
        );
        let exp = o["expected"].as_obj();
        assert_eq!(got.action, exp["action"].as_str(), "{name}: action mismatch");
        assert_eq!(got.reason, exp["reason"].as_str(), "{name}: reason mismatch");
        assert_eq!(got.contracts, exp["contracts"].as_i64(), "{name}: contracts mismatch");
        match &exp["limit_price"] {
            JsonVal::Null => assert!(got.limit_price.is_none(), "{name}: expected None limit_price"),
            JsonVal::Num(ep) => {
                let gp = got.limit_price.expect("expected Some limit_price");
                assert!((gp - ep).abs() < 1e-9, "{name}: limit_price mismatch");
            }
            other => panic!("unexpected limit_price: {other:?}"),
        }
        assert!(
            (got.collateral_required_usd - exp["collateral_required_usd"].as_f64()).abs() < 1e-6,
            "{name}: collateral mismatch"
        );
        assert!(
            (got.net_edge_usd_total - exp["net_edge_usd_total"].as_f64()).abs() < 1e-5,
            "{name}: net_edge mismatch"
        );
    }
}
