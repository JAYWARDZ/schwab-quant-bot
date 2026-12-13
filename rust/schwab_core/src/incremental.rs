//! O(1) incremental signal engines for all 4 strategies
//! (1:1 mirror of `src/schwab_bot/strategies/incremental.py`).

use std::collections::{BTreeMap, VecDeque};

use crate::session::{SessionMode, SessionPolicy};
use crate::ticks::{
    dollars_to_ticks, marketable_buy_limit_ticks, stop_price_ticks, DOLLAR_TICKS,
};

const SEC_0930: u32 = 34_200;
const SEC_0935: u32 = 34_500;
const SEC_0945: u32 = 35_100;
const SEC_1555: u32 = 57_300;
const SIXTY_SECONDS_NS: i64 = 60_000_000_000;

#[derive(Debug, Clone)]
pub struct BarEvent {
    pub ts_utc_ns: i64,
    pub session_date_int: i32,
    pub et_seconds_from_midnight: u32,
    pub et_weekday: u8,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub bid: f64,
    pub ask: f64,
    pub bid_size: i64,
    pub ask_size: i64,
    pub venue: String,
}

#[derive(Debug, Clone)]
pub struct QuoteEvent {
    pub ts_utc_ns: i64,
    pub bid_ticks: i64,
    pub ask_ticks: i64,
    pub bid_size: i64,
    pub ask_size: i64,
    pub venue: String,
}

#[derive(Debug, Clone)]
pub struct BarSignal {
    pub enter_long: bool,
    pub exit_long: bool,
    pub reason: String,
    pub target_move_per_share: f64,
    pub stop_pct: f64,
    pub indicators: BTreeMap<String, f64>,
}

#[derive(Debug, Clone)]
pub struct QuoteEntrySignal {
    pub limit_price_ticks: i64,
    pub target_move_ticks: i64,
    pub stop_price_ticks: i64,
    pub reason: String,
    pub indicators: BTreeMap<String, f64>,
}

pub trait SignalEngine {
    fn on_bar(&mut self, bar: &BarEvent) -> BarSignal;
    fn evaluate_quote_entry(
        &self,
        _quote: &QuoteEvent,
        _min_increment_ticks: Option<i64>,
    ) -> Option<QuoteEntrySignal> {
        None
    }
}

#[derive(Debug, Clone)]
pub struct RollingRvol {
    window: usize,
    min_periods: usize,
    buf: VecDeque<f64>,
    sum: f64,
}

impl RollingRvol {
    pub fn new(window: usize, min_periods: usize) -> Self {
        let w = window.max(1);
        let mp = min_periods.max(1).min(w);
        Self {
            window: w,
            min_periods: mp,
            buf: VecDeque::with_capacity(w),
            sum: 0.0,
        }
    }

    pub fn update(&mut self, volume: f64) -> f64 {
        if self.buf.len() == self.window {
            if let Some(old) = self.buf.pop_front() {
                self.sum -= old;
            }
        }
        self.buf.push_back(volume);
        self.sum += volume;
        if self.buf.len() < self.min_periods {
            return 1.0;
        }
        let baseline = (self.sum / self.buf.len() as f64).max(1.0);
        volume / baseline
    }
}

#[derive(Debug, Clone)]
pub struct IntradayVwap {
    session_date: i32,
    cum_pv: f64,
    cum_vol: f64,
}

impl Default for IntradayVwap {
    fn default() -> Self {
        Self {
            session_date: -1,
            cum_pv: 0.0,
            cum_vol: 0.0,
        }
    }
}

impl IntradayVwap {
    pub fn current_session_date(&self) -> i32 {
        self.session_date
    }

    pub fn update(
        &mut self,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
        effective_session_date: i32,
    ) -> f64 {
        if effective_session_date != self.session_date {
            self.session_date = effective_session_date;
            self.cum_pv = 0.0;
            self.cum_vol = 0.0;
        }
        let typical = (high + low + close) / 3.0;
        self.cum_pv += typical * volume;
        self.cum_vol += volume;
        self.cum_pv / self.cum_vol.max(1.0)
    }
}

#[derive(Debug, Clone)]
pub struct Ema {
    alpha: f64,
    value: f64,
    initialized: bool,
}

impl Ema {
    pub fn new(span: usize) -> Self {
        let s = span.max(1) as f64;
        Self {
            alpha: 2.0 / (s + 1.0),
            value: 0.0,
            initialized: false,
        }
    }

    pub fn update(&mut self, value: f64) -> f64 {
        if !self.initialized {
            self.value = value;
            self.initialized = true;
        } else {
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value;
        }
        self.value
    }
}

#[derive(Debug, Clone)]
pub struct WilderRsi {
    period: usize,
    alpha: f64,
    count: usize,
    prev_close: Option<f64>,
    avg_gain: f64,
    avg_loss: f64,
}

impl WilderRsi {
    pub fn new(period: usize) -> Self {
        let p = period.max(2);
        Self {
            period: p,
            alpha: 1.0 / p as f64,
            count: 0,
            prev_close: None,
            avg_gain: 0.0,
            avg_loss: 0.0,
        }
    }

    pub fn update(&mut self, close: f64) -> f64 {
        match self.prev_close {
            None => {
                self.avg_gain = 0.0;
                self.avg_loss = 0.0;
            }
            Some(prev) => {
                let delta = close - prev;
                let gain = if delta > 0.0 { delta } else { 0.0 };
                let loss = if delta < 0.0 { -delta } else { 0.0 };
                self.avg_gain = self.alpha * gain + (1.0 - self.alpha) * self.avg_gain;
                self.avg_loss = self.alpha * loss + (1.0 - self.alpha) * self.avg_loss;
            }
        }
        self.prev_close = Some(close);
        self.count += 1;
        if self.count < self.period {
            return 50.0;
        }
        if self.avg_loss > 0.0 {
            let rs = self.avg_gain / self.avg_loss;
            100.0 - (100.0 / (1.0 + rs))
        } else if self.avg_gain > 0.0 {
            100.0
        } else {
            50.0
        }
    }
}

#[derive(Debug, Clone)]
pub struct RollingBollinger {
    period: usize,
    std_mult: f64,
    buf: VecDeque<f64>,
}

impl RollingBollinger {
    pub fn new(period: usize, std_mult: f64) -> Self {
        let p = period.max(5);
        Self {
            period: p,
            std_mult,
            buf: VecDeque::with_capacity(p),
        }
    }

    pub fn update(&mut self, close: f64) -> (Option<f64>, Option<f64>) {
        if self.buf.len() == self.period {
            self.buf.pop_front();
        }
        self.buf.push_back(close);
        if self.buf.len() < self.period {
            return (None, None);
        }
        let n = self.period as f64;
        // Neumaier compensated summation for exact mean/variance stability matching Python math.fsum
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for &x in &self.buf {
            let t = s + x;
            if s.abs() >= x.abs() {
                c += (s - t) + x;
            } else {
                c += (x - t) + s;
            }
            s = t;
        }
        let mean = (((s + c) / n) * 1e12).round() / 1e12;
        let mut vs = 0.0_f64;
        let mut vc = 0.0_f64;
        for &x in &self.buf {
            let d = (x - mean) * (x - mean);
            let t = vs + d;
            if vs.abs() >= d.abs() {
                vc += (vs - t) + d;
            } else {
                vc += (d - t) + vs;
            }
            vs = t;
        }
        let var = (vs + vc) / n;
        let sigma = var.max(0.0).sqrt();
        (Some(mean), Some(mean - self.std_mult * sigma))
    }
}

fn window_flags(bar: &BarEvent, default_start_sec: u32, policy: Option<SessionPolicy>) -> (bool, bool) {
    let et_sec = bar.et_seconds_from_midnight;
    match policy {
        None => (
            et_sec >= default_start_sec && et_sec < SEC_1555,
            et_sec >= SEC_1555,
        ),
        Some(p)
            if p.mode == SessionMode::RegularOnly
                && p.entry_start_sec == SEC_0930
                && p.entry_end_sec == SEC_1555
                && p.flatten_sec == Some(SEC_1555) =>
        {
            (
                et_sec >= default_start_sec && et_sec < SEC_1555,
                et_sec >= SEC_1555,
            )
        }
        Some(p) => {
            let is_eod = p.should_flatten(et_sec, bar.et_weekday);
            let in_win = if p.mode == SessionMode::RegularOnly {
                let start_sec = p.entry_start_sec.max(default_start_sec);
                !is_eod && et_sec >= start_sec && et_sec < p.entry_end_sec
            } else {
                p.is_entry_allowed(et_sec, bar.et_weekday, true)
            };
            (in_win, is_eod)
        }
    }
}

pub struct VwapPullbackSignalEngine {
    ema_fast_span: usize,
    ema_slow_span: usize,
    pullback_pct: f64,
    min_rvol: f64,
    target_pct: f64,
    stop_pct: f64,
    policy: Option<SessionPolicy>,
    vwap: IntradayVwap,
    ema_fast: Ema,
    ema_slow: Ema,
    rvol: RollingRvol,
}

impl VwapPullbackSignalEngine {
    pub fn new(params: &BTreeMap<String, f64>, policy: Option<SessionPolicy>) -> Self {
        let ema_fast_span = (*params.get("ema_fast").unwrap_or(&9.0) as usize).max(2);
        let ema_slow_span = (*params.get("ema_slow").unwrap_or(&21.0) as usize).max(ema_fast_span + 1);
        Self {
            ema_fast_span,
            ema_slow_span,
            pullback_pct: *params.get("pullback_pct").unwrap_or(&0.005),
            min_rvol: *params.get("min_rvol").unwrap_or(&1.3),
            target_pct: *params.get("target_pct").unwrap_or(&0.015),
            stop_pct: *params.get("stop_pct").unwrap_or(&0.008),
            policy,
            vwap: IntradayVwap::default(),
            ema_fast: Ema::new(ema_fast_span),
            ema_slow: Ema::new(ema_slow_span),
            rvol: RollingRvol::new(20, 5),
        }
    }
}

impl SignalEngine for VwapPullbackSignalEngine {
    fn on_bar(&mut self, bar: &BarEvent) -> BarSignal {
        let eff_date = match self.policy {
            Some(p) => p.effective_session_date(
                bar.session_date_int,
                bar.et_seconds_from_midnight,
                self.vwap.current_session_date(),
            ),
            None => bar.session_date_int,
        };
        let vwap = self.vwap.update(bar.high, bar.low, bar.close, bar.volume, eff_date);
        let ema_fast = self.ema_fast.update(bar.close);
        let ema_slow = self.ema_slow.update(bar.close);
        let rvol = self.rvol.update(bar.volume);

        let (in_window, is_eod) = window_flags(bar, SEC_0935, self.policy);
        let in_pullback =
            bar.low <= vwap * (1.0 + self.pullback_pct) && bar.close >= vwap * (1.0 - self.pullback_pct);
        let enter_long = in_window && ema_fast > ema_slow && in_pullback && rvol >= self.min_rvol;

        let exit_stop_band = bar.close < vwap * (1.0 - self.stop_pct);
        let exit_trend_lost = ema_fast < ema_slow;
        let exit_long = is_eod || exit_stop_band || exit_trend_lost;

        let target_move = (bar.close * self.target_pct).max(0.05);
        let reason = if enter_long {
            format!(
                "VWAP pullback: close ${:.2} near VWAP ${:.2}, EMA{} ${:.2} > EMA{} ${:.2}, RVOL {:.2}x",
                bar.close, vwap, self.ema_fast_span, ema_fast, self.ema_slow_span, ema_slow, rvol
            )
        } else if is_eod {
            "EOD flat window (>= 15:55 ET)".to_string()
        } else if exit_stop_band {
            "Close broke below VWAP stop band".to_string()
        } else if exit_trend_lost {
            "Fast EMA crossed below slow EMA".to_string()
        } else {
            "Hold / wait".to_string()
        };

        let mut indicators = BTreeMap::new();
        indicators.insert("vwap".to_string(), vwap);
        indicators.insert("ema_fast".to_string(), ema_fast);
        indicators.insert("ema_slow".to_string(), ema_slow);
        indicators.insert("rvol".to_string(), rvol);

        BarSignal {
            enter_long,
            exit_long,
            reason,
            target_move_per_share: target_move,
            stop_pct: self.stop_pct,
            indicators,
        }
    }
}

pub struct OrbBreakoutSignalEngine {
    orb_minutes: i32,
    min_rvol: f64,
    trailing_stop_pct: f64,
    target_pct: f64,
    policy: Option<SessionPolicy>,
    rvol: RollingRvol,
    session_date: i32,
    orb_high: Option<f64>,
    prev_close: Option<f64>,
}

impl OrbBreakoutSignalEngine {
    pub fn new(params: &BTreeMap<String, f64>, policy: Option<SessionPolicy>) -> Self {
        Self {
            orb_minutes: (*params.get("orb_minutes").unwrap_or(&15.0) as i32).max(1),
            min_rvol: *params.get("min_rvol").unwrap_or(&1.4),
            trailing_stop_pct: *params.get("trailing_stop_pct").unwrap_or(&0.01),
            target_pct: *params.get("target_pct").unwrap_or(&0.02),
            policy,
            rvol: RollingRvol::new(20, 5),
            session_date: -1,
            orb_high: None,
            prev_close: None,
        }
    }
}

impl SignalEngine for OrbBreakoutSignalEngine {
    fn on_bar(&mut self, bar: &BarEvent) -> BarSignal {
        let eff_date = match self.policy {
            Some(p) => p.effective_session_date(
                bar.session_date_int,
                bar.et_seconds_from_midnight,
                self.session_date,
            ),
            None => bar.session_date_int,
        };
        if eff_date != self.session_date {
            self.session_date = eff_date;
            self.orb_high = None;
            self.prev_close = None;
        }

        let mins_from_open = (bar.et_seconds_from_midnight / 60) as i32 - 570;
        if mins_from_open >= 0 && mins_from_open < self.orb_minutes {
            self.orb_high = Some(match self.orb_high {
                Some(h) => h.max(bar.high),
                None => bar.high,
            });
        }

        let rvol = self.rvol.update(bar.volume);
        let default_after_orb_sec = SEC_0930 + (self.orb_minutes as u32) * 60;
        let (in_window, is_eod) = window_flags(bar, default_after_orb_sec, self.policy);
        let after_orb = match self.policy {
            None => mins_from_open >= self.orb_minutes && !is_eod,
            Some(p) if p.mode == SessionMode::RegularOnly => {
                mins_from_open >= self.orb_minutes && !is_eod
            }
            Some(_) => in_window,
        };

        let fresh_break = match (self.orb_high, self.prev_close) {
            (Some(oh), Some(pc)) => bar.close > oh && pc <= oh,
            _ => false,
        };
        let enter_long = after_orb && fresh_break && rvol >= self.min_rvol;
        let failed_retest = match self.orb_high {
            Some(oh) => after_orb && bar.close < oh * (1.0 - self.trailing_stop_pct),
            None => false,
        };
        let exit_long = is_eod || failed_retest;

        self.prev_close = Some(bar.close);
        let target_move = (bar.close * self.target_pct).max(0.06);
        let reason = if enter_long {
            format!(
                "ORB({}m) breakout: close ${:.2} > ORB high ${:.2}, RVOL {:.2}x",
                self.orb_minutes,
                bar.close,
                self.orb_high.unwrap_or(0.0),
                rvol
            )
        } else if is_eod {
            "EOD flat window (>= 15:55 ET)".to_string()
        } else if failed_retest {
            "Price fell below ORB trailing stop level".to_string()
        } else {
            "Hold / wait".to_string()
        };

        let mut indicators = BTreeMap::new();
        indicators.insert("rvol".to_string(), rvol);
        if let Some(oh) = self.orb_high {
            indicators.insert("orb_high".to_string(), oh);
        }

        BarSignal {
            enter_long,
            exit_long,
            reason,
            target_move_per_share: target_move,
            stop_pct: self.trailing_stop_pct,
            indicators,
        }
    }
}

pub struct RsiBbReversionSignalEngine {
    rsi_period: usize,
    rsi_oversold: f64,
    stop_pct: f64,
    policy: Option<SessionPolicy>,
    bb: RollingBollinger,
    rsi: WilderRsi,
    touched_win: VecDeque<bool>,
    prev_rsi: Option<f64>,
}

impl RsiBbReversionSignalEngine {
    pub fn new(params: &BTreeMap<String, f64>, policy: Option<SessionPolicy>) -> Self {
        let bb_period = (*params.get("bb_period").unwrap_or(&20.0) as usize).max(5);
        let bb_std = *params.get("bb_std").unwrap_or(&2.0);
        let rsi_period = (*params.get("rsi_period").unwrap_or(&14.0) as usize).max(2);
        Self {
            rsi_period,
            rsi_oversold: *params.get("rsi_oversold").unwrap_or(&35.0),
            stop_pct: *params.get("stop_pct").unwrap_or(&0.01),
            policy,
            bb: RollingBollinger::new(bb_period, bb_std),
            rsi: WilderRsi::new(rsi_period),
            touched_win: VecDeque::with_capacity(4),
            prev_rsi: None,
        }
    }
}

impl SignalEngine for RsiBbReversionSignalEngine {
    fn on_bar(&mut self, bar: &BarEvent) -> BarSignal {
        let (bb_mid, bb_lower) = self.bb.update(bar.close);
        let rsi = self.rsi.update(bar.close);

        let touched_now = match bb_lower {
            Some(bl) => bar.low <= bl || bar.close <= bl,
            None => false,
        };
        if self.touched_win.len() == 4 {
            self.touched_win.pop_front();
        }
        self.touched_win.push_back(touched_now);
        let touched_lower = self.touched_win.iter().any(|&v| v);

        let rsi_recovering = match self.prev_rsi {
            Some(pr) => rsi > self.rsi_oversold && pr <= self.rsi_oversold,
            None => false,
        };
        self.prev_rsi = Some(rsi);

        let (in_window, is_eod) = window_flags(bar, SEC_0945, self.policy);
        let enter_long = match (bb_mid, bb_lower) {
            (Some(mid), Some(_)) => {
                in_window && touched_lower && rsi_recovering && bar.close < mid
            }
            _ => false,
        };
        let exit_long = is_eod || matches!(bb_mid, Some(mid) if bar.close >= mid);

        let raw_target = match bb_mid {
            Some(mid) if mid > bar.close => mid - bar.close,
            _ => bar.close * 0.015,
        };
        let target_move = raw_target.max(0.05);
        let bb_mid_val = bb_mid.unwrap_or(bar.close);
        let bb_lower_val = bb_lower.unwrap_or(bar.close);

        let reason = if enter_long {
            format!(
                "RSI+BB reversion: close ${:.2} near lower BB ${:.2}, RSI({}) recovered to {:.1} (> {:.0})",
                bar.close, bb_lower_val, self.rsi_period, rsi, self.rsi_oversold
            )
        } else if is_eod {
            "EOD flat window (>= 15:55 ET)".to_string()
        } else if exit_long {
            "Mean reversion target (BB mid) or max-hold reached".to_string()
        } else {
            "Hold / wait".to_string()
        };

        let mut indicators = BTreeMap::new();
        indicators.insert("bb_mid".to_string(), bb_mid_val);
        indicators.insert("bb_lower".to_string(), bb_lower_val);
        indicators.insert("rsi".to_string(), rsi);

        BarSignal {
            enter_long,
            exit_long,
            reason,
            target_move_per_share: target_move,
            stop_pct: self.stop_pct,
            indicators,
        }
    }
}

pub struct MicroMomentumSignalEngine {
    min_imbalance: f64,
    min_vol_burst: f64,
    target_pct: f64,
    stop_pct: f64,
    policy: Option<SessionPolicy>,
    rvol: RollingRvol,
    recent_vol_burst: f64,
    recent_bar_ts_ns: i64,
}

impl MicroMomentumSignalEngine {
    pub fn new(params: &BTreeMap<String, f64>, policy: Option<SessionPolicy>) -> Self {
        let vol_window = (*params.get("vol_window").unwrap_or(&10.0) as usize).max(3);
        Self {
            min_imbalance: *params.get("min_imbalance").unwrap_or(&0.25),
            min_vol_burst: *params.get("min_vol_burst").unwrap_or(&1.6),
            target_pct: *params.get("target_pct").unwrap_or(&0.008),
            stop_pct: *params.get("stop_pct").unwrap_or(&0.005),
            policy,
            rvol: RollingRvol::new(vol_window, 3),
            recent_vol_burst: 0.0,
            recent_bar_ts_ns: 0,
        }
    }
}

impl SignalEngine for MicroMomentumSignalEngine {
    fn on_bar(&mut self, bar: &BarEvent) -> BarSignal {
        let total_sz = bar.bid_size + bar.ask_size;
        let imbalance = if total_sz > 0 {
            (bar.bid_size - bar.ask_size) as f64 / total_sz as f64
        } else {
            0.0
        };
        let vol_burst = self.rvol.update(bar.volume);
        self.recent_vol_burst = vol_burst;
        self.recent_bar_ts_ns = bar.ts_utc_ns;

        let (in_window, is_eod) = window_flags(bar, SEC_0935, self.policy);
        let enter_long = in_window
            && imbalance >= self.min_imbalance
            && vol_burst >= self.min_vol_burst
            && bar.close >= bar.open;
        let imbalance_flip = imbalance <= -self.min_imbalance;
        let exit_long = is_eod || imbalance_flip;

        let min_target = if bar.close < 1.0 { 0.001 } else { 0.04 };
        let target_move = (bar.close * self.target_pct).max(min_target);

        let reason = if enter_long {
            format!(
                "Micro-momentum L1 burst: imbalance {:+.2} >= {:.2}, vol_burst {:.2}x >= {:.2}x",
                imbalance, self.min_imbalance, vol_burst, self.min_vol_burst
            )
        } else if is_eod {
            "EOD flat window (>= 15:55 ET)".to_string()
        } else if imbalance_flip {
            "L1 order-book imbalance flipped bearish".to_string()
        } else {
            "Hold / wait".to_string()
        };

        let mut indicators = BTreeMap::new();
        indicators.insert("imbalance".to_string(), imbalance);
        indicators.insert("vol_burst".to_string(), vol_burst);

        BarSignal {
            enter_long,
            exit_long,
            reason,
            target_move_per_share: target_move,
            stop_pct: self.stop_pct,
            indicators,
        }
    }

    fn evaluate_quote_entry(
        &self,
        quote: &QuoteEvent,
        min_increment_ticks: Option<i64>,
    ) -> Option<QuoteEntrySignal> {
        if quote.bid_ticks <= 0 || quote.ask_ticks <= 0 || quote.ask_ticks < quote.bid_ticks {
            return None;
        }
        if self.recent_vol_burst < self.min_vol_burst || self.recent_bar_ts_ns <= 0 {
            return None;
        }
        if quote.ts_utc_ns - self.recent_bar_ts_ns > SIXTY_SECONDS_NS {
            return None;
        }
        let total_sz = quote.bid_size + quote.ask_size;
        let imbalance = if total_sz > 0 {
            (quote.bid_size - quote.ask_size) as f64 / total_sz as f64
        } else {
            0.0
        };
        if imbalance < self.min_imbalance {
            return None;
        }
        let limit_ticks = marketable_buy_limit_ticks(quote.ask_ticks, min_increment_ticks).ok()?;
        let min_target_ticks = if quote.ask_ticks < DOLLAR_TICKS { 10 } else { 400 };
        let pct_target_ticks =
            dollars_to_ticks((quote.ask_ticks as f64 / 10_000.0) * self.target_pct).ok()?;
        let target_move_ticks = min_target_ticks.max(pct_target_ticks);
        let stop_ticks = stop_price_ticks(quote.ask_ticks, self.stop_pct).ok()?;
        let mut indicators = BTreeMap::new();
        indicators.insert("imbalance".to_string(), imbalance);
        indicators.insert("vol_burst".to_string(), self.recent_vol_burst);
        Some(QuoteEntrySignal {
            limit_price_ticks: limit_ticks,
            target_move_ticks,
            stop_price_ticks: stop_ticks,
            reason: format!(
                "Live L1 micro-momentum: imbalance {:+.2} >= {:.2}, vol_burst {:.2}x",
                imbalance, self.min_imbalance, self.recent_vol_burst
            ),
            indicators,
        })
    }
}

pub fn create_signal_engine(
    strategy_name: &str,
    params: &BTreeMap<String, f64>,
    policy: Option<SessionPolicy>,
) -> Result<Box<dyn SignalEngine>, String> {
    match strategy_name {
        "vwap_pullback" => Ok(Box::new(VwapPullbackSignalEngine::new(params, policy))),
        "orb_breakout" => Ok(Box::new(OrbBreakoutSignalEngine::new(params, policy))),
        "rsi_bb_reversion" => Ok(Box::new(RsiBbReversionSignalEngine::new(params, policy))),
        "micro_momentum" => Ok(Box::new(MicroMomentumSignalEngine::new(params, policy))),
        other => Err(format!("Unknown strategy_name: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_micro_momentum_quote_hook_rust() {
        let params = BTreeMap::new();
        let mut eng = create_signal_engine("micro_momentum", &params, None).unwrap();
        let base_ns: i64 = 1_767_623_700_000_000_000;
        for i in 0..6 {
            let bar = BarEvent {
                ts_utc_ns: base_ns + i * 60_000_000_000,
                session_date_int: 20260105,
                et_seconds_from_midnight: 34_500 + (i as u32) * 60,
                et_weekday: 0,
                open: 5.00,
                high: 5.04,
                low: 4.99,
                close: 5.03,
                volume: if i == 5 { 5000.0 } else { 1000.0 },
                bid: 5.02,
                ask: 5.03,
                bid_size: 100,
                ask_size: 100,
                venue: "NASDAQ".to_string(),
            };
            eng.on_bar(&bar);
        }
        let burst_ns = base_ns + 5 * 60_000_000_000;
        let q_ok = QuoteEvent {
            ts_utc_ns: burst_ns + 15_000_000_000,
            bid_ticks: 50_200,
            ask_ticks: 50_300,
            bid_size: 900,
            ask_size: 100,
            venue: "NASDAQ".to_string(),
        };
        let sig = eng.evaluate_quote_entry(&q_ok, None).unwrap();
        assert_eq!(sig.limit_price_ticks, 50_300);
        let q_late = QuoteEvent {
            ts_utc_ns: burst_ns + 65_000_000_000,
            ..q_ok
        };
        assert!(eng.evaluate_quote_entry(&q_late, None).is_none());
    }
}
