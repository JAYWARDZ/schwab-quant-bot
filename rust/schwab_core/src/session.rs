//! Configurable trading session windows (1:1 mirror of `src/schwab_bot/engine/session.py`).

pub const SECONDS_PER_DAY: u32 = 86_400;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMode {
    RegularOnly,
    ExtendedHours,
    Continuous24x5,
    Continuous24x7,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderSession {
    Normal,
    Am,
    Pm,
    Seamless,
}

pub fn parse_hhmm_to_sec(hh_mm: &str) -> Result<u32, String> {
    let parts: Vec<&str> = hh_mm.trim().split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(format!("Invalid HH:MM time string: {hh_mm:?}"));
    }
    let hour: u32 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid hour in {hh_mm:?}"))?;
    let minute: u32 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid minute in {hh_mm:?}"))?;
    let second: u32 = if parts.len() == 3 {
        parts[2]
            .parse()
            .map_err(|_| format!("Invalid second in {hh_mm:?}"))?
    } else {
        0
    };
    if hour > 23 || minute > 59 || second > 59 {
        return Err(format!("Out-of-range time string: {hh_mm:?}"));
    }
    Ok(hour * 3600 + minute * 60 + second)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionPolicy {
    pub mode: SessionMode,
    pub entry_start_sec: u32,
    pub entry_end_sec: u32,
    pub flatten_sec: Option<u32>,
    pub weekend_flatten_weekday: Option<u8>, // 0=Mon .. 6=Sun, 4=Fri
    pub weekend_flatten_sec: Option<u32>,
    pub vwap_reset_sec: u32,
    pub order_session: OrderSession,
}

impl Default for SessionPolicy {
    fn default() -> Self {
        Self {
            mode: SessionMode::RegularOnly,
            entry_start_sec: 34_200, // 09:30 ET
            entry_end_sec: 57_300,   // 15:55 ET
            flatten_sec: Some(57_300),
            weekend_flatten_weekday: None,
            weekend_flatten_sec: None,
            vwap_reset_sec: 34_200,
            order_session: OrderSession::Normal,
        }
    }
}

impl SessionPolicy {
    pub fn is_in_time_window(&self, et_sec: u32) -> bool {
        if self.entry_start_sec == self.entry_end_sec {
            return true;
        }
        if self.entry_start_sec < self.entry_end_sec {
            return et_sec >= self.entry_start_sec && et_sec < self.entry_end_sec;
        }
        et_sec >= self.entry_start_sec || et_sec < self.entry_end_sec
    }

    pub fn should_flatten(&self, et_sec: u32, et_weekday: u8) -> bool {
        if let Some(flat_sec) = self.flatten_sec {
            if et_sec >= flat_sec
                && (self.entry_start_sec <= self.entry_end_sec || et_sec < self.entry_start_sec)
            {
                return true;
            }
        }
        if let (Some(wday), Some(wsec)) = (self.weekend_flatten_weekday, self.weekend_flatten_sec) {
            if et_weekday == wday && et_sec >= wsec {
                return true;
            }
        }
        false
    }

    pub fn is_entry_allowed(&self, et_sec: u32, et_weekday: u8, is_trading_day: bool) -> bool {
        match self.mode {
            SessionMode::Continuous24x7 => self.is_in_time_window(et_sec),
            SessionMode::Continuous24x5 => {
                if et_weekday == 5 {
                    return false;
                }
                if self.should_flatten(et_sec, et_weekday) {
                    return false;
                }
                self.is_in_time_window(et_sec)
            }
            SessionMode::RegularOnly | SessionMode::ExtendedHours => {
                if !is_trading_day || self.should_flatten(et_sec, et_weekday) {
                    return false;
                }
                self.is_in_time_window(et_sec)
            }
        }
    }

    pub fn effective_session_date(
        &self,
        session_date_int: i32,
        et_sec: u32,
        prev_date_int: i32,
    ) -> i32 {
        if matches!(
            self.mode,
            SessionMode::Continuous24x5 | SessionMode::Continuous24x7
        ) && et_sec < self.vwap_reset_sec
            && prev_date_int > 0
        {
            return prev_date_int;
        }
        session_date_int
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_regular_and_overnight_session_policy() {
        let reg = SessionPolicy::default();
        assert!(!reg.is_entry_allowed(parse_hhmm_to_sec("09:29").unwrap(), 1, true));
        assert!(reg.is_entry_allowed(parse_hhmm_to_sec("09:30").unwrap(), 1, true));
        assert!(!reg.is_entry_allowed(parse_hhmm_to_sec("15:55").unwrap(), 1, true));
        assert!(reg.should_flatten(parse_hhmm_to_sec("15:55").unwrap(), 1));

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
        assert!(overnight.is_entry_allowed(parse_hhmm_to_sec("23:30").unwrap(), 0, true));
        assert!(overnight.is_entry_allowed(parse_hhmm_to_sec("02:15").unwrap(), 1, true));
        assert!(!overnight.is_entry_allowed(parse_hhmm_to_sec("12:00").unwrap(), 1, true));
        assert!(!overnight.should_flatten(parse_hhmm_to_sec("15:55").unwrap(), 1));
        assert!(overnight.should_flatten(parse_hhmm_to_sec("19:55").unwrap(), 4));
        assert_eq!(
            overnight.effective_session_date(20260106, parse_hhmm_to_sec("08:00").unwrap(), 20260105),
            20260105
        );
        assert_eq!(
            overnight.effective_session_date(20260106, parse_hhmm_to_sec("09:30").unwrap(), 20260105),
            20260106
        );
    }
}
