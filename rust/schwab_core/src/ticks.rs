//! Fixed-point integer sub-penny tick math (1:1 mirror of `src/schwab_bot/engine/ticks.py`).
//! `1 tick = $0.0001` (`TICKS_PER_DOLLAR = 10_000`).

pub const TICKS_PER_DOLLAR: i64 = 10_000;
pub const DOLLAR_TICKS: i64 = 10_000;
pub const PENNY_TICKS: i64 = 100;
pub const SUBPENNY_TICKS: i64 = 1;

pub fn price_to_ticks(price: f64) -> Result<i64, String> {
    if !price.is_finite() || price <= 0.0 {
        return Err(format!("price must be finite and positive (got {price})"));
    }
    let ticks = (price * TICKS_PER_DOLLAR as f64).round() as i64;
    if ticks <= 0 {
        return Err(format!("price rounds to non-positive ticks (got {price})"));
    }
    Ok(ticks)
}

pub fn dollars_to_ticks(amount: f64) -> Result<i64, String> {
    if !amount.is_finite() {
        return Err(format!("amount must be finite (got {amount})"));
    }
    Ok((amount * TICKS_PER_DOLLAR as f64).round() as i64)
}

pub fn ticks_to_price(ticks: i64) -> f64 {
    if ticks >= DOLLAR_TICKS && ticks % PENNY_TICKS == 0 {
        ((ticks as f64 / TICKS_PER_DOLLAR as f64) * 100.0).round() / 100.0
    } else {
        ((ticks as f64 / TICKS_PER_DOLLAR as f64) * 10_000.0).round() / 10_000.0
    }
}

pub fn tick_increment_for_ticks(price_ticks: i64, min_increment_ticks: Option<i64>) -> i64 {
    let rule_612 = if price_ticks >= DOLLAR_TICKS {
        PENNY_TICKS
    } else {
        SUBPENNY_TICKS
    };
    match min_increment_ticks {
        Some(inc) if inc > rule_612 => inc,
        _ => rule_612,
    }
}

pub fn marketable_buy_limit_ticks(
    ask_ticks: i64,
    min_increment_ticks: Option<i64>,
) -> Result<i64, String> {
    if ask_ticks <= 0 {
        return Err(format!("ask_ticks must be positive (got {ask_ticks})"));
    }
    let inc = tick_increment_for_ticks(ask_ticks, min_increment_ticks);
    let mut rounded = ((ask_ticks + inc - 1) / inc) * inc;
    let inc_after = tick_increment_for_ticks(rounded, min_increment_ticks);
    if inc_after > inc {
        rounded = ((rounded + inc_after - 1) / inc_after) * inc_after;
    }
    Ok(rounded)
}

pub fn marketable_sell_limit_ticks(
    bid_ticks: i64,
    slippage_pct: f64,
    min_increment_ticks: Option<i64>,
) -> Result<i64, String> {
    if bid_ticks <= 0 {
        return Err(format!("bid_ticks must be positive (got {bid_ticks})"));
    }
    if !slippage_pct.is_finite() || slippage_pct < 0.0 {
        return Err(format!(
            "slippage_pct must be finite and non-negative (got {slippage_pct})"
        ));
    }
    let slip = slippage_pct.min(1.0);
    let scaled = ((bid_ticks as f64 * (1.0 - slip)) * 1_000_000.0).round() / 1_000_000.0;
    let raw_ticks = (scaled.floor() as i64).max(SUBPENNY_TICKS);
    let inc = tick_increment_for_ticks(raw_ticks, min_increment_ticks);
    let floored = (raw_ticks / inc) * inc;
    Ok(floored.max(inc))
}

pub fn stop_price_ticks(ref_ticks: i64, stop_pct: f64) -> Result<i64, String> {
    if ref_ticks <= 0 {
        return Err(format!("ref_ticks must be positive (got {ref_ticks})"));
    }
    if !stop_pct.is_finite() || stop_pct < 0.0 {
        return Err(format!(
            "stop_pct must be finite and non-negative (got {stop_pct})"
        ));
    }
    let raw = (ref_ticks as f64 * (1.0 - stop_pct)).round() as i64;
    Ok(raw.max(SUBPENNY_TICKS))
}

pub fn target_price_ticks(entry_ticks: i64, target_move_ticks: i64) -> Result<i64, String> {
    if entry_ticks <= 0 {
        return Err(format!("entry_ticks must be positive (got {entry_ticks})"));
    }
    let move_ticks = target_move_ticks.max(0);
    Ok((entry_ticks + move_ticks).max(entry_ticks + SUBPENNY_TICKS))
}

pub fn notional_ticks(shares: i64, price_ticks: i64) -> Result<i64, String> {
    if shares < 0 || price_ticks < 0 {
        return Err("shares and price_ticks must be non-negative".to_string());
    }
    shares
        .checked_mul(price_ticks)
        .ok_or_else(|| "notional_ticks overflow".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rule_612_and_limits() {
        assert_eq!(price_to_ticks(0.29).unwrap(), 2_900);
        assert_eq!(price_to_ticks(0.9999).unwrap(), 9_999);
        assert_eq!(price_to_ticks(1.00).unwrap(), 10_000);
        assert_eq!(price_to_ticks(1.0001).unwrap(), 10_001);
        assert_eq!(price_to_ticks(6.85).unwrap(), 68_500);
        assert_eq!(ticks_to_price(68_500), 6.85);
        assert_eq!(ticks_to_price(9_999), 0.9999);
        assert!(price_to_ticks(0.0).is_err());
        assert!(price_to_ticks(f64::NAN).is_err());

        assert_eq!(tick_increment_for_ticks(9_999, None), 1);
        assert_eq!(tick_increment_for_ticks(10_000, None), 100);
        assert_eq!(tick_increment_for_ticks(9_999, Some(100)), 100);

        assert_eq!(marketable_buy_limit_ticks(9_999, None).unwrap(), 9_999);
        assert_eq!(marketable_buy_limit_ticks(10_000, None).unwrap(), 10_000);
        assert_eq!(marketable_buy_limit_ticks(10_001, None).unwrap(), 10_100);
        assert_eq!(marketable_buy_limit_ticks(68_401, None).unwrap(), 68_500);
        assert_eq!(marketable_buy_limit_ticks(9_950, Some(100)).unwrap(), 10_000);

        assert_eq!(
            marketable_sell_limit_ticks(68_500, 0.005, None).unwrap(),
            68_100
        );
        assert_eq!(
            marketable_sell_limit_ticks(10_000, 0.005, None).unwrap(),
            9_950
        );
        assert_eq!(
            marketable_sell_limit_ticks(5_000, 0.005, Some(100)).unwrap(),
            4_900
        );
        assert_eq!(stop_price_ticks(68_500, 0.01).unwrap(), 67_815);
        assert_eq!(target_price_ticks(68_500, 1_500).unwrap(), 70_000);
        assert_eq!(notional_ticks(100, 68_500).unwrap(), 6_850_000);
    }
}
