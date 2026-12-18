"""Stage 2 persistent daily paper runner for Method #4: Cash-Secured ETF Wheel (1:1 BSM Engine).

Runs an isolated, strictly zero-leverage 1-contract cash-secured Wheel paper portfolio
(default `XLF`, $5,500 collateral budget) exercising `black_scholes.py` (`bsm_price_and_greeks`,
`find_strike_for_delta`, `evaluate_option_quote` with covered-call share checks) daily alongside
Track A & Core Blend.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from schwab_bot.data.etf_daily import EtfDailyDataLoader
from schwab_bot.engine.etf_swing import DailyBar
from schwab_bot.options.black_scholes import (
    CONTRACT_MULTIPLIER,
    OptionQuoteGateConfig,
    bsm_price_and_greeks,
    evaluate_option_quote,
    find_strike_for_delta,
)
from schwab_bot.options.core_blend_runner import _resolve_latest_series_value
from schwab_bot.options.macro_wheel import CashSecuredWheelConfig, load_or_fetch_macro_daily_bars
from schwab_bot.options.xsp_overlay import fetch_or_load_vix_series


class WheelPaperHaltedError(RuntimeError):
    """Raised when Method #4 Wheel paper execution is blocked by an active kill switch."""


@dataclass
class WheelPaperResult:
    trade_date: str
    executed_at_utc: str
    skipped_duplicate: bool
    symbol: str
    spot_price: float
    sma200: float
    vix: float | None
    vix3m: float | None
    trading_days_completed: int
    equity_before_usd: float
    equity_after_usd: float
    cash_after_usd: float
    shares_held: int
    open_option: dict[str, Any] | None
    action: str
    reason: str
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_not_killed(data_dir: Path) -> None:
    kill_path = data_dir / "kill_switch.json"
    if kill_path.exists():
        try:
            payload = json.loads(kill_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WheelPaperHaltedError(
                f"Method #4 Wheel paper blocked (fail-closed): corrupt or unreadable kill_switch.json ({exc})."
            ) from exc
        if not isinstance(payload, dict):
            raise WheelPaperHaltedError(
                "Method #4 Wheel paper blocked (fail-closed): kill_switch.json must be a JSON object."
            )
        if payload.get("active") is True or payload.get("tripped") is True:
            raise WheelPaperHaltedError(
                "Method #4 Wheel paper blocked: emergency kill switch is ACTIVE (run `bot kill --reset` to clear)."
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_wheel_paper_step(
    *,
    data_dir: Path,
    symbol: str = "XLF",
    starting_equity_usd: float = 5500.0,
    refresh: bool = True,
    force: bool = False,
    config: CashSecuredWheelConfig | None = None,
    bars: list[DailyBar] | None = None,
    vix_map: dict[date, float] | None = None,
    vix3m_map: dict[date, float] | None = None,
    close_dte_days: int = 5,
) -> WheelPaperResult:
    """Execute one idempotent EOD paper step for Method #4 Cash-Secured ETF Wheel."""
    data_dir = Path(data_dir)
    _assert_not_killed(data_dir)
    sym = symbol.strip().upper()
    cfg = config or CashSecuredWheelConfig(symbol=sym)
    etf_dir = data_dir / "cache" / "etf_daily"

    if bars is None:
        loader = EtfDailyDataLoader(etf_dir)
        bars = loader.load_symbol(sym, refresh=refresh, source="yahoo" if refresh else "cache")
        if not bars:
            bars = load_or_fetch_macro_daily_bars(sym, cache_dir=etf_dir, refresh=refresh)
    if len(bars) < 205:
        raise RuntimeError(f"Insufficient daily history for Method #4 Wheel on {sym} ({len(bars)} bars)")

    bars_sorted = sorted(bars, key=lambda b: b.trade_date)
    latest_bar = bars_sorted[-1]
    latest_date = latest_bar.trade_date
    latest_iso = latest_date.isoformat()
    spot = float(latest_bar.close)
    sma200 = sum(b.close for b in bars_sorted[-200:]) / 200.0

    vix_series = vix_map if vix_map is not None else fetch_or_load_vix_series("^VIX", cache_dir=etf_dir, refresh=refresh)
    vix3m_series = (
        vix3m_map if vix3m_map is not None else fetch_or_load_vix_series("^VIX3M", cache_dir=etf_dir, refresh=refresh)
    )
    vix_val = _resolve_latest_series_value(vix_series, latest_date)
    vix3m_val = _resolve_latest_series_value(vix3m_series, latest_date)
    sigma = max(0.12, min(0.80, ((vix_val / 100.0) if vix_val is not None else 0.20) + 0.03))
    rf = float(cfg.cash_rf_annual)

    state_path = data_dir / "wheel_paper_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "symbol": sym,
            "starting_equity_usd": float(starting_equity_usd),
            "cash_usd": float(starting_equity_usd),
            "shares": 0,
            "open_option": None,
            "last_trade_date": None,
            "trading_days_completed": 0,
            "completed_cycles": 0,
            "total_premium_collected_usd": 0.0,
            "total_commissions_usd": 0.0,
            "equity_curve": [],
        }

    cash = float(state.get("cash_usd", starting_equity_usd))
    shares = int(state.get("shares", 0))
    open_opt: dict[str, Any] | None = dict(state["open_option"]) if state.get("open_option") else None

    def _option_liability(opt: dict[str, Any] | None, cur_spot: float, cur_sigma: float) -> float:
        if not opt:
            return 0.0
        rem_dte = max(0, int(opt.get("dte_remaining", 0)))
        t_yr = rem_dte / 252.0
        val = bsm_price_and_greeks(
            opt["option_type"],
            cur_spot,
            float(opt["strike"]),
            t_yr,
            rf,
            0.015,
            cur_sigma,
        )
        return float(val.price) * CONTRACT_MULTIPLIER * int(opt.get("contracts", 1))

    eq_before = cash + shares * spot - _option_liability(open_opt, spot, sigma)
    now_iso = datetime.now(timezone.utc).isoformat()

    if state.get("last_trade_date") == latest_iso and not force:
        return WheelPaperResult(
            trade_date=latest_iso,
            executed_at_utc=now_iso,
            skipped_duplicate=True,
            symbol=sym,
            spot_price=round(spot, 2),
            sma200=round(sma200, 2),
            vix=round(vix_val, 2) if vix_val is not None else None,
            vix3m=round(vix3m_val, 2) if vix3m_val is not None else None,
            trading_days_completed=int(state.get("trading_days_completed", 0)),
            equity_before_usd=round(eq_before, 2),
            equity_after_usd=round(eq_before, 2),
            cash_after_usd=round(cash, 2),
            shares_held=shares,
            open_option=open_opt,
            action="SKIPPED_DUPLICATE",
            reason=f"Already evaluated {latest_iso}",
            events=[],
        )

    is_rerun_same_date = state.get("last_trade_date") == latest_iso
    events: list[dict[str, Any]] = []
    action = "HOLD_CASH_SGOV"
    reason = "Standing by in SGOV T-bill carry"

    # 1. Accrue 1 trading day of SGOV T-bill carry on cash (skip on same-day force rerun)
    if not is_rerun_same_date and cash > 0.0 and state.get("last_trade_date") is not None:
        cash += cash * (rf / 252.0)

    # 2. Manage existing short option (mark-to-market, 60% early profit take, pin-risk close/roll, or expiration)
    pin_risk_closed = False
    pin_risk_close_reason = ""
    skip_new_entry = False
    if open_opt is not None:
        if not is_rerun_same_date:
            open_opt["dte_remaining"] = max(0, int(open_opt["dte_remaining"]) - 1)
        rem_dte = int(open_opt["dte_remaining"])
        strike = float(open_opt["strike"])
        ot = str(open_opt["option_type"])
        contracts = max(1, int(open_opt.get("contracts", 1)))
        entry_credit = float(open_opt["entry_credit_per_share"])
        mark_val = bsm_price_and_greeks(ot, spot, strike, rem_dte / 252.0, rf, 0.015, sigma)
        open_opt["mark_price"] = round(mark_val.price, 4)
        open_opt["delta"] = round(mark_val.delta, 4)
        open_opt["theta_per_day"] = round(mark_val.theta_per_day, 4)

        if rem_dte <= 0:
            if ot == "put" and spot < strike:
                # Cash-secured assignment: buy 100 shares at strike
                cost = strike * CONTRACT_MULTIPLIER * contracts
                cash -= cost
                shares += int(CONTRACT_MULTIPLIER) * contracts
                action = "PUT_ASSIGNED"
                reason = f"Short {sym} ${strike:.0f}P assigned at expiry (spot ${spot:.2f}) -> now hold {shares} sh"
            elif ot == "call" and spot > strike and shares >= int(CONTRACT_MULTIPLIER) * contracts:
                # Covered call assignment: deliver 100 shares at strike
                proceeds = strike * CONTRACT_MULTIPLIER * contracts
                cash += proceeds
                shares -= int(CONTRACT_MULTIPLIER) * contracts
                action = "CALL_ASSIGNED"
                reason = f"Covered {sym} ${strike:.0f}C called away at expiry (spot ${spot:.2f})"
            else:
                action = "EXPIRED_WORTHLESS"
                reason = f"Short {sym} ${strike:.0f}{ot[0].upper()} expired worthless (100% premium kept)"
            state["completed_cycles"] = int(state.get("completed_cycles", 0)) + 1
            events.append({"event": action, "option_type": ot, "strike": strike, "spot": round(spot, 2)})
            open_opt = None
        elif mark_val.price <= entry_credit * float(cfg.early_close_mark_ratio):
            buyback_px = mark_val.price + float(cfg.slippage_per_contract_pts)
            cost = buyback_px * CONTRACT_MULTIPLIER * contracts + float(cfg.commission_per_leg_usd) * contracts
            if cost <= cash:
                cash -= cost
                state["total_commissions_usd"] = round(
                    float(state.get("total_commissions_usd", 0.0)) + float(cfg.commission_per_leg_usd) * contracts, 2
                )
                state["completed_cycles"] = int(state.get("completed_cycles", 0)) + 1
                action = "EARLY_PROFIT_TAKE"
                reason = f"Closed short {sym} ${strike:.0f}{ot[0].upper()} at ${buyback_px:.2f} (<=40% mark)"
                events.append({"event": action, "option_type": ot, "strike": strike, "buyback_px": round(buyback_px, 4)})
                open_opt = None
            else:
                action = "HOLD_SHORT_OPTION"
                reason = (
                    f"Holding short {sym} ${strike:.0f}{ot[0].upper()} ({rem_dte}d left; "
                    f"early-close cost ${cost:.2f} > cash ${cash:.2f}, zero margin borrowing)"
                )
        elif close_dte_days > 0 and rem_dte <= int(close_dte_days):
            # Pin-risk guard: close/roll before expiry Friday 5:30 PM ET after-hours assignment window
            buyback_px = mark_val.price + float(cfg.slippage_per_contract_pts)
            comm_usd = float(cfg.commission_per_leg_usd) * contracts
            cost = buyback_px * CONTRACT_MULTIPLIER * contracts + comm_usd
            unwind_shares = int(CONTRACT_MULTIPLIER) * contracts
            if cost <= cash:
                cash -= cost
                state["total_commissions_usd"] = round(
                    float(state.get("total_commissions_usd", 0.0)) + comm_usd, 2
                )
                state["completed_cycles"] = int(state.get("completed_cycles", 0)) + 1
                action = "PIN_RISK_CLOSE"
                reason = (
                    f"Closed short {sym} ${strike:.0f}{ot[0].upper()} at ${buyback_px:.2f} "
                    f"(pin-risk guard: {rem_dte}d <= {int(close_dte_days)}d DTE before expiry pin window)"
                )
                pin_risk_closed = True
                pin_risk_close_reason = reason
                events.append(
                    {
                        "event": action,
                        "option_type": ot,
                        "strike": strike,
                        "rem_dte": rem_dte,
                        "buyback_px": round(buyback_px, 4),
                    }
                )
                open_opt = None
            elif ot == "call" and shares >= unwind_shares:
                # Cash-safe buy-write unwind: sell covered shares at spot & buy-to-close deep ITM call
                # in the same step so cash remains strictly >= 0.0 (zero margin borrowing!)
                share_proceeds = spot * unwind_shares
                if cash + share_proceeds >= cost:
                    cash = cash + share_proceeds - cost
                    shares -= unwind_shares
                    state["total_commissions_usd"] = round(
                        float(state.get("total_commissions_usd", 0.0)) + comm_usd, 2
                    )
                    state["completed_cycles"] = int(state.get("completed_cycles", 0)) + 1
                    action = "PIN_RISK_BUYWRITE_UNWIND"
                    reason = (
                        f"Buy-write unwind: sold {unwind_shares} sh {sym} @ ${spot:.2f} & closed deep-ITM "
                        f"${strike:.0f}C @ ${buyback_px:.2f} (pin-risk guard {rem_dte}d <= {int(close_dte_days)}d, "
                        f"cash-safe ${cash:.2f} >= $0)"
                    )
                    pin_risk_closed = True
                    pin_risk_close_reason = reason
                    skip_new_entry = True
                    events.append(
                        {
                            "event": action,
                            "option_type": ot,
                            "strike": strike,
                            "rem_dte": rem_dte,
                            "shares_sold": unwind_shares,
                            "spot": round(spot, 2),
                            "buyback_px": round(buyback_px, 4),
                            "cash_after_usd": round(cash, 2),
                        }
                    )
                    open_opt = None
                else:
                    action = "HOLD_SHORT_OPTION"
                    reason = (
                        f"Holding short {sym} ${strike:.0f}C ({rem_dte}d left; buy-write unwind still below cost, "
                        "zero margin borrowing)"
                    )
            else:
                action = "HOLD_SHORT_OPTION"
                reason = (
                    f"Holding short {sym} ${strike:.0f}{ot[0].upper()} ({rem_dte}d left; "
                    f"pin-risk close cost ${cost:.2f} > cash ${cash:.2f}, zero margin borrowing)"
                )
        else:
            action = "HOLD_SHORT_OPTION"
            reason = f"Holding short {sym} ${strike:.0f}{ot[0].upper()} ({rem_dte}d left, mark ${mark_val.price:.2f}, delta {mark_val.delta:+.2f})"

    # 3. If no open option, check entry gates using hardened 1:1 BSM engine
    if open_opt is None and not skip_new_entry:
        vix_ok = (
            (not cfg.require_vix_contango)
            or (vix_val is not None and vix3m_val is not None and vix_val < vix3m_val)
        )
        vix_cap_ok = (vix_val is None) or (vix_val <= float(cfg.max_vix_entry))
        sma_ok = (not cfg.require_above_sma200) or (spot > sma200)
        t_entry = float(cfg.dte_entry_trading_days) / 252.0
        cal_dte = float(cfg.dte_entry_trading_days) * (365.0 / 252.0)

        if shares >= int(CONTRACT_MULTIPLIER):
            # Phase 2 of Wheel: sell strictly covered call (verified by owned_underlying_shares >= 100)
            k_call = max(1.0, round(spot * (1.0 + float(cfg.call_otm_pct))))
            val = bsm_price_and_greeks("call", spot, k_call, t_entry, rf, 0.015, sigma)
            # Construct conservative synthetic NBBO around BSM fair value for passive sell gate check
            bid = max(0.05, round(val.price + 0.05, 2))
            ask = round(bid + 0.04, 2)
            gate_cfg = OptionQuoteGateConfig(
                min_net_edge_usd_per_share=0.02,
                max_spread_pct=0.25,
                min_abs_delta=0.10,
                max_abs_delta=0.45,
                cash_collateral_budget_usd=cash,
                contracts=1,
                owned_underlying_shares=shares,
            )
            dec = evaluate_option_quote(val, k_call, cal_dte, bid, ask, gate_cfg)
            if dec.action == "PASSIVE_SELL_LIMIT" and val.price > float(cfg.slippage_per_contract_pts) + 0.05:
                fill_px = max(0.05, round(val.price - float(cfg.slippage_per_contract_pts), 4))
                net_credit = fill_px * CONTRACT_MULTIPLIER - float(cfg.commission_per_leg_usd)
                cash += net_credit
                state["total_premium_collected_usd"] = round(
                    float(state.get("total_premium_collected_usd", 0.0)) + net_credit, 2
                )
                state["total_commissions_usd"] = round(
                    float(state.get("total_commissions_usd", 0.0)) + float(cfg.commission_per_leg_usd), 2
                )
                open_opt = {
                    "option_type": "call",
                    "strike": k_call,
                    "contracts": 1,
                    "entry_date": latest_iso,
                    "dte_remaining": int(cfg.dte_entry_trading_days),
                    "entry_credit_per_share": fill_px,
                    "mark_price": round(val.price, 4),
                    "delta": round(val.delta, 4),
                    "theta_per_day": round(val.theta_per_day, 4),
                }
                leg_action = "SELL_COVERED_CALL"
                leg_reason = f"Sold 1 covered {sym} ${k_call:.0f}C @ ${fill_px:.2f} (delta {val.delta:+.2f})"
                events.append({"event": leg_action, "strike": k_call, "credit_per_share": fill_px})
                if pin_risk_closed:
                    action = "PIN_RISK_ROLL"
                    reason = f"{pin_risk_close_reason} -> {leg_reason}"
                else:
                    action = leg_action
                    reason = leg_reason
        elif sma_ok and vix_ok and vix_cap_ok:
            # Phase 1 of Wheel: sell cash-secured 25-delta OTM put
            k_put = find_strike_for_delta("put", spot, float(cfg.put_abs_delta), t_entry, rf, 0.015, sigma, step=1.0)
            val = bsm_price_and_greeks("put", spot, k_put, t_entry, rf, 0.015, sigma)
            bid = max(0.05, round(val.price + 0.05, 2))
            ask = round(bid + 0.04, 2)
            gate_cfg = OptionQuoteGateConfig(
                min_net_edge_usd_per_share=0.02,
                max_spread_pct=0.25,
                min_abs_delta=0.10,
                max_abs_delta=0.45,
                cash_collateral_budget_usd=cash,
                contracts=1,
                owned_underlying_shares=0,
            )
            dec = evaluate_option_quote(val, k_put, cal_dte, bid, ask, gate_cfg)
            if dec.action == "PASSIVE_SELL_LIMIT" and val.price > float(cfg.slippage_per_contract_pts) + 0.05:
                fill_px = max(0.05, round(val.price - float(cfg.slippage_per_contract_pts), 4))
                net_credit = fill_px * CONTRACT_MULTIPLIER - float(cfg.commission_per_leg_usd)
                cash += net_credit
                state["total_premium_collected_usd"] = round(
                    float(state.get("total_premium_collected_usd", 0.0)) + net_credit, 2
                )
                state["total_commissions_usd"] = round(
                    float(state.get("total_commissions_usd", 0.0)) + float(cfg.commission_per_leg_usd), 2
                )
                open_opt = {
                    "option_type": "put",
                    "strike": k_put,
                    "contracts": 1,
                    "entry_date": latest_iso,
                    "dte_remaining": int(cfg.dte_entry_trading_days),
                    "entry_credit_per_share": fill_px,
                    "mark_price": round(val.price, 4),
                    "delta": round(val.delta, 4),
                    "theta_per_day": round(val.theta_per_day, 4),
                }
                leg_action = "SELL_CASH_SECURED_PUT"
                leg_reason = f"Sold 1 cash-secured {sym} ${k_put:.0f}P @ ${fill_px:.2f} (collateral ${k_put * 100:,.0f}, delta {val.delta:+.2f})"
                events.append({"event": leg_action, "strike": k_put, "credit_per_share": fill_px})
                if pin_risk_closed:
                    action = "PIN_RISK_ROLL"
                    reason = f"{pin_risk_close_reason} -> {leg_reason}"
                else:
                    action = leg_action
                    reason = leg_reason
            elif not pin_risk_closed:
                reason = f"Entry gate skipped short put ({dec.reason})"
        elif not pin_risk_closed:
            blocks = []
            if not sma_ok:
                blocks.append(f"{sym} ${spot:.2f} <= SMA200 ${sma200:.2f}")
            if not vix_ok:
                blocks.append(f"VIX {vix_val} >= VIX3M {vix3m_val}")
            if not vix_cap_ok:
                blocks.append(f"VIX {vix_val} > {cfg.max_vix_entry}")
            reason = "Gated in SGOV carry: " + "; ".join(blocks)

    eq_after = cash + shares * spot - _option_liability(open_opt, spot, sigma)
    days_done = int(state.get("trading_days_completed", 0)) + (0 if is_rerun_same_date else 1)

    state["symbol"] = sym
    state["cash_usd"] = round(cash, 2)
    state["shares"] = shares
    state["open_option"] = open_opt
    state["last_trade_date"] = latest_iso
    state["trading_days_completed"] = days_done
    state["current_equity_usd"] = round(eq_after, 2)
    state["last_spot"] = round(spot, 2)
    state["last_sma200"] = round(sma200, 2)
    state["last_action"] = action
    state["last_reason"] = reason
    curve = [pt for pt in (state.get("equity_curve") or []) if pt.get("date") != latest_iso]
    curve.append(
        {
            "date": latest_iso,
            "equity_usd": round(eq_after, 2),
            "cash_usd": round(cash, 2),
            "shares": shares,
            "action": action,
        }
    )
    state["equity_curve"] = curve[-500:]
    _write_json(state_path, state)

    result = WheelPaperResult(
        trade_date=latest_iso,
        executed_at_utc=now_iso,
        skipped_duplicate=False,
        symbol=sym,
        spot_price=round(spot, 2),
        sma200=round(sma200, 2),
        vix=round(vix_val, 2) if vix_val is not None else None,
        vix3m=round(vix3m_val, 2) if vix3m_val is not None else None,
        trading_days_completed=days_done,
        equity_before_usd=round(eq_before, 2),
        equity_after_usd=round(eq_after, 2),
        cash_after_usd=round(cash, 2),
        shares_held=shares,
        open_option=open_opt,
        action=action,
        reason=reason,
        events=events,
    )
    log_path = data_dir / "wheel_paper_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict()) + "\n")
    return result
