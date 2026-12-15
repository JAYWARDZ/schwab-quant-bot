"""Unit tests for Defensive Live News/Macro Shield and Core Blend daily paper runner."""

from __future__ import annotations

from schwab_bot.data.news_shield import (
    NewsHeadlineItem,
    evaluate_news_shield,
    parse_polygon_news_item,
)
from schwab_bot.options import compute_shielded_core_blend_weights


def test_parse_polygon_news_and_evaluate_green_amber_red_states():
    raw_normal = {
        "title": "S&P 500 edges higher as tech earnings beat estimates",
        "description": "Broad market index climbs smoothly.",
        "published_utc": "2026-12-15T18:00:00Z",
        "publisher": {"name": "MarketWatch"},
        "tickers": ["SPY", "QQQ"],
        "insights": [{"ticker": "SPY", "sentiment": "positive"}],
    }
    h_ok = parse_polygon_news_item(raw_normal)
    assert h_ok is not None
    assert h_ok.sentiment == "positive"
    assert not h_ok.matched_severe

    # 1. GREEN: normal VIX contango + calm news
    g = evaluate_news_shield([h_ok], vix=15.5, vix3m=18.2)
    assert g.status == "GREEN"
    assert g.risk_scale_factor == 1.0
    assert not g.vix_inverted

    # 2. AMBER: single severe systemic headline (without VIX inversion) -> 0.75x scale
    h_sev1 = parse_polygon_news_item(
        {
            "title": "Regional lender hit by bank run concerns after deposit outflow",
            "published_utc": "2026-12-15T19:00:00Z",
            "publisher": {"name": "Reuters"},
            "tickers": ["XLF", "SPY"],
            "insights": [{"ticker": "XLF", "sentiment": "negative"}],
        }
    )
    assert h_sev1 is not None and "bank run" in h_sev1.matched_severe
    a = evaluate_news_shield([h_ok, h_sev1], vix=19.0, vix3m=20.5)
    assert a.status == "AMBER"
    assert a.risk_scale_factor == 0.75

    # 3. RED: VIX inversion (VIX > VIX3M) -> 0.50x scale
    r_vix = evaluate_news_shield([h_ok], vix=24.5, vix3m=21.0)
    assert r_vix.status == "RED"
    assert r_vix.risk_scale_factor == 0.50
    assert r_vix.vix_inverted

    # 4. RED: >= 2 severe headlines -> 0.50x scale
    h_sev2 = NewsHeadlineItem(
        published_utc="2026-12-15T19:10:00Z",
        publisher="Bloomberg",
        title="NYSE triggers circuit breaker amid flash crash",
        tickers=["SPY"],
        sentiment="negative",
        matched_severe=["circuit breaker", "flash crash"],
    )
    r_news = evaluate_news_shield([h_sev1, h_sev2], vix=22.0, vix3m=23.0)
    assert r_news.status == "RED"
    assert r_news.risk_scale_factor == 0.50


def test_shielded_core_blend_trims_equities_but_preserves_safe_havens():
    # Track A holds 60% SPY + 40% SGOV; Macro holds 40% QQQ + 30% UUP + 30% TLT
    # Under RED shield (0.50x): risky equities (SPY, QQQ) get cut in half into SGOV,
    # while safe havens (UUP, TLT) stay intact and total weight == 1.00 (zero leverage).
    w = compute_shielded_core_blend_weights(
        track_a_weights={"SPY": 0.60, "SGOV": 0.40},
        macro_trend_weights={"QQQ": 0.40, "UUP": 0.30, "TLT": 0.30},
        risk_scale_factor=0.50,
    )
    assert abs(w["SPY"] - 0.15) < 1e-5   # 0.60 * 0.50 * 0.50
    assert abs(w["QQQ"] - 0.10) < 1e-5   # 0.40 * 0.50 * 0.50
    assert abs(w["UUP"] - 0.15) < 1e-5   # 0.30 * 0.50 (untrimmed safe haven)
    assert abs(w["TLT"] - 0.15) < 1e-5   # 0.30 * 0.50 (untrimmed safe haven)
    assert abs(w["SGOV"] - 0.45) < 1e-5  # Remainder swept cleanly into SGOV
    assert abs(sum(w.values()) - 1.0) < 1e-5
