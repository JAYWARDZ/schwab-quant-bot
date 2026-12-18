"""Defensive verification suite for Superhero Programmer #3: SovereignShield (Rounds 1 + 2).

Seals Red-Team Antagonist #3 (Foreign / International Government & Sovereign Geopolitical Shocks):
1. NewsShield batched 6-ticker coverage, cross-ticker eviction shield, sovereign keywords,
   title-only severe match + negation filter, fuzzy dedup, exact Tier-1 allowlist, same-article
   cluster check, sentiment!=positive gate, VIX>=25 stress gate, partial blackout fail-safe,
   and follow_redirects=False.
2. Core Blend T-bill-only SAFE_HAVEN_ETFS, post-blend 35% tech cluster cap, fail-closed kill-switch
   (active/tripped/corrupt), <=1 NYSE trading-day VIX staleness, and tier hysteresis persistence.
3. EtfSwingPortfolioEngine & RegimeGate fail-safe benchmark handling, BEAR_RED IBS block,
   daily Sleeve B SMA200 defensive prune, and 35% tech cluster cap.
4. DailyScanner 5-letter foreign/ADR/bankrupt/warrant/right/unit suffix + non-alpha (.,-,+,/)
   rejection & no fabricated NASDAQ venue in grouped-daily fallback.
5. XSP overlay Yahoo VIX ET timestamp alignment, follow_redirects=False, and atomic Parquet write.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from polygon.exceptions import BadResponse

from schwab_bot.config import BotConfig
from schwab_bot.data.news_shield import (
    CAUTION_MACRO_KEYWORDS,
    DEFAULT_SHIELD_TICKERS,
    SEVERE_MACRO_KEYWORDS,
    TIER1_PUBLISHERS,
    NewsHeadlineItem,
    deduplicate_headline_clusters,
    evaluate_news_shield,
    fetch_live_news_shield,
    headline_jaccard_similarity,
    is_tier1_publisher,
    parse_polygon_news_item,
)
from schwab_bot.data.watchlist import DailyScanner, is_restricted_symbol
from schwab_bot.engine.etf_swing import (
    TECH_CLUSTER_ETFS,
    ControlMode,
    DailyBar,
    EtfSwingConfig,
    EtfSwingPortfolioEngine,
    MarketRegime,
    RegimeGate,
)
from schwab_bot.options.core_blend_runner import (
    SAFE_HAVEN_ETFS,
    CoreBlendHaltedError,
    _assert_core_blend_not_killed,
    _resolve_latest_series_value,
    compute_shielded_core_blend_weights,
)
from schwab_bot.options.xsp_overlay import fetch_or_load_vix_series


def test_news_shield_batched_six_tickers_no_redirects_no_eviction_and_sovereign_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queried_tickers: list[str] = []
    request_count = 0
    captured_follow_redirects: list[bool] = []

    class _RecordingResp:
        status_code = 200

        def __init__(self, results: list[dict[str, object]]) -> None:
            self._results = results

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"results": self._results}

    class _RecordingClient:
        def __init__(self, *args, **kwargs) -> None:
            captured_follow_redirects.append(bool(kwargs.get("follow_redirects", True)))

        def __enter__(self) -> _RecordingClient:
            return self

        def __exit__(self, *args) -> bool:
            return False

        def get(self, url: str, params=None) -> _RecordingResp:
            nonlocal request_count
            request_count += 1
            p = params or {}
            raw_t = str(p.get("ticker.any_of") or p.get("ticker") or "")
            syms = [s.strip() for s in raw_t.split(",") if s.strip()]
            queried_tickers.extend(syms)
            # Flood SPY/QQQ bucket with 15 newer benign fluff items, while XLE/UUP bucket has 2 older severe shocks
            if "SPY" in syms:
                fluff = [
                    {
                        "title": f"SPY quiet midday market wrap #{i}",
                        "published_utc": f"2026-12-16T19:{i:02d}:00Z",
                        "publisher": {"name": "MarketWatch"},
                        "tickers": ["SPY"],
                        "insights": [{"ticker": "SPY", "sentiment": "neutral"}],
                    }
                    for i in range(15)
                ]
                return _RecordingResp(fluff)
            if "XLE" in syms or "UUP" in syms:
                return _RecordingResp(
                    [
                        {
                            "title": "Gulf oil embargo declared after tanker seizure",
                            "published_utc": "2026-12-16T12:00:00Z",
                            "publisher": {"name": "Reuters"},
                            "tickers": ["XLE"],
                            "insights": [{"ticker": "XLE", "sentiment": "negative"}],
                        },
                        {
                            "title": "Emerging market currency crisis sparks emergency capital controls",
                            "published_utc": "2026-12-16T12:05:00Z",
                            "publisher": {"name": "Bloomberg"},
                            "tickers": ["UUP"],
                            "insights": [{"ticker": "UUP", "sentiment": "negative"}],
                        },
                    ]
                )
            return _RecordingResp([])

    monkeypatch.setattr(httpx, "Client", _RecordingClient)
    assessment = fetch_live_news_shield(
        limit=10,
        vix=16.0,
        vix3m=18.5,
        api_key="test-key",
        request_delay_sec=0.0,
    )
    # All 6 tickers covered in <= 3 batched requests (under Polygon free-tier 5 req/min 429 limit)
    assert set(queried_tickers) == set(DEFAULT_SHIELD_TICKERS)
    assert request_count <= 3
    assert captured_follow_redirects == [False]
    # Older XLE/UUP severe shocks MUST NOT be evicted by 15 newer SPY fluff headlines!
    assert assessment.severe_keyword_hits == 2
    assert assessment.status == "RED"
    assert assessment.risk_scale_factor == 0.50

    # Stale "jerome powell" replaced by "fed chair", and sovereign shock keywords present
    assert "jerome powell" not in CAUTION_MACRO_KEYWORDS
    assert "fed chair" in CAUTION_MACRO_KEYWORDS
    assert "opec cut" in CAUTION_MACRO_KEYWORDS
    for kw in (
        "export ban",
        "naval blockade",
        "oil embargo",
        "capital controls",
        "martial law",
        "sovereign default",
        "currency crisis",
        "missile strike",
    ):
        assert kw in SEVERE_MACRO_KEYWORDS
        parsed = parse_polygon_news_item({"title": f"Breaking: {kw} shakes global markets"})
        assert parsed is not None
        assert kw in parsed.matched_severe


def test_news_shield_anti_spoofing_exact_tier1_same_article_sentiment_and_vix25() -> None:
    # 1. SEO description smuggling ignored
    seo_spoof = parse_polygon_news_item(
        {
            "title": "Top 5 dividend ETFs to watch this quarter",
            "description": "Unlike the 2010 flash crash or a bank run or missile strike, dividends stay steady.",
            "publisher": {"name": "ClickbaitFinance"},
            "insights": [{"ticker": "SPY", "sentiment": "positive"}],
        }
    )
    assert seo_spoof is not None and seo_spoof.matched_severe == []

    # 2. Negated severe phrases ignored
    for negated_title in (
        "Regulator sees no risk of bank failure in 2026",
        "Emerging nation avoids sovereign default with IMF deal",
        "Bank run unlikely after Treasury liquidity backstop",
        "Central bank sees no systemic risk from bond volatility",
        "Fed chair rules out emergency rate cut",
    ):
        item = parse_polygon_news_item({"title": negated_title, "publisher": {"name": "Reuters"}})
        assert item is not None and item.matched_severe == []

    # 3. Exact normalized Tier-1 publisher check blocks "Reuters-Style Wire" & spoofed substrings!
    assert {"reuters", "bloomberg", "wsj", "wall street journal", "cnbc", "marketwatch"} <= TIER1_PUBLISHERS
    assert is_tier1_publisher("Reuters")
    assert is_tier1_publisher("The Wall Street Journal")
    assert is_tier1_publisher("Barron's")
    assert not is_tier1_publisher("Reuters-Style Wire")
    assert not is_tier1_publisher("FakeReutersBlog")
    assert not is_tier1_publisher("Bloomberg-Like Rumors")

    # 4. Syndicated 1-word rewrites (Jaccard >= 0.60) collapse into ONE cluster -> AMBER, NOT RED!
    rewrites = [
        NewsHeadlineItem(
            published_utc="2026-12-16T14:00:00Z",
            publisher="Reuters",
            title="Regional bank failure sparks major deposit run fears",
            tickers=["XLF"],
            sentiment="negative",
            matched_severe=["bank failure"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:01:00Z",
            publisher="Bloomberg",
            title="Regional bank failure triggers major deposit run fears",
            tickers=["XLF"],
            sentiment="negative",
            matched_severe=["bank failure"],
        ),
    ]
    assert headline_jaccard_similarity(rewrites[0].title, rewrites[1].title) >= 0.60
    assert len(deduplicate_headline_clusters(rewrites)) == 1
    dedup_eval = evaluate_news_shield(rewrites, vix=17.0, vix3m=19.0)
    assert dedup_eval.severe_keyword_hits == 1
    assert dedup_eval.status == "AMBER"

    # 5. Cross-article cluster spoof join BLOCKED: neutral Reuters + negative blog in SAME cluster
    #    must NOT satisfy tier1_neg_severe_clusters (must be same single article!).
    cross_article_spoof = [
        NewsHeadlineItem(
            published_utc="2026-12-16T14:00:00Z",
            publisher="Reuters",
            title="Foreign export ban review starts in semiconductor sector",
            tickers=["SMH"],
            sentiment="neutral",
            matched_severe=["export ban"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:01:00Z",
            publisher="AnonBlog",
            title="Foreign export ban review escalates in semiconductor sector",
            tickers=["SMH"],
            sentiment="negative",
            matched_severe=["export ban"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:02:00Z",
            publisher="Bloomberg",
            title="Naval blockade drill reported near Asian shipping lane",
            tickers=["XLE"],
            sentiment="neutral",
            matched_severe=["naval blockade"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:03:00Z",
            publisher="RumorMill",
            title="Naval blockade drill threatens major Asian shipping lane",
            tickers=["XLE"],
            sentiment="negative",
            matched_severe=["naval blockade"],
        ),
    ]
    cross_eval = evaluate_news_shield(cross_article_spoof, vix=18.0, vix3m=20.0)
    assert cross_eval.status == "AMBER"  # Capped at AMBER — NOT RED!

    # 6. Positive-sentiment severe headlines NEVER trigger AMBER or RED (even at VIX=26.0!)
    pos_severe = [
        NewsHeadlineItem(
            published_utc="2026-12-16T14:00:00Z",
            publisher="Reuters",
            title="Stocks rally sharply after brief trading halt resolves",
            tickers=["SPY"],
            sentiment="positive",
            matched_severe=["trading halt"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:05:00Z",
            publisher="Bloomberg",
            title="Oil plunges as oil embargo lifted in peace agreement",
            tickers=["XLE"],
            sentiment="positive",
            matched_severe=["oil embargo"],
        ),
    ]
    pos_single = evaluate_news_shield([pos_severe[0]], vix=16.0, vix3m=18.0)
    assert pos_single.status == "GREEN"
    pos_high_vix = evaluate_news_shield(pos_severe, vix=26.0, vix3m=27.0)
    assert pos_high_vix.status == "GREEN"

    # 7. VIX stress threshold raised to >= 25.0 for non-Tier-1 severe clusters
    spoof_clusters = [
        NewsHeadlineItem(
            published_utc="2026-12-16T14:00:00Z",
            publisher="Reuters-Style Wire",
            title="Unverified report claims naval blockade in South China Sea",
            tickers=["SPY"],
            sentiment="negative",
            matched_severe=["naval blockade"],
        ),
        NewsHeadlineItem(
            published_utc="2026-12-16T14:05:00Z",
            publisher="AnonRumorWire",
            title="Blog alleges emergency capital controls across Europe",
            tickers=["UUP"],
            sentiment="negative",
            matched_severe=["capital controls"],
        ),
    ]
    vix22 = evaluate_news_shield(spoof_clusters, vix=22.0, vix3m=23.5)
    assert vix22.status == "AMBER"  # 22.0 < 25.0 -> still capped at AMBER!
    vix25 = evaluate_news_shield(spoof_clusters, vix=25.5, vix3m=26.5)
    assert vix25.status == "RED" and vix25.risk_scale_factor == 0.50


def test_news_shield_partial_and_total_blackout_fail_safe_to_amber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DownClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> _DownClient:
            return self

        def __exit__(self, *args) -> bool:
            return False

        def get(self, *args, **kwargs):
            raise httpx.ConnectError("network blackout")

    monkeypatch.setattr(httpx, "Client", _DownClient)
    # Total blackout: both vix & vix3m None -> AMBER
    total = fetch_live_news_shield(vix=None, vix3m=None, api_key="test-key", request_delay_sec=0.0)
    assert total.status == "AMBER" and total.risk_scale_factor == 0.75

    # Partial blackout: vix3m missing (cannot check VIX > VIX3M inversion!) -> AMBER
    partial_no_vix3m = evaluate_news_shield([], vix=18.0, vix3m=None, error="Polygon 503 outage")
    assert partial_no_vix3m.status == "AMBER" and partial_no_vix3m.risk_scale_factor == 0.75

    partial_no_vix = evaluate_news_shield([], vix=None, vix3m=20.0, error="Polygon 503 outage")
    assert partial_no_vix.status == "AMBER" and partial_no_vix.risk_scale_factor == 0.75

    # Complete calm VIX+VIX3M fallback -> GREEN
    with_both = fetch_live_news_shield(vix=15.0, vix3m=18.0, api_key="test-key", request_delay_sec=0.0)
    assert with_both.status == "GREEN" and with_both.risk_scale_factor == 1.0


def test_core_blend_tbill_safe_havens_post_blend_tech_cap_kill_switch_and_1td_vix_stale(
    tmp_path: Path,
) -> None:
    # 1. SAFE_HAVEN_ETFS strictly T-bills ONLY
    assert SAFE_HAVEN_ETFS == frozenset({"SGOV", "SHV", "BIL"})
    for non_tbill in ("TLT", "GLD", "UUP", "SHY"):
        assert non_tbill not in SAFE_HAVEN_ETFS

    weights = compute_shielded_core_blend_weights(
        track_a_weights={"SPY": 0.40, "TLT": 0.40, "SGOV": 0.20},
        macro_trend_weights={"GLD": 0.40, "UUP": 0.40, "SHV": 0.20},
        risk_scale_factor=0.50,
    )
    assert weights["SPY"] == pytest.approx(0.10)
    assert weights["TLT"] == pytest.approx(0.10)
    assert weights["GLD"] == pytest.approx(0.10)
    assert weights["UUP"] == pytest.approx(0.10)
    assert weights["SHV"] == pytest.approx(0.10)
    assert weights["SGOV"] == pytest.approx(0.50)

    # 2. Post-blend tech cluster cap (<= 0.35 across QQQ/XLK/SMH/SCHG/SOXQ), excess swept into SGOV
    tech_heavy = compute_shielded_core_blend_weights(
        track_a_weights={"QQQ": 0.35, "XLK": 0.35, "SMH": 0.30},
        macro_trend_weights={"QQQ": 0.50, "XLK": 0.50},
        risk_scale_factor=1.0,
    )
    tech_sum = sum(w for s, w in tech_heavy.items() if s in TECH_CLUSTER_ETFS)
    assert tech_sum == pytest.approx(0.35, abs=1e-4)
    assert tech_heavy["SGOV"] == pytest.approx(0.65, abs=1e-4)

    # 3. Fail-closed kill-switch on corrupt JSON, non-dict, active=True, tripped=True
    kill_path = tmp_path / "kill_switch.json"
    kill_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(CoreBlendHaltedError, match="failing closed"):
        _assert_core_blend_not_killed(tmp_path)

    kill_path.write_text("[]", encoding="utf-8")
    with pytest.raises(CoreBlendHaltedError, match="failing closed"):
        _assert_core_blend_not_killed(tmp_path)

    kill_path.write_text(json.dumps({"tripped": True}), encoding="utf-8")
    with pytest.raises(CoreBlendHaltedError, match="kill switch is ACTIVE"):
        _assert_core_blend_not_killed(tmp_path)

    kill_path.write_text(json.dumps({"active": False, "tripped": False}), encoding="utf-8")
    _assert_core_blend_not_killed(tmp_path)

    # 4. <= 1 NYSE trading day staleness via UsMarketCalendar:
    # Mon Dec 14 -> Fri Dec 18 (4 trading days, even though 4 calendar days!) MUST be rejected!
    assert _resolve_latest_series_value({date(2026, 12, 14): 20.0}, date(2026, 12, 18)) is None
    # Fri Dec 11 -> Tue Dec 15 (Mon + Tue = 2 trading days) MUST be rejected!
    assert _resolve_latest_series_value({date(2026, 12, 11): 22.5}, date(2026, 12, 15)) is None
    # Fri Dec 11 -> Mon Dec 14 (1 trading day) ACCEPTED!
    assert _resolve_latest_series_value({date(2026, 12, 11): 22.5}, date(2026, 12, 14)) == pytest.approx(22.5)
    # 3-day holiday weekend: Fri Jan 16 -> Tue Jan 20 (Mon Jan 19 is MLK Day = 1 trading day!) ACCEPTED!
    assert _resolve_latest_series_value({date(2026, 1, 16): 19.8}, date(2026, 1, 20)) == pytest.approx(19.8)


def test_etf_swing_benchmark_fail_safe_bear_red_daily_prune_and_tech_cap() -> None:
    gate = RegimeGate(ControlMode.AUTO)
    bear = gate.evaluate(benchmark_close=400.0, benchmark_sma20=430.0, benchmark_sma200=450.0)
    assert bear.regime == MarketRegime.BEAR_RED
    assert "etf_ibs_reversion" not in bear.enabled_sleeves

    cfg = EtfSwingConfig(
        universe=("SPY", "QQQ", "TLT"),
        benchmark_symbol="QQQ",
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=2,
        rebalance_every_days=5,
    )
    eng = EtfSwingPortfolioEngine(cfg)
    d0 = date(2026, 1, 2)

    # Warmup (< sma_days) fails safe to BEAR_RED + 100% SGOV
    snap_w = eng.step(
        d0,
        {
            "SPY": DailyBar(d0, 100.0, 101.0, 99.0, 100.5),
            "QQQ": DailyBar(d0, 100.0, 101.0, 99.0, 100.5),
            "TLT": DailyBar(d0, 100.0, 101.0, 99.0, 100.5),
        },
        equity=5000.0,
    )
    assert snap_w.regime_decision.regime == MarketRegime.BEAR_RED
    assert snap_w.target_weights == {"SGOV": 1.0}

    # Advance through Day 20 (rebalance day: SPY & QQQ enter Sleeve B trend)
    for i in range(1, 20):
        d = d0 + timedelta(days=i)
        snap_20 = eng.step(
            d,
            {
                "SPY": DailyBar(d, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i),
                "QQQ": DailyBar(d, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i),
                "TLT": DailyBar(d, 100.0 - i * 0.5, 100.5 - i * 0.5, 99.5 - i * 0.5, 100.0 - i * 0.5),
            },
            equity=5000.0,
        )
    assert "SPY" in snap_20.target_weights and "QQQ" in snap_20.target_weights

    # Day 21 (non-rebalance day: 21 % 5 != 0): sudden sovereign crash sends QQQ & SPY below 20-DMA!
    # Daily defensive prune MUST exit BOTH into 100% SGOV immediately on Day 21 (NOT wait 4 days!)
    d21 = d0 + timedelta(days=20)
    snap_21 = eng.step(
        d21,
        {
            "SPY": DailyBar(d21, 80.0, 81.0, 79.0, 80.0),
            "QQQ": DailyBar(d21, 80.0, 81.0, 79.0, 80.0),
            "TLT": DailyBar(d21, 90.0, 90.5, 89.5, 90.0),
        },
        equity=5000.0,
    )
    assert snap_21.regime_decision.regime == MarketRegime.BEAR_RED
    assert "SPY" not in snap_21.target_weights
    assert "QQQ" not in snap_21.target_weights
    assert snap_21.target_weights == {"SGOV": 1.0}

    # Missing benchmark QQQ -> 100% SGOV
    d22 = d0 + timedelta(days=21)
    snap_miss = eng.step(
        d22,
        {"SPY": DailyBar(d22, 130.0, 131.0, 129.0, 130.0)},
        equity=5000.0,
    )
    assert snap_miss.regime_decision.regime == MarketRegime.BEAR_RED
    assert snap_miss.target_weights == {"SGOV": 1.0}

    # Tech cluster concentration cap <= 0.35
    cfg_tech = EtfSwingConfig(
        universe=("QQQ", "XLK", "SMH", "TLT"),
        benchmark_symbol="QQQ",
        sma_days=20,
        trend_lookback_days=10,
        trend_top_n=3,
        rebalance_every_days=5,
        ibs_max_slots=4,
        max_tech_cluster_weight=0.35,
    )
    eng_tech = EtfSwingPortfolioEngine(cfg_tech)
    snap_tech = None
    for i in range(25):
        d = d0 + timedelta(days=i)
        c = 100.0 + i
        hi = c + 3.0 if i == 24 else c + 0.3
        lo = c - 0.05 if i == 24 else c - 0.3
        snap_tech = eng_tech.step(
            d,
            {
                "QQQ": DailyBar(d, c, hi, lo, c),
                "XLK": DailyBar(d, c, hi, lo, c),
                "SMH": DailyBar(d, c, hi, lo, c),
                "TLT": DailyBar(d, 100.0 - i * 0.5, 100.2 - i * 0.5, 99.8 - i * 0.5, 100.0 - i * 0.5),
            },
            equity=10_000.0,
        )
    assert snap_tech is not None
    tech_sum = sum(w for s, w in snap_tech.target_weights.items() if s in TECH_CLUSTER_ETFS)
    assert tech_sum == pytest.approx(0.35, abs=1e-4)
    assert snap_tech.target_weights["SGOV"] == pytest.approx(0.65, abs=1e-4)


def test_watchlist_blocks_5char_traps_non_alpha_warrants_and_never_fabricates_nasdaq(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad in ("NSRGF", "TCEHY", "BBBYQ", "SPACW", "SPACR", "SPACU", "ABCD.W", "ABCD-WT", "XYZ+A", "DEF/WS"):
        assert is_restricted_symbol(bad) is True
    for ok in ("CIFR", "SOFI", "GOOD", "SPY", "AAPL", "EDGE6"):
        assert is_restricted_symbol(ok) is False

    raw = [
        {"symbol": "CIFR", "venue": "NASDAQ", "price": 6.80, "volume": 2_000_000, "rvol": 2.5, "bid": 6.79, "ask": 6.81},
        {"symbol": "NSRGF", "venue": "OTC", "price": 6.50, "volume": 2_000_000, "rvol": 3.0, "bid": 6.49, "ask": 6.51},
        {"symbol": "TCEHY", "venue": "OTC", "price": 6.60, "volume": 2_000_000, "rvol": 3.0, "bid": 6.59, "ask": 6.61},
        {"symbol": "ABCD.W", "venue": "NYSE", "price": 3.00, "volume": 2_000_000, "rvol": 4.0, "bid": 2.99, "ask": 3.01},
        {"symbol": "ABCD-WT", "venue": "NYSE", "price": 3.00, "volume": 2_000_000, "rvol": 4.0, "bid": 2.99, "ask": 3.01},
        {"symbol": "XYZ+A", "venue": "NYSE", "price": 6.50, "volume": 2_000_000, "rvol": 4.0, "bid": 6.49, "ask": 6.51},
        {"symbol": "DEF/WS", "venue": "NYSE", "price": 6.50, "volume": 2_000_000, "rvol": 4.0, "bid": 6.49, "ask": 6.51},
    ]
    cands = DailyScanner(BotConfig(), snapshot_provider=lambda: raw).scan()
    assert [c.symbol for c in cands] == ["CIFR"]

    calls = 0

    class _GroupedFallbackClient:
        def __init__(self, api_key: str) -> None:
            pass

        def get_snapshot_all(self, market_type: str, include_otc: bool = False):
            raise BadResponse("NOT_AUTHORIZED")

        def get_grouped_daily_aggs(self, date: str, include_otc: bool = False, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return [
                    SimpleNamespace(ticker="UNVR", close=7.10, volume=1_500_000, otc=False),
                    SimpleNamespace(ticker="VERF", close=7.00, volume=1_600_000, otc=False, primary_exchange="XNAS"),
                    SimpleNamespace(ticker="NSRGF", close=6.80, volume=2_000_000, otc=False),
                ]
            return [
                SimpleNamespace(ticker="UNVR", close=7.00, volume=750_000, otc=False),
                SimpleNamespace(ticker="VERF", close=6.90, volume=800_000, otc=False),
            ]

    monkeypatch.setenv("POLYGON_API_KEY", "free-key")
    monkeypatch.setattr("schwab_bot.data.watchlist.RESTClient", _GroupedFallbackClient)
    by_sym = {c.symbol: c for c in DailyScanner(BotConfig()).scan()}
    assert set(by_sym) == {"UNVR", "VERF"}
    assert by_sym["UNVR"].venue == "UNKNOWN" and by_sym["UNVR"].commission == 6.95
    assert by_sym["VERF"].venue == "NASDAQ" and by_sym["VERF"].commission == 0.0


def test_xsp_overlay_vix_et_date_no_redirects_and_atomic_parquet_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    et = ZoneInfo("America/New_York")
    ts_summer = int(datetime(2026, 7, 15, 20, 30, tzinfo=et).timestamp())
    ts_winter = int(datetime(2026, 12, 16, 20, 15, tzinfo=et).timestamp())
    assert datetime.fromtimestamp(ts_summer, tz=timezone.utc).date() == date(2026, 7, 16)
    assert datetime.fromtimestamp(ts_winter, tz=timezone.utc).date() == date(2026, 12, 17)

    captured_follow_redirects: list[bool] = []
    replace_calls: list[tuple[str, str]] = []
    orig_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        return orig_replace(src, dst)

    class _FakeYahooResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "chart": {
                    "result": [
                        {
                            "timestamp": [ts_summer, ts_winter],
                            "indicators": {"quote": [{"close": [19.25, 24.80]}]},
                        }
                    ]
                }
            }

    class _FakeYahooClient:
        def __init__(self, *args, **kwargs) -> None:
            captured_follow_redirects.append(bool(kwargs.get("follow_redirects", True)))

        def __enter__(self) -> _FakeYahooClient:
            return self

        def __exit__(self, *args) -> bool:
            return False

        def get(self, *args, **kwargs) -> _FakeYahooResp:
            return _FakeYahooResp()

    monkeypatch.setattr(httpx, "Client", _FakeYahooClient)
    monkeypatch.setattr(os, "replace", _spy_replace)
    series = fetch_or_load_vix_series("^VIX", cache_dir=tmp_path, refresh=True)
    assert series == {
        date(2026, 7, 15): pytest.approx(19.25),
        date(2026, 12, 16): pytest.approx(24.80),
    }
    assert captured_follow_redirects == [False]
    assert len(replace_calls) == 1
    assert replace_calls[0][0].endswith(".parquet.tmp")
    assert replace_calls[0][1].endswith("VIX_daily.parquet")
    assert (tmp_path / "VIX_daily.parquet").exists()
    assert not (tmp_path / "VIX_daily.parquet.tmp").exists()
