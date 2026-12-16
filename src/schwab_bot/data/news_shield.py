"""Defensive Live News & Macro Event Shield powered by Polygon.io `/v2/reference/news` + VIX term structure.

Mission Gate Design Principle:
- Retail news APIs arrive seconds after institutional news wires, so we NEVER chase headlines
  to enter directional trades.
- Instead, live financial headlines + `VIX / VIX3M` term-structure inversion act strictly as a
  DEFENSIVE RISK SHIELD: trimming risky equity exposure into `SGOV` Treasuries during sudden
  macro shocks (FOMC surprises, CPI/inflation shocks, bank stress, geopolitical escalations)
  and logging exact headlines for full auditability.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx

POLYGON_NEWS_URL = "https://api.polygon.io/v2/reference/news"
DEFAULT_SHIELD_TICKERS: tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD", "XLE", "UUP")

# Curated severe macro / systemic risk keywords (case-insensitive substring match)
SEVERE_MACRO_KEYWORDS: tuple[str, ...] = (
    "circuit breaker",
    "flash crash",
    "bank failure",
    "bank run",
    "sovereign default",
    "debt default",
    "emergency rate",
    "credit downgrade",
    "liquidity crisis",
    "systemic risk",
    "trading halt",
)

CAUTION_MACRO_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "federal reserve",
    "jerome powell",
    "cpi",
    "inflation shock",
    "rate hike",
    "recession",
    "tariff",
    "stagflation",
    "yield curve",
    "geopolitical",
    "sanctions",
    "oil shock",
    "sovereign downgrade",
)

_SEVERE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"\b{re.escape(kw.strip())}\b", re.IGNORECASE)) for kw in SEVERE_MACRO_KEYWORDS
)
_CAUTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"\b{re.escape(kw.strip())}\b", re.IGNORECASE)) for kw in CAUTION_MACRO_KEYWORDS
)


def _sanitize_error_message(exc: Exception, secret: str = "") -> str:
    """Redact credentials and URL query strings from HTTP/network exceptions before logging."""
    msg = str(exc)
    if secret:
        msg = msg.replace(secret, "[REDACTED]")
    msg = re.sub(r"(apiKey=)[^&\s'\"]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    msg = re.sub(r"(Bearer\s+)[^\s'\"]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    return f"{type(exc).__name__}: {msg}"


@dataclass(frozen=True)
class NewsHeadlineItem:
    """Normalized live financial news headline with sentiment & shock keyword matches."""

    published_utc: str
    publisher: str
    title: str
    tickers: list[str]
    sentiment: Literal["positive", "neutral", "negative"]
    matched_severe: list[str] = field(default_factory=list)
    matched_caution: list[str] = field(default_factory=list)
    article_url: str = ""


@dataclass(frozen=True)
class NewsShieldAssessment:
    """Defensive risk assessment combining live news shock signals and VIX/VIX3M term structure."""

    evaluated_at_utc: str
    status: Literal["GREEN", "AMBER", "RED"]
    risk_scale_factor: float  # 1.0 (GREEN), 0.75 (AMBER), 0.50 (RED)
    vix: float | None
    vix3m: float | None
    vix_inverted: bool
    headlines_analyzed: int
    negative_headlines: int
    severe_keyword_hits: int
    caution_keyword_hits: int
    reasons: list[str]
    top_headlines: list[dict[str, Any]]
    source: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_polygon_news_item(raw: Mapping[str, Any]) -> NewsHeadlineItem | None:
    """Parse one Polygon.io `/v2/reference/news` article into a normalized headline record."""
    title = str(raw.get("title") or "").strip()
    if not title:
        return None
    desc = str(raw.get("description") or "").strip()
    haystack = f"{title} {desc}".lower()

    pub_obj = raw.get("publisher")
    publisher = str(pub_obj.get("name") if isinstance(pub_obj, Mapping) else (pub_obj or "unknown")).strip()
    published_utc = str(raw.get("published_utc") or "").strip()
    tickers = [str(t).strip().upper() for t in (raw.get("tickers") or []) if str(t).strip()]

    # Use Polygon's structured `insights` sentiment when present
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"
    insights = raw.get("insights")
    if isinstance(insights, Sequence) and not isinstance(insights, (str, bytes)):
        votes = {"positive": 0, "negative": 0, "neutral": 0}
        for ins in insights:
            if isinstance(ins, Mapping):
                s = str(ins.get("sentiment") or "").strip().lower()
                if s in votes:
                    votes[s] += 1
        if votes["negative"] > votes["positive"]:
            sentiment = "negative"
        elif votes["positive"] > votes["negative"]:
            sentiment = "positive"

    severe_hits = [kw for kw, pat in _SEVERE_PATTERNS if pat.search(haystack)]
    caution_hits = [kw for kw, pat in _CAUTION_PATTERNS if pat.search(haystack)]
    return NewsHeadlineItem(
        published_utc=published_utc,
        publisher=publisher,
        title=title,
        tickers=tickers[:8],
        sentiment=sentiment,
        matched_severe=severe_hits,
        matched_caution=caution_hits,
        article_url=str(raw.get("article_url") or "").strip(),
    )


def evaluate_news_shield(
    headlines: Sequence[NewsHeadlineItem],
    *,
    vix: float | None = None,
    vix3m: float | None = None,
    source: str = "polygon",
    error: str | None = None,
    now_utc: datetime | None = None,
) -> NewsShieldAssessment:
    """Deterministically evaluate GREEN / AMBER / RED defensive risk posture."""
    ts = (now_utc or datetime.now(timezone.utc)).isoformat()
    vix_inv = (vix is not None and vix3m is not None and vix > vix3m)
    vix_panic = (vix is not None and vix >= 30.0)

    n_total = len(headlines)
    n_neg = sum(1 for h in headlines if h.sentiment == "negative")
    n_sev = sum(1 for h in headlines if h.matched_severe)
    n_caut = sum(1 for h in headlines if h.matched_caution)
    neg_ratio = (n_neg / n_total) if n_total >= 4 else 0.0

    reasons: list[str] = []
    status: Literal["GREEN", "AMBER", "RED"] = "GREEN"
    scale = 1.0

    # RED conditions (cut risky equity exposure 50% into SGOV):
    # - VIX term structure inversion (VIX > VIX3M) OR VIX >= 30 panic
    # - >= 2 distinct severe systemic headlines (circuit breaker, bank run, default, etc.)
    if vix_inv:
        reasons.append(f"VIX term-structure inverted ({vix:.2f} > VIX3M {vix3m:.2f})")
    if vix_panic:
        reasons.append(f"VIX panic regime ({vix:.2f} >= 30.0)")
    if n_sev >= 2:
        reasons.append(f"{n_sev} severe macro shock headlines detected")

    if vix_inv or vix_panic or n_sev >= 2:
        status = "RED"
        scale = 0.50
    else:
        # AMBER conditions (trim risky equity exposure 25% into SGOV):
        # - 1 severe headline, OR heavy negative sentiment (>= 50% negative across >= 4 headlines),
        #   OR >= 4 macro caution headlines (FOMC/CPI/tariff/recession cluster) with negative tilt
        if n_sev == 1:
            reasons.append("1 severe macro headline detected")
        if n_total >= 4 and neg_ratio >= 0.50:
            reasons.append(f"High negative news sentiment ({n_neg}/{n_total} headlines negative)")
        if n_caut >= 4 and n_neg >= 2:
            reasons.append(f"Macro event cluster ({n_caut} FOMC/CPI/macro headlines, {n_neg} negative)")
        if reasons:
            status = "AMBER"
            scale = 0.75
        else:
            reasons.append("Normal macro & news backdrop (VIX contango, no systemic headline shock)")

    top = [
        {
            "published_utc": h.published_utc,
            "publisher": h.publisher,
            "title": h.title,
            "tickers": h.tickers,
            "sentiment": h.sentiment,
            "severe": h.matched_severe,
            "caution": h.matched_caution,
        }
        for h in headlines[:8]
    ]
    return NewsShieldAssessment(
        evaluated_at_utc=ts,
        status=status,
        risk_scale_factor=scale,
        vix=round(vix, 2) if vix is not None else None,
        vix3m=round(vix3m, 2) if vix3m is not None else None,
        vix_inverted=vix_inv,
        headlines_analyzed=n_total,
        negative_headlines=n_neg,
        severe_keyword_hits=n_sev,
        caution_keyword_hits=n_caut,
        reasons=reasons,
        top_headlines=top,
        source=source,
        error=error,
    )


def fetch_live_news_shield(
    *,
    tickers: Sequence[str] = DEFAULT_SHIELD_TICKERS,
    lookback_hours: int = 24,
    limit: int = 20,
    vix: float | None = None,
    vix3m: float | None = None,
    api_key: str | None = None,
    data_dir: Path | None = None,
    timeout_sec: float = 10.0,
    max_requests: int = 2,
    request_delay_sec: float = 1.0,
) -> NewsShieldAssessment:
    """Fetch live financial news from Polygon.io and return a defensive NewsShieldAssessment."""
    key = (api_key if api_key is not None else os.environ.get("POLYGON_API_KEY", "")).strip()
    now = datetime.now(timezone.utc)
    since_iso = (now - timedelta(hours=max(1, int(lookback_hours)))).strftime("%Y-%m-%dT%H:%M:%SZ")

    headlines: list[NewsHeadlineItem] = []
    seen_titles: set[str] = set()
    err_msg: str | None = None
    source = "polygon" if key else "vix_only(no_polygon_key)"

    if key:
        try:
            # Authenticate via Authorization header (never leak apiKey in URLs or exception logs)
            auth_headers = {"Authorization": f"Bearer {key}"}
            with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=auth_headers) as client:
                # Keep free-tier request count minimal (<= max_requests) with pacing to prevent HTTP 429 bursts
                req_cap = max(1, int(max_requests))
                query_syms = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))[:req_cap]
                for idx, sym in enumerate(query_syms):
                    if idx > 0 and request_delay_sec > 0.0:
                        time.sleep(float(request_delay_sec))
                    resp = client.get(
                        POLYGON_NEWS_URL,
                        params={
                            "ticker": sym,
                            "published_utc.gte": since_iso,
                            "order": "desc",
                            "sort": "published_utc",
                            "limit": max(5, min(50, int(limit))),
                        },
                    )
                    if resp.status_code == 429:
                        err_msg = "Polygon news rate limit (429); evaluated partial headlines + VIX."
                        break
                    resp.raise_for_status()
                    for raw in (resp.json() or {}).get("results") or []:
                        item = parse_polygon_news_item(raw)
                        if item is not None and item.title not in seen_titles:
                            seen_titles.add(item.title)
                            headlines.append(item)
        except Exception as exc:
            err_msg = f"Polygon news fetch warning: {_sanitize_error_message(exc, key)}"

    headlines.sort(key=lambda h: h.published_utc, reverse=True)
    assessment = evaluate_news_shield(
        headlines[:limit],
        vix=vix,
        vix3m=vix3m,
        source=source,
        error=err_msg,
        now_utc=now,
    )
    if data_dir is not None:
        out_path = Path(data_dir) / "news_shield_latest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(assessment.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(out_path)
    return assessment
