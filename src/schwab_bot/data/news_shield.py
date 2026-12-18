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

# Curated severe macro / systemic risk keywords (word-boundary match strictly on headline TITLE)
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
    "export ban",
    "naval blockade",
    "oil embargo",
    "capital controls",
    "martial law",
    "currency crisis",
    "missile strike",
)

CAUTION_MACRO_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "federal reserve",
    "fed chair",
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
    "opec cut",
    "sovereign downgrade",
)

# Verified Tier-1 financial newswires (exact normalized publisher names; blocks spoofed substrings like "Reuters-Style Wire")
TIER1_PUBLISHERS: frozenset[str] = frozenset(
    {
        "reuters",
        "thomson reuters",
        "bloomberg",
        "bloomberg news",
        "wall street journal",
        "the wall street journal",
        "wsj",
        "associated press",
        "ap",
        "financial times",
        "cnbc",
        "dow jones",
        "dow jones newswires",
        "barron's",
        "barrons",
        "marketwatch",
    }
)

HEADLINE_DEDUP_JACCARD_THRESHOLD: float = 0.60

_HEADLINE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "of",
        "to",
        "for",
        "and",
        "or",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "with",
        "amid",
        "after",
        "from",
        "over",
        "into",
        "that",
        "this",
        "it",
        "its",
        "be",
        "has",
        "have",
    }
)

_NEGATION_PRE_PATTERN: re.Pattern[str] = re.compile(
    r"\b("
    r"no\s+risk\s+of|"
    r"no\s+signs?\s+of|"
    r"no\s+threat\s+of|"
    r"no\s+systemic|"
    r"avoids?|"
    r"avoided|"
    r"avoiding|"
    r"averts?|"
    r"averted|"
    r"unlikely(?:\s+to)?|"
    r"rules?\s+out|"
    r"ruled\s+out|"
    r"denies|"
    r"denied|"
    r"dismisses|"
    r"dismissed|"
    r"false\s+alarm|"
    r"without"
    r")\b",
    re.IGNORECASE,
)
_NEGATION_POST_PATTERN: re.Pattern[str] = re.compile(
    r"\b(unlikely|avoided|averted|ruled\s+out|dismissed|denied|eases?|easing|fades?|fading|unfounded)\b",
    re.IGNORECASE,
)

_SEVERE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"\b{re.escape(kw.strip())}\b", re.IGNORECASE)) for kw in SEVERE_MACRO_KEYWORDS
)
_CAUTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (kw, re.compile(rf"\b{re.escape(kw.strip())}\b", re.IGNORECASE)) for kw in CAUTION_MACRO_KEYWORDS
)


def is_tier1_publisher(publisher: str) -> bool:
    """Return True if publisher matches an exact normalized Tier-1 financial newswire."""
    norm = re.sub(r"\s+", " ", (publisher or "").strip().lower())
    if not norm:
        return False
    return norm in TIER1_PUBLISHERS


def _is_negated_match(text: str, match: re.Match[str]) -> bool:
    """Return True if a matched keyword occurs inside a negated clause (e.g. 'no risk of', 'avoids', 'unlikely')."""
    clause_start = 0
    for sep in (".", ";", "!", "?", ":"):
        pos = text.rfind(sep, 0, match.start())
        if pos >= 0 and pos + 1 > clause_start:
            clause_start = pos + 1
    pre_start = max(clause_start, match.start() - 48)

    clause_end = len(text)
    for sep in (".", ";", "!", "?"):
        pos = text.find(sep, match.end())
        if pos >= 0 and pos < clause_end:
            clause_end = pos
    post_end = min(clause_end, match.end() + 36)

    pre_and_match = text[pre_start : match.end()]
    post_span = text[match.end() : post_end]
    return bool(
        _NEGATION_PRE_PATTERN.search(pre_and_match)
        or _NEGATION_POST_PATTERN.search(post_span)
    )


def headline_tokens(title: str) -> frozenset[str]:
    """Extract normalized alphanumeric tokens from a headline title for fuzzy deduplication."""
    raw = re.findall(r"[a-z0-9]+", (title or "").lower())
    filtered = frozenset(tok for tok in raw if tok not in _HEADLINE_STOPWORDS)
    return filtered if filtered else frozenset(raw)


def headline_jaccard_similarity(title_a: str, title_b: str) -> float:
    """Compute token Jaccard similarity in [0.0, 1.0] between two headline titles."""
    ta = headline_tokens(title_a)
    tb = headline_tokens(title_b)
    if not ta or not tb:
        return 0.0
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def deduplicate_headline_clusters(
    headlines: Sequence[NewsHeadlineItem],
    *,
    similarity_threshold: float = HEADLINE_DEDUP_JACCARD_THRESHOLD,
) -> list[list[NewsHeadlineItem]]:
    """Group exact and syndicated fuzzy-duplicate headlines (Jaccard >= threshold) into event clusters."""
    clusters: list[tuple[list[frozenset[str]], list[NewsHeadlineItem]]] = []
    for item in headlines:
        toks = headline_tokens(item.title)
        placed = False
        for tok_list, items in clusters:
            if any(
                (len(toks & ref) / len(toks | ref)) >= similarity_threshold
                for ref in tok_list
                if (toks | ref)
            ):
                tok_list.append(toks)
                items.append(item)
                placed = True
                break
        if not placed:
            clusters.append(([toks], [item]))
    return [items for _, items in clusters]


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

    # Match SEVERE_MACRO_KEYWORDS strictly on headline title (never SEO description) and skip negated clauses
    severe_hits = [
        kw
        for kw, pat in _SEVERE_PATTERNS
        if any(not _is_negated_match(title, m) for m in pat.finditer(title))
    ]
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

    # Deduplicate syndicated/rewritten headlines into distinct event clusters (Jaccard >= 0.60).
    # Positive-sentiment severe headlines (e.g. relief rallies after a halt lifts) are excluded from risk triggers.
    all_clusters = deduplicate_headline_clusters(headlines)
    severe_clusters = deduplicate_headline_clusters(
        [h for h in headlines if h.matched_severe and h.sentiment != "positive"]
    )

    n_total = len(all_clusters)
    n_neg = sum(1 for cl in all_clusters if any(h.sentiment == "negative" for h in cl))
    n_sev = len(severe_clusters)
    n_caut = sum(1 for cl in all_clusters if any(h.matched_caution for h in cl))
    neg_ratio = (n_neg / n_total) if n_total >= 4 else 0.0

    # Anti-spoofing confirmation gate for headline-only RED escalation:
    # Require either live VIX stress (VIX >= 25 or inverted) OR >= 2 distinct clusters where a
    # single article inside the cluster is BOTH from an exact Tier-1 publisher AND negative sentiment.
    vix_stress = vix_inv or (vix is not None and vix >= 25.0)
    tier1_neg_severe_clusters = sum(
        1
        for cl in severe_clusters
        if any(is_tier1_publisher(h.publisher) and h.sentiment == "negative" for h in cl)
    )
    severe_red_confirmed = n_sev >= 2 and (vix_stress or tier1_neg_severe_clusters >= 2)

    reasons: list[str] = []
    status: Literal["GREEN", "AMBER", "RED"] = "GREEN"
    scale = 1.0

    # RED conditions (cut risky exposure 50% into SGOV):
    # - VIX term structure inversion (VIX > VIX3M) OR VIX >= 30 panic
    # - >= 2 distinct non-positive severe systemic event clusters confirmed by VIX stress or Tier-1 negative reporting
    if vix_inv:
        reasons.append(f"VIX term-structure inverted ({vix:.2f} > VIX3M {vix3m:.2f})")
    if vix_panic:
        reasons.append(f"VIX panic regime ({vix:.2f} >= 30.0)")
    if severe_red_confirmed:
        reasons.append(f"{n_sev} confirmed severe macro shock headline clusters detected")

    if vix_inv or vix_panic or severe_red_confirmed:
        status = "RED"
        scale = 0.50
    else:
        # AMBER conditions (trim risky exposure 25% into SGOV):
        # - Unconfirmed non-positive severe clusters (anti-spoofing cap at AMBER), OR 1 non-positive severe cluster,
        #   OR heavy negative sentiment (>= 50% negative across >= 4 distinct event clusters),
        #   OR >= 4 macro caution clusters with negative tilt,
        #   OR partial/total telemetry blackout (news API error with missing VIX or VIX3M fallback)
        if n_sev >= 2:
            reasons.append(
                f"{n_sev} unconfirmed severe macro headline clusters "
                "(awaiting Tier-1 negative or VIX>=25 confirmation; capped at AMBER)"
            )
        elif n_sev == 1:
            reasons.append("1 severe macro headline detected")
        if n_total >= 4 and neg_ratio >= 0.50:
            reasons.append(f"High negative news sentiment ({n_neg}/{n_total} headline clusters negative)")
        if n_caut >= 4 and n_neg >= 2:
            reasons.append(f"Macro event cluster ({n_caut} FOMC/CPI/macro headline clusters, {n_neg} negative)")
        if error and (vix is None or vix3m is None):
            reasons.append(
                "Telemetry blackout (news API error with incomplete VIX/VIX3M fallback) — failing safe to AMBER"
            )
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
    max_requests: int = len(DEFAULT_SHIELD_TICKERS),
    request_delay_sec: float = 1.0,
) -> NewsShieldAssessment:
    """Fetch live financial news from Polygon.io and return a defensive NewsShieldAssessment."""
    key = (api_key if api_key is not None else os.environ.get("POLYGON_API_KEY", "")).strip()
    now = datetime.now(timezone.utc)
    since_iso = (now - timedelta(hours=max(1, int(lookback_hours)))).strftime("%Y-%m-%dT%H:%M:%SZ")

    bucketed_headlines: list[list[NewsHeadlineItem]] = []
    seen_titles: set[str] = set()
    err_msg: str | None = None
    source = "polygon" if key else "vix_only(no_polygon_key)"

    if key:
        try:
            # Authenticate via Authorization header and disable redirects (prevent Bearer leak / SSRF)
            auth_headers = {"Authorization": f"Bearer {key}"}
            with httpx.Client(timeout=timeout_sec, follow_redirects=False, headers=auth_headers) as client:
                unique_syms = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
                # Group tickers into <= min(max_requests, 3) balanced `ticker.any_of` batches so all
                # macro assets (equities, bonds, gold, energy, FX) are covered without triggering
                # Polygon's 5 req/min free-tier 429 cliff.
                req_cap = max(1, int(max_requests))
                if len(unique_syms) <= 1:
                    query_groups = [unique_syms] if unique_syms else []
                else:
                    n_groups = min(req_cap, 3, len(unique_syms))
                    chunk_sz = (len(unique_syms) + n_groups - 1) // n_groups
                    query_groups = [
                        unique_syms[i : i + chunk_sz] for i in range(0, len(unique_syms), chunk_sz)
                    ][:req_cap]

                per_group_limit = max(5, min(50, int(limit)))
                for idx, grp in enumerate(query_groups):
                    if idx > 0 and request_delay_sec > 0.0:
                        time.sleep(float(request_delay_sec))
                    ticker_param = (
                        {"ticker": grp[0]}
                        if len(grp) == 1
                        else {"ticker.any_of": ",".join(grp)}
                    )
                    resp = client.get(
                        POLYGON_NEWS_URL,
                        params={
                            **ticker_param,
                            "published_utc.gte": since_iso,
                            "order": "desc",
                            "sort": "published_utc",
                            "limit": per_group_limit,
                        },
                    )
                    if resp.status_code == 429:
                        err_msg = "Polygon news rate limit (429); evaluated partial headlines + VIX."
                        break
                    resp.raise_for_status()
                    grp_items: list[NewsHeadlineItem] = []
                    for raw in (resp.json() or {}).get("results") or []:
                        item = parse_polygon_news_item(raw)
                        if item is not None and item.title not in seen_titles:
                            seen_titles.add(item.title)
                            grp_items.append(item)
                    if grp_items:
                        bucketed_headlines.append(grp_items)
        except Exception as exc:
            err_msg = f"Polygon news fetch warning: {_sanitize_error_message(exc, key)}"
    elif vix is None or vix3m is None:
        err_msg = "Polygon API key not configured and incomplete VIX/VIX3M telemetry."

    # Fair cross-bucket merge: preserve ALL severe shock headlines first, then cap per-bucket
    # retention so high-volume SPY/QQQ fluff can NEVER evict TLT/GLD/XLE/UUP macro shock headlines.
    all_fetched = [item for grp in bucketed_headlines for item in grp]
    severe_priority = sorted(
        [h for h in all_fetched if h.matched_severe and h.sentiment != "positive"],
        key=lambda h: h.published_utc,
        reverse=True,
    )
    selected: list[NewsHeadlineItem] = []
    picked_titles: set[str] = set()
    for item in severe_priority:
        if len(selected) >= limit:
            break
        selected.append(item)
        picked_titles.add(item.title)

    remaining_slots = max(0, int(limit) - len(selected))
    if remaining_slots > 0 and bucketed_headlines:
        per_bucket_cap = max(1, (remaining_slots + len(bucketed_headlines) - 1) // len(bucketed_headlines))
        fair_pool: list[NewsHeadlineItem] = []
        for grp in bucketed_headlines:
            grp_sorted = sorted(
                (h for h in grp if h.title not in picked_titles),
                key=lambda h: (1 if h.matched_caution else 0, h.published_utc),
                reverse=True,
            )
            fair_pool.extend(grp_sorted[:per_bucket_cap])
        fair_pool.sort(key=lambda h: h.published_utc, reverse=True)
        for item in fair_pool:
            if len(selected) >= limit:
                break
            if item.title not in picked_titles:
                selected.append(item)
                picked_titles.add(item.title)

    # Final ordering: severe non-positive headlines first (newest first), then remaining newest first
    selected.sort(
        key=lambda h: (1 if (h.matched_severe and h.sentiment != "positive") else 0, h.published_utc),
        reverse=True,
    )
    assessment = evaluate_news_shield(
        selected[:limit],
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
