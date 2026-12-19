#!/usr/bin/env python3
"""
Collect HaqCheck fact-checks as labeled training examples.

HaqCheck (https://haqcheck.org) publishes fact-checks in English, Amharic,
Afaan Oromo and Tigrinya. Each article states a rating in prose (e.g.
"Rating: False", "HaqCheck rated the claim Misleading"). This script:

1. downloads every post through the public WordPress REST API
   (robots.txt allows crawling; requests are spaced out politely),
2. skips analysis pieces and weekly round-ups,
3. extracts the rating from the article's conclusion and keeps the exact
   sentence it came from in ``rating_evidence`` so a human can check it,
4. uses the claim's own words where the article quotes them
   (``text_source=quote``), otherwise the article's lead paragraph
   (``text_source=lead``: HaqCheck's wording, not the original post),
5. maps the rating to a *suggested* label (False/Altered/Scam -> fake,
   True -> real, everything else -> blank) and writes
   ``data/raw/haqcheck_YYYYMMDD.csv`` for ``create_labeling_sheet.py``.

Labels are suggestions: confirm them in the labeling sheet's ``label`` column.

Usage:
    python scripts/collect_haqcheck.py              # download + write CSV
    python scripts/collect_haqcheck.py --cache-dir /tmp/haq   # reuse pages
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
API = "https://haqcheck.org/wp-json/wp/v2/posts"
USER_AGENT = "TruthGram-research/1.0 (university course project)"
FIELDS = "id,date,link,title,content,categories,tags"

# WordPress category ids on haqcheck.org
FACT_CHECK_CATEGORIES = {1: "en", 15: "am", 20: "ti", 34: "om", 38: "so"}
SKIP_TAG_NAMES = {"weekly", "#weekly", "monthly", "summary", "annual report"}
# Round-ups and trend reports are not single claims.
SKIP_TITLE = re.compile(
    r"(?i)trend\s+analysis|misinformative\s+contents|round[\s-]?up|weekly|monthly|"
    r"annual\s+report|disinformation\s+trends?|\bsummary\b"
)

# Rating -> suggested training label (see README "Rating -> label rules").
RATING_TO_LABEL = {
    "False": "fake",
    "Altered": "fake",
    "Scam": "fake",
    "True": "real",
    "Misleading": "",
    "Partly False": "",
    "Satire": "",
}

# Ordered: more specific phrases first. Each maps to a canonical rating.
RATING_TERMS: list[tuple[str, str]] = [
    # English
    (r"partly\s+(?:false|true)|partially\s+(?:false|true)|half[\s-]+true|mostly\s+true|mixture", "Partly False"),
    (r"false\s+context|missing\s+context|misleading|out\s+of\s+context|false\s+connection", "Misleading"),
    (r"altered|manipulated|doctored|edited\s+(?:image|video|photo)", "Altered"),
    (r"\bscam\b|phishing|fraud(?:ulent)?", "Scam"),
    (r"satire|satirical|parody", "Satire"),
    (r"not\s+true|untrue|fabricated|\bfalse\b|\bfake\b|baseless|incorrect|inaccurate", "False"),
    (r"\b(?:is|as|was|be)\s+(?:true|accurate|correct)\b|^\W*true\b", "True"),
    # Amharic / Tigrinya
    (r"በከፊል\s*(?:ሀሰት|ሐሰት|ሓሶት)", "Partly False"),
    (r"አሳሳች|ዘደናግር|ዘታልል", "Misleading"),
    (r"የተቀናበረ|የተቀነባበረ|ተቀናብሮ|ዝተቐነበረ", "Altered"),
    (r"ማጭበርበር|ማታለያ", "Scam"),
    (r"ሀሰት|ሐሰት|ሓሶት|ውሸት|ሀሰተኛ|ሐሰተኛ", "False"),
    (r"ትክክለኛ|እውነት|ሓቂ", "True"),
    # Afaan Oromo
    (r"gartokkeen\s+soba", "Partly False"),
    (r"dogoggors", "Misleading"),
    (r"\bsoba\b|sobaa|sobadha", "False"),
    (r"dhugaa|sirrii", "True"),
]

# Sentences that state the verdict.
VERDICT_CUES = re.compile(
    r"(?i)rating\s*:|\brat(?:ed|es|ing)\b|\brender(?:ed|s)\b|\bverdict\b|"
    r"\bconclu(?:de|des|ded|sion)\b|\bdeem(?:s|ed)?\b|\bfound\s+(?:the\s+)?(?:claim|post)|"
    r"ደረጃ|ሀቅቼክ|ብሎ\s*ፈርጆታል|ፈርጆ|sadarkaa|madaal|HaqCheck"
)

# The word(s) right after "rated ... as", "rendered ... as", "Rating:" etc.
DIRECT_VERDICT = re.compile(
    r"(?i)(?:rating\s*:|\brat(?:ed|es|e)\b|\brender(?:ed|s)?\b|\bclassifie[ds]\b|"
    r"\blabell?ed\b|\bdeem(?:ed|s)?\b|"
    r"\bconfirm(?:ed|s)?\s+(?:that\s+)?(?:the\s+)?(?:claim|post|it)\s+(?:is|was|as)\b|"
    r"\bconclude[sd]?\s+(?:that\s+)?(?:the\s+)?(?:claim|post)\s+is\b)"
    r"\s*(?:(?:the|this|that|it|its|claim|claims|post|posts|image|images|video|picture|"
    r"facebook|twitter|tiktok|tweet|above|as|to\s+be|being|a|an)\s+){0,6}[\W_]*"
    r"([A-Za-z][A-Za-z \-]{2,30})"
)
ADVICE = re.compile(r"(?i)\brecommend|\burge[sd]?\b|\badvise[sd]?\b|\bshould\b")

QUOTE_RE = re.compile(r"[“\"«]([^”\"»]{40,700})[”\"»]")


def _text(fragment: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html.unescape(no_tags)).strip()


def _paragraphs(content_html: str) -> list[str]:
    parts = re.findall(r"<(?:p|h\d|li|blockquote)[^>]*>(.*?)</(?:p|h\d|li|blockquote)>", content_html, re.S)
    return [t for t in (_text(p) for p in parts) if t]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?።])\s+", text) if s.strip()]


def classify_rating(sentence: str) -> str:
    for pattern, rating in RATING_TERMS:
        if re.search(pattern, sentence, flags=re.IGNORECASE):
            return rating
    return ""


def extract_rating(paragraphs: list[str]) -> tuple[str, str]:
    """
    Return (rating, evidence sentence). Looks at the last part of the article,
    newest sentence first, and only at sentences that read like a verdict.
    """
    tail = paragraphs[-12:]
    sentences = [s for p in tail for s in _sentences(p)]
    candidates = [
        s for s in reversed(sentences)
        if len(s) <= 600 and VERDICT_CUES.search(s) and not ADVICE.search(s)
    ]
    # 1) an explicit "rated/rendered/Rating: <term>" wins
    for sentence in candidates:
        for match in DIRECT_VERDICT.finditer(sentence):
            rating = classify_rating(match.group(1))
            if rating:
                return rating, sentence
    # 2) otherwise any rating term in a verdict-like sentence
    for sentence in candidates:
        rating = classify_rating(sentence)
        if rating:
            return rating, sentence
    return "", ""


def extract_claim_text(paragraphs: list[str]) -> tuple[str, str]:
    """Prefer a quote of the claim near the top; else the lead paragraph."""
    head = paragraphs[: max(3, len(paragraphs) // 3)]
    for para in head:
        for quote in QUOTE_RE.findall(para):
            if not re.search(r"(?i)haqcheck", quote):
                return quote.strip(), "quote"
    for para in paragraphs:
        if len(para) >= 60:
            return para, "lead"
    return "", ""


def fetch_all(cache_dir: Path | None = None, delay: float = 1.0) -> list[dict]:
    posts: list[dict] = []
    page = 1
    while True:
        cached = cache_dir / f"page{page}.json" if cache_dir else None
        if cached and cached.exists():
            batch = json.loads(cached.read_text())
        else:
            url = f"{API}?per_page=100&page={page}&_fields={FIELDS}"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    batch = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code == 400:  # past the last page
                    break
                raise
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(batch, ensure_ascii=False))
            time.sleep(delay)
        if not batch:
            break
        posts.extend(batch)
        print(f"  page {page}: {len(batch)} posts", file=sys.stderr)
        if len(batch) < 100:
            break
        page += 1
    return posts


def fetch_tag_names(tag_ids: set[int]) -> dict[int, str]:
    names: dict[int, str] = {}
    ids = sorted(tag_ids)
    for i in range(0, len(ids), 100):
        chunk = ",".join(map(str, ids[i : i + 100]))
        url = f"https://haqcheck.org/wp-json/wp/v2/tags?include={chunk}&per_page=100&_fields=id,name"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            for tag in json.loads(resp.read().decode("utf-8")):
                names[tag["id"]] = html.unescape(tag["name"]).strip().lower()
    return names


def build_rows(posts: list[dict], tag_names: dict[int, str]) -> list[dict]:
    rows = []
    for post in posts:
        cats = [c for c in post.get("categories", []) if c in FACT_CHECK_CATEGORIES]
        if not cats:
            continue  # analysis pieces etc.
        if any(tag_names.get(t, "") in SKIP_TAG_NAMES for t in post.get("tags", [])):
            continue
        if SKIP_TITLE.search(_text(post["title"]["rendered"])):
            continue
        paragraphs = _paragraphs(post["content"]["rendered"])
        if not paragraphs:
            continue
        rating, evidence = extract_rating(paragraphs)
        text, text_source = extract_claim_text(paragraphs)
        if not text:
            continue
        rows.append(
            {
                "text": text,
                "date": post["date"][:10],
                "channel": "haqcheck",
                "label": RATING_TO_LABEL.get(rating, ""),
                "rating": rating,
                "source_url": post["link"],
                "note": f"HaqCheck: {_text(post['title']['rendered'])}",
                "language": FACT_CHECK_CATEGORIES[cats[0]],
                "text_source": text_source,
                "rating_evidence": evidence,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect HaqCheck fact-checks")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Reuse/save API pages here")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output CSV path")
    args = parser.parse_args(argv)

    print("Downloading HaqCheck posts...", file=sys.stderr)
    posts = fetch_all(args.cache_dir)
    tag_names = fetch_tag_names({t for p in posts for t in p.get("tags", [])})
    rows = build_rows(posts, tag_names)
    df = pd.DataFrame(rows)

    out = args.output or RAW_DIR / f"haqcheck_{date.today():%Y%m%d}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"Wrote {len(df)} fact-checks to {out}")
    if not df.empty:
        print("Ratings:", df["rating"].replace("", "(not found)").value_counts().to_dict())
        print("Suggested labels:", df["label"].replace("", "(none)").value_counts().to_dict())
        print("Text source:", df["text_source"].value_counts().to_dict())
        print("Languages:", df["language"].value_counts().to_dict())


if __name__ == "__main__":
    main()
