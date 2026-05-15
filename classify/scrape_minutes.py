"""Scrape FOMC minutes from federalreserve.gov.

Discovers meeting dates via the historical and calendars pages, then fetches
/monetarypolicy/fomcminutes{YYYYMMDD}.htm for each, extracts the article body,
and writes plain text to data/minutes/minutes_YYYYMMDD.txt.

Already-cached files are skipped.
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "minutes"
INDEX_URLS = [
    "https://www.federalreserve.gov/monetarypolicy/fomchistorical2018.htm",
    "https://www.federalreserve.gov/monetarypolicy/fomchistorical2019.htm",
    "https://www.federalreserve.gov/monetarypolicy/fomchistorical2020.htm",
    "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
]
MIN_URL = "https://www.federalreserve.gov/monetarypolicy/fomcminutes{ymd}.htm"
HDRS = {"User-Agent": "Mozilla/5.0 (powell-ablation-demo)"}

MIN_RE = re.compile(r"/monetarypolicy/fomcminutes(\d{8})\.htm")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HDRS)
    return urllib.request.urlopen(req, timeout=30).read()


def discover_dates() -> list[str]:
    dates = set()
    for u in INDEX_URLS:
        html = fetch(u).decode("utf-8", errors="replace")
        dates |= set(MIN_RE.findall(html))
    return sorted(dates)


def extract_text(html: bytes) -> str:
    soup = BeautifulSoup(html, "lxml")
    article = soup.select_one("#article")
    if article is None:
        return ""
    # collapse multiple blank lines, but otherwise preserve paragraph breaks
    text = article.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("discovering meeting dates ...")
    dates = discover_dates()
    print(f"  {len(dates)} dates: {dates[0]} .. {dates[-1]}")

    failures: list[str] = []
    saved = 0
    skipped = 0
    for ymd in dates:
        dest = OUT_DIR / f"minutes_{ymd}.txt"
        if dest.exists() and dest.stat().st_size > 0:
            skipped += 1
            continue
        url = MIN_URL.format(ymd=ymd)
        try:
            html = fetch(url)
            text = extract_text(html)
        except Exception as e:
            print(f"  FAIL {ymd}: {e}", file=sys.stderr)
            failures.append(ymd)
            continue
        if len(text) < 1000:
            print(f"  WARN {ymd}: only {len(text)} chars extracted", file=sys.stderr)
        dest.write_text(text, encoding="utf-8")
        saved += 1
        print(f"  saved {ymd} ({len(text):,} chars)")
        time.sleep(0.4)

    print()
    print(f"summary: {saved} saved, {skipped} cached, {len(failures)} failed")
    if failures:
        print("failed:", failures)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
