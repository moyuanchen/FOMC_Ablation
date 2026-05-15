#!/usr/bin/env python3
"""Scrape FOMC meeting transcripts for Powell's chairmanship (2018-2020).

Transcripts are released with a 5-year lag, so as of 2026-05 only 2018-2020 are out.
URL pattern (PDF only, no HTML version exists):
    https://www.federalreserve.gov/monetarypolicy/files/FOMC{YYYYMMDD}meeting.pdf

Discovery: scrape /monetarypolicy/fomchistorical{year}.htm for each year.

Output:
    data/raw_pdf/FOMC_{YYYYMMDD}.pdf       (cached downloads)
    data/raw/transcript_{YYYYMMDD}.txt     (extracted text, one per meeting)
    data/corpus.txt                        (concatenation in chronological order)

Requires: pdftotext (poppler). Install with `brew install poppler`.

Usage:
    python scrape_transcripts.py --dry-run    # list discovered transcripts
    python scrape_transcripts.py              # download + extract + write corpus
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

BASE = "https://www.federalreserve.gov"
HISTORICAL_URL = BASE + "/monetarypolicy/fomchistorical{year}.htm"
TRANSCRIPT_URL = BASE + "/monetarypolicy/files/FOMC{ymd}meeting.pdf"

YEARS = (2018, 2019, 2020)  # all transcript-released years during Powell's tenure

PDF_DIR = Path("data/raw_pdf")
TXT_DIR = Path("data/raw")
CORPUS = Path("data/corpus.txt")
UA = "powell-ablation-demo/0.1 (research; contact: chenmoyuan1@gmail.com)"


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_binary(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)


def discover() -> list[date]:
    dates: set[date] = set()
    for year in YEARS:
        html = fetch_text(HISTORICAL_URL.format(year=year))
        for m in re.finditer(r"FOMC(\d{8})meeting\.pdf", html):
            ymd = m.group(1)
            dates.add(date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8])))
    return sorted(dates)


def pdf_to_text(pdf: Path) -> str:
    """Run pdftotext on the PDF. No -layout flag: we want flowing text for LM training."""
    result = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", "-nopgbrk", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


_PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")
_HEADER_RE = re.compile(r"^\s*(?:transcript\s+of\s+the\s+federal\s+open\s+market\s+committee.*|page\s+\d+\s+of\s+\d+)\s*$", re.I)
_DATE_HEADER_RE = re.compile(r"^\s*[A-Z][a-z]+\s+\d+(?:[–-](?:[A-Z][a-z]+\s+)?\d+)?,\s*\d{4}\s*$")
_PAGE_OF_RE = re.compile(r"^\s*\d+\s+of\s+\d+\s*$")


def clean(text: str) -> str:
    """Drop page artifacts: standalone page numbers, doc headers, date headers, 'N of M' markers."""
    out: list[str] = []
    for line in text.splitlines():
        if (_PAGE_NUM_RE.match(line) or _HEADER_RE.match(line)
                or _DATE_HEADER_RE.match(line) or _PAGE_OF_RE.match(line)):
            continue
        out.append(line.rstrip())
    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="list transcripts, do not download")
    ap.add_argument("--sleep", type=float, default=0.5, help="delay between requests (s)")
    args = ap.parse_args()

    dates = discover()
    print(f"discovered {len(dates)} transcripts: {dates[0]} .. {dates[-1]}", file=sys.stderr)
    if args.dry_run:
        for d in dates:
            print(d.isoformat())
        return 0

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)

    failures: list[date] = []
    for d in dates:
        ymd = d.strftime("%Y%m%d")
        pdf = PDF_DIR / f"FOMC_{ymd}.pdf"
        txt = TXT_DIR / f"transcript_{ymd}.txt"
        if txt.exists():
            print(f"  skip {ymd} (cached)", file=sys.stderr)
            continue
        if not pdf.exists():
            url = TRANSCRIPT_URL.format(ymd=ymd)
            try:
                fetch_binary(url, pdf)
            except Exception as e:
                print(f"  FAIL download {ymd}: {e}", file=sys.stderr)
                failures.append(d)
                continue
            time.sleep(args.sleep)
        try:
            raw = pdf_to_text(pdf)
            text = clean(raw)
        except subprocess.CalledProcessError as e:
            print(f"  FAIL extract {ymd}: pdftotext exit {e.returncode}", file=sys.stderr)
            failures.append(d)
            continue
        txt.write_text(text, encoding="utf-8")
        print(f"  saved {ymd} ({len(text):,} chars, {pdf.stat().st_size // 1024} KB pdf)", file=sys.stderr)

    chunks: list[str] = []
    for d in dates:
        p = TXT_DIR / f"transcript_{d:%Y%m%d}.txt"
        if p.exists():
            chunks.append(f"\n\n===== TRANSCRIPT {d:%Y-%m-%d} =====\n\n")
            chunks.append(p.read_text("utf-8"))
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    CORPUS.write_text("".join(chunks), encoding="utf-8")
    print(f"\nwrote {CORPUS} ({CORPUS.stat().st_size:,} bytes from {len(dates) - len(failures)} transcripts)")
    if failures:
        print(f"FAILED ({len(failures)}): {[d.isoformat() for d in failures]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
