#!/usr/bin/env python3
"""Backfill historical NYTimes headlines via the Archive API."""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

SECTION_FILTERS = {
    "nytimes_world": lambda d: d.get("section_name") == "World",
    "nytimes_us":    lambda d: d.get("section_name") == "U.S.",
    "nytimes_tech":  lambda d: d.get("section_name") == "Technology",
    "nytimes_home":  lambda d: d.get("print_section") == "A" and d.get("print_page") == "1",
}

SOURCE_NAMES = {
    "nytimes_world": "NYTimes World",
    "nytimes_us":    "NYTimes US",
    "nytimes_tech":  "NYTimes Technology",
    "nytimes_home":  "NYTimes Home Page",
}


def fetch_month(year, month, api_key):
    """GET archive API for one month; returns response.docs list."""
    url = f"https://api.nytimes.com/svc/archive/v1/{year}/{month}.json?api-key={api_key}"
    req = urllib.request.Request(url, headers={"User-Agent": "NewsHeadlines/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", {}).get("docs", [])
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code} fetching {year}/{month}: {e.reason}", file=sys.stderr)
        return []
    except urllib.error.URLError as e:
        print(f"URL error fetching {year}/{month}: {e.reason}", file=sys.stderr)
        return []


def group_by_date(docs, filter_fn, limit):
    """Filter docs, group by pub_date[:10], sort by pub_date, cap at limit."""
    filtered = [d for d in docs if filter_fn(d)]
    by_date = {}
    for doc in filtered:
        pub = doc.get("pub_date", "")
        day = pub[:10]
        if day:
            by_date.setdefault(day, []).append(doc)
    # Sort each day's articles by pub_date and cap at limit
    for day in by_date:
        by_date[day] = sorted(by_date[day], key=lambda d: d.get("pub_date", ""))[:limit]
    return by_date


def format_markdown(day_docs, source_name, date_str):
    """Format docs as Markdown matching fetch_headlines.py output format."""
    lines = [
        f"# Headlines — {date_str}",
        f"Source: {source_name}",
        "",
    ]
    for i, doc in enumerate(day_docs, 1):
        title = doc.get("headline", {}).get("main", "(no title)")
        pub_date = doc.get("pub_date", "")
        abstract = doc.get("abstract", "") or doc.get("snippet", "")
        web_url = doc.get("web_url", "")

        lines.append(f"{i}. **{title}**")
        if pub_date:
            lines.append(f"   _Published: {pub_date}_")
        if abstract:
            lines.append(f"   {abstract}")
        if web_url:
            lines.append(f"   [Read more]({web_url})")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Backfill historical NYTimes headlines via the Archive API."
    )
    parser.add_argument("--api-key", default=os.environ.get("NYT_API_KEY"),
                        help="NYTimes API key (or set NYT_API_KEY env var)")
    parser.add_argument("--days", type=int, default=100,
                        help="Number of days to backfill counting back from yesterday (default: 100)")
    parser.add_argument("--source", default="nytimes_world",
                        choices=list(SECTION_FILTERS.keys()),
                        help="Source filter to apply (default: nytimes_world)")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root output directory (default: ../NewsHeadlines_data/headlines)")
    parser.add_argument("--limit", type=int, default=20,
                        help="Max headlines per day (default: 20)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip dates whose output file already exists")
    args = parser.parse_args()

    if not args.api_key:
        print("Error: NYT_API_KEY not set. Use --api-key or set the NYT_API_KEY env var.",
              file=sys.stderr)
        sys.exit(1)

    yesterday = date.today() - timedelta(days=1)
    start_date = yesterday - timedelta(days=args.days - 1)
    date_range = [start_date + timedelta(days=i) for i in range(args.days)]

    # Collect unique (year, month) pairs in chronological order
    months_seen = {}
    for d in date_range:
        key = (d.year, d.month)
        if key not in months_seen:
            months_seen[key] = True
    month_list = sorted(months_seen.keys())

    print(f"Fetching {len(month_list)} month(s) from NYTimes Archive API...")

    # Fetch all months and merge docs
    all_docs = []
    for idx, (year, month) in enumerate(month_list):
        print(f"  Fetching {year}/{month:02d}...")
        docs = fetch_month(year, month, args.api_key)
        all_docs.extend(docs)
        if idx < len(month_list) - 1:
            time.sleep(1)

    filter_fn = SECTION_FILTERS[args.source]
    source_name = SOURCE_NAMES[args.source]
    by_date = group_by_date(all_docs, filter_fn, args.limit)

    output_dir = Path(args.output_dir) / args.source
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    skipped = 0
    empty = 0

    for d in date_range:
        date_str = d.isoformat()
        output_file = output_dir / f"{date_str}.md"

        if args.skip_existing and output_file.exists():
            skipped += 1
            continue

        day_docs = by_date.get(date_str, [])
        if not day_docs:
            empty += 1
            continue

        content = format_markdown(day_docs, source_name, date_str)
        output_file.write_text(content, encoding="utf-8")
        saved += 1

    print(f"\nDone. Saved: {saved}, Skipped (existing): {skipped}, Empty: {empty}")


if __name__ == "__main__":
    main()
