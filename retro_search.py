#!/usr/bin/env python3
"""RetroSearch — keyword search over GDELT constrained to articles before a given date.

Usage:
    python retro_search.py "Ukraine ceasefire" 2026-01-15
    python retro_search.py "Trump tariffs" 2025-11-01 --window 14 --limit 10
"""

import argparse
import sys
from datetime import date, timedelta

try:
    from gdeltdoc import GdeltDoc, Filters
except ImportError:
    print("Error: gdeltdoc not installed. Run: pip install gdeltdoc>=1.1", file=sys.stderr)
    sys.exit(1)

from fetch_gdelt import format_seendate

_GDELT_WINDOW_DAYS = 90  # GDELT DOC 2.0 full-text search rolling window


def retro_search(
    query: str,
    before_date: str,
    window_days: int = 30,
    limit: int = 20,
    language: str = "English",
) -> list[dict]:
    """Search GDELT for articles matching query published before before_date.

    Args:
        query:       Keyword search string.
        before_date: ISO date "YYYY-MM-DD" — results are strictly before this date.
        window_days: How many days back from before_date to search (default: 30).
        limit:       Max number of results to return (default: 20).
        language:    Language filter (default: "English").

    Returns:
        List of dicts with keys: title, url, date, domain. Sorted by date descending.
    """
    end_dt = date.fromisoformat(before_date) - timedelta(days=1)  # exclusive → inclusive
    start_dt = end_dt - timedelta(days=window_days - 1)

    cutoff = date.today() - timedelta(days=_GDELT_WINDOW_DAYS)
    if end_dt < cutoff:
        print(
            f"Warning: before_date {before_date} is more than {_GDELT_WINDOW_DAYS} days ago. "
            "GDELT DOC 2.0 has a rolling ~3-month window; results will likely be empty.",
            file=sys.stderr,
        )

    f = Filters(
        keyword=query,
        start_date=start_dt.isoformat(),
        end_date=end_dt.isoformat(),
        language=language,
        num_records=limit,
    )
    gd = GdeltDoc()
    try:
        df = gd.article_search(f)
    except Exception as e:
        print(f"Error querying GDELT: {e}", file=sys.stderr)
        return []

    if df is None or df.empty:
        return []

    results = [
        {
            "title":  r.get("title", ""),
            "url":    r.get("url", ""),
            "date":   format_seendate(r.get("seendate", "")),
            "domain": r.get("domain", ""),
        }
        for r in df.to_dict("records")
    ]
    return sorted(results, key=lambda x: x["date"], reverse=True)


def main():
    parser = argparse.ArgumentParser(
        description="Search GDELT for articles matching a query before a given date."
    )
    parser.add_argument("query", help="Keyword search string")
    parser.add_argument("before_date", help="Upper bound date YYYY-MM-DD (exclusive)")
    parser.add_argument("--window", type=int, default=30, dest="window_days",
                        help="Days back from before_date to search (default: 30)")
    parser.add_argument("--limit", type=int, default=20,
                        help="Max results (default: 20)")
    parser.add_argument("--language", default="English",
                        help="Language filter (default: English)")
    args = parser.parse_args()

    results = retro_search(
        query=args.query,
        before_date=args.before_date,
        window_days=args.window_days,
        limit=args.limit,
        language=args.language,
    )

    if not results:
        print("No results found.")
        return

    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['date']}] {r['title']}")
        print(f"   {r['domain']}  {r['url']}")
        print()


if __name__ == "__main__":
    main()
