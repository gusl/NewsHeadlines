#!/usr/bin/env python3
"""Fetch politics/geopolitics headlines from GDELT Doc API."""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

try:
    from gdeltdoc import GdeltDoc, Filters
except ImportError:
    print("Error: gdeltdoc not installed. Run: pip install gdeltdoc>=1.1", file=sys.stderr)
    sys.exit(1)


def format_seendate(seendate):
    """Convert GDELT seendate '20230101T120000Z' to readable string."""
    s = str(seendate)
    if len(s) >= 8 and s[:8].isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def format_markdown(articles, date_str, source_name="GDELT Geopolitics"):
    lines = [
        f"# Headlines — {date_str}",
        f"Source: {source_name}",
        "",
    ]
    for i, row in enumerate(articles, 1):
        title = row.get("title", "(no title)") or "(no title)"
        url = row.get("url", "")
        seendate = format_seendate(row.get("seendate", ""))
        domain = row.get("domain", "")

        lines.append(f"{i}. **{title}**")
        if seendate:
            pub = f"{seendate}"
            if domain:
                pub += f" — {domain}"
            lines.append(f"   _Published: {pub}_")
        if url:
            lines.append(f"   [Read more]({url})")
        lines.append("")

    return "\n".join(lines)


def fetch_day(gd, date_str, args):
    """Fetch articles for a single date string 'YYYY-MM-DD'. Returns list of dicts."""
    kwargs = dict(
        start_date=date_str,
        end_date=date_str,
        language=args.language,
        num_records=args.limit,
    )
    if args.theme:
        kwargs["theme"] = args.theme
    if args.keyword:
        kwargs["keyword"] = args.keyword
    f = Filters(**kwargs)
    try:
        df = gd.article_search(f)
    except Exception as e:
        print(f"  Error fetching {date_str}: {e}", file=sys.stderr)
        return []

    if df is None or df.empty:
        return []

    # Sort by domain for stability, cap at limit
    df = df.sort_values("domain").head(args.limit)
    return df.to_dict("records")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch politics/geopolitics headlines from GDELT Doc API."
    )
    parser.add_argument("--days", type=int, default=7,
                        help="Days to fetch back from yesterday (default: 7)")
    parser.add_argument("--limit", type=int, default=20,
                        help="Max headlines per day (default: 20)")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root output directory (default: ../NewsHeadlines_data/headlines)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip dates whose output file already exists")
    parser.add_argument("--theme", default=None,
                        help="GDELT theme code (e.g. GEOPOLITICS). Omit to fetch all news.")
    parser.add_argument("--keyword", default=None,
                        help="Keyword filter (alternative to --theme).")
    parser.add_argument("--language", default="English",
                        help="Filter by language (default: English)")
    args = parser.parse_args()

    if args.theme:
        source_key = f"gdelt_{args.theme.lower()}"
    elif args.keyword:
        source_key = f"gdelt_{args.keyword.lower().replace(' ', '_')}"
    else:
        source_key = "gdelt_all"
    output_dir = Path(args.output_dir) / source_key
    output_dir.mkdir(parents=True, exist_ok=True)

    yesterday = date.today() - timedelta(days=1)
    start_date = yesterday - timedelta(days=args.days - 1)
    date_range = [start_date + timedelta(days=i) for i in range(args.days)]

    gd = GdeltDoc()
    saved = skipped = empty = 0

    for d in date_range:
        date_str = d.isoformat()
        output_file = output_dir / f"{date_str}.md"

        if args.skip_existing and output_file.exists():
            print(f"  Skipping {date_str}: file already exists")
            skipped += 1
            continue

        print(f"Fetching {date_str}...")
        articles = fetch_day(gd, date_str, args)

        if not articles:
            print(f"  No articles found for {date_str}.")
            empty += 1
            continue

        content = format_markdown(articles, date_str)
        output_file.write_text(content, encoding="utf-8")
        print(f"  Saved {len(articles)} headlines to {output_file}")
        saved += 1

    print(f"\nDone. Saved: {saved}, Skipped (existing): {skipped}, Empty: {empty}")


if __name__ == "__main__":
    main()
