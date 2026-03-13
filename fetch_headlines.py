#!/usr/bin/env python3
"""Fetch daily headlines from RSS feeds and save as Markdown."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import feedparser

FEEDS = {
    "nytimes_home": ("https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml", "NYTimes Home Page"),
    "nytimes_world": ("https://rss.nytimes.com/services/xml/rss/nyt/World.xml", "NYTimes World"),
    "nytimes_us": ("https://rss.nytimes.com/services/xml/rss/nyt/US.xml", "NYTimes US"),
    "nytimes_tech": ("https://rss.nytimes.com/services/xml/rss/nyt/Technology.xml", "NYTimes Technology"),
    "bbc": ("http://feeds.bbci.co.uk/news/rss.xml", "BBC News"),
}


def strip_html(text):
    if not text:
        return ""
    return re.sub(r"<[^>]+>", "", text).strip()


def fetch_feed(url):
    feed = feedparser.parse(url)
    if feed.bozo and not feed.entries:
        raise ValueError(f"Failed to parse feed: {feed.bozo_exception}")
    return feed


def format_markdown(entries, source_name, today):
    lines = [
        f"# Headlines — {today}",
        f"Source: {source_name}",
        "",
    ]
    for i, entry in enumerate(entries, 1):
        title = strip_html(entry.get("title", "(no title)"))
        published = entry.get("published", "")
        summary = strip_html(entry.get("summary", ""))
        link = entry.get("link", "")

        lines.append(f"{i}. **{title}**")
        if published:
            lines.append(f"   _Published: {published}_")
        if summary:
            lines.append(f"   {summary}")
        if link:
            lines.append(f"   [Read more]({link})")
        lines.append("")

    return "\n".join(lines)


def fetch_and_save(source_key, args, today):
    url, source_name = FEEDS[source_key]
    output_dir = Path(args.output_dir) / source_key
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{today}.md"

    if args.skip_existing and output_file.exists():
        print(f"Skipping {source_name}: {output_file} already exists")
        return True

    print(f"Fetching {source_name}...")
    try:
        feed = fetch_feed(url)
    except Exception as e:
        print(f"Error fetching {source_name}: {e}", file=sys.stderr)
        return False

    entries = feed.entries[: args.limit]
    if not entries:
        print(f"No entries found for {source_name}.", file=sys.stderr)
        return False

    content = format_markdown(entries, source_name, today)
    output_file.write_text(content, encoding="utf-8")
    print(f"Saved {len(entries)} headlines to {output_file}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Fetch daily news headlines from RSS feeds.")
    parser.add_argument(
        "--source",
        default="nytimes_home",
        choices=list(FEEDS.keys()),
        help="RSS feed source (default: nytimes_home)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="all_sources",
        help="Fetch all configured sources",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of headlines to fetch (default: 20)",
    )
    parser.add_argument(
        "--output-dir",
        default="../NewsHeadlines_data/headlines",
        help="Directory to save Markdown files (default: ../NewsHeadlines_data/headlines)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip sources whose output file already exists (useful for cron)",
    )
    args = parser.parse_args()

    today = date.today().isoformat()

    if args.all_sources:
        results = {key: fetch_and_save(key, args, today) for key in FEEDS}
        succeeded = sum(results.values())
        total = len(results)
        print(f"\n{succeeded}/{total} sources fetched successfully.")
        if succeeded < total:
            sys.exit(1)
    else:
        if not fetch_and_save(args.source, args, today):
            sys.exit(1)


if __name__ == "__main__":
    main()
