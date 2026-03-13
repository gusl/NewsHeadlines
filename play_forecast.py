#!/usr/bin/env python3
"""Interactive headline forecasting game with Claude-based scoring."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from openai import OpenAI

_openai_client = None
_SCORING_MODEL = "gpt-4o-mini"
_CLAUDE_ENV = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}


def _get_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client

# ANSI colors for informativeness display (empty when not a TTY or NO_COLOR set)
_use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
GREEN = "\033[32m" if _use_color else ""
RED = "\033[31m" if _use_color else ""
RESET = "\033[0m" if _use_color else ""
LARGE_INFORMATIVENESS_BITS = 2.0


def find_consecutive_pairs(source_dir: Path) -> list[tuple[str, str]]:
    """Return sorted list of (date_N, date_N+1) pairs where both files exist
    and the dates are exactly 1 calendar day apart."""
    md_files = sorted(source_dir.glob("????-??-??.md"))
    date_strs = [f.stem for f in md_files]
    pairs = []
    for i in range(len(date_strs) - 1):
        d1 = date_strs[i]
        d2 = date_strs[i + 1]
        try:
            dt1 = date.fromisoformat(d1)
            dt2 = date.fromisoformat(d2)
            if (dt2 - dt1).days == 1:
                pairs.append((d1, d2))
        except ValueError:
            continue
    return pairs


def parse_headlines(path: Path) -> list[str]:
    """Parse titles from Markdown file. Returns list of title strings."""
    content = path.read_text(encoding="utf-8")
    return re.findall(r'\d+\. \*\*(.+?)\*\*', content)



def get_multiline_input(prompt: str) -> str:
    """Print prompt, read lines until blank line, return joined text."""
    print(prompt)
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "":
            break
        lines.append(line)
    return " ".join(lines)


def score_headline(title: str, forecast: str) -> dict:
    """Use claude CLI to score how well the forecast anticipated this headline.
    Returns {title, probability, reasoning, bits}."""
    system = (
        "You are a forecasting evaluator. Given a user's prediction text and a headline "
        "that actually appeared the next day, estimate the probability (0.0 to 1.0) that "
        "someone with this forecast would have anticipated this specific headline. "
        "A probability of 1.0 means the forecast explicitly predicted this exact story. "
        "A probability of 0.05 means the forecast gave no indication of this topic. "
        "Respond with JSON only, no other text."
    )
    user_msg = (
        f'User forecast: """{forecast}"""\n\n'
        f'Actual headline: "{title}"\n\n'
        'Rate how well the forecast anticipated this headline.\n'
        'Return JSON: {"probability": <0.0-1.0>, "reasoning": "<one sentence>"}'
    )

    try:
        result = subprocess.run(
            [
                "claude", "-p", user_msg,
                "--model", "claude-haiku-4-5-20251001",
                "--system-prompt", system,
                "--tools", "",
                "--no-session-persistence",
            ],
            capture_output=True, text=True, timeout=60, env=_CLAUDE_ENV,
        )
        raw = result.stdout.strip()

        # Strip markdown code fences if present
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)

        data = json.loads(raw)
        prob = float(data.get("probability", 0.05))
        reasoning = str(data.get("reasoning", ""))
    except (json.JSONDecodeError, KeyError, IndexError, ValueError, subprocess.TimeoutExpired):
        prob = 0.05
        reasoning = "(parse error — fallback probability used)"

    # Clamp
    prob = max(0.001, min(0.999, prob))
    bits = -math.log2(prob)

    return {
        "title": title,
        "probability": prob,
        "reasoning": reasoning,
        "bits": bits,
    }


def display_results(results: list[dict], n_baseline: int) -> None:
    """Print per-headline table, then final score."""
    baseline_bits = math.log2(n_baseline) if n_baseline > 1 else 0.0

    print("\n" + "=" * 60)
    print("=== SCORING ===")
    print("=" * 60)
    for i, r in enumerate(results, 1):
        bits_with = r["bits"]
        bits_without = baseline_bits
        informativeness = baseline_bits - bits_with
        diff_str = f"({informativeness:+.2f})"
        if informativeness < 0:
            diff_str = f"{RED}{diff_str}{RESET}"
        elif informativeness >= LARGE_INFORMATIVENESS_BITS:
            diff_str = f"{GREEN}{diff_str}{RESET}"
        print(f'\n {i}. "{r["title"]}"')
        print(f'    with: {bits_with:.2f} bits  |  without: {bits_without:.2f} bits  |  {diff_str}  "{r["reasoning"]}"')

    avg_bits = sum(r["bits"] for r in results) / len(results) if results else 0.0
    baseline = baseline_bits

    if avg_bits < 2:
        rating = "Excellent"
    elif avg_bits < 3.5:
        rating = "Good"
    elif avg_bits <= 5:
        rating = "Average"
    else:
        rating = "Poor"

    print(f"\n{'=' * 60}")
    print(f"FINAL SCORE: {avg_bits:.2f} bits/headline  →  {rating}")
    print(f"Baseline (random): log2({n_baseline}) = {baseline:.2f} bits  |  Perfect prediction: 0 bits")
    print("Rating: <2 = Excellent | 2-3.5 = Good | 3.5-5 = Average | >5 = Poor")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive headline forecasting game with Claude scoring."
    )
    parser.add_argument("--source", default="nytimes_world",
                        help="Source subdirectory to use (default: nytimes_world)")
    parser.add_argument("--date", default=None,
                        help="Context date (YYYY-MM-DD); actual day is date+1. "
                             "Defaults to most recent consecutive pair.")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root headlines directory (default: ../NewsHeadlines_data/headlines)")
    args = parser.parse_args()

    source_dir = Path(args.output_dir) / args.source
    if not source_dir.exists():
        print(
            f"Error: Source directory '{source_dir}' not found.\n"
            "Run fetch_archive.py first to download historical headlines.",
            file=sys.stderr,
        )
        sys.exit(1)

    pairs = find_consecutive_pairs(source_dir)
    if not pairs:
        print(
            "Error: No consecutive date pairs found in the headlines directory.\n"
            "Run fetch_archive.py to download historical headlines, e.g.:\n"
            "  python fetch_archive.py --api-key $NYT_API_KEY --days 100 "
            f"--source {args.source}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Select pair
    if args.date:
        context_date = args.date
        actual_date = (date.fromisoformat(context_date) + timedelta(days=1)).isoformat()
        if (context_date, actual_date) not in pairs:
            print(
                f"Error: No consecutive pair found for date '{context_date}' → '{actual_date}'.\n"
                f"Available context dates: {[p[0] for p in pairs[-5:]]} (last 5)",
                file=sys.stderr,
            )
            sys.exit(1)
        context_date, actual_date = context_date, actual_date
    else:
        context_date, actual_date = pairs[-1]

    context_path = source_dir / f"{context_date}.md"
    actual_path = source_dir / f"{actual_date}.md"

    context_titles = parse_headlines(context_path)
    actual_titles = parse_headlines(actual_path)

    if not context_titles:
        print(f"Warning: No headlines found in {context_path}", file=sys.stderr)
    if not actual_titles:
        print(f"Error: No headlines found in {actual_path}", file=sys.stderr)
        sys.exit(1)

    # Show context day
    print(f"\n{'=' * 60}")
    print(f"CONTEXT: Headlines from {context_date}")
    print("=" * 60)
    for i, title in enumerate(context_titles, 1):
        print(f"  {i}. {title}")

    # Get forecast
    forecast = get_multiline_input(
        f"\n--- Enter your forecast for {actual_date} ---\n"
        "(Describe what you think will be in tomorrow's headlines. "
        "Press Enter on a blank line when done.)\n"
    )
    if not forecast.strip():
        print("No forecast entered. Exiting.", file=sys.stderr)
        sys.exit(1)

    # Reveal actual headlines
    print(f"\n{'=' * 60}")
    print(f"ACTUAL: Headlines from {actual_date}")
    print("=" * 60)
    for i, title in enumerate(actual_titles, 1):
        print(f"  {i}. {title}")

    # Score with Claude
    print(f"\nScoring {len(actual_titles)} headlines with Claude...")
    results = []
    for i, title in enumerate(actual_titles, 1):
        print(f"  Scoring {i}/{len(actual_titles)}: {title[:60]}...")
        result = score_headline(title, forecast)
        results.append(result)

    display_results(results, n_baseline=len(actual_titles))


if __name__ == "__main__":
    main()
