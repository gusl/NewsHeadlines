#!/usr/bin/env python3
"""Evaluate Claude as forecaster: vary cutoff date (gap) and report avg bits."""

import argparse
import csv
import sys
from datetime import date, timedelta
from pathlib import Path

from openai import OpenAI

from play_forecast import find_consecutive_pairs, parse_headlines, score_headline

_openai_client = OpenAI()
DEFAULT_FORECASTER_MODEL = "gpt-4o-mini"
DEFAULT_MAX_CONTEXT_DAYS = 30


def get_available_dates(source_dir: Path) -> list[str]:
    """Return sorted list of date strings (YYYY-MM-DD) that have headline files."""
    md_files = sorted(source_dir.glob("????-??-??.md"))
    return [f.stem for f in md_files]


def build_context_message(
    source_dir: Path,
    cutoff_date: str,
    max_context_days: int,
) -> str:
    """Build user message content: headlines for dates in [cutoff - max_context_days + 1, cutoff]."""
    available = get_available_dates(source_dir)
    cutoff_dt = date.fromisoformat(cutoff_date)
    start_dt = cutoff_dt - timedelta(days=max_context_days - 1)
    dates_to_include = [
        d for d in available
        if start_dt <= date.fromisoformat(d) <= cutoff_dt
    ]
    if not dates_to_include:
        return ""

    blocks = []
    for d in sorted(dates_to_include):
        path = source_dir / f"{d}.md"
        if not path.exists():
            continue
        titles = parse_headlines(path)
        lines = [f"{i}. {t}" for i, t in enumerate(titles, 1)]
        blocks.append(f"{d}:\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def get_forecast(
    source_dir: Path,
    cutoff_date: str,
    actual_date: str,
    model: str,
    max_context_days: int = DEFAULT_MAX_CONTEXT_DAYS,
) -> str:
    """Call Claude CLI with headlines up to cutoff; return forecast paragraph for actual_date."""
    context_body = build_context_message(source_dir, cutoff_date, max_context_days)
    if not context_body.strip():
        return ""

    system = (
        "You are a news forecaster. Given headlines up to a cutoff date, you predict "
        "what will be in the headlines on a specific future date. Respond with one "
        "paragraph only: your forecast of the main topics and stories that will appear. "
        "Do not use markdown or bullet points."
    )
    user_msg = (
        f"Here are headlines from the past, up to and including {cutoff_date}:\n\n"
        f"{context_body}\n\n"
        f"Write a short forecast for what will be in the headlines on {actual_date}. "
        "One paragraph."
    )

    try:
        result = subprocess.run(
            [
                "claude", "-p", user_msg,
                "--model", model,
                "--system-prompt", system,
                "--tools", "",
                "--no-session-persistence",
            ],
            capture_output=True, text=True, timeout=120, env=_CLAUDE_ENV,
        )
        text = result.stdout.strip()
        return text if text else ""
    except subprocess.TimeoutExpired:
        print("  Forecaster timed out.", file=sys.stderr)
        return ""
    except Exception as e:
        print(f"  Forecaster error: {e}", file=sys.stderr)
        return ""


def run_evaluation(
    source_dir: Path,
    actual_date: str,
    gaps: list[int],
    forecaster_model: str,
    max_context_days: int,
    csv_path: str | None,
    verbose: bool,
) -> None:
    """For each gap: get forecast, score vs actual headlines, record and print results."""
    actual_path = source_dir / f"{actual_date}.md"
    if not actual_path.exists():
        print(f"Error: No headlines file for actual date '{actual_date}'.", file=sys.stderr)
        sys.exit(1)

    actual_titles = parse_headlines(actual_path)
    if not actual_titles:
        print(f"Error: No headlines found in {actual_path}.", file=sys.stderr)
        sys.exit(1)

    rows: list[tuple[str, int, float]] = []

    for gap in sorted(gaps):
        if gap < 1:
            print(f"Warning: Skipping gap {gap} (must be >= 1).", file=sys.stderr)
            continue
        cutoff_dt = date.fromisoformat(actual_date) - timedelta(days=gap)
        cutoff_date = cutoff_dt.isoformat()
        cutoff_path = source_dir / f"{cutoff_date}.md"
        if not cutoff_path.exists():
            print(f"Warning: No file for cutoff {cutoff_date}, skipping gap {gap}.", file=sys.stderr)
            continue

        print(f"  Gap {gap} (cutoff {cutoff_date}): getting forecast...", file=sys.stderr)
        forecast = get_forecast(
            source_dir, cutoff_date, actual_date,
            forecaster_model, max_context_days,
        )
        if not forecast.strip():
            print(f"    Empty forecast, using placeholder.", file=sys.stderr)
            forecast = "(No forecast generated.)"

        print(f"    Scoring {len(actual_titles)} headlines...", file=sys.stderr)
        results = []
        for i, title in enumerate(actual_titles, 1):
            if verbose:
                print(f"      {i}/{len(actual_titles)}: {title[:50]}...", file=sys.stderr)
            r = score_headline(title, forecast)
            results.append(r)

        avg_bits = sum(r["bits"] for r in results) / len(results)
        rows.append((cutoff_date, gap, avg_bits))
        if verbose:
            print(f"    avg_bits = {avg_bits:.2f}", file=sys.stderr)

    # Print table
    print("\ncutoff_date   gap_days  avg_bits")
    print("-" * 36)
    for cutoff_date, gap_days, avg_bits in rows:
        print(f"{cutoff_date}  {gap_days:>8}  {avg_bits:.2f}")

    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cutoff_date", "gap_days", "avg_bits"])
            w.writerows(rows)
        print(f"\nWrote {csv_path}.", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Claude as forecaster: vary cutoff (gap) and report performance (avg bits).",
    )
    parser.add_argument("--source", default="nytimes_world",
                        help="Source subdirectory (default: nytimes_world)")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root headlines directory (default: ../NewsHeadlines_data/headlines)")
    parser.add_argument("--date", default=None,
                        help="Actual (test) date YYYY-MM-DD. Default: latest date from consecutive pairs.")
    parser.add_argument("--gaps", default="1,2,3,5,7,14",
                        help="Comma-separated gap days, e.g. 1,2,3,5,7,14 (default: 1,2,3,5,7,14)")
    parser.add_argument("--forecaster-model", default=DEFAULT_FORECASTER_MODEL,
                        help=f"Model for forecaster (default: {DEFAULT_FORECASTER_MODEL})")
    parser.add_argument("--max-context-days", type=int, default=DEFAULT_MAX_CONTEXT_DAYS,
                        help=f"Max days of headlines up to cutoff (default: {DEFAULT_MAX_CONTEXT_DAYS})")
    parser.add_argument("--csv", default=None, metavar="PATH",
                        help="Write results to CSV file")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-headline scoring progress to stderr")
    args = parser.parse_args()

    source_dir = Path(args.output_dir) / args.source
    if not source_dir.exists():
        print(f"Error: Source directory '{source_dir}' not found.", file=sys.stderr)
        sys.exit(1)

    pairs = find_consecutive_pairs(source_dir)
    if not pairs:
        print("Error: No consecutive date pairs found. Run fetch_archive.py first.", file=sys.stderr)
        sys.exit(1)

    if args.date:
        actual_date = args.date
        try:
            date.fromisoformat(actual_date)
        except ValueError:
            print(f"Error: Invalid --date '{actual_date}'. Use YYYY-MM-DD.", file=sys.stderr)
            sys.exit(1)
        if not (source_dir / f"{actual_date}.md").exists():
            print(f"Error: No headline file for date '{actual_date}'.", file=sys.stderr)
            sys.exit(1)
    else:
        actual_date = pairs[-1][1]

    gaps = [int(g.strip()) for g in args.gaps.split(",") if g.strip()]

    print(f"Actual (test) date: {actual_date}", file=sys.stderr)
    print(f"Gaps: {gaps}", file=sys.stderr)
    print(f"Forecaster model: {args.forecaster_model}", file=sys.stderr)

    run_evaluation(
        source_dir=source_dir,
        actual_date=actual_date,
        gaps=gaps,
        forecaster_model=args.forecaster_model,
        max_context_days=args.max_context_days,
        csv_path=args.csv,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
