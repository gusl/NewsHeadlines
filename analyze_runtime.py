#!/usr/bin/env python3
"""Compare LLM runtimes from logprob experiment results."""

import sqlite3
from pathlib import Path

DB = Path("/Users/gusl/my-drive/Projects/NewsHeadlines_data/logprob_results.db")


def _table(header, rows, alignments=None):
    cols = list(zip(header, *rows))
    widths = [max(len(str(c)) for c in col) for col in cols]
    if alignments is None:
        alignments = ["<"] * len(header)
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:{a}{w}}}" for a, w in zip(alignments, widths)) + " |"
    print(sep)
    print(fmt.format(*header))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)


def main():
    con = sqlite3.connect(DB)

    # ── 1. Overall by model ───────────────────────────────────────────────────
    overall = con.execute("""
        SELECT model, COUNT(*) AS n,
               AVG(duration_s)            AS avg_s,
               AVG(n_tokens)              AS avg_tok,
               AVG(duration_s / n_tokens) AS s_per_tok
        FROM scores
        GROUP BY model
        ORDER BY avg_s
    """).fetchall()

    print("\n=== Overall by model ===\n")
    rows = [(m, str(n), f"{avg_s:.3f}s", f"{avg_tok:.1f}", f"{spt:.4f}")
            for m, n, avg_s, avg_tok, spt in overall]
    _table(("model", "n", "avg_s", "avg_tokens", "s/token"), rows,
           ["<", ">", ">", ">", ">"])

    # ── 2. By context_days × model ────────────────────────────────────────────
    detail = con.execute("""
        SELECT context_days, model, AVG(duration_s), COUNT(*)
        FROM scores
        GROUP BY context_days, model
        ORDER BY context_days, model
    """).fetchall()

    # Collect all models and context_days values
    models = sorted({r[1] for r in detail})
    ctx_days_vals = sorted({r[0] for r in detail})
    # Also include any context_days a model is expected to have but hasn't reached yet
    max_ctx = max(ctx_days_vals)
    ctx_days_vals = list(range(max_ctx + 1))

    cell = {}  # (ctx, model) -> (avg_s, n)
    for ctx, model, avg_s, n in detail:
        cell[(ctx, model)] = (avg_s, n)

    # Determine expected n per cell (max across all models at ctx=0)
    expected_n = max(cell.get((0, m), (0, 0))[1] for m in models)

    print("\n=== Runtime by context_days × model ===\n")
    header = ("ctx_days",) + tuple(models)
    table_rows = []
    for ctx in ctx_days_vals:
        row = [str(ctx)]
        for m in models:
            if (ctx, m) not in cell:
                row.append("(pending)")
            else:
                avg_s, n = cell[(ctx, m)]
                suffix = f" (partial:{n})" if n < expected_n else ""
                row.append(f"{avg_s:.3f}s{suffix}")
        table_rows.append(tuple(row))
    _table(header, table_rows)

    # ── 3. Per-token rate ─────────────────────────────────────────────────────
    print("\n=== Per-token rate (s/token) by model ===\n")
    rows = [(m, f"{spt:.4f}", f"{avg_tok:.1f}")
            for m, n, avg_s, avg_tok, spt in overall]
    _table(("model", "s/token", "avg_tokens"), rows, ["<", ">", ">"])

    con.close()


if __name__ == "__main__":
    main()
