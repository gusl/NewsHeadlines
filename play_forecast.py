#!/usr/bin/env python3
"""Interactive headline forecasting game with Claude-based scoring."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

_openai_client = None
_SCORING_MODEL = "gpt-4o-mini"
_CLAUDE_ENV = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}

_llama_model = None

# Known training cutoffs for local models (approximate)
SOURCE_LABELS = {
    "nytimes_world": "New York Times, World section",
}

TRAINING_CUTOFFS = {
    "tinyllama":        "2023-09",
    "tinyllama:latest": "2023-09",
    "deepseek-r1:1.5b": "2024-07",
    "deepseek-r1:8b":   "2024-07",
    "deepseek-r1":      "2024-07",
    "llama3":           "2023-12",
    "llama3:latest":    "2023-12",
    "llama3.1":         "2024-07",
    "llama3.2":         "2024-07",
    "mistral":          "2023-09",
    "mistral:latest":   "2023-09",
}

# Context window sizes per model (tokens)
MODEL_CTX_SIZES = {
    "tinyllama":        2048,
    "tinyllama:latest": 2048,
    "deepseek-r1:1.5b": 8192,
    "deepseek-r1:8b":   16384,
    "deepseek-r1":      16384,
    "llama3":           8192,
    "llama3:latest":    8192,
    "llama3.1":         16384,
    "llama3.2":         16384,
    "mistral":          8192,
    "mistral:latest":   8192,
}
_DEFAULT_CTX = 4096  # fallback for unknown models

def get_training_cutoff(model: str) -> str:
    return TRAINING_CUTOFFS.get(model, "unknown")

def context_hash(context_headlines: list[tuple[str, str]]) -> str:
    """SHA256 of the canonical serialisation of the context list."""
    blob = json.dumps(context_headlines, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()

def instructions_hash(instructions: str) -> str:
    """SHA256 of the thinking instructions text (empty string if none)."""
    return hashlib.sha256(instructions.encode()).hexdigest()

def save_logprob_result(
    db_path: Path,
    model: str,
    training_cutoff: str,
    ctx_hash: str,
    context_headlines: list[tuple[str, str]],
    instr_hash: str,
    thinking_instructions: str,
    condition_name: str,
    target_date: str,
    headline: str,
    bits: float,
    bits_per_token: float,
    n_tokens: int,
    word_logprobs: list,
    duration_s: float,
    context_days: int = 0,
    processed_at: str = "",
) -> None:
    """Upsert one scored headline into the SQLite results database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""
        CREATE TABLE IF NOT EXISTS contexts (
            context_hash TEXT PRIMARY KEY,
            context_json TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS instructions (
            instructions_hash TEXT PRIMARY KEY,
            instructions_text TEXT NOT NULL,
            name              TEXT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            model               TEXT    NOT NULL,
            training_cutoff     TEXT    NOT NULL,
            context_hash        TEXT    NOT NULL,
            instructions_hash   TEXT    NOT NULL,
            target_date         TEXT    NOT NULL,
            headline            TEXT    NOT NULL,
            bits                REAL,
            bits_per_token      REAL,
            n_tokens            INTEGER,
            word_logprobs       TEXT,
            duration_s          REAL,
            context_days        INTEGER,
            condition_name      TEXT,
            processed_at        TEXT,
            PRIMARY KEY (model, context_hash, instructions_hash, target_date, headline)
        )
    """)
    # Migrate older schemas that are missing columns
    existing_instr = {row[1] for row in con.execute("PRAGMA table_info(instructions)")}
    if "name" not in existing_instr:
        con.execute("ALTER TABLE instructions ADD COLUMN name TEXT")
    existing = {row[1] for row in con.execute("PRAGMA table_info(scores)")}
    for col, defn in [
        ("instructions_hash", "TEXT NOT NULL DEFAULT ''"),
        ("target_date",       "TEXT NOT NULL DEFAULT ''"),
        ("duration_s",        "REAL"),
        ("context_days",      "INTEGER"),
        ("condition_name",    "TEXT"),
        ("processed_at",      "TEXT"),
    ]:
        if col not in existing:
            con.execute(f"ALTER TABLE scores ADD COLUMN {col} {defn}")
    con.execute(
        "INSERT OR IGNORE INTO contexts VALUES (?, ?)",
        (ctx_hash, json.dumps(context_headlines)),
    )
    con.execute(
        "INSERT OR IGNORE INTO instructions VALUES (?, ?, ?)",
        (instr_hash, thinking_instructions, condition_name),
    )
    con.execute(
        """INSERT OR REPLACE INTO scores
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            model, training_cutoff, ctx_hash, instr_hash,
            target_date, headline,
            bits, bits_per_token, n_tokens,
            json.dumps(word_logprobs),
            duration_s, context_days, condition_name, processed_at,
        ),
    )
    con.commit()
    con.close()

    token_str = "; ".join(
        f"{w['token'].strip()}:{w['bits']:.2f}" for w in word_logprobs
    )

    csv_path = db_path.with_suffix(".csv")
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "model", "training_cutoff", "condition_name",
                "context_days", "target_date", "headline",
                "bits", "bits_per_token", "n_tokens", "duration_s", "token_logprobs",
                "processed_at",
            ])
        writer.writerow([
            model, training_cutoff, condition_name,
            context_days, target_date, headline,
            bits, bits_per_token, n_tokens, duration_s, token_str,
            processed_at,
        ])


def ollama_model_path(model_name: str) -> Path:
    """Return the GGUF blob path for an Ollama model name (e.g. 'tinyllama')."""
    name, _, tag = model_name.partition(":")
    tag = tag or "latest"
    manifest_path = (
        Path.home() / ".ollama/models/manifests/registry.ollama.ai/library" / name / tag
    )
    manifest = json.loads(manifest_path.read_text())
    for layer in manifest["layers"]:
        if layer["mediaType"] == "application/vnd.ollama.image.model":
            digest = layer["digest"].replace(":", "-")
            return Path.home() / f".ollama/models/blobs/{digest}"
    raise FileNotFoundError(f"No model layer found in manifest for {model_name}")


def _get_llama(model_name: str):
    global _llama_model
    if _llama_model is None:
        from llama_cpp import Llama
        model_path = ollama_model_path(model_name)
        n_ctx = MODEL_CTX_SIZES.get(model_name, _DEFAULT_CTX)
        n_threads = max(1, (os.cpu_count() or 4) - 2)
        print(f"Loading {model_name} (n_ctx={n_ctx}, n_threads={n_threads})...", flush=True)
        _llama_model = Llama(model_path=str(model_path), n_ctx=n_ctx, verbose=False, n_threads=n_threads, n_gpu_layers=-1)
    return _llama_model


def _get_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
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


def get_context_headlines(target_date: str, context_days: int, source_dir: Path) -> list[tuple[str, str]]:
    """Return (date_str, headline) pairs for the context_days prior to target_date."""
    target_dt = date.fromisoformat(target_date)
    result = []
    for i in range(context_days, 0, -1):
        d = (target_dt - timedelta(days=i)).isoformat()
        path = source_dir / f"{d}.md"
        if path.exists():
            for h in parse_headlines(path):
                result.append((d, h))
    return result


def generate_scenario_analysis(context_headlines: list[tuple[str, str]], target_date: str,
                               model_name: str, pages: int = 1,
                               max_tokens: int | None = None) -> str:
    """Use the model under evaluation to generate a forward-looking scenario analysis.

    The model reads the recent context headlines and writes a few paragraphs per
    important topic, imagining how each might develop and assessing plausibility.
    The returned text becomes the thinking_instructions prepended to the logprob
    prompt when scoring the next day's headlines.  Returns "" when there is no context.
    """
    if not context_headlines:
        return ""

    if max_tokens is None:
        max_tokens = pages * 400   # ~400 tokens per dense page

    label = "news"
    headlines_text = "\n".join(f"{d} | {h}" for d, h in context_headlines)
    page_word = "page" if pages == 1 else "pages"
    prompt = (
        f"Recent {label} headlines (leading up to {target_date}):\n"
        f"{headlines_text}\n\n"
        "Based on the headlines above, identify the most important ongoing topics "
        "and describe how each might develop over the next few days. "
        "For each topic write a few paragraphs: first outline plausible ways the "
        "story could progress, then assess how likely each scenario seems. "
        f"Write approximately {pages} {page_word} of analysis.\n\n"
        "Analysis:\n"
    )

    llama = _get_llama(model_name)
    llama.reset()
    output = llama.create_completion(prompt, max_tokens=max_tokens, temperature=0.7,
                                     echo=False, stop=None)
    llama.reset()  # clear KV cache so subsequent logprob calls start clean
    text = output["choices"][0]["text"].strip()
    return prompt + text  # include the prompt so the analysis is self-contained


def _build_prefix(context_headlines: list[tuple[str, str]], thinking_instructions: str, source: str = "") -> str:
    prefix = ""
    if thinking_instructions:
        prefix = thinking_instructions.rstrip() + "\n\n"
    label = SOURCE_LABELS.get(source, source) if source else "news"
    prefix += f"Recent {label} headlines:\n"
    for d, h in context_headlines:
        prefix += f"{d} | {h}\n"
    prefix += "\nNext headline: "
    return prefix


def split_bits_by_first_n_words(word_logprobs: list[dict], n: int) -> tuple[float, float]:
    """Return (first_n_words_bits, rest_bits) by splitting on word boundaries.

    Words are identified from the concatenated token text, so the split is
    independent of how different models tokenize the headline.
    A token is assigned to the first group if it starts before the split point.
    """
    full_text = "".join(w["token"] for w in word_logprobs)

    # Find the character index where the nth word ends (first space after it)
    word_count = 0
    in_word = False
    split_char = len(full_text)  # default: everything in first group

    for i, ch in enumerate(full_text):
        if ch not in " \t\n":
            if not in_word:
                in_word = True
        else:
            if in_word:
                in_word = False
                word_count += 1
                if word_count == n:
                    split_char = i
                    break

    pos = 0
    first_bits = 0.0
    rest_bits = 0.0
    for w in word_logprobs:
        if pos < split_char:
            first_bits += w["bits"]
        else:
            rest_bits += w["bits"]
        pos += len(w["token"])

    return first_bits, rest_bits


def score_surprisingness_logprob(
    headline: str,
    context_headlines: list[tuple[str, str]],
    model: str = "tinyllama",
    thinking_instructions: str = "",
    source: str = "",
) -> dict:
    """Score headline surprisingness as -log2 P(headline | context).

    Uses llama-cpp-python to load the model directly from Ollama's GGUF blob.
    Evals the prefix in one batched pass (populating the KV cache), then steps
    through headline tokens one at a time, reading only the last position's logits
    via llama_get_logits_ith — avoiding the (n_ctx × vocab_size) scores allocation
    that made logits_all=True very slow for large-context models.

    Returns {logprob, bits, bits_per_token, n_tokens, word_logprobs}.
    Higher bits = more surprising given recent news context.
    """
    import numpy as np
    from llama_cpp import llama_cpp as _lc

    prefix = _build_prefix(context_headlines, thinking_instructions, source=source)

    llama = _get_llama(model)

    # Truncate context from the oldest end to fit within the model's context window.
    max_tokens = llama.n_ctx() - 4  # small safety margin
    while context_headlines:
        full = prefix + headline
        n_tokens = len(llama.tokenize(full.encode()))
        if n_tokens <= max_tokens:
            break
        context_headlines = context_headlines[1:]
        prefix = _build_prefix(context_headlines, thinking_instructions, source=source)

    print(f"  Using {len(context_headlines)} context headlines after truncation.", file=sys.stderr)
    print("--- PROMPT ---", file=sys.stderr)
    print(prefix + headline, file=sys.stderr)
    print("--- END PROMPT ---", file=sys.stderr)

    # Tokenize as one string so the headline tokens match in-context tokenization
    # (BPE tokenizers can produce different splits when tokenizing in isolation).
    all_tokens = llama.tokenize((prefix + headline).encode())

    # Find the split point by character-counting rather than by comparing token
    # counts from prefix tokenized in isolation.  The trailing space of the prefix
    # (e.g. "Next headline: ") merges with the first headline word into a single
    # token (e.g. " Trump"), so len(llama.tokenize(prefix)) would be one too large
    # and hl_tokens would skip the first word entirely.
    prefix_len = len(prefix)
    cumulative = ""
    split_idx = len(all_tokens)
    for i, tok in enumerate(all_tokens):
        if len(cumulative) >= prefix_len:
            split_idx = i
            break
        tok_str = llama.detokenize([tok]).decode("utf-8", errors="replace")
        if len(cumulative) + len(tok_str) > prefix_len:
            # This token straddles the prefix/headline boundary — start here.
            split_idx = i
            break
        cumulative += tok_str

    prefix_tokens = all_tokens[:split_idx]
    hl_tokens     = all_tokens[split_idx:]

    # Eval prefix in one batched pass; only last-position logits are computed.
    llama.reset()
    llama.eval(prefix_tokens)

    # Step through headline tokens one at a time using the KV cache.
    n_vocab = llama.n_vocab()
    token_data = []
    n_tokens = len(hl_tokens)
    for i, tok in enumerate(hl_tokens):
        tok_str = llama.detokenize([tok]).decode("utf-8", errors="ignore")
        print(f"  token {i+1}/{n_tokens} {tok_str!r} ", end="", flush=True)
        t0 = time.perf_counter()
        # Read vocab_size logits for the current last position via C pointer.
        logits_ptr = _lc.llama_get_logits_ith(llama._ctx.ctx, -1)
        logits = np.ctypeslib.as_array(logits_ptr, shape=(n_vocab,)).copy()
        # Numerically stable log-softmax.
        logits -= logits.max()
        log_probs = logits - np.log(np.exp(logits).sum())
        lp = float(log_probs[tok])
        llama.eval([tok])  # advance KV cache by one token
        elapsed = time.perf_counter() - t0
        print(f"[{elapsed:.2f}s]", flush=True)
        token_data.append({
            "token": tok_str,
            "logprob": lp,
            "bits": -lp / math.log(2),
        })

    if not token_data:
        return {"logprob": 0.0, "bits": 0.0, "bits_per_token": 0.0, "n_tokens": 0, "word_logprobs": []}

    total_logprob = sum(w["logprob"] for w in token_data)
    bits = sum(w["bits"] for w in token_data)
    return {
        "logprob": total_logprob,
        "bits": bits,
        "bits_per_token": bits / len(token_data),
        "n_tokens": len(token_data),
        "word_logprobs": token_data,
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


def _check_ollama(base_url: str, model: str) -> bool:
    """Return True if Ollama is reachable and the model responds."""
    try:
        from openai import OpenAI
        client = OpenAI(base_url=base_url, api_key="ollama", timeout=180.0)
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        return True
    except Exception:
        return False


def _run_logprob(args, source_dir: Path) -> None:
    """Score headline(s) by logprob against recent context headlines."""
    target_date = args.date
    if not target_date:
        pairs = find_consecutive_pairs(source_dir)
        if not pairs:
            print("Error: No consecutive date pairs found.", file=sys.stderr)
            sys.exit(1)
        target_date = pairs[-1][1]

    target_dt = date.fromisoformat(target_date)

    # Load context: args.context_days prior days
    context_headlines = []  # list of (date_str, headline)
    for i in range(args.context_days, 0, -1):
        d = (target_dt - timedelta(days=i)).isoformat()
        path = source_dir / f"{d}.md"
        if path.exists():
            for h in parse_headlines(path):
                context_headlines.append((d, h))

    if not context_headlines and args.context_days > 0:
        print(f"Error: No context headlines found in the {args.context_days} days before {target_date}.", file=sys.stderr)
        sys.exit(1)

    # Determine headlines to score
    if args.headline:
        headlines_to_score = [args.headline]
    else:
        target_path = source_dir / f"{target_date}.md"
        if not target_path.exists():
            print(f"Error: No headlines file for {target_date}.", file=sys.stderr)
            sys.exit(1)
        headlines_to_score = parse_headlines(target_path)

    cutoff = get_training_cutoff(args.model)
    n_threads = max(1, (os.cpu_count() or 4) - 2)
    print(f"Model: {args.model}  |  Training cutoff: {cutoff}  |  Cores: {n_threads}/{os.cpu_count()}")
    print(f"Context: {len(context_headlines)} headlines from {args.context_days} days before {target_date}")
    print(f"Scoring {len(headlines_to_score)} headline(s)...\n", flush=True)

    ctx_hash = context_hash(context_headlines)
    instr = args.thinking_instructions or ""
    instr_hash = instructions_hash(instr)
    condition_name = getattr(args, "condition_name", None) or instr_hash[:8]
    db_path = Path(args.output_dir).parent / "logprob_results.db"

    # Find already-scored headlines for this exact (model, context, instructions, date) combo
    already_scored: set[str] = set()
    if not getattr(args, "clean", False) and db_path.exists():
        con = sqlite3.connect(db_path)
        rows = con.execute(
            "SELECT headline FROM scores "
            "WHERE model=? AND context_hash=? AND instructions_hash=? AND target_date=?",
            (args.model, ctx_hash, instr_hash, target_date),
        ).fetchall()
        con.close()
        already_scored = {r[0] for r in rows}

    if already_scored:
        print(f"Skipping {len(already_scored)} already-scored headline(s).")

    for h in headlines_to_score:
        if h in already_scored:
            continue
        print(f"  scoring [{args.model}]: {h[:80]}", flush=True)
        t0 = time.perf_counter()
        result = score_surprisingness_logprob(h, context_headlines, model=args.model, thinking_instructions=instr, source=args.source)
        duration_s = time.perf_counter() - t0
        if result["n_tokens"] == 0:
            print(f"ERR  {h}")
            continue
        print(f"{h}  →  {result['bits']:.2f} bits ({result['bits_per_token']:.2f}/word)  [{duration_s:.1f}s]")
        print(f"  {'bits':>7}  token")
        for w in result["word_logprobs"]:
            print(f"  {w['bits']:7.2f}  {w['token']!r}")
        print()
        save_logprob_result(
            db_path=db_path,
            model=args.model,
            training_cutoff=cutoff,
            ctx_hash=ctx_hash,
            context_headlines=context_headlines,
            instr_hash=instr_hash,
            thinking_instructions=instr,
            condition_name=condition_name,
            target_date=target_date,
            headline=h,
            bits=result["bits"],
            bits_per_token=result["bits_per_token"],
            n_tokens=result["n_tokens"],
            word_logprobs=result["word_logprobs"],
            duration_s=duration_s,
            context_days=args.context_days,
            processed_at=datetime.now().isoformat(timespec="seconds"),
        )


def main():
    parser = argparse.ArgumentParser(
        description="Interactive headline forecasting game with Claude scoring."
    )
    parser.add_argument("--source", default="nytimes_world",
                        help="Source subdirectory to use (default: nytimes_world)")
    parser.add_argument("--date", default=None,
                        help="Context date (YYYY-MM-DD); actual day is date+1 for game mode, "
                             "or the target date for --logprob mode. "
                             "Defaults to most recent consecutive pair.")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root headlines directory (default: ../NewsHeadlines_data/headlines)")
    parser.add_argument("--logprob", action="store_true",
                        help="Score headline(s) by logprob instead of playing the game")
    parser.add_argument("--headline", default=None,
                        help="Single headline to score with --logprob (default: score all on --date)")
    parser.add_argument("--context-days", type=int, default=7,
                        help="Days of prior headlines to use as context for --logprob (default: 7)")
    parser.add_argument("--model", default="tinyllama",
                        help="Ollama model name for --logprob scoring (default: tinyllama)")
    parser.add_argument("--thinking-instructions", default="",
                        help="Thinking strategies to prepend to the prompt (default: none)")
    parser.add_argument("--condition-name", default="",
                        help="Short nickname for the thinking instructions condition (default: hash prefix)")
    parser.add_argument("--clean", action="store_true",
                        help="Re-run scoring even if results already exist in the database")
    args = parser.parse_args()

    source_dir = Path(args.output_dir) / args.source
    if not source_dir.exists():
        print(
            f"Error: Source directory '{source_dir}' not found.\n"
            "Run fetch_archive.py first to download historical headlines.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.logprob:
        _run_logprob(args, source_dir)
        return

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
