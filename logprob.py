#!/usr/bin/env python3
"""Headline logprob scoring: score how surprising a headline is given recent context.

Core library for the logprob experiment pipeline.  Entry point for direct use:
    python logprob.py --logprob --date 2026-03-23 --model llama3.1:8b
"""

import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from play_forecast import find_consecutive_pairs, parse_headlines

# ── Constants ─────────────────────────────────────────────────────────────────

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
    "llama3.1:8b":      16384,
    "llama3.1:latest":  16384,
    "llama3.2":         16384,
    "llama3.2:3b":      16384,
    "llama3.2:latest":  16384,
    "mistral":          8192,
    "mistral:latest":   8192,
}
_DEFAULT_CTX = 4096  # fallback for unknown models

_llama_model = None

# ── Data types ────────────────────────────────────────────────────────────────

class ScenarioResult(NamedTuple):
    """Return value from scenario analysis generators."""
    text: str           # generated analysis text to use as thinking_instructions
    words_final: int    # word count of the final (most recent) thinking stage
    tokens_final: int   # token count of the final thinking stage
    words_total: int    # word count across all thinking stages (B)
    tokens_total: int   # token count across all thinking stages (B)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_training_cutoff(model: str) -> str:
    return TRAINING_CUTOFFS.get(model, "unknown")


def context_hash(context_headlines: list[tuple[str, str]]) -> str:
    """SHA256 of the canonical serialisation of the context list."""
    blob = json.dumps(context_headlines, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def instructions_hash(instructions: str) -> str:
    """SHA256 of the thinking instructions text (empty string if none)."""
    return hashlib.sha256(instructions.encode()).hexdigest()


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
        _llama_model = Llama(model_path=str(model_path), n_ctx=n_ctx, verbose=False,
                             n_threads=n_threads, n_gpu_layers=-1)
    return _llama_model


def _count_tokens(text: str, llama) -> int:
    """Count LLM tokens in *text* using the loaded llama tokenizer."""
    return len(llama.tokenize(text.encode(), add_bos=False, special=False))


# ── DB / CSV persistence ──────────────────────────────────────────────────────

def save_logprob_result(
    db_path: Path,
    model: str,
    training_cutoff: str,
    ctx_hash: str,
    context_headlines: list[tuple[str, str]],
    instr_hash: str,
    thinking_instructions: str,
    thinking_pages_asked: str,
    target_date: str,
    headline: str,
    bits: float,
    bits_per_token: float,
    n_tokens: int,
    word_logprobs: list,
    duration_s: float,
    context_days: int = 0,
    processed_at: str = "",
    thinking_num_words: int = 0,
    thinking_num_tokens: int = 0,
    thinking_words_b: int = 0,
    thinking_tokens_b: int = 0,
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
            thinking_pages_asked      TEXT,
            processed_at        TEXT,
            thinking_num_words    INTEGER,
            thinking_num_tokens   INTEGER,
            thinking_words_b    INTEGER,
            thinking_tokens_b   INTEGER,
            PRIMARY KEY (model, context_hash, instructions_hash, target_date, headline)
        )
    """)
    # Migrate older schemas that are missing columns
    existing_instr = {row[1] for row in con.execute("PRAGMA table_info(instructions)")}
    if "name" not in existing_instr:
        con.execute("ALTER TABLE instructions ADD COLUMN name TEXT")
    existing = {row[1] for row in con.execute("PRAGMA table_info(scores)")}
    # Rename old column names if they still exist (one-time migration)
    for old, new in [("thinking_words_a", "thinking_num_words"),
                     ("thinking_tokens_a", "thinking_num_tokens"),
                     ("thinking_pages_asked",    "thinking_pages_asked")]:
        if old in existing and new not in existing:
            con.execute(f"ALTER TABLE scores RENAME COLUMN {old} TO {new}")
            existing.add(new); existing.discard(old)
    for col, defn in [
        ("instructions_hash",  "TEXT NOT NULL DEFAULT ''"),
        ("target_date",        "TEXT NOT NULL DEFAULT ''"),
        ("duration_s",         "REAL"),
        ("context_days",       "INTEGER"),
        ("thinking_pages_asked",     "TEXT"),
        ("processed_at",       "TEXT"),
        ("thinking_num_words",   "INTEGER DEFAULT 0"),
        ("thinking_num_tokens",  "INTEGER DEFAULT 0"),
        ("thinking_words_b",   "INTEGER DEFAULT 0"),
        ("thinking_tokens_b",  "INTEGER DEFAULT 0"),
    ]:
        if col not in existing:
            con.execute(f"ALTER TABLE scores ADD COLUMN {col} {defn}")
    con.execute(
        "INSERT OR IGNORE INTO contexts VALUES (?, ?)",
        (ctx_hash, json.dumps(context_headlines)),
    )
    con.execute(
        "INSERT OR IGNORE INTO instructions VALUES (?, ?, ?)",
        (instr_hash, thinking_instructions, thinking_pages_asked),
    )
    con.execute(
        """INSERT OR REPLACE INTO scores
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            model, training_cutoff, ctx_hash, instr_hash,
            target_date, headline,
            bits, bits_per_token, n_tokens,
            json.dumps(word_logprobs),
            duration_s, context_days, thinking_pages_asked, processed_at,
            thinking_num_words, thinking_num_tokens, thinking_words_b, thinking_tokens_b,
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
                "model", "training_cutoff", "thinking_pages_asked",
                "context_days", "target_date", "headline",
                "bits", "bits_per_token", "n_tokens", "duration_s", "token_logprobs",
                "processed_at",
                "thinking_num_words", "thinking_num_tokens",
                "thinking_words_b", "thinking_tokens_b",
            ])
        writer.writerow([
            model, training_cutoff, thinking_pages_asked,
            context_days, target_date, headline,
            bits, bits_per_token, n_tokens, duration_s, token_str,
            processed_at,
            thinking_num_words, thinking_num_tokens,
            thinking_words_b, thinking_tokens_b,
        ])


# ── Context loading ───────────────────────────────────────────────────────────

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


# ── Scenario analysis generators ─────────────────────────────────────────────

def _scenario_prompt(context_headlines: list[tuple[str, str]], target_date: str,
                     label: str, pages: int, page_word: str) -> str:
    headlines_text = "\n".join(f"{d} | {h}" for d, h in context_headlines)
    return (
        f"Recent {label} headlines (leading up to {target_date}):\n"
        f"{headlines_text}\n\n"
        "Based on the headlines above, identify the most important ongoing topics "
        "and describe how each might develop over the next few days. "
        "For each topic write a few paragraphs: first outline plausible ways the "
        "story could progress, then assess how likely each scenario seems. "
        f"Write approximately {pages} {page_word} of analysis.\n\n"
        "Analysis:\n"
    )


def generate_scenario_analysis(context_headlines: list[tuple[str, str]], target_date: str,
                               model_name: str, pages: int = 1,
                               max_tokens: int | None = None) -> ScenarioResult:
    """Use the model under evaluation to generate a forward-looking scenario analysis.

    The model reads the recent context headlines and writes a few paragraphs per
    important topic, imagining how each might develop and assessing plausibility.
    The returned text becomes the thinking_instructions prepended to the logprob
    prompt when scoring the next day's headlines.  Returns an empty ScenarioResult
    when there is no context.
    """
    if not context_headlines:
        return ScenarioResult(text="", words_final=0, tokens_final=0, words_total=0, tokens_total=0)

    if max_tokens is None:
        max_tokens = pages * 400   # ~400 tokens per dense page

    label = "news"
    page_word = "page" if pages == 1 else "pages"

    llama = _get_llama(model_name)

    # Trim oldest headlines until prompt + output budget fits the context window.
    max_prompt_tokens = llama.n_ctx() - max_tokens - 4   # 4-token safety margin
    prompt = _scenario_prompt(context_headlines, target_date, label, pages, page_word)
    while len(context_headlines) > 1:
        if len(llama.tokenize(prompt.encode())) <= max_prompt_tokens:
            break
        context_headlines = context_headlines[1:]
        prompt = _scenario_prompt(context_headlines, target_date, label, pages, page_word)

    llama.reset()
    output = llama.create_completion(prompt, max_tokens=max_tokens, temperature=0.7,
                                     echo=False, stop=None)
    llama.reset()  # clear KV cache so subsequent logprob calls start clean
    text = output["choices"][0]["text"].strip()
    words = len(text.split())
    tokens = _count_tokens(text, llama)
    return ScenarioResult(text=text, words_final=words, tokens_final=tokens,
                          words_total=words, tokens_total=tokens)


def generate_rolling_scenario_analysis(context_headlines: list[tuple[str, str]], target_date: str,
                                       model_name: str, pages: int = 1,
                                       max_tokens: int | None = None) -> ScenarioResult:
    """Day-by-day rolling variant of generate_scenario_analysis.

    Instead of seeing all context days at once, the model processes headlines one
    day at a time in chronological order.  Each day's prompt includes the previous
    day's analysis, so understanding accumulates incrementally — mirroring what an
    analyst would experience reading the news each evening.

    The final day's analysis is returned as thinking_instructions for scoring.
    Returns an empty ScenarioResult when there is no context.
    """
    if not context_headlines:
        return ScenarioResult(text="", words_final=0, tokens_final=0, words_total=0, tokens_total=0)

    if max_tokens is None:
        max_tokens = pages * 400

    # Group headlines by date, preserving chronological order.
    days: dict[str, list[str]] = {}
    for d, h in context_headlines:
        days.setdefault(d, []).append(h)
    sorted_dates = sorted(days)

    label = "news"
    page_word = "page" if pages == 1 else "pages"
    llama = _get_llama(model_name)
    max_prompt_tokens = llama.n_ctx() - max_tokens - 4   # 4-token safety margin
    prior_analysis = ""
    total_words = 0
    total_tokens = 0
    stage_words = 0
    stage_tokens = 0

    for day_date in sorted_dates:
        day_headlines_list = days[day_date]
        day_headlines = "\n".join(f"{day_date} | {h}" for h in day_headlines_list)

        if prior_analysis:
            prompt = (
                f"Your analysis from previous days:\n{prior_analysis}\n\n"
                f"New {label} headlines for {day_date}:\n{day_headlines}\n\n"
                "Update your analysis to incorporate today's developments. "
                "For each important ongoing topic, revise your scenarios and "
                "plausibility assessments in light of the new headlines. "
                f"Write approximately {pages} {page_word} of analysis.\n\n"
                "Updated analysis:\n"
            )
        else:
            prompt = (
                f"{label.capitalize()} headlines for {day_date}:\n{day_headlines}\n\n"
                "Identify the most important ongoing topics and describe how each "
                "might develop over the next few days. For each topic write a few "
                "paragraphs: first outline plausible ways the story could progress, "
                f"then assess how likely each scenario seems. "
                f"Write approximately {pages} {page_word} of analysis.\n\n"
                "Analysis:\n"
            )

        if len(llama.tokenize(prompt.encode())) > max_prompt_tokens:
            print(f"  Warning: rolling prompt for {day_date} too long; truncating headlines.", file=sys.stderr)
            while len(day_headlines_list) > 1 and len(llama.tokenize(prompt.encode())) > max_prompt_tokens:
                day_headlines_list = day_headlines_list[1:]
                day_headlines = "\n".join(f"{day_date} | {h}" for h in day_headlines_list)
                if prior_analysis:
                    prompt = (
                        f"Your analysis from previous days:\n{prior_analysis}\n\n"
                        f"New {label} headlines for {day_date}:\n{day_headlines}\n\n"
                        "Update your analysis to incorporate today's developments. "
                        "For each important ongoing topic, revise your scenarios and "
                        "plausibility assessments in light of the new headlines. "
                        f"Write approximately {pages} {page_word} of analysis.\n\n"
                        "Updated analysis:\n"
                    )
                else:
                    prompt = (
                        f"{label.capitalize()} headlines for {day_date}:\n{day_headlines}\n\n"
                        "Identify the most important ongoing topics and describe how each "
                        "might develop over the next few days. For each topic write a few "
                        "paragraphs: first outline plausible ways the story could progress, "
                        f"then assess how likely each scenario seems. "
                        f"Write approximately {pages} {page_word} of analysis.\n\n"
                        "Analysis:\n"
                    )

        llama.reset()
        output = llama.create_completion(prompt, max_tokens=max_tokens, temperature=0.7,
                                         echo=False, stop=None)
        prior_analysis = output["choices"][0]["text"].strip()
        stage_text = prompt + prior_analysis
        stage_words = len(stage_text.split())
        stage_tokens = _count_tokens(stage_text, llama)
        total_words += stage_words
        total_tokens += stage_tokens

    llama.reset()
    # stage_words/tokens from last iteration = final-stage counts (A)
    return ScenarioResult(text=prior_analysis, words_final=stage_words,
                          tokens_final=stage_tokens, words_total=total_words,
                          tokens_total=total_tokens)


# ── Scoring ───────────────────────────────────────────────────────────────────

def _build_prefix(context_headlines: list[tuple[str, str]], thinking_instructions: str, source: str = "") -> str:
    label = SOURCE_LABELS.get(source, source) if source else "news"
    prefix = f"Recent {label} headlines:\n"
    for d, h in context_headlines:
        prefix += f"{d} | {h}\n"
    if thinking_instructions:
        prefix += "\n" + thinking_instructions.rstrip() + "\n"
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


# ── Runner ────────────────────────────────────────────────────────────────────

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
    thinking_pages_asked = getattr(args, "thinking_pages_asked", None) or instr_hash[:8]
    db_path = Path(args.output_dir).parent / "logprob_results.db"
    thinking_num_words  = getattr(args, "thinking_num_words",  0) or 0
    thinking_num_tokens = getattr(args, "thinking_num_tokens", 0) or 0
    thinking_words_b  = getattr(args, "thinking_words_b",  0) or 0
    thinking_tokens_b = getattr(args, "thinking_tokens_b", 0) or 0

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
        result = score_surprisingness_logprob(h, context_headlines, model=args.model,
                                              thinking_instructions=instr, source=args.source)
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
            thinking_pages_asked=thinking_pages_asked,
            target_date=target_date,
            headline=h,
            bits=result["bits"],
            bits_per_token=result["bits_per_token"],
            n_tokens=result["n_tokens"],
            word_logprobs=result["word_logprobs"],
            duration_s=duration_s,
            context_days=args.context_days,
            processed_at=datetime.now().isoformat(timespec="seconds"),
            thinking_num_words=thinking_num_words,
            thinking_num_tokens=thinking_num_tokens,
            thinking_words_b=thinking_words_b,
            thinking_tokens_b=thinking_tokens_b,
        )


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Score headline(s) by logprob given recent context."
    )
    parser.add_argument("--source", default="nytimes_world")
    parser.add_argument("--date", default=None,
                        help="Target date (YYYY-MM-DD); defaults to most recent.")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines")
    parser.add_argument("--headline", default=None,
                        help="Single headline to score (default: score all on --date)")
    parser.add_argument("--context-days", type=int, default=7)
    parser.add_argument("--model", default="tinyllama")
    parser.add_argument("--thinking-instructions", default="")
    parser.add_argument("--thinking-pages-asked", default="")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    source_dir = Path(args.output_dir) / args.source
    if not source_dir.exists():
        print(f"Error: Source directory '{source_dir}' not found.", file=sys.stderr)
        sys.exit(1)

    _run_logprob(args, source_dir)


if __name__ == "__main__":
    main()
