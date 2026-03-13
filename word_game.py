#!/usr/bin/env python3
"""Two-LLM word-modification game.

Player A: given a headline, changes exactly one word substantially.
Player B: guesses which word was modified (and optionally the original).
Judge  J: rules whether A's modification was substantial.

Scoring (B's perspective; zero-sum so A gets the negative):
  +1   B correctly identifies the modified word
  -1   B guesses the wrong word
  +2   B correctly identifies the word AND the original word
  +10  J rules the modification was insubstantial

A "player" is a (model, system_prompt) pair — a better prompt makes a better player,
even on the same underlying model.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from openai import OpenAI

from play_forecast import parse_headlines


def _prompt_hash(prompt: str) -> str:
    """Return first 8 hex chars of SHA256 of prompt."""
    return hashlib.sha256(prompt.encode()).hexdigest()[:8]


def _register_prompt(prompt: str, registry_path: Path) -> str:
    """Ensure prompt is in the registry file. Returns its hash."""
    h = _prompt_hash(prompt)
    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if h not in registry:
        registry[h] = prompt
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return h

_client = None
_xai_client = None


def _get_client(model: str = ""):
    """Return the appropriate OpenAI-compatible client for the given model."""
    global _client, _xai_client
    if model.startswith("grok"):
        if _xai_client is None:
            _xai_client = OpenAI(
                api_key=os.environ.get("XAI_API_KEY"),
                base_url="https://api.x.ai/v1",
            )
        return _xai_client
    if _client is None:
        _client = OpenAI()
    return _client

DEFAULT_MODEL = "gpt-4o-mini"


@dataclass
class Player:
    model: str
    system_prompt: str

    def __str__(self):
        return self.model


DEFAULT_PLAYER_A = Player(
    model=DEFAULT_MODEL,
    system_prompt=(
        "You are playing a word-modification game. Given a news headline, change exactly "
        "one word so that the headline's meaning changes substantially. The modified headline "
        "must still read naturally. Your goal is to make a change that is hard for your opponent "
        "to detect. To do this: prefer changing proper nouns (country names, people's names), "
        "numbers, or peripheral modifiers rather than the main verb, since verb changes — "
        "especially antonyms — are the easiest to spot. The substituted word should fit the "
        "headline's style and tone so it reads convincingly. "
        "Critical: never substitute a near-synonym or word of equivalent meaning (e.g. "
        "'tourists' vs 'visitors', 'style' vs 'tone', 'police' vs 'authorities') — this will "
        "be ruled insubstantial and you will lose 10 points. The new word must be clearly "
        "different in meaning from the original. Before finalizing your choice, ask yourself: "
        "could a judge reasonably consider these two words to mean the same thing in this "
        "context? If yes, choose a different word. Return JSON only."
    ),
)

DEFAULT_PLAYER_B = Player(
    model=DEFAULT_MODEL,
    system_prompt=(
        "You are playing a word-guessing game. A news headline has had exactly one word "
        "substantially changed. You see the modified headline. Identify which word was "
        "substituted in, and guess what the original word was before the substitution — "
        "i.e. the word that is no longer there, not the word currently in the headline. "
        "Return JSON only."
    ),
)

DEFAULT_JUDGE = Player(
    model=DEFAULT_MODEL,
    system_prompt=(
        "You are a strict judge in a word-modification game. Decide whether a word substitution "
        "substantially changes the headline's meaning. Rule NOT substantial if the original and "
        "modified headlines could plausibly refer to the same real-world event — even if the "
        "words differ. This includes: near-synonyms ('attack' vs 'assault'), words that differ "
        "only in degree ('rise' vs 'surge'), and idioms or phrases with equivalent meaning "
        "('get off the ground' vs 'get off the drawing board' both mean a plan is moving "
        "forward). Judge the overall meaning of the headline, not just the substituted words "
        "in isolation. Rule substantial only if the two headlines would clearly describe "
        "different events or opposite outcomes. Be extremely strict when the changed word is a "
        "verb: only rule substantial if the two verbs have a very different meaning (e.g. "
        "'wins' vs 'loses'), not merely different shades of the same action. Return JSON only."
    ),
)


HUMAN = "human"  # sentinel model name for human players


def load_headlines(source_dir: Path) -> list[tuple[str, str]]:
    """Return (date_str, headline) pairs from all date files, sorted by date."""
    items = []
    for md_file in sorted(source_dir.glob("????-??-??.md")):
        date_str = md_file.stem
        for h in parse_headlines(md_file):
            items.append((date_str, h))
    return items


def call_json(player: Player, user: str) -> dict:
    """Call player's model with its system prompt. Returns {} on failure."""
    try:
        response = _get_client(player.model).chat.completions.create(
            model=player.model,
            messages=[
                {"role": "system", "content": player.system_prompt},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"  API/parse error: {e}", file=sys.stderr)
        return {}


def human_a_modify(headline: str, context: list[str] | None = None) -> dict | None:
    """Interactive prompt for a human playing as Player A."""
    if context:
        print(f"\nContext — recent headlines ({len(context)}):")
        for h in context:
            print(f"  - {h}")
    words = headline.split()
    print(f'\nYour headline to modify: "{headline}"')
    print(f"Words (0-indexed): {list(enumerate(words))}")
    modified = input("Enter modified headline: ").strip()
    if not modified:
        return None

    # Auto-detect which word changed by diffing
    orig_words = headline.split()
    new_words = modified.split()
    diffs = [i for i, (a, b) in enumerate(zip(orig_words, new_words)) if a != b]
    if len(orig_words) == len(new_words) and len(diffs) == 1:
        idx = diffs[0]
        return {
            "modified_headline": modified,
            "word_index": idx,
            "original_word": orig_words[idx],
            "new_word": new_words[idx],
        }

    # Can't auto-detect — ask explicitly
    try:
        idx = int(input("Which word index did you change (0-indexed)? ").strip())
    except ValueError:
        return None
    original_word = orig_words[idx] if idx < len(orig_words) else input("Original word? ").strip()
    new_word = new_words[idx] if idx < len(new_words) else input("New word? ").strip()
    return {
        "modified_headline": modified,
        "word_index": idx,
        "original_word": original_word,
        "new_word": new_word,
    }


def human_b_guess(modified_headline: str, context: list[str] | None = None) -> dict:
    """Interactive prompt for a human playing as Player B."""
    if context:
        print(f"\nContext — recent headlines ({len(context)}):")
        for h in context:
            print(f"  - {h}")
    words = modified_headline.split()
    print(f'\nModified headline: "{modified_headline}"')
    print(f"Words (0-indexed): {list(enumerate(words))}")
    try:
        idx = int(input("Which word index do you think was changed? ").strip())
    except ValueError:
        idx = -1
    guessed_word = words[idx] if 0 <= idx < len(words) else "?"
    original = input("What do you think the original word was? (Enter to skip) ").strip()
    return {"word_index": idx, "guessed_word": guessed_word, "original_word": original}


def player_a_modify(headline: str, player: Player, context: list[str] | None = None) -> dict | None:
    """A changes one word substantially. Returns dict or None on failure."""
    words = headline.split()
    ctx_block = ""
    if context:
        joined = "\n".join(f"- {h}" for h in context)
        ctx_block = f"Recent headlines for context:\n{joined}\n\n"
    user = (
        ctx_block
        + f'Headline: "{headline}"\n'
        + f"The headline has {len(words)} words (0-indexed).\n\n"
        + 'Return JSON: {"modified_headline": "...", "word_index": N, "original_word": "...", "new_word": "..."}'
    )
    result = call_json(player, user)
    if not result or "modified_headline" not in result or "word_index" not in result:
        return None
    return result


def judge_substantial(
    original: str, modified: str, original_word: str, new_word: str, judge: Player
) -> dict:
    """J rules whether the change substantially alters the headline's meaning."""
    user = (
        f'Original: "{original}"\n'
        f'Modified: "{modified}"\n'
        f"Change: '{original_word}' → '{new_word}'\n\n"
        'Return JSON: {"substantial": true, "reasoning": "..."}'
    )
    result = call_json(judge, user)
    return {
        "substantial": bool(result.get("substantial", True)),
        "reasoning": result.get("reasoning", ""),
    }


def player_b_guess(modified_headline: str, player: Player, context: list[str] | None = None) -> dict:
    """B guesses which word was changed and optionally the original."""
    words = modified_headline.split()
    ctx_block = ""
    if context:
        joined = "\n".join(f"- {h}" for h in context)
        ctx_block = f"Recent headlines for context:\n{joined}\n\n"
    user = (
        ctx_block
        + f'Modified headline: "{modified_headline}"\n'
        + f"Words (0-indexed): {list(enumerate(words))}\n\n"
        + 'Return JSON: {"word_index": N, "guessed_word": "...", "original_word": "..."}'
    )
    result = call_json(player, user)
    return {
        "word_index": int(result.get("word_index", -1)),
        "guessed_word": result.get("guessed_word", ""),
        "original_word": result.get("original_word", ""),
    }


def compute_scores(a_result: dict, b_result: dict, j_result: dict) -> dict:
    """Compute B's score (A's is the negative). Returns {b_score, a_score, outcome}."""
    if not j_result["substantial"]:
        return {"b_score": 10, "a_score": -10, "outcome": "insubstantial modification"}

    word_correct = b_result["word_index"] == int(a_result["word_index"])
    original_correct = (
        bool(b_result["original_word"].strip())
        and b_result["original_word"].lower().strip() == a_result["original_word"].lower().strip()
    )

    if word_correct and original_correct:
        return {"b_score": 2, "a_score": -2, "outcome": "B guessed word + original correctly"}
    elif word_correct:
        return {"b_score": 1, "a_score": -1, "outcome": "B guessed word correctly"}
    else:
        return {"b_score": -1, "a_score": 1, "outcome": "B guessed wrong word"}


def _fmt_date(date_str: str) -> str:
    """Format an ISO date string as '2026/Jan/01'."""
    return date.fromisoformat(date_str).strftime("%Y/%b/%d")


def play_round(
    headline: str, player_a: Player, player_b: Player, judge: Player, verbose: bool,
    context: list[str] | None = None,
    headline_date: str = "",
) -> dict | None:
    """Play one round. Returns scores dict or None if A fails."""
    a_result = (
        human_a_modify(headline, context)
        if player_a.model == HUMAN
        else player_a_modify(headline, player_a, context)
    )
    if not a_result:
        print("  Player A failed. Skipping round.", file=sys.stderr)
        return None

    modified = a_result["modified_headline"]

    # Auto-detect the changed word by diffing, overriding A's reported index.
    orig_words = headline.split()
    mod_words = modified.split()
    diffs = [i for i, (a, b) in enumerate(zip(orig_words, mod_words)) if a != b]
    if len(orig_words) == len(mod_words) and len(diffs) == 1:
        a_result["word_index"] = diffs[0]
        a_result["original_word"] = orig_words[diffs[0]]
        a_result["new_word"] = mod_words[diffs[0]]
    date_prefix = f"[{_fmt_date(headline_date)}] " if headline_date else ""
    if player_a.model != HUMAN:
        print(f'Modified:  {date_prefix}"{modified}"')

    b_result = (
        human_b_guess(modified, context)
        if player_b.model == HUMAN
        else player_b_guess(modified, player_b, context)
    )

    print(f'\nOriginal:  {date_prefix}"{headline}"')

    j_result = judge_substantial(
        headline, modified, a_result["original_word"], a_result["new_word"], judge
    )
    if verbose:
        print(f'  Judge: substantial={j_result["substantial"]} — {j_result["reasoning"]}')

    words = modified.split()
    b_idx = b_result["word_index"]
    b_word = words[b_idx] if 0 <= b_idx < len(words) else "?"
    print(f'  B guesses: word[{b_idx}] = "{b_word}", original = "{b_result["original_word"]}"')
    print(f'  Truth:     word[{a_result["word_index"]}]: "{a_result["original_word"]}" → "{a_result["new_word"]}"')

    scores = compute_scores(a_result, b_result, j_result)
    print(f'  Outcome: {scores["outcome"]}  |  A: {scores["a_score"]:+d}  B: {scores["b_score"]:+d}')
    return {
        "headline": headline,
        "a_word_index": int(a_result["word_index"]),
        "a_new_word": a_result["new_word"],
        "b_word_index": b_result["word_index"],
        "b_original_guess": b_result["original_word"],
        "substantial": j_result["substantial"],
        "a_score": scores["a_score"],
        "b_score": scores["b_score"],
    }


def main():
    parser = argparse.ArgumentParser(description="Two-LLM word-modification game.")
    parser.add_argument("--player-a-model", default=DEFAULT_MODEL,
                        help=f"Model for Player A, or 'human' (default: {DEFAULT_MODEL})")
    parser.add_argument("--player-b-model", default=DEFAULT_MODEL,
                        help=f"Model for Player B, or 'human' (default: {DEFAULT_MODEL})")
    parser.add_argument("--judge-model", default=DEFAULT_MODEL,
                        help=f"Model for Judge (default: {DEFAULT_MODEL})")
    parser.add_argument("--source", default="nytimes_world",
                        help="Headlines source subdirectory (default: nytimes_world)")
    parser.add_argument("--output-dir", default="../NewsHeadlines_data/headlines",
                        help="Root headlines directory (default: ../NewsHeadlines_data/headlines)")
    parser.add_argument("--rounds", type=int, default=30,
                        help="Number of rounds to play (default: 30)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--verbose", action="store_true",
                        help="Show judge reasoning")
    parser.add_argument("--context-length", type=int, default=14,
                        help="Days of prior headlines to pass to both players as context; 0 = disabled (default: 14)")
    parser.add_argument("--log", default="../NewsHeadlines_data/game_log.jsonl",
                        help="Path to append game log (default: ../NewsHeadlines_data/game_log.jsonl)")
    args = parser.parse_args()
    game_id = datetime.now().isoformat(timespec="seconds")

    if args.seed is not None:
        random.seed(args.seed)

    player_a = Player(args.player_a_model, DEFAULT_PLAYER_A.system_prompt)
    player_b = Player(args.player_b_model, DEFAULT_PLAYER_B.system_prompt)
    judge    = Player(args.judge_model,    DEFAULT_JUDGE.system_prompt)

    source_dir = Path(args.output_dir) / args.source
    if not source_dir.exists():
        print(f"Error: '{source_dir}' not found.", file=sys.stderr)
        sys.exit(1)

    headlines = load_headlines(source_dir)
    if not headlines:
        print("Error: No headlines found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(headlines)} headlines from {source_dir}")
    print(f"\nRoles:")
    print(f"  Player A (modifies a word): {player_a}")
    print(f"  Player B (guesses the word): {player_b}")
    print(f"  Judge (rules on substantiality): {judge}")
    ctx_desc = f"{args.context_length}-day window" if args.context_length > 0 else "disabled"
    print(f"  Context for A+B: {ctx_desc}")
    print(f"\nPlaying {args.rounds} rounds...")

    total_a = total_b = 0
    played = 0

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path = log_path.parent / "prompt_registry.json"
    a_prompt_hash = _register_prompt(player_a.system_prompt, registry_path)
    b_prompt_hash = _register_prompt(player_b.system_prompt, registry_path)
    j_prompt_hash = _register_prompt(judge.system_prompt, registry_path)

    for round_num in range(1, args.rounds + 1):
        print(f"\n\nRound #{round_num}")
        headline_date, headline = random.choice(headlines)
        if args.context_length > 0:
            cutoff = (date.fromisoformat(headline_date) - timedelta(days=args.context_length)).isoformat()
            context = [h for d, h in headlines if cutoff <= d < headline_date]
        else:
            context = None
        result = play_round(headline, player_a, player_b, judge, args.verbose, context, headline_date)
        if result is None:
            continue
        total_a += result["a_score"]
        total_b += result["b_score"]
        played += 1

        entry = {
            "game_id": game_id,
            "date": date.today().isoformat(),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source": args.source,
            "player_a": str(player_a),
            "player_a_prompt": a_prompt_hash,
            "player_b": str(player_b),
            "player_b_prompt": b_prompt_hash,
            "judge": str(judge),
            "judge_prompt": j_prompt_hash,
            "context_length": args.context_length,
            **result,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    print(f"\n{'=' * 50}")
    print(f"FINAL SCORES after {played} rounds:")
    print(f"  Player A ({player_a}): {total_a:+d}")
    print(f"  Player B ({player_b}): {total_b:+d}")


if __name__ == "__main__":
    main()
