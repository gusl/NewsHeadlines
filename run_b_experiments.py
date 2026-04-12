#!/usr/bin/env python3
"""Run all 6 Player B prompt variants and print comparison table.

Player A is fixed at gpt-4o-mini. Each variant patches DEFAULT_PLAYER_B
(or player_b_guess for CoT) via a temp wrapper script, then calls wg.main().
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

DATA    = Path("/Users/gusl/NewsHeadlines_data")
PROJECT = Path("/Users/gusl/NewsHeadlines")
ROUNDS  = 50
SEED    = 99

BASE_ARGS = [
    "--rounds", str(ROUNDS), "--seed", str(SEED),
    "--player-a-model", "gpt-4o-mini",
    "--output-dir", str(DATA / "headlines"),
]

CURRENT_B_PROMPT = (
    "You are playing a word-guessing game. A news headline has had exactly one word "
    "substantially changed. You see the modified headline. Identify which word was "
    "substituted in, and guess what the original word was before the substitution — "
    "i.e. the word that is no longer there, not the word currently in the headline. "
    "Return JSON only."
)

# ── wrapper templates ─────────────────────────────────────────────────────────

HEADER = "import sys; sys.path.insert(0, '.')\nimport word_game as wg\n"

# Exp 0: Control — no changes
B_EXP0 = HEADER + "wg.main()\n"

# Exp 1: Meta-knowledge — tell B that A prefers proper nouns and numbers
B_EXP1 = HEADER + f"""
wg.DEFAULT_PLAYER_B.system_prompt = (
    "You are playing a word-guessing game. A news headline has had exactly one word "
    "substantially changed. You see the modified headline. Identify which word was "
    "substituted in, and guess what the original word was before the substitution — "
    "i.e. the word that is no longer there, not the word currently in the headline. "
    "Important: Player A was instructed to prefer changing proper nouns (country names, "
    "place names, people's names, organizations) and numbers rather than verbs. "
    "Scan capitalized words and numbers first — the change is most likely there. "
    "Return JSON only."
)
wg.main()
"""

# Exp 2: Anomaly framing — look for the word that seems out of place
B_EXP2 = HEADER + f"""
wg.DEFAULT_PLAYER_B.system_prompt = (
    "You are playing a word-guessing game. A news headline has had exactly one word "
    "substantially changed. You see the modified headline. Identify which word was "
    "substituted in, and guess what the original word was before the substitution — "
    "i.e. the word that is no longer there, not the word currently in the headline. "
    "Strategy: ask yourself which word seems most out of place or inconsistent with "
    "the rest of the headline. The changed word will be grammatically correct but "
    "semantically anomalous — it will feel like it does not belong. "
    "Return JSON only."
)
wg.main()
"""

# Exp 3: Context cross-check — explicitly use context headlines to spot swapped proper nouns
B_EXP3 = HEADER + f"""
wg.DEFAULT_PLAYER_B.system_prompt = (
    "You are playing a word-guessing game. A news headline has had exactly one word "
    "substantially changed. You see the modified headline. Identify which word was "
    "substituted in, and guess what the original word was before the substitution — "
    "i.e. the word that is no longer there, not the word currently in the headline. "
    "Strategy: cross-check every proper noun in the headline against the context "
    "headlines. If a country, name, or organization in the modified headline "
    "contradicts or is absent from context headlines covering the same event, it is "
    "likely the changed word. Use the context to infer what the original word was. "
    "Return JSON only."
)
wg.main()
"""

# Exp 4: Chain-of-thought — patch player_b_guess to request reasoning before JSON fields
B_EXP4 = HEADER + r"""
_orig_b_guess = wg.player_b_guess

def _cot_b_guess(modified_headline, player, context=None):
    words = modified_headline.split()
    ctx_block = ""
    if context:
        joined = "\n".join(f"- {h}" for h in context)
        ctx_block = f"Recent headlines for context:\n{joined}\n\n"
    user = (
        ctx_block
        + f'Modified headline: "{modified_headline}"\n'
        + f"Words (0-indexed): {list(enumerate(words))}\n\n"
        + "First, in one sentence, explain which word looks most anomalous and why. "
        + 'Return JSON: {"reasoning": "...", "word_index": N, "guessed_word": "...", "original_word": "..."}'
    )
    result = wg.call_json(player, user)
    return {
        "word_index": int(result.get("word_index", -1)),
        "guessed_word": result.get("guessed_word", ""),
        "original_word": result.get("original_word", ""),
    }

wg.player_b_guess = _cot_b_guess
wg.main()
"""

# Exp 5: Combined — meta-knowledge + context cross-check
B_EXP5 = HEADER + f"""
wg.DEFAULT_PLAYER_B.system_prompt = (
    "You are playing a word-guessing game. A news headline has had exactly one word "
    "substantially changed. You see the modified headline. Identify which word was "
    "substituted in, and guess what the original word was before the substitution — "
    "i.e. the word that is no longer there, not the word currently in the headline. "
    "Important: Player A was instructed to prefer changing proper nouns (country names, "
    "place names, people's names, organizations) and numbers rather than verbs. "
    "Scan capitalized words and numbers first — the change is most likely there. "
    "Cross-check every proper noun in the headline against the context headlines. "
    "If a country, name, or organization in the modified headline contradicts or is "
    "absent from context headlines covering the same event, it is likely the changed "
    "word. Use the context to infer what the original word was. "
    "Return JSON only."
)
wg.main()
"""

# ── runner ────────────────────────────────────────────────────────────────────

EXPERIMENTS = [
    (0, "Control",              B_EXP0),
    (1, "Meta-knowledge",       B_EXP1),
    (2, "Anomaly framing",      B_EXP2),
    (3, "Context cross-check",  B_EXP3),
    (4, "Chain-of-thought",     B_EXP4),
    (5, "Combined (1+3)",       B_EXP5),
]


def run_exp(n, name, wrapper):
    print(f"\n{'='*60}")
    print(f"B-Exp {n}: {name}")
    print('='*60, flush=True)
    log = DATA / f"b_exp_{n}_log.jsonl"
    args = BASE_ARGS + ["--log", str(log)]
    with tempfile.NamedTemporaryFile(
        suffix=".py", mode="w", encoding="utf-8", dir=PROJECT, delete=False
    ) as f:
        f.write(wrapper)
        tmp = f.name
    try:
        proc = subprocess.Popen(
            [sys.executable, tmp] + args, cwd=str(PROJECT),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
    finally:
        os.unlink(tmp)


def parse_log(n):
    path = DATA / f"b_exp_{n}_log.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None
    insub       = sum(1 for r in rows if not r["substantial"])
    substantial = [r for r in rows if r["substantial"]]
    b_correct   = sum(1 for r in substantial if r["b_word_index"] == r["a_word_index"])
    b_both      = sum(1 for r in substantial if r["b_score"] == 2)
    a_score     = sum(r["a_score"] for r in rows)
    b_score     = sum(r["b_score"] for r in rows)
    return len(rows), insub, len(substantial), b_correct, b_both, a_score, b_score


def print_table(results):
    rows = []
    for n, name, _ in EXPERIMENTS:
        r = results.get(n)
        label = f"B-Exp {n}"
        if r is None:
            rows.append((label, name, "ERR", "ERR", "ERR", "ERR", "ERR"))
        else:
            total, insub, subst, b_correct, b_both, a_score, b_score = r
            rows.append((
                label, name,
                f"{insub}/{total}",
                f"{b_correct}/{subst}",
                f"{b_both}/{subst}",
                f"{a_score:+d}",
                f"{b_score:+d}",
            ))

    header = ("Agent", "Variant", "Insubstantial", "B-word", "B-word+orig", "A score", "B score")
    cols = list(zip(header, *rows))
    widths = [max(len(c) for c in col) for col in cols]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print(f"\n\n{'='*60}")
    print("RESULTS")
    print('='*60)
    print(sep)
    print(fmt.format(*header))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)


class _Tee:
    def __init__(self, path):
        self._file = open(path, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout
    def write(self, data):
        self._file.write(data); self._stdout.write(data)
    def flush(self):
        self._file.flush(); self._stdout.flush()
    def close(self):
        self._file.close()


if __name__ == "__main__":
    out_path = DATA / "b_exp_run_output.txt"
    tee = _Tee(out_path)
    sys.stdout = tee
    try:
        results = {}
        for n, name, wrapper in EXPERIMENTS:
            run_exp(n, name, wrapper)
            results[n] = parse_log(n)
        print_table(results)
    finally:
        sys.stdout = tee._stdout
        tee.close()
    print(f"Output written to {out_path}")
