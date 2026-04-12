#!/usr/bin/env python3
"""Run all 5 Player A experiments sequentially and print comparison table.

Each experiment writes a tiny wrapper script that monkey-patches word_game,
then calls word_game.main(). The wrapper receives CLI args normally.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

DATA    = Path("/Users/gusl/NewsHeadlines_data")
PROJECT = Path("/Users/gusl/NewsHeadlines")
ROUNDS  = 100
SEED    = 46

BASE_ARGS = [
    "--rounds", str(ROUNDS), "--seed", str(SEED),
    "--output-dir", str(DATA / "headlines"),
]

# ── wrapper templates ─────────────────────────────────────────────────────────

HEADER = "import sys; sys.path.insert(0, '.')\nimport word_game as wg\n"

# Exp 1: Few-shot examples appended to Player A system prompt
EXP1 = HEADER + r"""
FEW_SHOT = (
    "Examples of good vs bad substitutions: "
    "- 'Police arrest suspect' \u2192 BAD: changed 'Police' to 'Officers' (near-synonym). "
    "GOOD: changed 'Police' to 'Students' (clearly different meaning). "
    "- 'Attack kills dozens' \u2192 BAD: changed 'Attack' to 'Assault' (near-synonym). "
    "GOOD: changed 'Attack' to 'Flood' (clearly different meaning). "
    "- 'Tourists visit ruins' \u2192 BAD: changed 'Tourists' to 'Visitors' (near-synonym). "
    "GOOD: changed 'Tourists' to 'Soldiers' (clearly different meaning). "
    "Return JSON only."
)
wg.DEFAULT_PLAYER_A.system_prompt = wg.DEFAULT_PLAYER_A.system_prompt.replace(
    "Return JSON only.", FEW_SHOT
)
wg.main()
"""

# Exp 2: Chain-of-thought — add "reasoning" field to player_a_modify JSON prompt
EXP2 = HEADER + r"""
_orig_modify = wg.player_a_modify

def _cot_modify(headline, player, context=None):
    words = headline.split()
    ctx_block = ""
    if context:
        joined = "\n".join(f"- {h}" for h in context)
        ctx_block = f"Recent headlines for context:\n{joined}\n\n"
    user = (
        ctx_block
        + f'Headline: "{headline}"\n'
        + f"The headline has {len(words)} words (0-indexed).\n\n"
        + "First, in one sentence, explain why your chosen replacement is NOT a near-synonym "
        + "of the original word. "
        + 'Return JSON: {"reasoning": "...", "modified_headline": "...", "word_index": N, "original_word": "...", "new_word": "..."}'
    )
    result = wg.call_json(player, user)
    if not result or "modified_headline" not in result or "word_index" not in result:
        return None
    return result

wg.player_a_modify = _cot_modify
wg.main()
"""

# Exp 3: gpt-4o as Player A — no code patch, just CLI flag
EXP3 = HEADER + "wg.main()\n"

# Exp 4: Two-step self-evaluation with up to 5 retries inside player_a_modify
EXP4 = HEADER + r"""
def _call_text(player, user):
    try:
        resp = wg._get_client(player.model).chat.completions.create(
            model=player.model,
            messages=[
                {"role": "system", "content": player.system_prompt},
                {"role": "user",   "content": user},
            ],
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        import sys as _sys
        print(f"  call_text error: {e}", file=_sys.stderr)
        return ""

def _two_step_modify(headline, player, context=None):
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
    import sys as _sys
    for attempt in range(5):
        result = wg.call_json(player, user)
        if not result or "modified_headline" not in result or "word_index" not in result:
            continue
        orig_w = result.get("original_word", "")
        new_w  = result.get("new_word", "")
        check  = _call_text(player,
            f'In the headline "{headline}", is "{orig_w}" substantially different '
            f'in meaning from "{new_w}"? Reply with just YES or NO.')
        if check.strip().upper().startswith("YES"):
            return result
        print(f'  Self-check rejected (attempt {attempt+1}): "{orig_w}" \u2192 "{new_w}"',
              file=_sys.stderr)
    return None

wg.player_a_modify = _two_step_modify
wg.main()
"""

# Exp 5: Explicit forbidden word categories appended to Player A system prompt
EXP5 = HEADER + r"""
FORBIDDEN = (
    "Explicitly forbidden substitutions (always ruled insubstantial): "
    "military/violence synonyms (attack/assault/strike/raid/offensive/battle); "
    "people synonyms (tourists/visitors/travelers, police/officers/authorities/officials); "
    "conflict synonyms (war/conflict/crisis/dispute); "
    "communication synonyms (said/stated/declared/announced/claimed); "
    "any word sharing a root with the original (e.g. legal/legally, attack/attacked). "
    "Return JSON only."
)
wg.DEFAULT_PLAYER_A.system_prompt = wg.DEFAULT_PLAYER_A.system_prompt.replace(
    "Return JSON only.", FORBIDDEN
)
wg.main()
"""

# ── runner ────────────────────────────────────────────────────────────────────

EXPERIMENTS = [
    (0, "Control (baseline)",      EXP3, []),   # EXP3 = no patches, default model
    (1, "Few-shot examples",       EXP1, []),
    (2, "Chain-of-thought",        EXP2, []),
    (3, "gpt-4o model",            EXP3, ["--player-a-model", "gpt-4o"]),
    (4, "Two-step self-eval",      EXP4, []),
    (5, "Forbidden categories",    EXP5, []),
]

def run_exp(n, name, wrapper, extra_args):
    print(f"\n{'='*60}")
    print(f"Exp {n}: {name}")
    print('='*60, flush=True)
    log = DATA / f"exp_{n}_log.jsonl"
    args = BASE_ARGS + ["--log", str(log)] + extra_args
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
    path = DATA / f"exp_{n}_log.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None
    insub     = sum(1 for r in rows if not r["substantial"])
    b_correct = sum(1 for r in rows if r["b_word_index"] == r["a_word_index"])
    return len(rows), insub, b_correct, sum(r["a_score"] for r in rows), sum(r["b_score"] for r in rows)

def print_table(results):
    rows = []
    for n, name, _, _ in EXPERIMENTS:
        r = results.get(n)
        label = "Control" if n == 0 else f"Exp {n}"
        if r is None:
            rows.append((label, name, "ERR", "ERR", "ERR", "ERR"))
        else:
            total, insub, b_correct, a_score, b_score = r
            rows.append((
                label, name,
                f"{insub}/{total}",
                f"{b_correct}/{total - insub}",
                f"{a_score:+d}",
                f"{b_score:+d}",
            ))

    header = ("Agent", "Trick", "Insubstantial", "B-correct", "A score", "B score")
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
    """Write to both a file and the original stdout."""
    def __init__(self, path):
        self._file = open(path, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout
    def write(self, data):
        self._file.write(data)
        self._stdout.write(data)
    def flush(self):
        self._file.flush()
        self._stdout.flush()
    def close(self):
        self._file.close()


if __name__ == "__main__":
    out_path = DATA / "exp_run_output.txt"
    tee = _Tee(out_path)
    sys.stdout = tee

    try:
        results = {}
        for n, name, wrapper, extra in EXPERIMENTS:
            run_exp(n, name, wrapper, extra)
            results[n] = parse_log(n)
        print_table(results)
    finally:
        sys.stdout = tee._stdout
        tee.close()

    print(f"Output written to {out_path}")
