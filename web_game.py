#!/usr/bin/env python3
"""LevSpot — Flask web front-end for the word-modification guessing game."""

import json
import os
import random
import secrets
from datetime import date, datetime
from pathlib import Path

from flask import (
    Flask,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from word_game import (
    Player,
    DEFAULT_PLAYER_A,
    DEFAULT_JUDGE,
    load_headlines,
    player_a_modify,
    judge_substantial,
    compute_scores,
    _register_prompt,
    _fmt_date,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))

PASSWORD = "ED1"
SOURCE = "nytimes_world"
HEADLINES_DIR = Path("../NewsHeadlines_data/headlines")
LOG_PATH = Path("../NewsHeadlines_data/web_game_log.jsonl")
TIMEOUT_SECONDS = 15

# Cache headlines at startup
_headlines: list[str] = []

# Server-side round storage keyed by session id
_rounds: dict[str, dict] = {}


def _load_headlines() -> None:
    global _headlines
    source_dir = HEADLINES_DIR / SOURCE
    if source_dir.exists():
        _headlines = load_headlines(source_dir)  # list[tuple[str, str]] — (date_str, headline)


_load_headlines()

_registry_path = LOG_PATH.parent / "prompt_registry.json"
_a_prompt_hash = _register_prompt(DEFAULT_PLAYER_A.system_prompt, _registry_path)
_j_prompt_hash = _register_prompt(DEFAULT_JUDGE.system_prompt, _registry_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_auth():
    """Return None if authenticated, else a redirect response."""
    if not session.get("authenticated"):
        return redirect(url_for("index"))
    return None


def _detect_diff(original: str, modified: str) -> dict | None:
    """Return {word_index, original_word, new_word} if exactly one word differs."""
    orig_words = original.split()
    mod_words = modified.split()
    if len(orig_words) != len(mod_words):
        return None
    diffs = [i for i, (a, b) in enumerate(zip(orig_words, mod_words)) if a != b]
    if len(diffs) != 1:
        return None
    idx = diffs[0]
    return {
        "word_index": idx,
        "original_word": orig_words[idx],
        "new_word": mod_words[idx],
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    if session.get("authenticated"):
        return redirect(url_for("game"))
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    password = request.form.get("password", "")
    if password == PASSWORD:
        session.clear()
        session["authenticated"] = True
        session["sid"] = secrets.token_hex(16)
        return redirect(url_for("game"))
    return render_template("login.html", error="Incorrect password.")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/game")
def game():
    redirect_resp = _require_auth()
    if redirect_resp:
        return redirect_resp

    if not _headlines:
        return "No headlines available.", 500

    sid = session.get("sid", secrets.token_hex(16))
    session["sid"] = sid

    # Try up to 10 times to get a valid Player A modification
    for _ in range(10):
        headline_date, headline = random.choice(_headlines)
        a_result = player_a_modify(headline, DEFAULT_PLAYER_A)
        if not a_result:
            continue

        modified = a_result.get("modified_headline", "")
        if not modified:
            continue

        # Override A's reported index with diff detection
        diff = _detect_diff(headline, modified)
        if diff:
            a_result["word_index"] = diff["word_index"]
            a_result["original_word"] = diff["original_word"]
            a_result["new_word"] = diff["new_word"]
        elif "word_index" not in a_result or "original_word" not in a_result:
            continue

        # Store round data server-side
        _rounds[sid] = {
            "headline": headline,
            "headline_date": headline_date,
            "modified": modified,
            "a_word_index": int(a_result["word_index"]),
            "a_original_word": a_result["original_word"],
            "a_new_word": a_result["new_word"],
        }

        words = list(enumerate(modified.split()))
        return render_template(
            "game.html",
            modified_headline=modified,
            headline_date=_fmt_date(headline_date),
            words=words,
            timeout=TIMEOUT_SECONDS,
        )

    # All attempts failed — redirect to retry
    return redirect(url_for("game"))


@app.route("/guess", methods=["POST"])
def guess():
    redirect_resp = _require_auth()
    if redirect_resp:
        return redirect_resp

    sid = session.get("sid")
    round_data = _rounds.get(sid)
    if not round_data:
        return redirect(url_for("game"))

    # Parse form inputs
    try:
        b_word_index = int(request.form.get("word_index", -1))
    except (ValueError, TypeError):
        b_word_index = -1

    b_original_guess = request.form.get("original_word", "").strip()
    timed_out = request.form.get("timed_out", "0") == "1"

    headline = round_data["headline"]
    headline_date = round_data["headline_date"]
    modified = round_data["modified"]
    a_word_index = round_data["a_word_index"]
    a_original_word = round_data["a_original_word"]
    a_new_word = round_data["a_new_word"]

    mod_words = modified.split()
    b_guessed_word = mod_words[b_word_index] if 0 <= b_word_index < len(mod_words) else "?"

    # Build result dicts matching compute_scores expectations
    a_result = {
        "word_index": a_word_index,
        "original_word": a_original_word,
        "new_word": a_new_word,
    }
    b_result = {
        "word_index": b_word_index,
        "guessed_word": b_guessed_word,
        "original_word": b_original_guess,
    }

    j_result = judge_substantial(headline, modified, a_original_word, a_new_word, DEFAULT_JUDGE)
    scores = compute_scores(a_result, b_result, j_result)

    # Log the round
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "date": date.today().isoformat(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": SOURCE,
        "player_a": str(DEFAULT_PLAYER_A),
        "player_a_prompt": _a_prompt_hash,
        "player_b": "human_web",
        "judge": str(DEFAULT_JUDGE),
        "judge_prompt": _j_prompt_hash,
        "headline": headline,
        "a_word_index": a_word_index,
        "a_new_word": a_new_word,
        "b_word_index": b_word_index,
        "b_original_guess": b_original_guess,
        "substantial": j_result["substantial"],
        "a_score": scores["a_score"],
        "b_score": scores["b_score"],
        "timed_out": timed_out,
        "ip": request.headers.get("X-Forwarded-For", request.remote_addr),
        "user_agent": request.headers.get("User-Agent", ""),
        "accept_language": request.headers.get("Accept-Language", ""),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    # Clean up round data
    _rounds.pop(sid, None)

    return render_template(
        "result.html",
        headline=headline,
        headline_date=_fmt_date(headline_date),
        modified_headline=modified,
        a_word_index=a_word_index,
        a_original_word=a_original_word,
        a_new_word=a_new_word,
        b_word_index=b_word_index,
        b_guessed_word=b_guessed_word,
        b_original_guess=b_original_guess,
        substantial=j_result["substantial"],
        a_score=scores["a_score"],
        b_score=scores["b_score"],
        timed_out=timed_out,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
