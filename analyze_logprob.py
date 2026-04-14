#!/usr/bin/env python3
"""Analyze logprob experiment results.

Sections:
  1. Dataset overview
  2. Condition comparison (reference model, all context days pooled)
  3. Context window effects (mean bpt by model/condition/ctx_days)
  4. Model comparison (thinking_pages_asked='none' only)
  5. Headline-level analysis (per-model rankings, none/ctx=0)
  6. Token-level breakdown (thinking_pages_asked='none', ctx=0, all models)

Outputs to terminal (ANSI color) and logprob_analysis.html.
"""

import colorsys
import csv
import html as _html_lib
import json as _json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DATA     = Path("/Users/gusl/my-drive/Projects/NewsHeadlines_data/logprob_results.csv")
HTML_OUT = Path("/Users/gusl/my-drive/Projects/NewsHeadlines_data/logprob_analysis.html")

COND_ORDER = ["none", "minimal", "better", "superforecasting"]

# ── Color helpers (shared by terminal and HTML) ────────────────────────────────
# Piecewise keypoints (bits, hue°): blue→cyan→teal→green→yellow→orange→red
_BITS_KEYPOINTS = [(0, 240), (1, 180), (2, 165), (4, 120), (7, 60), (12, 30), (20, 0)]

def _bits_rgb(bits: float) -> tuple[int, int, int]:
    """Map bits → RGB via piecewise linear hue interpolation over named keypoints."""
    bits = max(0.0, bits)
    kp = _BITS_KEYPOINTS
    for i in range(len(kp) - 1):
        b0, h0 = kp[i]
        b1, h1 = kp[i + 1]
        if bits <= b1:
            frac = (bits - b0) / (b1 - b0)
            hue  = (h0 + frac * (h1 - h0)) / 360.0
            r, g, b_ = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            return int(r * 255), int(g * 255), int(b_ * 255)
    r, g, b_ = colorsys.hsv_to_rgb(0.0, 1.0, 1.0)   # ≥ 20b → full red
    return int(r * 255), int(g * 255), int(b_ * 255)

# ANSI true-color terminal support
_use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
RESET      = "\033[0m" if _use_color else ""

def _bits_color(bits: float) -> str:
    if not _use_color:
        return ""
    r, g, b = _bits_rgb(bits)
    return f"\033[38;2;{r};{g};{b}m"


# ── HTML output accumulator ────────────────────────────────────────────────────

def _esc(s: object) -> str:
    return _html_lib.escape(str(s))

class Html:
    def __init__(self):
        self._buf: list[str] = []
        self._sidebar_models: list[str] = []
        self._sidebar_conds:  list[str] = []
        self._sidebar_ctx:    list[int] = []

    def set_sidebar_dims(self, models: list[str], conditions: list[str], ctx_days: list[int]) -> None:
        self._sidebar_models = models
        self._sidebar_conds  = conditions
        self._sidebar_ctx    = ctx_days

    def _add(self, s: str) -> None:
        self._buf.append(s)

    def h1(self, text: str) -> None:
        self._add(f"<h1>{_esc(text)}</h1>")

    def h2(self, text: str, sid: str = "") -> None:
        id_attr = f' id="{_esc(sid)}"' if sid else ""
        self._add(f"<h2{id_attr}>{_esc(text)}</h2>")

    def raw(self, s: str) -> None:
        self._add(s)

    def h3(self, text: str) -> None:
        self._add(f"<h3>{_esc(text)}</h3>")

    def p(self, *parts: str) -> None:
        self._add("<p>" + " ".join(_esc(p) for p in parts) + "</p>")

    def table(self, header: list[str], rows: list[list],
              row_attrs: list[dict] | None = None) -> None:
        ths = "".join(f"<th>{_esc(h)}</th>" for h in header)
        body = ""
        for i, row in enumerate(rows):
            attrs = row_attrs[i] if row_attrs else {}
            attr_str = "".join(f' {k}="{_esc(str(v))}"' for k, v in attrs.items())
            tds = "".join(f"<td>{_esc(c)}</td>" for c in row)
            body += f"<tr{attr_str}>{tds}</tr>\n"
        self._add(f'<table>\n<thead><tr>{ths}</tr></thead>\n<tbody>\n{body}</tbody>\n</table>')

    def token_block(self, headline: str,
                    model_rows: list[tuple[str, float, list[tuple[str, float]] | None]]) -> None:
        """Render one headline with per-model word-colored token rows.

        Colors are applied at the word level (sum of sub-token bits) so that
        differently-tokenized models can be compared meaningfully.  Individual
        token bits appear in the hover tooltip.
        """
        lines = [f'<div class="token-block">',
                 f'<div class="hl-text">{_esc(headline)}</div>']
        for model_name, bpt, tokens in model_rows:
            if tokens is None:
                lines.append(
                    f'<div class="model-row">'
                    f'<span class="mname">{_esc(model_name)}</span>'
                    f'<em>no data</em></div>'
                )
            else:
                words = group_by_word(tokens, headline)
                word_spans = []
                for word, total_bits, sub in words:
                    ri, gi, bi = _bits_rgb(total_bits)
                    color    = f"rgb({ri},{gi},{bi})"
                    sub_desc = "  |  ".join(f"{tok}: {b:.1f}b" for tok, b in sub)
                    title    = f"{total_bits:.1f} bits total  ({sub_desc})"
                    inner    = "·".join(_esc(tok) for tok, _ in sub)
                    word_spans.append(
                        f'<span class="word" style="color:{color}" title="{_esc(title)}">'
                        f'{inner}</span>'
                    )
                tok_html = " ".join(word_spans)
                lines.append(
                    f'<div class="model-row">'
                    f'<span class="mname">{_esc(model_name)}</span>'
                    f'<span class="bpw">({bpt:.2f} bpw)</span>'
                    f'<span class="toks">{tok_html}</span>'
                    f'</div>'
                )
        lines.append("</div>")
        self._add("\n".join(lines))

    def token_table(self, headline: str,
                    rows: list[tuple[str, int, str, float,
                                     list[tuple[str, float]] | None]]) -> None:
        """Render one headline as a flat word-aligned table.

        rows = [(model, ctx, condition, bpw, tokens)]
        Columns: LLM | ctx | condition | bpw | word1 | word2 | ...
        All four left columns are sortable via attachTokenTableSort.
        """
        import re as _re
        words = _re.findall(r'\S+', headline)

        ths = ('<th>LLM</th><th>ctx</th><th>condition</th><th>bpw</th>'
               + "".join(f'<th>{_esc(w)}</th>' for w in words))

        word_bits: list[list[float]] = [[] for _ in words]  # bits per word column

        body_rows = []
        for model_name, ctx_val, cond_val, bpt, tokens in rows:
            word_groups = [] if tokens is None else group_by_word(tokens, headline)
            left_cells = [
                f'<td>{_esc(model_name)}</td>',
                f'<td>{ctx_val}</td>',
                f'<td>{_esc(cond_val)}</td>',
                f'<td data-bpw="{bpt:.4f}">{bpt:.2f}</td>',
            ]
            if not word_groups:
                word_cells = [f'<td><em>—</em></td>'] * len(words)
            else:
                word_cells = []
                for wi, (_word, total_bits, sub) in enumerate(word_groups):
                    if not sub:
                        word_cells.append('<td class="missing-word"><div class="cell-bits">—</div></td>')
                        continue
                    if wi < len(words):
                        word_bits[wi].append(total_bits)
                    ri, gi, bi = _bits_rgb(total_bits)
                    bg     = f"rgba({ri},{gi},{bi},0.12)"
                    border = f"rgb({ri},{gi},{bi})"
                    style  = f'style="background:{bg};border-top:3px solid {border}"'
                    sub_tip = " | ".join(f"{t}:{tb:.1f}b" for t, tb in sub)
                    tok_spans = "·".join(
                        f'<span style="color:rgb{_bits_rgb(tb)}" title="{_esc(sub_tip)}">{_esc(t)}</span>'
                        for t, tb in sub
                    )
                    word_cells.append(
                        f'<td {style} title="{_esc(sub_tip)}">'
                        f'<div class="cell-toks">{tok_spans}</div>'
                        f'<div class="cell-bits">{total_bits:.1f}b</div>'
                        f'</td>'
                    )
            body_rows.append(
                f'<tr data-model="{_esc(model_name)}"'
                f' data-condition="{_esc(cond_val)}"'
                f' data-context="{ctx_val}">'
                + "".join(left_cells + word_cells) + "</tr>"
            )

        # CoV footer row
        cov_cells = []
        for bits_list in word_bits:
            if len(bits_list) < 2:
                cov_cells.append('<td style="text-align:center;font-size:.72em;color:#aaa">—</td>')
            else:
                mean = sum(bits_list) / len(bits_list)
                std  = (sum((b - mean) ** 2 for b in bits_list) / len(bits_list)) ** 0.5
                cov  = std / mean if mean > 0 else 0.0
                t    = min(cov, 1.0)
                gb   = round(255 * (1 - t))
                bg   = f"rgb(255,{gb},{gb})"
                cov_cells.append(
                    f'<td style="background:{bg};text-align:center;'
                    f'font-size:.72em;color:#000">{cov:.2f}</td>'
                )
        _label_style = 'style="font-size:.72em;color:#888;text-align:right;padding-right:.5em;white-space:nowrap"'
        empty_word_cells = '<td></td>' * len(words)
        tfoot = (
            f'<tfoot>'
            f'<tr>'
            f'<td colspan="4" {_label_style}>CoV</td>'
            + "".join(cov_cells)
            + '</tr>'
            f'<tr class="delta-p-row" style="display:none">'
            f'<td colspan="4" {_label_style}>\u0394P</td>'
            + empty_word_cells
            + '</tr>'
            f'</tfoot>'
        )

        self._add(
            f'<table class="no-sort token-table">'
            f'<thead><tr>{ths}</tr></thead>'
            f'<tbody>{"".join(body_rows)}</tbody>'
            f'{tfoot}'
            f'</table>'
        )

    def write(self, path: Path) -> None:
        has_sidebar = bool(self._sidebar_models)

        css = """
body { font-family: system-ui, sans-serif; margin: 0; padding: 0; }
.content { max-width: 1200px; margin: 2em auto; padding: 0 1em; }
h1   { border-bottom: 2px solid #333; padding-bottom: .3em; }
h2   { border-bottom: 1px solid #ccc; margin-top: 2em; }
h3   { margin-top: 1.5em; color: #444; }
table { border-collapse: collapse; margin: 1em 0; font-size: .9em; }
th, td { border: 1px solid #ccc; padding: .3em .7em; text-align: left; }
th { background: #f0f0f0; cursor: pointer; user-select: none; white-space: nowrap; }
th:hover { background: #e0e0e0; }
th.sorted-asc::after  { content: " ▲"; font-size: .75em; }
th.sorted-desc::after { content: " ▼"; font-size: .75em; }
tr:nth-child(even) { background: #fafafa; }
.token-block { margin: 1em 0; padding: .5em; background: #f9f9f9; border-radius: 4px; }
.hl-text { font-weight: bold; margin-bottom: .4em; }
.model-row { font-family: monospace; font-size: .95em; margin: .2em 0; display: flex; gap: .6em; align-items: baseline; flex-wrap: wrap; }
.mname { min-width: 16em; color: #555; font-size: .85em; }
.bpw   { color: #888; font-size: .85em; white-space: nowrap; }
.toks  { letter-spacing: .05em; }
.word  { font-weight: bold; }
.token-table { table-layout: auto; width: 100%; font-family: monospace; margin: .5em 0 1.5em; }
.token-table thead th { font-style: italic; font-weight: normal; text-align: center; font-size: .85em; cursor: pointer; background: #f8f8f8; white-space: nowrap; }
.token-table thead th:first-child { cursor: pointer; }
.sidebar label.draggable { cursor: grab; }
.sidebar label.draggable:active { cursor: grabbing; }
.sidebar label.drag-before { border-top: 2px solid #4488ff; margin-top: -1px; }
.sidebar label.drag-after  { border-bottom: 2px solid #4488ff; margin-bottom: -1px; }
.token-table td { vertical-align: top; text-align: center; padding: .35em .3em .2em; }
.token-table td.mname { text-align: left; font-size: .8em; color: #555; white-space: nowrap; font-family: system-ui, sans-serif; font-weight: bold; padding-right: .8em; }
.cell-toks { font-size: .95em; line-height: 1.4; }
.cell-bits { font-size: .72em; color: #555; margin-top: .25em; border-top: 1px solid #e0e0e0; padding-top: .15em; }
.hl-heading { font-weight: bold; margin: 1.8em 0 .4em; font-size: 1.05em; }
.hl-group { border-left: 3px solid #e0e0e0; padding-left: .8em; margin-bottom: 1.5em; }
.token-table td.missing-word { background: #f5f5f5; color: #bbb; font-size: .8em; vertical-align: middle; }
.wrap-label { font-size: .75em; color: #888; font-style: italic; margin: .4em 0 .2em; }
/* Sidebar */
.sidebar { position: fixed; left: 0; top: 0; bottom: 0; width: 200px; background: #f8f8f8;
           border-right: 1px solid #ddd; padding: 1em .8em; overflow-y: auto;
           font-size: .82em; box-sizing: border-box; z-index: 100; }
.sidebar h4 { margin: 0 0 .8em; font-size: 1em; color: #333; border-bottom: 1px solid #ccc; padding-bottom: .3em; }
.sidebar-section { margin-bottom: 1.2em; }
.sidebar-title { font-weight: bold; margin-bottom: .3em; display: flex; align-items: center; gap: .3em; }
.sidebar-title span { flex: 1; }
.sidebar-btn { font-size: .7em; padding: 1px 5px; cursor: pointer; border: 1px solid #bbb;
               background: #fff; border-radius: 3px; color: #555; }
.sidebar-btn:hover { background: #e8e8e8; }
.sidebar label { display: block; margin: .25em 0; cursor: pointer; white-space: nowrap;
                 overflow: hidden; text-overflow: ellipsis; }
.sidebar label:hover { color: #000; }
.sidebar-nav a { display: block; margin: .2em 0; color: #336; text-decoration: none;
                 white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 1em; }
.dim-order-item-unused { display: block; margin: .25em 0; cursor: grab; user-select: none;
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.dim-order-item:active { cursor: grabbing; }
.dim-order-item.drag-before { border-top: 2px solid #4488ff; margin-top: -1px; }
.dim-order-item.drag-after  { border-bottom: 2px solid #4488ff; margin-bottom: -1px; }
.sidebar-nav a:hover { text-decoration: underline; color: #000; }
.sidebar-divider { border-top: 1px solid #ddd; margin: .8em 0; }
/* Tab bar — fixed at top, beside the sidebar */
.tab-bar { position: fixed; top: 0; left: 212px; right: 0; z-index: 200; display: flex;
           gap: 0; background: #fff; border-bottom: 2px solid #ccc; padding: 0; margin: 0; }
.tab-btn { padding: .5em 1.1em; cursor: pointer; border: 1px solid #ccc; border-bottom: none;
           background: #f4f4f4; font-size: .9em; margin-right: -1px;
           border-radius: 4px 4px 0 0; color: #444; }
.tab-btn:hover { background: #e8e8e8; }
.tab-btn.active { background: #fff; font-weight: bold; color: #000;
                  border-bottom: 2px solid #fff; margin-bottom: -2px; }
/* Content pane: fixed, scrollable — makes sticky children reliable */
.content-with-sidebar { position: fixed; top: 2.6em; left: 212px; right: 0; bottom: 0;
                        overflow-y: auto; overscroll-behavior-y: none;
                        padding: 0 16px 16px; box-sizing: border-box; margin: 0; }
/* Sticky section heading — top: 0 is the top of the scrollable pane */
.tab-section { padding-bottom: 10vh; }
.tab-section > h2:first-of-type { position: sticky; top: 0; z-index: 150;
  background: #fff; margin: 0 0 .5em; padding: .4em 0; border-bottom: 1px solid #ccc; }
/* Sticky header block (h2 + legend) used by §6 */
.sticky-header { position: sticky; top: 0; z-index: 150; background: #fff;
  padding-bottom: .4em; border-bottom: 1px solid #ccc; margin-bottom: .5em; }
.sticky-header h2 { margin: 0 0 .2em; padding: .4em 0 0; border: none; }
"""
        # Build sidebar HTML
        def _cb_group(title: str, cls: str, items: list, val_fn=str,
                      label_fn=None,
                      default: set | None = None, top2: bool = False,
                      none_is_solo: bool = False) -> str:
            lbl_fn = label_fn if label_fn is not None else val_fn
            checks = "\n".join(
                f'<label title="{_esc(lbl_fn(v))}">'
                f'<input type="checkbox" class="{cls}" value="{_esc(val_fn(v))}"'
                f'{" checked" if default is None or val_fn(v) in default else ""}> '
                f'{_esc(lbl_fn(v))}</label>'
                for v in items
            )
            top2_btn = (f'<button class="sidebar-btn btn-top2" data-group="{cls}">Top2</button>'
                        if top2 else '')
            # For "Thinking pages asked": the solo-none button selects only value="none"
            none_btn = (f'<button class="sidebar-btn btn-solo-none" data-group="{cls}">{{0}}</button>'
                        if none_is_solo else
                        f'<button class="sidebar-btn btn-none" data-group="{cls}">none</button>')
            return (
                f'<div class="sidebar-section">'
                f'<div class="sidebar-title"><span>{_esc(title)}</span>'
                f'<button class="sidebar-btn btn-all"  data-group="{cls}">all</button>'
                f'{none_btn}'
                f'<button class="sidebar-btn btn-undo" data-group="{cls}">undo</button>'
                f'{top2_btn}'
                f'</div>'
                f'{checks}'
                f'</div>'
            )

        sidebar_html = ""
        if has_sidebar:
            ctx_labels = [
                f"{c} day{'s' if c != 1 else ''}" if c > 0 else "no context"
                for c in self._sidebar_ctx
            ]
            ctx_items = list(zip(self._sidebar_ctx, ctx_labels))
            ctx_checks = "\n".join(
                f'<label title="{_esc(lbl)}">'
                f'<input type="checkbox" class="filter-ctx" value="{v}" checked> '
                f'{_esc(lbl)}</label>'
                for v, lbl in ctx_items
            )
            sidebar_html = (
                f'<div class="sidebar">'
                + '<h4>Filters</h4>'
                + _cb_group("LLMs",                  "filter-model", self._sidebar_models,
                            default={"llama3.1:8b", "qwen2.5:7b"}, top2=True)
                + _cb_group("Thinking pages asked", "filter-cond",  self._sidebar_conds,
                            label_fn=lambda c: {"none":"0","scenario_1p":"1",
                                                "scenario_2p":"2","scenario_4p":"4"}.get(c, c),
                            default={"none"}, none_is_solo=True)
                + f'<div class="sidebar-section">'
                  f'<div class="sidebar-title"><span>Context length</span>'
                  f'<button class="sidebar-btn btn-all"  data-group="filter-ctx">all</button>'
                  f'<button class="sidebar-btn btn-none" data-group="filter-ctx">none</button>'
                  f'<button class="sidebar-btn btn-undo" data-group="filter-ctx">undo</button>'
                  f'<button class="sidebar-btn btn-ctx-max" data-group="filter-ctx">only max</button>'
                  f'</div>'
                  f'{ctx_checks}'
                  f'</div>'
                + '</div>'
            )

        js = """
// ── Table column sorting ──────────────────────────────────────────────────────
document.querySelectorAll('table:not(.no-sort)').forEach(table => {
    const ths = Array.from(table.querySelectorAll('th'));
    ths.forEach((th, col) => {
        th.addEventListener('click', () => {
            const tbody = table.querySelector('tbody');
            if (!tbody) return;
            const rows = Array.from(tbody.querySelectorAll('tr'));
            const asc = !th.classList.contains('sorted-asc');
            ths.forEach(h => h.classList.remove('sorted-asc', 'sorted-desc'));
            th.classList.add(asc ? 'sorted-asc' : 'sorted-desc');
            rows.sort((a, b) => {
                const av = a.cells[col]?.textContent.trim() ?? '';
                const bv = b.cells[col]?.textContent.trim() ?? '';
                const an = parseFloat(av.replace(/[+,]/g, ''));
                const bn = parseFloat(bv.replace(/[+,]/g, ''));
                const numeric = !isNaN(an) && !isNaN(bn);
                const cmp = numeric ? an - bn : av.localeCompare(bv, undefined, {numeric: true});
                return asc ? cmp : -cmp;
            });
            rows.forEach(r => tbody.appendChild(r));
        });
    });
});

// ── Checkbox group helpers (undo/redo / top2) ─────────────────────────────────
var _undoState = {};

function _cbSnapshot(cls) {
    return [...document.querySelectorAll('.'+cls)].map(cb => [cb.value, cb.checked]);
}
function _cbStatesEqual(a, b) {
    if (!a || !b || a.length !== b.length) return false;
    return a.every(function(pair, i){ return pair[0]===b[i][0] && pair[1]===b[i][1]; });
}
// Call AFTER making checkbox changes, passing the snapshot taken before.
// Saves undo state and resets button label only when something actually changed.
function cbMaybeSaveUndo(cls, before) {
    var after = _cbSnapshot(cls);
    if (!_cbStatesEqual(before, after)) {
        _undoState[cls] = before;
        document.querySelectorAll('.btn-undo[data-group="'+cls+'"]').forEach(function(btn){
            btn.textContent = 'undo';
        });
    }
}
function cbAll(cls, callback) {
    var before = _cbSnapshot(cls);
    document.querySelectorAll('.'+cls).forEach(function(cb){ cb.checked = true; });
    cbMaybeSaveUndo(cls, before);
    if (callback) callback();
}
function cbNone(cls, callback) {
    var before = _cbSnapshot(cls);
    document.querySelectorAll('.'+cls).forEach(function(cb){ cb.checked = false; });
    cbMaybeSaveUndo(cls, before);
    if (callback) callback();
}
// btn (optional): the undo button element itself, for inline-onclick callers in Section 3.
function cbUndo(cls, callback, btn) {
    var saved = _undoState[cls];
    if (!saved) return;
    var current = _cbSnapshot(cls);
    saved.forEach(function(pair) {
        var el = document.querySelector('.'+cls+'[value="'+pair[0]+'"]');
        if (el) el.checked = pair[1];
    });
    _undoState[cls] = current;   // current becomes the new redo state
    // Toggle label: undo↔redo
    var toggle = function(b){ b.textContent = b.textContent === 'undo' ? 'redo' : 'undo'; };
    if (btn) { toggle(btn); }
    else { document.querySelectorAll('.btn-undo[data-group="'+cls+'"]').forEach(toggle); }
    if (callback) callback();
}
function cbTop2(cls, callback) {
    var before = _cbSnapshot(cls);
    var items = [...document.querySelectorAll('.'+cls)];
    var ranked = items.map(function(cb) {
        var m = cb.value;
        var hls = ((window.S4_BPW||{})[m]||{})['none']||{};
        hls = hls['3'] || {};
        var vals = Object.values(hls);
        return [m, vals.length ? vals.reduce(function(a,b){return a+b;},0)/vals.length : 1e9];
    });
    ranked.sort(function(a,b){return a[1]-b[1];});
    var top2 = new Set(ranked.slice(0,2).map(function(x){return x[0];}));
    items.forEach(function(cb){cb.checked = top2.has(cb.value);});
    cbMaybeSaveUndo(cls, before);
    if (callback) callback();
}

// ── Token-table footer rows (CoV + ΔP), recomputed after every filter change) ─
function _tokenTableWordBitsPerLLM(tbl) {
    // Returns { llms: [m1,m2,...], bitsPerLLM: {model: [[col0bits],[col1bits],...]} }
    var visibleRows = [...tbl.querySelectorAll('tbody tr')].filter(function(tr) {
        return tr.style.display !== 'none';
    });
    var llms = [...new Set(visibleRows.map(function(tr){ return tr.dataset.model; }))];
    var tfootCells = [...(tbl.querySelector('tfoot tr') || {querySelectorAll:()=>[]}).querySelectorAll('td')];
    var nWordCols = Math.max(0, tfootCells.length - 1);
    var bitsPerLLM = {};
    llms.forEach(function(m) {
        bitsPerLLM[m] = Array.from({length: nWordCols}, function(){ return []; });
    });
    visibleRows.forEach(function(tr) {
        var m = tr.dataset.model;
        if (!bitsPerLLM[m]) return;
        for (var wi = 0; wi < nWordCols; wi++) {
            var td = tr.cells[wi + 4];
            if (!td) continue;
            var el = td.querySelector('.cell-bits');
            if (!el) continue;
            var v = parseFloat(el.textContent);   // "17.3b" → 17.3
            if (!isNaN(v)) bitsPerLLM[m][wi].push(v);
        }
    });
    return {llms: llms, bitsPerLLM: bitsPerLLM, nWordCols: nWordCols, visibleRows: visibleRows};
}

function updateTokenTableCoV() {
    document.querySelectorAll('.token-table').forEach(function(tbl) {
        var info = _tokenTableWordBitsPerLLM(tbl);
        var tfootRow = tbl.querySelector('tfoot tr');
        if (!tfootRow) return;
        var tfootCells = [...tfootRow.querySelectorAll('td')];
        for (var wi = 0; wi < info.nWordCols; wi++) {
            var cell = tfootCells[wi + 1];
            var bits = [];
            info.visibleRows.forEach(function(tr) {
                var td = tr.cells[wi + 4];
                if (!td) return;
                var el = td.querySelector('.cell-bits');
                if (!el) return;
                var v = parseFloat(el.textContent);
                if (!isNaN(v)) bits.push(v);
            });
            if (bits.length < 2) {
                cell.textContent = '—';
                cell.style.background = '';
                cell.style.color = '#aaa';
            } else {
                var mean = bits.reduce(function(a,b){return a+b;},0) / bits.length;
                var vari = bits.reduce(function(a,b){return a+(b-mean)*(b-mean);},0) / bits.length;
                var cov  = mean > 0 ? Math.sqrt(vari) / mean : 0;
                var t    = Math.min(cov, 1.0);
                var gb   = Math.round(255 * (1 - t));
                cell.style.background = 'rgb(255,' + gb + ',' + gb + ')';
                cell.style.color = '#000';
                cell.textContent = cov.toFixed(2);
            }
        }
    });
}

function updateTokenTableDeltaP() {
    document.querySelectorAll('.token-table').forEach(function(tbl) {
        var dpRow = tbl.querySelector('.delta-p-row');
        if (!dpRow) return;
        var info = _tokenTableWordBitsPerLLM(tbl);
        if (info.llms.length !== 2) { dpRow.style.display = 'none'; return; }
        dpRow.style.display = '';
        var dpCells = [...dpRow.querySelectorAll('td')];
        var m1 = info.llms[0], m2 = info.llms[1];
        for (var wi = 0; wi < info.nWordCols; wi++) {
            var cell = dpCells[wi + 1];
            var b1 = info.bitsPerLLM[m1][wi], b2 = info.bitsPerLLM[m2][wi];
            if (!b1.length || !b2.length) {
                cell.textContent = '—'; cell.style.background = ''; cell.style.color = 'red'; continue;
            }
            var avg1 = b1.reduce(function(a,b){return a+b;},0) / b1.length;
            var avg2 = b2.reduce(function(a,b){return a+b;},0) / b2.length;
            var dp   = Math.pow(2, -avg1) - Math.pow(2, -avg2);
            var t    = Math.min(Math.abs(dp) / 0.3, 1.0);
            var lum  = Math.round(255 * (1 - t));
            cell.style.background = 'rgb(' + lum + ',' + lum + ',' + lum + ')';
            cell.style.color      = 'orange';
            cell.style.fontSize   = '.72em';
            cell.style.textAlign  = 'center';
            cell.textContent      = (dp >= 0 ? '+' : '') + dp.toFixed(3);
        }
    });
}

// ── Sidebar filtering ─────────────────────────────────────────────────────────
(function () {
    function applyFilters() {
        const activeModels = new Set([...document.querySelectorAll('.filter-model:checked')].map(e => e.value));
        const activeConds  = new Set([...document.querySelectorAll('.filter-cond:checked')].map(e => e.value));
        const activeCtx    = new Set([...document.querySelectorAll('.filter-ctx:checked')].map(e => e.value));

        // ── Sections 1–5: regular table rows ──────────────────────────────────

        // Rows tagged with only data-model
        document.querySelectorAll('table:not(.token-table) tbody tr[data-model]:not([data-condition])').forEach(tr => {
            tr.style.display = activeModels.has(tr.dataset.model) ? '' : 'none';
        });

        // Rows tagged with only data-condition
        document.querySelectorAll('table:not(.token-table) tbody tr[data-condition]:not([data-model])').forEach(tr => {
            tr.style.display = activeConds.has(tr.dataset.condition) ? '' : 'none';
        });

        // Rows tagged with both (Section 3)
        document.querySelectorAll('table:not(.token-table) tbody tr[data-model][data-condition]').forEach(tr => {
            tr.style.display = (activeModels.has(tr.dataset.model) && activeConds.has(tr.dataset.condition)) ? '' : 'none';
        });

        // Whole blocks (h3 + table) keyed to a model (Sections 4, 5)
        document.querySelectorAll('.model-block[data-model]').forEach(div => {
            div.style.display = activeModels.has(div.dataset.model) ? '' : 'none';
        });

        // ── Section 6: token tables ────────────────────────────────────────────

        // Show/hide rows by (model, condition, ctx)
        document.querySelectorAll('.token-table tbody tr[data-model]').forEach(tr => {
            tr.style.display = (activeModels.has(tr.dataset.model) &&
                                 activeConds.has(tr.dataset.condition) &&
                                 activeCtx.has(tr.dataset.context)) ? '' : 'none';
        });

        // Hide hl-group when all its token-table rows are hidden
        document.querySelectorAll('.hl-group').forEach(group => {
            const anyVisible = [...group.querySelectorAll('.token-table tbody tr')]
                .some(tr => tr.style.display !== 'none');
            group.style.display = anyVisible ? '' : 'none';
        });

        // ── Headline ranking table: show/hide model columns ───────────────────
        document.querySelectorAll('#hl-rank-table th[data-model], #hl-rank-table td[data-model]').forEach(cell => {
            cell.style.display = activeModels.has(cell.dataset.model) ? '' : 'none';
        });

        updateCorrTable();
        updateTokenTableCoV();
        updateTokenTableDeltaP();
    }

    function updateCorrTable() {
        if (typeof S4_BPW === 'undefined') return;
        var activeModels = [...document.querySelectorAll('.filter-model:checked')].map(e => e.value);
        var activeConds  = [...document.querySelectorAll('.filter-cond:checked')].map(e => e.value);
        var activeCtx    = [...document.querySelectorAll('.filter-ctx:checked')].map(e => e.value);
        if (!activeModels.length) return;

        function hlMeans(model) {
            var hlMap = {};
            activeConds.forEach(function(cond) {
                activeCtx.forEach(function(ctx) {
                    var hlData = ((S4_BPW[model] || {})[cond] || {})[String(ctx)] || {};
                    Object.keys(hlData).forEach(function(hl) {
                        if (!hlMap[hl]) hlMap[hl] = [];
                        hlMap[hl].push(hlData[hl]);
                    });
                });
            });
            var result = {};
            Object.keys(hlMap).forEach(function(hl) {
                var arr = hlMap[hl];
                result[hl] = arr.reduce(function(a,b){return a+b;},0) / arr.length;
            });
            return result;
        }

        function pearsonR(xs, ys) {
            var n = xs.length;
            if (n < 2) return NaN;
            var mx = xs.reduce(function(a,b){return a+b;},0)/n;
            var my = ys.reduce(function(a,b){return a+b;},0)/n;
            var num=0, dx2=0, dy2=0;
            for (var i=0; i<n; i++) {
                var dx=xs[i]-mx, dy=ys[i]-my;
                num+=dx*dy; dx2+=dx*dx; dy2+=dy*dy;
            }
            var den = Math.sqrt(dx2*dy2);
            return den ? num/den : 0;
        }

        function corrColor(r) {
            var t = Math.max(-1, Math.min(1, isNaN(r) ? 0 : r));
            var ri, gi, bi;
            if (t >= 0) { ri=255; gi=Math.round(255*(1-t)); bi=Math.round(255*(1-t)); }
            else { var t2=-t; ri=Math.round(255*(1-t2)); gi=Math.round(255*(1-t2)); bi=255; }
            return 'rgb('+ri+','+gi+','+bi+')';
        }

        function shortName(m) { return m.replace('deepseek-r1:', 'ds-r1:'); }

        var means = {};
        activeModels.forEach(function(m) { means[m] = hlMeans(m); });

        var thead = '<tr><th></th>' + activeModels.map(function(m){ return '<th>'+shortName(m)+'</th>'; }).join('') + '</tr>';
        var tbody = activeModels.map(function(m1) {
            var cells = '<td><strong>'+shortName(m1)+'</strong></td>';
            activeModels.forEach(function(m2) {
                var hl1 = means[m1], hl2 = means[m2];
                var shared = Object.keys(hl1).filter(function(h){ return h in hl2; });
                var r = (m1 === m2) ? 1.0 : (!shared.length ? NaN :
                    pearsonR(shared.map(function(h){return hl1[h];}),
                             shared.map(function(h){return hl2[h];})));
                var txt = isNaN(r) ? 'n/a' : r.toFixed(3);
                cells += '<td style="background:'+corrColor(r)+';text-align:center">'+txt+'</td>';
            });
            return '<tr>'+cells+'</tr>';
        }).join('');

        var tbl = document.getElementById('s4-corr-table');
        if (tbl) {
            tbl.querySelector('thead').innerHTML = thead;
            tbl.querySelector('tbody').innerHTML = tbody;
        }
    }

    document.querySelectorAll('.filter-model, .filter-cond, .filter-ctx').forEach(cb => {
        cb.addEventListener('change', applyFilters);
    });

    document.querySelectorAll('.btn-all').forEach(btn => {
        btn.addEventListener('click', function () { cbAll(this.dataset.group, applyFilters); });
    });
    document.querySelectorAll('.btn-none').forEach(btn => {
        btn.addEventListener('click', function () { cbNone(this.dataset.group, applyFilters); });
    });
    document.querySelectorAll('.btn-solo-none').forEach(btn => {
        btn.addEventListener('click', function () {
            var cls = this.dataset.group;
            var before = _cbSnapshot(cls);
            document.querySelectorAll('.' + cls).forEach(function(cb) {
                cb.checked = (cb.value === 'none');
            });
            cbMaybeSaveUndo(cls, before);
            applyFilters();
        });
    });
    document.querySelectorAll('.btn-undo').forEach(btn => {
        btn.addEventListener('click', function () { cbUndo(this.dataset.group, applyFilters, this); });
    });
    document.querySelectorAll('.btn-ctx-max').forEach(btn => {
        btn.addEventListener('click', function () {
            var cls = this.dataset.group;
            var before = _cbSnapshot(cls);
            var items = [...document.querySelectorAll('.' + cls)];
            var maxVal = Math.max(...items.map(cb => parseFloat(cb.value)));
            items.forEach(function(cb) { cb.checked = (parseFloat(cb.value) === maxVal); });
            cbMaybeSaveUndo(cls, before);
            applyFilters();
        });
    });
    document.querySelectorAll('.btn-top2').forEach(btn => {
        btn.addEventListener('click', function () { cbTop2(this.dataset.group, applyFilters); });
    });

    applyFilters();

    // ── Model row reordering (used by drag-drop) ──────────────────────────────
    function reorderByModel() {
        const order = [...document.querySelectorAll('.filter-model')].map(cb => cb.value);
        document.querySelectorAll('tbody').forEach(tbody => {
            const rows = [...tbody.querySelectorAll('tr[data-model]')];
            if (!rows.length) return;
            rows.sort((a, b) => {
                const ai = order.indexOf(a.dataset.model);
                const bi = order.indexOf(b.dataset.model);
                return (ai < 0 ? 999 : ai) - (bi < 0 ? 999 : bi);
            });
            rows.forEach(r => tbody.appendChild(r));
        });
    }

    // ── Drag-and-drop reordering for model labels in sidebar ──────────────────
    const clearDragIndicators = () =>
        document.querySelectorAll('.drag-before, .drag-after')
                .forEach(el => el.classList.remove('drag-before', 'drag-after'));

    let dragSrc = null;
    document.querySelectorAll('.filter-model').forEach(cb => {
        const label = cb.closest('label');
        if (!label) return;
        label.classList.add('draggable');
        label.setAttribute('draggable', 'true');
        label.addEventListener('dragstart', e => {
            dragSrc = label;
            e.dataTransfer.effectAllowed = 'move';
        });
        label.addEventListener('dragover', e => {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
            if (label === dragSrc) return;
            clearDragIndicators();
            const rect = label.getBoundingClientRect();
            label.classList.add(e.clientY < rect.top + rect.height / 2 ? 'drag-before' : 'drag-after');
        });
        label.addEventListener('dragleave', () => label.classList.remove('drag-before', 'drag-after'));
        label.addEventListener('drop', e => {
            e.preventDefault();
            if (!dragSrc || dragSrc === label) { clearDragIndicators(); return; }
            const insertBefore = label.classList.contains('drag-before');
            clearDragIndicators();
            label.parentNode.insertBefore(dragSrc, insertBefore ? label : label.nextSibling);
            reorderByModel();
        });
        label.addEventListener('dragend', () => { clearDragIndicators(); dragSrc = null; });
    });
})();

// ── Section 6 token-table column sort ────────────────────────────────────────
// Cols 0=LLM (text), 1=ctx (num), 2=condition (text), 3=bpw (num), ≥4=word bits
function attachTokenTableSort(table) {
    const ths = [...table.querySelectorAll('thead th')];
    ths.forEach((th, col) => {
        th.style.cursor = 'pointer';
        th.addEventListener('click', () => {
            const tbody = table.querySelector('tbody');
            if (!tbody) return;
            const rows = [...tbody.querySelectorAll('tr')];
            const asc = !th.classList.contains('sorted-asc');
            ths.forEach(h => h.classList.remove('sorted-asc', 'sorted-desc'));
            th.classList.add(asc ? 'sorted-asc' : 'sorted-desc');
            rows.sort((a, b) => {
                if (col === 0 || col === 2) {
                    // LLM or condition: text sort
                    const av = a.cells[col]?.textContent.trim() || '';
                    const bv = b.cells[col]?.textContent.trim() || '';
                    return asc ? av.localeCompare(bv) : bv.localeCompare(av);
                }
                let av, bv;
                if (col === 1) {
                    av = parseFloat(a.cells[1]?.textContent) || 0;
                    bv = parseFloat(b.cells[1]?.textContent) || 0;
                } else if (col === 3) {
                    av = parseFloat(a.cells[3]?.dataset.bpw) || 0;
                    bv = parseFloat(b.cells[3]?.dataset.bpw) || 0;
                } else {
                    const getBits = row => {
                        const d = row.cells[col]?.querySelector('.cell-bits');
                        return d ? parseFloat(d.textContent) || 0 : 0;
                    };
                    av = getBits(a); bv = getBits(b);
                }
                return asc ? av - bv : bv - av;
            });
            rows.forEach(r => tbody.appendChild(r));
        });
    });
}
document.querySelectorAll('.token-table').forEach(attachTokenTableSort);

// ── Tab switching ─────────────────────────────────────────────────────────────
(function () {
    const btns = document.querySelectorAll('.tab-btn');
    function activate(tabId) {
        btns.forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
        document.querySelectorAll('.tab-section').forEach(s => {
            s.style.display = s.id === tabId ? '' : 'none';
        });
        const pane = document.querySelector('.content-with-sidebar');
        if (pane) pane.scrollTop = 0;
    }
    btns.forEach(btn => {
        btn.addEventListener('click', function () {
            location.hash = this.dataset.tab;
            activate(this.dataset.tab);
        });
    });
    // Restore tab from URL hash on load
    const initial = location.hash.slice(1);
    if (initial && document.getElementById(initial)) activate(initial);
})();
"""
        tab_bar_html = (
            '<div class="tab-bar">'
            '<button class="tab-btn active" data-tab="tab-s1">Dataset Overview</button>'
            '<button class="tab-btn" data-tab="tab-s2">Context and Thinking</button>'
            '<button class="tab-btn" data-tab="tab-s3">Model Comparison</button>'
            '<button class="tab-btn" data-tab="tab-s4">Word &amp; Token Level</button>'
            '</div>'
        )
        content_cls = "content content-with-sidebar" if has_sidebar else "content"
        body = "\n".join(self._buf)
        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Logprob Analysis</title>
<style>{css}</style>
</head>
<body>
{sidebar_html}
<div class="{content_cls}">
{tab_bar_html}
{body}
</div>
<script>{js}</script>
</body>
</html>"""
        path.write_text(html_doc, encoding="utf-8")
        print(f"\nHTML written to {path}")


# ── Terminal helpers ───────────────────────────────────────────────────────────

def sep(char="=", width=70):
    print(char * width)


def table(header: list[str], rows: list[list[str]]) -> None:
    cols   = list(zip(header, *rows)) if rows else [[h] for h in header]
    widths = [max(len(str(c)) for c in col) for col in cols]
    bar    = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt    = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(bar)
    print(fmt.format(*header))
    print(bar)
    for row in rows:
        print(fmt.format(*[str(x) for x in row]))
    print(bar)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


# ── Data loading ───────────────────────────────────────────────────────────────

def load() -> list[dict]:
    rows = list(csv.DictReader(DATA.open(encoding="utf-8")))
    for r in rows:
        r["bits_per_token"]    = float(r["bits_per_token"])
        r["bits"]              = float(r["bits"])
        r["context_days"]      = int(r["context_days"])
        r["thinking_num_words"]  = 0
        r["thinking_num_tokens"] = 0

    # Compatibility: old CSVs have 'condition_name' instead of 'thinking_pages_asked'
    for r in rows:
        if "condition_name" in r and "thinking_pages_asked" not in r:
            r["thinking_pages_asked"] = r.pop("condition_name")

    # Augment with thinking counts from DB (CSV predates these columns)
    db_path = DATA.parent / "logprob_results.db"
    if db_path.exists():
        import sqlite3
        con = sqlite3.connect(db_path)
        # Migrate DB column name if needed
        existing = {row[1] for row in con.execute("PRAGMA table_info(scores)")}
        if "condition_name" in existing and "thinking_pages_asked" not in existing:
            con.execute("ALTER TABLE scores RENAME COLUMN condition_name TO thinking_pages_asked")
            con.commit()
        # Per (thinking_pages_asked, context_days) these are constants — take max to get the value
        db_rows = con.execute(
            "SELECT thinking_pages_asked, context_days, MAX(thinking_num_words), MAX(thinking_num_tokens) "
            "FROM scores GROUP BY thinking_pages_asked, context_days"
        ).fetchall()
        con.close()
        lookup = {(cond, ctx): (wa, ta) for cond, ctx, wa, ta in db_rows}
        for r in rows:
            key = (r["thinking_pages_asked"], r["context_days"])
            if key in lookup:
                wa, ta = lookup[key]
                r["thinking_num_words"]  = wa or 0
                r["thinking_num_tokens"] = ta or 0
    return rows


# ── Section 1 ─────────────────────────────────────────────────────────────────

def section1(rows: list[dict], html: Html) -> None:
    sep()
    print("SECTION 1 — DATASET OVERVIEW")
    sep()
    html.h2("Dataset Overview", sid="s1")

    models    = sorted(set(r["model"] for r in rows))
    headlines = sorted(set(r["headline"] for r in rows))
    ctx_days  = sorted(set(r["context_days"] for r in rows))

    print(f"Total rows       : {len(rows)}")
    print(f"Unique headlines : {len(headlines)}")
    print(f"Target date      : {rows[0]['target_date']}")
    print(f"Context days     : {ctx_days}")
    print()

    html.p(f"Total rows: {len(rows)} | Unique headlines: {len(headlines)} "
           f"| Target date: {rows[0]['target_date']} | Context days: {ctx_days}")

    tbl = []
    for m in models:
        mrows = [r for r in rows if r["model"] == m]
        conds = sorted(set(r["thinking_pages_asked"] for r in mrows))
        print(f"  {m}")
        print(f"    conditions : {conds}")
        print(f"    rows       : {len(mrows)}")
        tbl.append([m, str(len(mrows)), ", ".join(conds)])
    print()
    html.table(["model", "rows", "conditions"], tbl,
               row_attrs=[{"data-model": m} for m in models])


# ── Section 2 ─────────────────────────────────────────────────────────────────

def section2(rows: list[dict], ref_model: str, html: Html) -> None:
    sep()
    print(f"SECTION 2 — CONDITION COMPARISON  ({ref_model}, all context days pooled)")
    sep()
    html.h2(f"Condition Comparison ({ref_model}, all context days pooled)", sid="s2")

    tl            = [r for r in rows if r["model"] == ref_model]
    baseline_mean = statistics.mean(r["bits_per_token"] for r in tl if r["thinking_pages_asked"] == "none")

    tbl = []
    for cond in COND_ORDER:
        vals = [r["bits_per_token"] for r in tl if r["thinking_pages_asked"] == cond]
        if not vals:
            continue
        m   = statistics.mean(vals)
        med = statistics.median(vals)
        delta = m - baseline_mean
        tbl.append([cond, str(len(vals)), f"{m:.3f}", f"{med:.3f}", f"{delta:+.3f}"])

    table(["thinking_pages_asked", "N", "mean bpw", "median bpw", "Δ vs none"], tbl)
    html.table(["thinking_pages_asked", "N", "mean bpw", "median bpw", "Δ vs none"], tbl,
               row_attrs=[{"data-condition": row[0]} for row in tbl])
    print()
    best = min(tbl, key=lambda r: float(r[2]))
    msg  = f"Lowest mean bpw: condition='{best[0]}' at {best[2]} bpw  (Δ={best[4]})"
    print(f"  {msg}")
    html.p(msg)
    print()


# ── Section 3 ─────────────────────────────────────────────────────────────────

def section3(rows: list[dict], html: Html, models: list[str] | None = None) -> None:
    sep()
    print("SECTION 3 — CONTEXT AND THINKING  (mean bpw by model / condition / ctx_days)")
    sep()
    html.h2("Context and Thinking (mean bpw by model / condition / ctx_days)", sid="s3")

    groups: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["model"], r["thinking_pages_asked"])][r["context_days"]].append(r["bits_per_token"])

    ctx_list   = sorted({r["context_days"] for r in rows})
    min_ctx, max_ctx = ctx_list[0], ctx_list[-1]
    header     = ["model", "thinking_pages_asked"] + [f"ctx={c}" for c in ctx_list] + [f"Δ ({max_ctx}-{min_ctx})"]
    tbl        = []
    best_delta = None
    best_key   = None

    for (model, cond) in sorted(groups.keys()):
        by_ctx = groups[(model, cond)]
        means  = [statistics.mean(by_ctx[c]) if by_ctx[c] else float("nan") for c in ctx_list]
        delta  = means[-1] - means[0] if not any(math.isnan(m) for m in means) else float("nan")
        row    = [model, cond] + [f"{m:.3f}" for m in means] + [f"{delta:+.3f}"]
        tbl.append(row)
        if not math.isnan(delta) and (best_delta is None or delta < best_delta):
            best_delta = delta
            best_key   = (model, cond)

    table(header, tbl)
    print()

    # ── Interactive scatter: all conditions, "none" at wa=0 ───────────────────
    scatter_pts = []
    for (model, cond) in sorted(groups.keys()):
        for c in ctx_list:
            vals = groups[(model, cond)][c]
            if not vals:
                continue
            sample = next((r for r in rows
                           if r["model"] == model and r["thinking_pages_asked"] == cond
                           and r["context_days"] == c), None)
            wa = sample["thinking_num_words"] if sample else 0
            ta = sample["thinking_num_tokens"] if sample else 0
            import re as _re
            _pm = _re.search(r'_(\d+)p$', cond)
            pages = int(_pm.group(1)) if _pm else 0
            scatter_pts.append((wa, ta, pages, statistics.mean(vals), c, cond, model))

    if scatter_pts:
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        ctx_colors   = {c: palette[i % len(palette)] for i, c in enumerate(ctx_list)}
        def _model_perf(m):
            pts = [p[3] for p in scatter_pts if p[6] == m and p[5] == "none" and p[4] == 3]
            return statistics.mean(pts) if pts else statistics.mean(p[3] for p in scatter_pts if p[6] == m)
        all_models_s = sorted(set(p[6] for p in scatter_pts), key=_model_perf)
        all_conds_s  = sorted(set(p[5] for p in scatter_pts))
        all_ctx_s    = sorted(set(p[4] for p in scatter_pts))
        model_colors = {m: palette[i % len(palette)] for i, m in enumerate(all_models_s)}
        cond_colors  = {c: palette[i % len(palette)] for i, c in enumerate(all_conds_s)}
        _shapes = ["circle", "square", "triangle", "diamond", "cross"]
        shape_by_model = {m: _shapes[i % len(_shapes)] for i, m in enumerate(all_models_s)}
        shape_by_cond  = {c: _shapes[i % len(_shapes)] for i, c in enumerate(all_conds_s)}
        shape_by_ctx   = {str(c): _shapes[i % len(_shapes)] for i, c in enumerate(all_ctx_s)}

        W, H = 400, 300
        PAD_L, PAD_R, PAD_T, PAD_B = 60, 20, 20, 50
        xs = [p[0] for p in scatter_pts]  # thinking words (default X)
        ys = [p[3] for p in scatter_pts]
        # X: always start at 0; round max up to a nice number
        xmin = 0.0
        raw_xmax = max(xs) * 1.10
        _mag = 10 ** math.floor(math.log10(max(raw_xmax, 1)))
        xmax = float(math.ceil(raw_xmax / _mag) * _mag)
        # Y: symmetric padding
        ymin, ymax = min(ys), max(ys)
        ypad = max((ymax - ymin) * 0.1, 0.01)
        ymin -= ypad; ymax += ypad

        pw = W - PAD_L - PAD_R
        ph = H - PAD_T - PAD_B

        def _sx(v):
            return PAD_L + (v - xmin) / (xmax - xmin) * pw

        def _sy(v):
            return H - PAD_B - (v - ymin) / (ymax - ymin) * ph

        # Circles: data-wa / data-bpw / data-model stored for JS; no point labels
        circles = ""
        r = 6  # marker radius
        for (wa, ta, pages, bpw, ctx, cond, model) in scatter_pts:
            color = ctx_colors.get(ctx, "#888")
            cx_ = _sx(wa); cy_ = _sy(bpw)
            # Initial shape = circle path; JS updates d when shape-by changes
            circ_d = (f"M {cx_:.1f},{cy_:.1f} "
                      f"m -{r},0 a {r},{r} 0 1,0 {2*r},0 a {r},{r} 0 1,0 -{2*r},0")
            circles += (
                f'<path d="{circ_d}" fill="{color}" '
                f'stroke="#fff" stroke-width="1" opacity="0.85" '
                f'data-cond="{cond}" data-ctx="{ctx}" data-model="{model}" '
                f'data-wa="{wa}" data-ta="{ta}" data-pages="{pages}" data-bpw="{bpw:.6f}" '
                f'data-cx="{cx_:.1f}" data-cy="{cy_:.1f}">'
                f'<title>LLM: {model}\ncondition: {cond}\nctx: {ctx}\nbpw: {bpw:.3f}</title>'
                f'</path>'
            )

        # Initial tick marks (in a named group so JS can replace them)
        ticks = ""
        for i in range(5):
            xv = xmin + i * (xmax - xmin) / 4
            yv = ymin + i * (ymax - ymin) / 4
            ticks += (
                f'<line x1="{_sx(xv):.1f}" y1="{H-PAD_B}" '
                f'x2="{_sx(xv):.1f}" y2="{H-PAD_B+4}" stroke="#999"/>'
                f'<text x="{_sx(xv):.1f}" y="{H-PAD_B+16}" text-anchor="middle" '
                f'font-size="10">{int(xv)}</text>'
                f'<line x1="{PAD_L-4}" y1="{_sy(yv):.1f}" '
                f'x2="{PAD_L}" y2="{_sy(yv):.1f}" stroke="#999"/>'
                f'<text x="{PAD_L-6}" y="{_sy(yv)+4:.1f}" text-anchor="end" '
                f'font-size="10">{yv:.2f}</text>'
            )

        mid_x = f"{(PAD_L + W - PAD_R) / 2:.0f}"
        mid_y = f"{(PAD_T + H - PAD_B) / 2:.0f}"
        svg = (
            f'<svg id="s3-scatter" xmlns="http://www.w3.org/2000/svg" '
            f'width="{W}" height="{H}" '
            f'data-xmin="{xmin:.4f}" data-xmax="{xmax:.4f}" '
            f'data-ymin="{ymin:.4f}" data-ymax="{ymax:.4f}" '
            f'data-padl="{PAD_L}" data-padr="{PAD_R}" '
            f'data-padt="{PAD_T}" data-padb="{PAD_B}" '
            f'style="border:1px solid #ddd;background:#fff;flex-shrink:0">'
            f'<g id="s3-axes">'
            f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{H-PAD_B}" stroke="#333"/>'
            f'<line x1="{PAD_L}" y1="{H-PAD_B}" x2="{W-PAD_R}" y2="{H-PAD_B}" stroke="#333"/>'
            f'</g>'
            f'<g id="s3-ticks">{ticks}</g>'
            f'<g id="s3-lines"></g>'
            f'<g id="s3-circles">{circles}</g>'
            f'<g id="s3-axis-labels">'
            f'<text id="s3-xlabel" x="{mid_x}" y="{H-5}" text-anchor="middle" font-size="11">'
            f'thinking words</text>'
            f'<text x="12" y="{mid_y}" text-anchor="middle" font-size="11" '
            f'transform="rotate(-90,12,{mid_y})">mean bpw</text>'
            f'</g>'
            f'</svg>'
        )

        # Color swatch: visible only when its dimension is the active color-by
        def _sw(color, dim):
            vis = "inline-block" if dim == "ctx" else "none"
            return (f'<span class="s3-swatch" data-for="{dim}" style="display:{vis};'
                    f'width:10px;height:10px;background:{color};'
                    f'border-radius:50%;vertical-align:middle;margin-right:3px"></span>')

        # Shape swatch: visible only when its dimension is the active shape-by
        _shape_symbols = {"circle": "●", "square": "■", "triangle": "▲", "diamond": "◆", "cross": "✚"}
        def _shape_sw(shape_name, dim):
            sym = _shape_symbols.get(shape_name, "●")
            return (f'<span class="s3-shape-swatch" data-shape-for="{dim}" '
                    f'style="display:none;vertical-align:middle;margin-right:2px;font-size:11px">'
                    f'{sym}</span>')

        # Filter panel checkboxes
        _default_models = {"llama3.1:8b", "qwen2.5:7b"}
        model_cbs = "".join(
            f'<label style="display:block;margin:3px 0;cursor:pointer">'
            f'{_sw(model_colors[m], "model")}'
            f'{_shape_sw(shape_by_model[m], "model")}'
            f'<input type="checkbox" class="s3-model-cb" value="{m}" '
            f'{"checked " if m in _default_models else ""}'
            f'onchange="updateScatterS3()"> {m}</label>'
            for m in all_models_s
        )
        cond_cbs = "".join(
            f'<label style="display:block;margin:3px 0;cursor:pointer">'
            f'{_sw(cond_colors[cond], "cond")}'
            f'{_shape_sw(shape_by_cond[cond], "cond")}'
            f'<input type="checkbox" class="s3-cond-cb" value="{cond}" checked '
            f'onchange="updateScatterS3()"> {cond}</label>'
            for cond in all_conds_s
        )
        ctx_cbs = "".join(
            f'<label style="display:block;margin:3px 0;cursor:pointer">'
            f'{_sw(ctx_colors[c], "ctx")}'
            f'{_shape_sw(shape_by_ctx[str(c)], "ctx")}'
            f'<input type="checkbox" class="s3-ctx-cb" value="{c}" checked '
            f'onchange="updateScatterS3()"> ctx={c}</label>'
            for c in all_ctx_s
        )

        lines_cb = (
            '<label style="display:block;margin:3px 0;cursor:pointer">'
            '<input type="checkbox" id="s3-lines-cb" checked onchange="updateScatterS3()"> '
            'Connect lines</label>'
        )
        colorby_dd = (
            '<label style="display:block;margin:4px 0 2px">'
            'Color by: <select id="s3-colorby" onchange="updateCircleColors()">'
            '<option value="model" selected>LLM</option>'
            '<option value="ctx">ctx_days</option>'
            '<option value="cond">thinking_pages_asked</option>'
            '<option value="none">none</option>'
            '</select></label>'
            '<label style="display:block;margin:4px 0 2px">'
            'Shape by: <select id="s3-shapeby" onchange="updateShapesS3()">'
            '<option value="none" selected>none</option>'
            '<option value="model">LLM</option>'
            '<option value="cond">thinking_pages_asked</option>'
            '<option value="ctx">ctx_days</option>'
            '</select></label>'
            '<label style="display:block;margin:4px 0 2px">'
            'X axis: <select id="s3-xaxis" onchange="updateXAxisS3()">'
            '<option value="wa" selected>thinking words</option>'
            '<option value="ta">thinking tokens</option>'
            '<option value="pages">pages requested</option>'
            '</select></label>'
        )

        _btn = (
            'style="font-size:10px;padding:1px 5px;margin-left:3px;'
            'cursor:pointer;border:1px solid #ccc;border-radius:3px;background:#fff"'
        )
        def _all_none(cls):
            is_model = 's3-model' in cls
            top2_btn = (f'<button {_btn} onclick="cbTop2(\'{cls}\',updateScatterS3)">Top2</button>'
                        if is_model else '')
            return (
                f'<button {_btn} onclick="cbAll(\'{cls}\',updateScatterS3)">all</button>'
                f'<button {_btn} onclick="cbNone(\'{cls}\',updateScatterS3)">none</button>'
                f'<button {_btn} onclick="cbUndo(\'{cls}\',updateScatterS3,this)">undo</button>'
                + top2_btn
            )

        # Inline (horizontal) variant of each checkbox list
        model_cbs_inline = "".join(
            f'<label style="display:inline-block;margin:2px 8px 2px 0;white-space:nowrap;cursor:pointer">'
            f'{_sw(model_colors[m], "model")}'
            f'{_shape_sw(shape_by_model[m], "model")}'
            f'<input type="checkbox" class="s3-model-cb" value="{m}" '
            f'{"checked " if m in _default_models else ""}'
            f'onchange="updateScatterS3()"> {m}</label>'
            for m in all_models_s
        )
        cond_cbs_inline = "".join(
            f'<label style="display:inline-block;margin:2px 8px 2px 0;white-space:nowrap;cursor:pointer">'
            f'{_sw(cond_colors[cond], "cond")}'
            f'{_shape_sw(shape_by_cond[cond], "cond")}'
            f'<input type="checkbox" class="s3-cond-cb" value="{cond}" checked '
            f'onchange="updateScatterS3()"> {cond}</label>'
            for cond in all_conds_s
        )
        ctx_cbs_inline = "".join(
            f'<label style="display:inline-block;margin:2px 8px 2px 0;white-space:nowrap;cursor:pointer">'
            f'{_sw(ctx_colors[c], "ctx")}'
            f'{_shape_sw(shape_by_ctx[str(c)], "ctx")}'
            f'<input type="checkbox" class="s3-ctx-cb" value="{c}" checked '
            f'onchange="updateScatterS3()"> ctx={c}</label>'
            for c in all_ctx_s
        )

        _grp = 'style="padding:6px 12px;border-right:1px solid #e0e0e0"'
        _grp_last = 'style="padding:6px 12px"'
        panel = (
            f'<div style="font-size:12px;border:1px solid #e0e0e0;border-radius:4px;'
            f'background:#fafafa;display:grid;grid-template-columns:repeat(4,1fr)">'
            f'<div {_grp}>'
            f'<strong>Options</strong><br>{lines_cb}{colorby_dd}'
            f'</div>'
            f'<div {_grp}>'
            f'<strong>LLM</strong>{_all_none("s3-model-cb")}<br>{model_cbs}'
            f'</div>'
            f'<div {_grp}>'
            f'<strong>thinking_pages_asked</strong>{_all_none("s3-cond-cb")}<br>{cond_cbs}'
            f'</div>'
            f'<div {_grp_last}>'
            f'<strong>ctx_days</strong>{_all_none("s3-ctx-cb")}<br>{ctx_cbs}'
            f'</div>'
            f'</div>'
        )

        def _jso(d):
            return "{" + ", ".join(
                f'"{k}": "{v}"'
                for k, v in sorted(d.items(), key=lambda x: str(x[0]))
            ) + "}"

        # Ordered label lists for the shape legend (preserves display order)
        def _jsa(pairs):  # [(label, shape), ...]
            return "[" + ", ".join(f'["{k}", "{v}"]' for k, v in pairs) + "]"

        colors_js = (
            f'var S3_COLORS = {{'
            f'"ctx": {_jso({str(k): v for k, v in ctx_colors.items()})}, '
            f'"model": {_jso(model_colors)}, '
            f'"cond": {_jso(cond_colors)}'
            f'}};\n'
            f'var S3_SHAPES = {{'
            f'"model": {_jso(shape_by_model)}, '
            f'"cond": {_jso(shape_by_cond)}, '
            f'"ctx": {_jso(shape_by_ctx)}'
            f'}};\n'
            f'var S3_SHAPE_LABELS = {{'
            f'"model": {_jsa([(m, shape_by_model[m]) for m in all_models_s])}, '
            f'"cond":  {_jsa([(c, shape_by_cond[c])  for c in all_conds_s])}, '
            f'"ctx":   {_jsa([(str(c), shape_by_ctx[str(c)]) for c in all_ctx_s])}'
            f'}};\n'
            f'var S3_SHAPE_SYMS = {{"circle":"●","square":"■","triangle":"▲","diamond":"◆","cross":"✚"}};\n'
        )

        js = (
            '<script>\n'
            + colors_js
            + 'function s3NiceCeil(v) {\n'
            '  if (v <= 0) return 100;\n'
            '  var mag = Math.pow(10, Math.floor(Math.log10(v)));\n'
            '  return Math.ceil(v / mag) * mag;\n'
            '}\n'
            'function shapePathS3(shape, cx, cy) {\n'
            '  var r = 6; cx = parseFloat(cx); cy = parseFloat(cy);\n'
            '  if (shape === "square") {\n'
            '    return "M"+(cx-r)+","+(cy-r)+" h"+(2*r)+" v"+(2*r)+" h-"+(2*r)+" Z";\n'
            '  } else if (shape === "triangle") {\n'
            '    var h = r*0.866;\n'
            '    return "M"+cx+","+(cy-r)+" L"+(cx+h)+","+(cy+r*0.5)+" L"+(cx-h)+","+(cy+r*0.5)+" Z";\n'
            '  } else if (shape === "diamond") {\n'
            '    return "M"+cx+","+(cy-r)+" L"+(cx+r)+","+cy+" L"+cx+","+(cy+r)+" L"+(cx-r)+","+cy+" Z";\n'
            '  } else if (shape === "cross") {\n'
            '    var s = r*0.35;\n'
            '    return "M"+(cx-s)+","+(cy-r)+" h"+(2*s)+" v"+(r-s)+" h"+(r-s)+" v"+(2*s)\n'
            '         +" h-"+(r-s)+" v"+(r-s)+" h-"+(2*s)+" v-"+(r-s)+" h-"+(r-s)+" v-"+(2*s)+" h"+(r-s)+" Z";\n'
            '  } else {\n'
            '    return "M"+cx+","+cy+" m-"+r+",0 a"+r+","+r+" 0 1,0 "+(2*r)+",0 a"+r+","+r+" 0 1,0 -"+(2*r)+",0";\n'
            '  }\n'
            '}\n'
            'function getS3X(el) {\n'
            '  var ax = (document.getElementById("s3-xaxis") || {value:"wa"}).value;\n'
            '  return parseFloat(ax==="ta" ? el.dataset.ta : ax==="pages" ? el.dataset.pages : ax==="ctx" ? el.dataset.ctx : el.dataset.wa);\n'
            '}\n'
            'function updateXAxisS3() {\n'
            '  var ax = (document.getElementById("s3-xaxis") || {value:"wa"}).value;\n'
            '  var lbl = ax==="ta" ? "thinking tokens" :\n'
            '            ax==="pages" ? "pages requested" :\n'
            '            ax==="ctx" ? "ctx days" : "thinking words";\n'
            '  var el = document.getElementById("s3-xlabel");\n'
            '  if (el) el.textContent = lbl;\n'
            '  generateS3TitleCaption();\n'
            '  var svg = document.getElementById("s3-scatter");\n'
            '  var vis = Array.from(svg.querySelectorAll("#s3-circles path"))'
            '.filter(function(e){return e.style.display !== "none";});\n'
            '  if (vis.length === 0) return;\n'
            '  var dxMin = Math.min.apply(null, vis.map(getS3X));\n'
            '  var dxMax = Math.max.apply(null, vis.map(getS3X));\n'
            '  var wys = vis.map(function(e){return parseFloat(e.dataset.bpw);});\n'
            '  var dyMin = Math.min.apply(null,wys), dyMax = Math.max.apply(null,wys);\n'
            '  var ypad = Math.max((dyMax-dyMin)*0.1, 0.01);\n'
            '  var nxMin, nxMax;\n'
            '  if (ax === "ctx") {\n'
            '    var span = dxMax - dxMin || 1;\n'
            '    nxMin = dxMin - span * 0.08; nxMax = dxMax + span * 0.08;\n'
            '  } else {\n'
            '    nxMin = 0; nxMax = s3NiceCeil(dxMax * 1.10);\n'
            '  }\n'
            '  redrawScatterS3(nxMin, nxMax, dyMin-ypad, dyMax+ypad);\n'
            '  refreshHiResModal();\n'
            '}\n'
            'function getS3Color(el) {\n'
            '  var by = (document.getElementById("s3-colorby") || {value:"model"}).value;\n'
            '  if (by === "none") return "#888";\n'
            '  var map = S3_COLORS[by] || S3_COLORS.ctx;\n'
            '  var key = by==="model" ? el.dataset.model : by==="cond" ? el.dataset.cond : el.dataset.ctx;\n'
            '  return map[key] || "#888";\n'
            '}\n'
            'function getS3Shape(el) {\n'
            '  var by = (document.getElementById("s3-shapeby") || {value:"none"}).value;\n'
            '  if (by === "none") return "circle";\n'
            '  var map = S3_SHAPES[by] || {};\n'
            '  var key = by==="model" ? el.dataset.model : by==="cond" ? el.dataset.cond : el.dataset.ctx;\n'
            '  return map[key] || "circle";\n'
            '}\n'
            'function updateCircleColors() {\n'
            '  var by = (document.getElementById("s3-colorby") || {value:"model"}).value;\n'
            '  document.querySelectorAll("#s3-circles path").forEach(function(el) {\n'
            '    el.setAttribute("fill", getS3Color(el));\n'
            '  });\n'
            '  document.querySelectorAll(".s3-swatch").forEach(function(s) {\n'
            '    s.style.display = (by !== "none" && s.dataset.for === by) ? "inline-block" : "none";\n'
            '  });\n'
            '  generateS3TitleCaption();\n'
            '  renderS3Legend();\n'
            '  updateLinesS3();\n'
            '  drawCtxScatter();\n'
            '  refreshHiResModal();\n'
            '}\n'
            'function updateShapesS3() {\n'
            '  document.querySelectorAll("#s3-circles path").forEach(function(el) {\n'
            '    el.setAttribute("d", shapePathS3(getS3Shape(el), el.dataset.cx, el.dataset.cy));\n'
            '  });\n'
            '  generateS3TitleCaption();\n'
            '  var by = (document.getElementById("s3-shapeby") || {value:"none"}).value;\n'
            '  document.querySelectorAll(".s3-shape-swatch").forEach(function(s) {\n'
            '    s.style.display = (by !== "none" && s.dataset.shapeFor === by) ? "inline" : "none";\n'
            '  });\n'
            '  renderS3Legend();\n'
            '  drawCtxScatter();\n'
            '  refreshHiResModal();\n'
            '}\n'
            'function updateScatterS3() {\n'
            '  var svg = document.getElementById("s3-scatter");\n'
            '  var models = new Set(\n'
            '    Array.from(document.querySelectorAll(".s3-model-cb:checked"))'
            '.map(function(cb){return cb.value;}));\n'
            '  var conds = new Set(\n'
            '    Array.from(document.querySelectorAll(".s3-cond-cb:checked"))'
            '.map(function(cb){return cb.value;}));\n'
            '  var ctxs = new Set(\n'
            '    Array.from(document.querySelectorAll(".s3-ctx-cb:checked"))'
            '.map(function(cb){return cb.value;}));\n'
            '  var all = Array.from(svg.querySelectorAll("#s3-circles path"));\n'
            '  all.forEach(function(el) {\n'
            '    el.style.display = (models.has(el.dataset.model) &&\n'
            '                        conds.has(el.dataset.cond) &&\n'
            '                        ctxs.has(el.dataset.ctx)) ? "" : "none";\n'
            '  });\n'
            '  updateCircleColors();\n'
            '  var vis = all.filter(function(el){return el.style.display !== "none";});\n'
            '  if (vis.length === 0) return;\n'
            '  var wxs = vis.map(getS3X);\n'
            '  var wys = vis.map(function(el){return parseFloat(el.dataset.bpw);});\n'
            '  var dxMin = Math.min.apply(null,wxs), dxMax = Math.max.apply(null,wxs);\n'
            '  var dyMin = Math.min.apply(null,wys), dyMax = Math.max.apply(null,wys);\n'
            '  var ax2 = (document.getElementById("s3-xaxis")||{value:"wa"}).value;\n'
            '  var nxMin, nxMax;\n'
            '  if (ax2 === "ctx") {\n'
            '    var sp2 = dxMax - dxMin || 1;\n'
            '    nxMin = dxMin - sp2 * 0.08; nxMax = dxMax + sp2 * 0.08;\n'
            '  } else { nxMin = 0; nxMax = s3NiceCeil(dxMax * 1.10); }\n'
            '  var ypad = Math.max((dyMax-dyMin)*0.1, 0.01);\n'
            '  var nyMin = dyMin-ypad, nyMax = dyMax+ypad;\n'
            '  var cxMin=parseFloat(svg.dataset.xmin), cxMax=parseFloat(svg.dataset.xmax);\n'
            '  var cyMin=parseFloat(svg.dataset.ymin), cyMax=parseFloat(svg.dataset.ymax);\n'
            '  var xOld=cxMax-cxMin, xNew=nxMax-nxMin;\n'
            '  var yOld=cyMax-cyMin, yNew=nyMax-nyMin;\n'
            '  if (Math.abs(xNew-xOld)/xOld > 0.3 || Math.abs(yNew-yOld)/yOld > 0.3) {\n'
            '    redrawScatterS3(nxMin, nxMax, nyMin, nyMax);\n'
            '  }\n'
            '}\n'
            'function redrawScatterS3(xmin, xmax, ymin, ymax) {\n'
            '  var svg = document.getElementById("s3-scatter");\n'
            '  var W = parseFloat(svg.getAttribute("width"));\n'
            '  var H = parseFloat(svg.getAttribute("height"));\n'
            '  var PL=parseFloat(svg.dataset.padl), PR=parseFloat(svg.dataset.padr);\n'
            '  var PT=parseFloat(svg.dataset.padt), PB=parseFloat(svg.dataset.padb);\n'
            '  var pw=W-PL-PR, ph=H-PT-PB;\n'
            '  function sx(v){return PL+(v-xmin)/(xmax-xmin)*pw;}\n'
            '  function sy(v){return H-PB-(v-ymin)/(ymax-ymin)*ph;}\n'
            '  svg.dataset.xmin=xmin; svg.dataset.xmax=xmax;\n'
            '  svg.dataset.ymin=ymin; svg.dataset.ymax=ymax;\n'
            '  Array.from(svg.querySelectorAll("#s3-circles path")).forEach(function(el) {\n'
            '    var ncx = sx(getS3X(el)).toFixed(1);\n'
            '    var ncy = sy(parseFloat(el.dataset.bpw)).toFixed(1);\n'
            '    el.dataset.cx = ncx; el.dataset.cy = ncy;\n'
            '    el.setAttribute("d", shapePathS3(getS3Shape(el), ncx, ncy));\n'
            '  });\n'
            '  var g = document.getElementById("s3-ticks");\n'
            '  while (g.firstChild) g.removeChild(g.firstChild);\n'
            '  var ns = "http://www.w3.org/2000/svg";\n'
            '  var ax = (document.getElementById("s3-xaxis") || {value:"wa"}).value;\n'
            '  var xTicks;\n'
            '  if (ax === "pages" || ax === "ctx") {\n'
            '    var dkey = ax === "ctx" ? "ctx" : "pages";\n'
            '    var xVals = Array.from(svg.querySelectorAll("#s3-circles path"))\n'
            '      .filter(function(e){return e.style.display !== "none";})\n'
            '      .map(function(e){return parseFloat(e.dataset[dkey]);});\n'
            '    xTicks = Array.from(new Set(xVals)).sort(function(a,b){return a-b;});\n'
            '  } else {\n'
            '    xTicks = [0,1,2,3,4].map(function(i){return xmin+i*(xmax-xmin)/4;});\n'
            '  }\n'
            '  var yTicks = [0,1,2,3,4].map(function(i){return ymin+i*(ymax-ymin)/4;});\n'
            '  for (var i=0; i<xTicks.length; i++) {\n'
            '    var xv=xTicks[i];\n'
            '    var xl=document.createElementNS(ns,"line");\n'
            '    xl.setAttribute("x1",sx(xv).toFixed(1)); xl.setAttribute("y1",H-PB);\n'
            '    xl.setAttribute("x2",sx(xv).toFixed(1)); xl.setAttribute("y2",H-PB+4);\n'
            '    xl.setAttribute("stroke","#999"); g.appendChild(xl);\n'
            '    var xt=document.createElementNS(ns,"text");\n'
            '    xt.setAttribute("x",sx(xv).toFixed(1)); xt.setAttribute("y",H-PB+16);\n'
            '    xt.setAttribute("text-anchor","middle"); xt.setAttribute("font-size","10");\n'
            '    xt.textContent=Math.round(xv); g.appendChild(xt);\n'
            '  }\n'
            '  for (var i=0; i<yTicks.length; i++) {\n'
            '    var yv=yTicks[i];\n'
            '    var yl=document.createElementNS(ns,"line");\n'
            '    yl.setAttribute("x1",PL-4); yl.setAttribute("y1",sy(yv).toFixed(1));\n'
            '    yl.setAttribute("x2",PL);   yl.setAttribute("y2",sy(yv).toFixed(1));\n'
            '    yl.setAttribute("stroke","#999"); g.appendChild(yl);\n'
            '    var yt=document.createElementNS(ns,"text");\n'
            '    yt.setAttribute("x",PL-6); yt.setAttribute("y",(sy(yv)+4).toFixed(1));\n'
            '    yt.setAttribute("text-anchor","end"); yt.setAttribute("font-size","10");\n'
            '    yt.textContent=yv.toFixed(2); g.appendChild(yt);\n'
            '  }\n'
            '  updateLinesS3();\n'
            '}\n'
            'function updateLinesS3() {\n'
            '  var g = document.getElementById("s3-lines");\n'
            '  while (g.firstChild) g.removeChild(g.firstChild);\n'
            '  var cb = document.getElementById("s3-lines-cb");\n'
            '  if (!cb || !cb.checked) return;\n'
            '  var ax = (document.getElementById("s3-xaxis") || {value:"wa"}).value;\n'
            '  // Group by all dims except the one that varies on X.\n'
            '  // wa/ta/pages all vary with condition → hold model+ctx constant.\n'
            '  function lineKey(el) {\n'
            '    if (ax === "ctx") return el.dataset.model + "|" + el.dataset.cond;\n'
            '    return el.dataset.model + "|" + el.dataset.ctx;\n'
            '  }\n'
            '  var byKey = {};\n'
            '  Array.from(document.querySelectorAll("#s3-circles path")).forEach(function(el) {\n'
            '    if (el.style.display === "none") return;\n'
            '    var key = lineKey(el);\n'
            '    if (!byKey[key]) byKey[key] = {color: el.getAttribute("fill") || "#888", pts: []};\n'
            '    byKey[key].pts.push({cx: parseFloat(el.dataset.cx),\n'
            '                         cy: parseFloat(el.dataset.cy)});\n'
            '  });\n'
            '  var ns = "http://www.w3.org/2000/svg";\n'
            '  Object.keys(byKey).forEach(function(key) {\n'
            '    var color = byKey[key].color, pts = byKey[key].pts;\n'
            '    pts.sort(function(a,b){return a.cx - b.cx;});\n'
            '    if (pts.length < 2) return;\n'
            '    var pl = document.createElementNS(ns, "polyline");\n'
            '    pl.setAttribute("points",\n'
            '      pts.map(function(p){return p.cx.toFixed(1)+","+p.cy.toFixed(1);}).join(" "));\n'
            '    pl.setAttribute("stroke", color);\n'
            '    pl.setAttribute("stroke-width", "1.5");\n'
            '    pl.setAttribute("fill", "none");\n'
            '    pl.setAttribute("opacity", "0.5");\n'
            '    g.appendChild(pl);\n'
            '  });\n'
            '}\n'
            'function buildLegendGeom(colorBy, shapeBy) {\n'
            '  var activeModels = new Set(Array.from(document.querySelectorAll(".s3-model-cb:checked")).map(function(cb){return cb.value;}));\n'
            '  var activeConds  = new Set(Array.from(document.querySelectorAll(".s3-cond-cb:checked")).map(function(cb){return cb.value;}));\n'
            '  var activeCtxs   = new Set(Array.from(document.querySelectorAll(".s3-ctx-cb:checked")).map(function(cb){return cb.value;}));\n'
            '  var activeSets   = {model: activeModels, cond: activeConds, ctx: activeCtxs};\n'
            '  var RH=18, TH=16, SEC_GAP=10;\n'
            '  var items=[], curY=0;\n'
            '  function addSection(dim, useColor, useShape) {\n'
            '    var dLabel = dim==="model" ? "LLM" : dim==="cond" ? "thinking_pages_asked" : "ctx_days";\n'
            '    var prefix = (useColor && useShape) ? "Color & Shape: " :\n'
            '                  useColor ? "Color: " : "Shape: ";\n'
            '    var active = activeSets[dim] || new Set();\n'
            '    var pairs = (S3_SHAPE_LABELS[dim] || []).filter(function(p){return active.has(p[0]);});\n'
            '    var colorMap = useColor ? (S3_COLORS[dim] || {}) : null;\n'
            '    var shapeMap = useShape ? (S3_SHAPES[dim] || {}) : null;\n'
            '    var y = curY + TH;\n'
            '    items.push({type:"title", x:0, y:y, label:prefix+dLabel});\n'
            '    y += RH;\n'
            '    pairs.forEach(function(p) {\n'
            '      var key=p[0];\n'
            '      var shape = shapeMap ? (shapeMap[key]||"circle") : "circle";\n'
            '      var color = colorMap ? (colorMap[key]||"#888") : "#888";\n'
            '      items.push({type:"entry", x:8, y:y, label:key, color:color, shape:shape});\n'
            '      y += RH;\n'
            '    });\n'
            '    curY = y + SEC_GAP;\n'
            '  }\n'
            '  if (colorBy !== "none" && shapeBy !== "none" && colorBy === shapeBy) {\n'
            '    addSection(colorBy, true, true);\n'
            '  } else {\n'
            '    if (colorBy !== "none") addSection(colorBy, true, false);\n'
            '    if (shapeBy !== "none") addSection(shapeBy, false, true);\n'
            '  }\n'
            '  return {items:items, height:curY > 0 ? curY - SEC_GAP : 0};\n'
            '}\n'
            'function appendLegendItems(parent, items, ns) {\n'
            '  items.forEach(function(item) {\n'
            '    if (item.type === "title") {\n'
            '      var t = document.createElementNS(ns, "text");\n'
            '      t.setAttribute("x", item.x); t.setAttribute("y", item.y);\n'
            '      t.setAttribute("font-size","11"); t.setAttribute("font-weight","bold");\n'
            '      t.setAttribute("font-family","system-ui,sans-serif");\n'
            '      t.textContent = item.label; parent.appendChild(t);\n'
            '    } else {\n'
            '      var p = document.createElementNS(ns, "path");\n'
            '      p.setAttribute("d", shapePathS3(item.shape, item.x, item.y - 5));\n'
            '      p.setAttribute("fill", item.color);\n'
            '      p.setAttribute("stroke","#fff"); p.setAttribute("stroke-width","1");\n'
            '      parent.appendChild(p);\n'
            '      var t = document.createElementNS(ns, "text");\n'
            '      t.setAttribute("x", item.x + 12); t.setAttribute("y", item.y - 5);\n'
            '      t.setAttribute("font-size","11");\n'
            '      t.setAttribute("font-family","system-ui,sans-serif");\n'
            '      t.setAttribute("dominant-baseline","middle");\n'
            '      t.textContent = item.label; parent.appendChild(t);\n'
            '    }\n'
            '  });\n'
            '}\n'
            'function renderS3Legend() {\n'
            '  var svg = document.getElementById("s3-legend-svg");\n'
            '  if (!svg) return;\n'
            '  var colorBy = (document.getElementById("s3-colorby")||{value:"model"}).value;\n'
            '  var shapeBy = (document.getElementById("s3-shapeby")||{value:"none"}).value;\n'
            '  while (svg.firstChild) svg.removeChild(svg.firstChild);\n'
            '  if (colorBy === "none" && shapeBy === "none") { svg.setAttribute("height","0"); return; }\n'
            '  var geom = buildLegendGeom(colorBy, shapeBy);\n'
            '  svg.setAttribute("height", geom.height);\n'
            '  appendLegendItems(svg, geom.items, "http://www.w3.org/2000/svg");\n'
            '}\n'
            'function refreshHiResModal() {\n'
            '  var modal = document.getElementById("s3-modal");\n'
            '  if (!modal || modal.style.display === "none") return;\n'
            '  svgToPng(buildCompositeSVG(2), function(canvas) {\n'
            '    var img = document.getElementById("s3-modal-img");\n'
            '    if (img) img.src = canvas.toDataURL("image/png");\n'
            '  });\n'
            '}\n'
            'function buildCompositeSVG(scale) {\n'
            '  var plotSvg = document.getElementById("s3-scatter");\n'
            '  var W = parseFloat(plotSvg.getAttribute("width"));\n'
            '  var H = parseFloat(plotSvg.getAttribute("height"));\n'
            '  var titleText = (document.getElementById("s3-plot-title") || {}).textContent || "";\n'
            '  var captionText = (document.getElementById("s3-plot-caption") || {}).textContent || "";\n'
            '  var colorBy = (document.getElementById("s3-colorby")||{value:"model"}).value;\n'
            '  var shapeBy = (document.getElementById("s3-shapeby")||{value:"none"}).value;\n'
            '  var legGeom = buildLegendGeom(colorBy, shapeBy);\n'
            '  var legH = legGeom.height;\n'
            '  var LEG_W = legH > 0 ? 340 : 0;\n'
            '  var LEG_GAP = legH > 0 ? 16 : 0;\n'
            '  var PAD_TOP = 28, PAD_BOT = 28;\n'
            '  var totalW = W + LEG_GAP + LEG_W;\n'
            '  var totalH = H + PAD_TOP + PAD_BOT;\n'
            '  var ns = "http://www.w3.org/2000/svg";\n'
            '  var root = document.createElementNS(ns, "svg");\n'
            '  root.setAttribute("xmlns", ns);\n'
            '  root.setAttribute("width", totalW * scale);\n'
            '  root.setAttribute("height", totalH * scale);\n'
            '  var bg = document.createElementNS(ns, "rect");\n'
            '  bg.setAttribute("width", totalW * scale); bg.setAttribute("height", totalH * scale);\n'
            '  bg.setAttribute("fill", "white"); root.appendChild(bg);\n'
            '  var titleEl = document.createElementNS(ns, "text");\n'
            '  titleEl.setAttribute("x", (W * scale) / 2);\n'
            '  titleEl.setAttribute("y", 18 * scale * 0.6);\n'
            '  titleEl.setAttribute("text-anchor", "middle");\n'
            '  titleEl.setAttribute("font-size", 13 * scale * 0.6);\n'
            '  titleEl.setAttribute("font-family", "system-ui, sans-serif");\n'
            '  titleEl.setAttribute("font-weight", "600");\n'
            '  titleEl.textContent = titleText;\n'
            '  root.appendChild(titleEl);\n'
            '  var g = document.createElementNS(ns, "g");\n'
            '  g.setAttribute("transform", "translate(0," + (PAD_TOP * scale) + ") scale(" + scale + ")");\n'
            '  Array.from(plotSvg.cloneNode(true).childNodes).forEach(function(c) { g.appendChild(c.cloneNode(true)); });\n'
            '  root.appendChild(g);\n'
            '  if (legH > 0) {\n'
            '    var lg = document.createElementNS(ns, "g");\n'
            '    lg.setAttribute("transform", "translate(" + ((W + LEG_GAP) * scale) + "," + (PAD_TOP * scale) + ") scale(" + scale + ")");\n'
            '    appendLegendItems(lg, legGeom.items, ns);\n'
            '    root.appendChild(lg);\n'
            '  }\n'
            '  var capEl = document.createElementNS(ns, "text");\n'
            '  capEl.setAttribute("x", (W * scale) / 2);\n'
            '  capEl.setAttribute("y", (PAD_TOP + H) * scale + 18 * scale * 0.6);\n'
            '  capEl.setAttribute("text-anchor", "middle");\n'
            '  capEl.setAttribute("font-size", 10 * scale * 0.6);\n'
            '  capEl.setAttribute("font-family", "system-ui, sans-serif");\n'
            '  capEl.setAttribute("fill", "#555");\n'
            '  capEl.textContent = captionText;\n'
            '  root.appendChild(capEl);\n'
            '  return root;\n'
            '}\n'
            'function generateS3TitleCaption() {\n'
            '  var ax = (document.getElementById("s3-xaxis") || {value:"wa"}).value;\n'
            '  var colorBy = (document.getElementById("s3-colorby") || {value:"model"}).value;\n'
            '  var shapeBy = (document.getElementById("s3-shapeby") || {value:"none"}).value;\n'
            '  var xLabel = ax==="ta" ? "thinking tokens" : ax==="pages" ? "pages requested" : ax==="ctx" ? "ctx days" : "thinking words";\n'
            '  var colorLabel = colorBy==="none" ? "" :\n'
            '    " · colored by " + (colorBy==="model" ? "LLM" : colorBy==="cond" ? "thinking_pages_asked" : "ctx_days");\n'
            '  var shapeLabel = shapeBy==="none" ? "" :\n'
            '    " · shaped by " + (shapeBy==="model" ? "LLM" : shapeBy==="cond" ? "thinking_pages_asked" : "ctx_days");\n'
            '  var titleEl = document.getElementById("s3-plot-title");\n'
            '  if (titleEl) titleEl.textContent = xLabel + " vs mean bpw" + colorLabel + shapeLabel;\n'
            '  var models = Array.from(document.querySelectorAll(".s3-model-cb:checked")).map(function(c){return c.value;});\n'
            '  var conds  = Array.from(document.querySelectorAll(".s3-cond-cb:checked")).map(function(c){return c.value;});\n'
            '  var ctxs   = Array.from(document.querySelectorAll(".s3-ctx-cb:checked")).map(function(c){return c.value;});\n'
            '  var capEl = document.getElementById("s3-plot-caption");\n'
            '  if (capEl) capEl.textContent =\n'
            '    "LLMs: " + (models.length ? models.join(", ") : "none") +\n'
            '    "  |  Conditions: " + (conds.length ? conds.join(", ") : "none") +\n'
            '    "  |  ctx_days: " + (ctxs.length ? ctxs.join(", ") : "none");\n'
            '}\n'
            'function svgToPng(root, onDone) {\n'
            '  var totalW = parseFloat(root.getAttribute("width"));\n'
            '  var totalH = parseFloat(root.getAttribute("height"));\n'
            '  var serializer = new XMLSerializer();\n'
            '  var svgStr = "<?xml version=\\"1.0\\" encoding=\\"UTF-8\\"?>" + serializer.serializeToString(root);\n'
            '  var blob = new Blob([svgStr], {type: "image/svg+xml"});\n'
            '  var url = URL.createObjectURL(blob);\n'
            '  var img = new Image();\n'
            '  img.onload = function() {\n'
            '    var canvas = document.createElement("canvas");\n'
            '    canvas.width = totalW; canvas.height = totalH;\n'
            '    var ctx = canvas.getContext("2d");\n'
            '    ctx.fillStyle = "white"; ctx.fillRect(0, 0, totalW, totalH);\n'
            '    ctx.drawImage(img, 0, 0);\n'
            '    URL.revokeObjectURL(url);\n'
            '    onDone(canvas);\n'
            '  };\n'
            '  img.src = url;\n'
            '}\n'
            '(function() {\n'
            '  // Escape the fixed-position stacking context so the overlay covers sidebar + tabbar\n'
            '  var modal = document.getElementById("s3-modal");\n'
            '  if (modal && modal.parentNode !== document.body) document.body.appendChild(modal);\n'
            '  function openHiResModal() {\n'
            '    var m = document.getElementById("s3-modal");\n'
            '    if (!m) return;\n'
            '    m.style.display = "flex";\n'
            '    svgToPng(buildCompositeSVG(2), function(canvas) {\n'
            '      var img = document.getElementById("s3-modal-img");\n'
            '      if (img) img.src = canvas.toDataURL("image/png");\n'
            '    });\n'
            '  }\n'
            '  var dlBtn = document.getElementById("s3-download-btn");\n'
            '  if (dlBtn) dlBtn.addEventListener("click", function() {\n'
            '    var titleText = (document.getElementById("s3-plot-title") || {}).textContent || "";\n'
            '    svgToPng(buildCompositeSVG(3), function(canvas) {\n'
            '      var a = document.createElement("a");\n'
            '      a.download = (titleText || "scatter").replace(/[^a-zA-Z0-9]+/g, "_") + ".png";\n'
            '      a.href = canvas.toDataURL("image/png");\n'
            '      a.click();\n'
            '    });\n'
            '  });\n'
            '  var hrBtn = document.getElementById("s3-hires-btn");\n'
            '  if (hrBtn) hrBtn.addEventListener("click", function() {\n'
            '    var m = document.getElementById("s3-modal");\n'
            '    if (m && m.style.display !== "none") { m.style.display = "none"; return; }\n'
            '    openHiResModal();\n'
            '  });\n'
            '  var plotSvg = document.getElementById("s3-scatter");\n'
            '  if (plotSvg) {\n'
            '    plotSvg.style.cursor = "pointer";\n'
            '    plotSvg.addEventListener("click", openHiResModal);\n'
            '  }\n'
            '})();\n'
            'function drawCtxScatter() {\n'
            '  var svg2 = document.getElementById("s3-scatter2");\n'
            '  if (!svg2) return;\n'
            '  var W=400, H=300, PL=60, PR=20, PT=20, PB=50;\n'
            '  var pw=W-PL-PR, ph=H-PT-PB;\n'
            '  svg2.innerHTML = "";\n'
            '  var ns = "http://www.w3.org/2000/svg";\n'
            '  var pts = Array.from(document.querySelectorAll("#s3-circles path"))\n'
            '    .filter(function(el){return el.style.display !== "none";})\n'
            '    .map(function(el){\n'
            '      return {ctx:parseFloat(el.dataset.ctx), bpw:parseFloat(el.dataset.bpw),\n'
            '              model:el.dataset.model, cond:el.dataset.cond,\n'
            '              color:el.getAttribute("fill")||"#888", shape:getS3Shape(el)};\n'
            '    });\n'
            '  if (!pts.length) return;\n'
            '  var ctxVals = Array.from(new Set(pts.map(function(p){return p.ctx;}))).sort(function(a,b){return a-b;});\n'
            '  var span = (ctxVals[ctxVals.length-1]-ctxVals[0])||1;\n'
            '  var nxmin=ctxVals[0]-span*0.08, nxmax=ctxVals[ctxVals.length-1]+span*0.08;\n'
            '  var ys=pts.map(function(p){return p.bpw;});\n'
            '  var ymin=Math.min.apply(null,ys), ymax=Math.max.apply(null,ys);\n'
            '  var ypad=Math.max((ymax-ymin)*0.1,0.01); ymin-=ypad; ymax+=ypad;\n'
            '  function sx(v){return PL+(v-nxmin)/(nxmax-nxmin)*pw;}\n'
            '  function sy(v){return H-PB-(v-ymin)/(ymax-ymin)*ph;}\n'
            '  function mkLine(x1,y1,x2,y2,stroke){\n'
            '    var l=document.createElementNS(ns,"line");\n'
            '    l.setAttribute("x1",x1);l.setAttribute("y1",y1);\n'
            '    l.setAttribute("x2",x2);l.setAttribute("y2",y2);\n'
            '    l.setAttribute("stroke",stroke||"#333"); svg2.appendChild(l);\n'
            '  }\n'
            '  mkLine(PL,PT,PL,H-PB); mkLine(PL,H-PB,W-PR,H-PB);\n'
            '  ctxVals.forEach(function(v){\n'
            '    var xp=sx(v);\n'
            '    mkLine(xp,H-PB,xp,H-PB+4,"#999");\n'
            '    var t=document.createElementNS(ns,"text");\n'
            '    t.setAttribute("x",xp);t.setAttribute("y",H-PB+16);\n'
            '    t.setAttribute("text-anchor","middle");t.setAttribute("font-size","10");\n'
            '    t.textContent=v; svg2.appendChild(t);\n'
            '  });\n'
            '  for(var i=0;i<=4;i++){\n'
            '    var yv=ymin+i*(ymax-ymin)/4, yp=sy(yv);\n'
            '    mkLine(PL-4,yp,PL,yp,"#999");\n'
            '    var t=document.createElementNS(ns,"text");\n'
            '    t.setAttribute("x",PL-6);t.setAttribute("y",yp+4);\n'
            '    t.setAttribute("text-anchor","end");t.setAttribute("font-size","10");\n'
            '    t.textContent=yv.toFixed(2); svg2.appendChild(t);\n'
            '  }\n'
            '  var cb=document.getElementById("s3-lines-cb");\n'
            '  if(cb&&cb.checked){\n'
            '    var byG={};\n'
            '    pts.forEach(function(p){\n'
            '      var key=p.model+"|"+p.cond;\n'
            '      if(!byG[key])byG[key]={color:p.color,pts:[]};\n'
            '      byG[key].pts.push({x:sx(p.ctx),y:sy(p.bpw)});\n'
            '    });\n'
            '    Object.keys(byG).forEach(function(key){\n'
            '      var g=byG[key]; g.pts.sort(function(a,b){return a.x-b.x;});\n'
            '      if(g.pts.length<2) return;\n'
            '      var pl=document.createElementNS(ns,"polyline");\n'
            '      pl.setAttribute("points",g.pts.map(function(p){return p.x.toFixed(1)+","+p.y.toFixed(1);}).join(" "));\n'
            '      pl.setAttribute("stroke",g.color);pl.setAttribute("stroke-width","1.5");\n'
            '      pl.setAttribute("fill","none");pl.setAttribute("opacity","0.5");\n'
            '      svg2.appendChild(pl);\n'
            '    });\n'
            '  }\n'
            '  pts.forEach(function(p){\n'
            '    var path=document.createElementNS(ns,"path");\n'
            '    path.setAttribute("d",shapePathS3(p.shape,sx(p.ctx),sy(p.bpw)));\n'
            '    path.setAttribute("fill",p.color);path.setAttribute("stroke","#fff");\n'
            '    path.setAttribute("stroke-width","1");path.setAttribute("opacity","0.85");\n'
            '    var tt=document.createElementNS(ns,"title");\n'
            '    tt.textContent=p.model+"\\n"+p.cond+"\\nctx="+p.ctx+"\\nbpw="+p.bpw.toFixed(3);\n'
            '    path.appendChild(tt); svg2.appendChild(path);\n'
            '  });\n'
            '  var mx2=((PL+W-PR)/2).toFixed(0), my2=((PT+H-PB)/2).toFixed(0);\n'
            '  var xl=document.createElementNS(ns,"text");\n'
            '  xl.setAttribute("x",mx2);xl.setAttribute("y",H-5);\n'
            '  xl.setAttribute("text-anchor","middle");xl.setAttribute("font-size","11");\n'
            '  xl.textContent="ctx days"; svg2.appendChild(xl);\n'
            '  var yl=document.createElementNS(ns,"text");\n'
            '  yl.setAttribute("x",12);yl.setAttribute("y",my2);\n'
            '  yl.setAttribute("text-anchor","middle");yl.setAttribute("font-size","11");\n'
            '  yl.setAttribute("transform","rotate(-90,12,"+my2+")");\n'
            '  yl.textContent="mean bpw"; svg2.appendChild(yl);\n'
            '}\n'
            'updateScatterS3(); updateXAxisS3();\n'
            '</script>'
        )

        html.raw(
            f'<p style="max-width:780px;line-height:1.6;margin:0.6em 0 1.2em;color:#333">'
            f'Each LLM scores a set of news headlines by measuring how surprising the text is — '
            f'expressed as <em>bits per word</em> (bpw). Lower bpw means the model found the '
            f'headline more predictable given its training. Each point in the plots below '
            f'represents one (model, thinking_pages_asked, ctx_days) combination averaged over '
            f'all scored headlines.'
            f'<br><br>'
            f'<strong>Does thinking help?</strong> (left) — the model is first asked to write a '
            f'scenario analysis of recent events before scoring. The X axis shows how much it '
            f'wrote; a downward slope would mean more thinking leads to better calibration.'
            f'<br>'
            f'<strong>Does context help?</strong> (right) — the model is given N days of recent '
            f'headlines as background before scoring. A downward slope means more context improves '
            f'calibration.'
            f'<br><br>'
            f'Use the controls to filter by model, thinking condition, or context window, and to '
            f'switch the color/shape encoding.'
            f'</p>'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin:4px 0 6px">'
            f'<div id="s3-plot-title" style="font-weight:600;font-size:13px;color:#333"></div>'
            f'<div style="display:flex;gap:6px">'
            f'<button id="s3-hires-btn" style="font-size:11px;padding:3px 10px;cursor:pointer;'
            f'border:1px solid #ccc;border-radius:3px;background:#fff">View Hi-Res</button>'
            f'<button id="s3-download-btn" style="font-size:11px;padding:3px 10px;cursor:pointer;'
            f'border:1px solid #ccc;border-radius:3px;background:#fff">&#x2193; Download PNG</button>'
            f'</div>'
            f'</div>'
            f'<div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:8px 0 4px">'
            f'{panel}'
            f'<svg id="s3-legend-svg" style="overflow:visible" width="200" height="0"></svg>'
            f'</div>'
            f'<div style="display:flex;gap:16px;align-items:flex-start;margin:4px 0;'
            f'flex-wrap:nowrap;overflow-x:auto">'
            f'<div style="display:flex;flex-direction:column;align-items:flex-start;flex-shrink:0">'
            f'<div style="font-weight:600;font-size:13px;margin-bottom:4px">Does thinking help?</div>'
            f'{svg}'
            f'</div>'
            f'<div style="display:flex;flex-direction:column;align-items:flex-start;flex-shrink:0">'
            f'<div style="font-weight:600;font-size:13px;margin-bottom:4px">Does context help?</div>'
            f'<svg id="s3-scatter2" xmlns="http://www.w3.org/2000/svg" width="400" height="300" '
            f'style="border:1px solid #ddd;background:#fff"></svg>'
            f'</div>'
            f'</div>'
            f'<div id="s3-plot-caption" style="font-size:11px;color:#666;margin:2px 0 8px"></div>'
            f'<div id="s3-modal" onclick="this.style.display=\'none\'" '
            f'style="display:none;position:fixed;top:0;left:0;width:100%;height:100%;'
            f'background:rgba(0,0,0,0.75);z-index:9999;cursor:pointer;'
            f'align-items:center;justify-content:center">'
            f'<img id="s3-modal-img" style="max-width:95vw;max-height:95vh;'
            f'box-shadow:0 4px 24px rgba(0,0,0,0.6);border-radius:3px"></div>'
            f'{js}'
        )
    print()

    # Headline-level rankings appended at the bottom of this tab
    if models:
        section5(rows, models, html)


# ── Section 4 ─────────────────────────────────────────────────────────────────

def section4(rows: list[dict], models: list[str], ref_model: str, html: Html) -> None:
    sep()
    print("SECTION 4 — MODEL COMPARISON")
    sep()
    html.h2("Section 4 — Model Comparison", sid="s4")

    conditions    = sorted(set(r["thinking_pages_asked"] for r in rows))
    ctx_days_list = sorted(set(r["context_days"]   for r in rows))

    # Build data: {model: {cond: {str(ctx): {headline: mean_bpw}}}}
    raw_acc: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        raw_acc[(r["model"], r["thinking_pages_asked"], r["context_days"])][r["headline"]].append(
            r["bits_per_token"]
        )

    s4_data: dict = {}
    for m in models:
        s4_data[m] = {}
        for cond in conditions:
            s4_data[m][cond] = {}
            for ctx in ctx_days_list:
                hl_means: dict = {}
                key = (m, cond, ctx)
                if key in raw_acc:
                    for hl, vals in raw_acc[key].items():
                        hl_means[hl] = statistics.mean(vals)
                s4_data[m][cond][str(ctx)] = hl_means

    # ── Ranking table: mean bpw at ctx=3, thinking_pages_asked='none' ────────────────────
    ranking = []
    for m in models:
        vals = list(raw_acc[(m, "none", 3)].values())
        if vals:
            ranking.append((statistics.mean(v[0] if isinstance(v, list) and len(v)==1 else statistics.mean(v)
                                            for v in raw_acc[(m, "none", 3)].values()), m))
    ranking.sort()   # ascending: lower bpw = better

    print("  LLM ranking (thinking_pages_asked=none, ctx=3):")
    rank_tbl = [[str(i+1), m, f"{bpw:.3f}"] for i, (bpw, m) in enumerate(ranking)]
    table(["rank", "model", "mean bpw"], rank_tbl)
    html.h3("LLM ranking (thinking_pages_asked=none, ctx=3)")
    html.table(["rank", "model", "mean bpw"], rank_tbl)
    print()

    # Pearson r correlation matrix (thinking_pages_asked='none', per-headline means pooled over ctx)
    none_rows = [r for r in rows if r["thinking_pages_asked"] == "none"]
    headlines = sorted(set(r["headline"] for r in none_rows))
    by_hl: dict = {m: defaultdict(list) for m in models}
    for r in none_rows:
        by_hl[r["model"]][r["headline"]].append(r["bits_per_token"])

    short = [m.replace("deepseek-r1:", "ds-r1:") for m in models]
    corr: dict = {}
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j:
                corr[(i, j)] = 1.0
            elif (j, i) in corr:
                corr[(i, j)] = corr[(j, i)]
            else:
                shared   = [h for h in headlines if by_hl[m1][h] and by_hl[m2][h]]
                m1_means = [statistics.mean(by_hl[m1][h]) for h in shared]
                m2_means = [statistics.mean(by_hl[m2][h]) for h in shared]
                corr[(i, j)] = pearson(m1_means, m2_means) if shared else float("nan")

    corr_header = [""] + short
    corr_tbl    = [[s] + [f"{corr[(i, j)]:.3f}" for j in range(len(models))]
                   for i, s in enumerate(short)]
    print("  Pearson r (per-headline mean bpw, thinking_pages_asked='none'):")
    table(corr_header, corr_tbl)
    html.h3("Pearson r (per-headline mean bpw, thinking_pages_asked='none')")

    def _corr_color(r_val: float) -> str:
        """Blue (r=-1) → white (r=0) → red (r=1)."""
        t = max(-1.0, min(1.0, r_val))
        if t >= 0:
            ri, gi, bi = 255, round(255 * (1 - t)), round(255 * (1 - t))
        else:
            t2 = -t
            ri, gi, bi = round(255 * (1 - t2)), round(255 * (1 - t2)), 255
        return f"rgb({ri},{gi},{bi})"

    ths = "".join(f"<th>{_esc(h)}</th>" for h in corr_header)
    body = ""
    for i, s in enumerate(short):
        tds = f"<td><strong>{_esc(s)}</strong></td>"
        for j in range(len(models)):
            v = corr[(i, j)]
            bg = _corr_color(v)
            txt = f"{v:.3f}"
            tds += f'<td style="background:{bg};text-align:center">{_esc(txt)}</td>'
        body += f"<tr>{tds}</tr>\n"
    html.raw(f'<table id="s4-corr-table">\n<thead><tr>{ths}</tr></thead>\n<tbody>\n{body}</tbody>\n</table>')
    html.raw('<div style="margin-bottom:2.5em"></div>')
    print()

    # Best two models for default dropdown selections
    best   = ranking[0][1]   if len(ranking) >= 1 else (models[0] if models else "")
    second = ranking[1][1]   if len(ranking) >= 2 else (models[1] if len(models) >= 2 else best)

    def _model_opts(selected: str) -> str:
        return "\n".join(
            f'<option value="{_esc(m)}"{"  selected" if m == selected else ""}>{_esc(m)}</option>'
            for m in models
        )

    conds_opts = "\n".join(
        f'<option value="{_esc(c)}"{"  selected" if c == "none" else ""}>{_esc(c)}</option>'
        for c in conditions
    )
    ctx_opts = "\n".join(
        f'<option value="{ctx}"{"  selected" if ctx == 3 else ""}>{ctx}</option>'
        for ctx in ctx_days_list
    )
    js_data = _json.dumps(s4_data, ensure_ascii=False)

    html._add(f"""
<div id="s4-controls" style="display:flex;gap:1em;align-items:center;flex-wrap:wrap;margin-bottom:1em">
  <label>X model: <select id="s4-mx">{_model_opts(best)}</select></label>
  <label>Y model: <select id="s4-my">{_model_opts(second)}</select></label>
  <label>thinking_pages_asked: <select id="s4-cond">{conds_opts}</select></label>
  <label>ctx days: <select id="s4-ctx">{ctx_opts}</select></label>
</div>
<div style="display:flex;gap:2em;align-items:flex-start;flex-wrap:wrap">
  <svg id="s4-svg" width="360" height="360" style="flex-shrink:0;border:1px solid #ccc;border-radius:3px"></svg>
  <div style="overflow-x:auto;max-height:400px;overflow-y:auto">
    <table id="s4-table" style="border-collapse:collapse;font-size:0.85em;white-space:nowrap">
      <thead style="position:sticky;top:0;background:#f5f5f5">
        <tr>
          <th id="s4-th-hl"  style="cursor:pointer;padding:4px 8px;text-align:left"  onclick="sortS4('headline')">Headline</th>
          <th id="s4-th-x"   style="cursor:pointer;padding:4px 8px;text-align:right" onclick="sortS4('x')">X bpw</th>
          <th id="s4-th-y"   style="cursor:pointer;padding:4px 8px;text-align:right" onclick="sortS4('y')">Y bpw</th>
          <th id="s4-th-d"   style="cursor:pointer;padding:4px 8px;text-align:right" onclick="sortS4('delta')">Δ (Y−X)</th>
        </tr>
      </thead>
      <tbody id="s4-tbody"></tbody>
    </table>
  </div>
</div>
<div id="s4-tip" style="position:fixed;background:rgba(0,0,0,0.78);color:#fff;padding:5px 9px;
  border-radius:4px;font-size:11px;pointer-events:none;display:none;white-space:pre;
  z-index:9000;line-height:1.5;max-width:360px;word-wrap:break-word"></div>
<script>
(function() {{
const S4_BPW = {js_data};
window.S4_BPW = S4_BPW;
let s4SortCol = 'delta', s4SortDir = -1;

function getS4Pairs(mx, my, cond, ctx) {{
  const xMap = (S4_BPW[mx] && S4_BPW[mx][cond] && S4_BPW[mx][cond][ctx]) || {{}};
  const yMap = (S4_BPW[my] && S4_BPW[my][cond] && S4_BPW[my][cond][ctx]) || {{}};
  const headlines = Object.keys(xMap).filter(h => yMap[h] !== undefined);
  return headlines.map(h => ({{headline: h, x: xMap[h], y: yMap[h], delta: yMap[h] - xMap[h]}}));
}}

function drawS4Scatter(pairs, mx, my) {{
  const svg = document.getElementById('s4-svg');
  const W = 360, H = 360, PAD = 48;
  svg.innerHTML = '';
  const ns = 'http://www.w3.org/2000/svg';

  if (!pairs.length) {{
    const t = document.createElementNS(ns, 'text');
    t.setAttribute('x', W/2); t.setAttribute('y', H/2);
    t.setAttribute('text-anchor', 'middle'); t.setAttribute('fill', '#999'); t.setAttribute('font-size', '13');
    t.textContent = 'No data';
    svg.appendChild(t); return;
  }}

  const xs = pairs.map(p => p.x), ys = pairs.map(p => p.y);
  const allV = [...xs, ...ys];
  const minV = Math.min(...allV), maxV = Math.max(...allV);
  const span = maxV - minV || 0.2;
  const lo = minV - span * 0.06, hi = maxV + span * 0.06;

  const scX = v => PAD + (v - lo) / (hi - lo) * (W - 2*PAD);
  const scY = v => H - PAD - (v - lo) / (hi - lo) * (H - 2*PAD);

  // Grid lines + tick labels
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {{
    const v = lo + i * (hi - lo) / ticks;
    const xp = scX(v), yp = scY(v);
    const gl = (x1,y1,x2,y2) => {{
      const l = document.createElementNS(ns,'line');
      l.setAttribute('x1',x1); l.setAttribute('y1',y1);
      l.setAttribute('x2',x2); l.setAttribute('y2',y2);
      l.setAttribute('stroke','#e8e8e8'); l.setAttribute('stroke-width','1');
      svg.appendChild(l);
    }};
    gl(xp, PAD, xp, H-PAD);
    gl(PAD, yp, W-PAD, yp);
    const xtl = document.createElementNS(ns,'text');
    xtl.setAttribute('x', xp); xtl.setAttribute('y', H-PAD+14);
    xtl.setAttribute('text-anchor','middle'); xtl.setAttribute('font-size','9'); xtl.setAttribute('fill','#666');
    xtl.textContent = v.toFixed(1); svg.appendChild(xtl);
    const ytl = document.createElementNS(ns,'text');
    ytl.setAttribute('x', PAD-5); ytl.setAttribute('y', yp+3);
    ytl.setAttribute('text-anchor','end'); ytl.setAttribute('font-size','9'); ytl.setAttribute('fill','#666');
    ytl.textContent = v.toFixed(1); svg.appendChild(ytl);
  }}

  // Diagonal y = x
  const diag = document.createElementNS(ns,'line');
  diag.setAttribute('x1', scX(lo)); diag.setAttribute('y1', scY(lo));
  diag.setAttribute('x2', scX(hi)); diag.setAttribute('y2', scY(hi));
  diag.setAttribute('stroke','#aaa'); diag.setAttribute('stroke-dasharray','5,3'); diag.setAttribute('stroke-width','1');
  svg.appendChild(diag);

  // Axes border
  const rect = document.createElementNS(ns,'rect');
  rect.setAttribute('x', PAD); rect.setAttribute('y', PAD);
  rect.setAttribute('width', W-2*PAD); rect.setAttribute('height', H-2*PAD);
  rect.setAttribute('fill','none'); rect.setAttribute('stroke','#ccc'); rect.setAttribute('stroke-width','1');
  svg.appendChild(rect);

  // Points — store tooltip text in data-tip instead of <title>
  pairs.forEach(p => {{
    const c = document.createElementNS(ns,'circle');
    c.setAttribute('cx', scX(p.x)); c.setAttribute('cy', scY(p.y));
    c.setAttribute('r', '5'); c.setAttribute('fill','steelblue'); c.setAttribute('fill-opacity','0.6');
    c.setAttribute('stroke','none'); c.style.cursor = 'pointer';
    c.dataset.tip = p.headline + '\\n' + mx + ': ' + p.x.toFixed(3) + ' bpw\\n' + my + ': ' + p.y.toFixed(3) + ' bpw\\n\u0394: ' + (p.delta >= 0 ? '+' : '') + p.delta.toFixed(3);
    svg.appendChild(c);
  }});

  // Axis labels
  const shortLabel = s => s.length > 22 ? s.slice(0,20)+'\u2026' : s;
  const xl = document.createElementNS(ns,'text');
  xl.setAttribute('x', W/2); xl.setAttribute('y', H-3);
  xl.setAttribute('text-anchor','middle'); xl.setAttribute('font-size','11'); xl.setAttribute('fill','#444');
  xl.textContent = shortLabel(mx) + ' bpw'; svg.appendChild(xl);
  const yl = document.createElementNS(ns,'text');
  yl.setAttribute('transform','rotate(-90)');
  yl.setAttribute('x', -(H/2)); yl.setAttribute('y', 13);
  yl.setAttribute('text-anchor','middle'); yl.setAttribute('font-size','11'); yl.setAttribute('fill','#444');
  yl.textContent = shortLabel(my) + ' bpw'; svg.appendChild(yl);

  // Correlation coefficient + N
  const n = pairs.length;
  let rVal = NaN;
  if (n >= 2) {{
    const mx_ = xs.reduce((a,b)=>a+b,0)/n, my_ = ys.reduce((a,b)=>a+b,0)/n;
    let num=0, dx2=0, dy2=0;
    for (let i=0; i<n; i++) {{
      const dx=xs[i]-mx_, dy=ys[i]-my_;
      num+=dx*dy; dx2+=dx*dx; dy2+=dy*dy;
    }}
    const den = Math.sqrt(dx2*dy2);
    rVal = den ? num/den : 0;
  }}
  const stat = document.createElementNS(ns,'text');
  stat.setAttribute('x', W-PAD-4); stat.setAttribute('y', PAD+14);
  stat.setAttribute('text-anchor','end'); stat.setAttribute('font-size','10'); stat.setAttribute('fill','#444');
  stat.textContent = 'r\u202f=\u202f' + (isNaN(rVal) ? 'n/a' : rVal.toFixed(3)) + ',\u2002N\u202f=\u202f' + n;
  svg.appendChild(stat);
}}

function renderS4Table(pairs, mx, my) {{
  const sorted = [...pairs].sort((a, b) => {{
    if (s4SortCol === 'headline') return s4SortDir * a.headline.localeCompare(b.headline);
    if (s4SortCol === 'x')       return s4SortDir * (a.x - b.x);
    if (s4SortCol === 'y')       return s4SortDir * (a.y - b.y);
    return s4SortDir * (Math.abs(b.delta) - Math.abs(a.delta));
  }});
  document.getElementById('s4-th-x').textContent = mx + ' bpw';
  document.getElementById('s4-th-y').textContent = my + ' bpw';
  const tbody = document.getElementById('s4-tbody');
  tbody.innerHTML = '';
  sorted.forEach(p => {{
    const tr = document.createElement('tr');
    const shortH = p.headline.length > 58 ? p.headline.slice(0,58) + '\u2026' : p.headline;
    const color  = p.delta > 0 ? '#b00' : (p.delta < 0 ? '#060' : '#444');
    const sign   = p.delta > 0 ? '+' : '';
    tr.innerHTML =
      '<td title="' + p.headline.replace(/"/g,'&quot;') + '" style="padding:2px 8px">' + shortH + '</td>' +
      '<td style="padding:2px 8px;text-align:right">' + p.x.toFixed(3) + '</td>' +
      '<td style="padding:2px 8px;text-align:right">' + p.y.toFixed(3) + '</td>' +
      '<td style="padding:2px 8px;text-align:right;color:' + color + '">' + sign + p.delta.toFixed(3) + '</td>';
    tbody.appendChild(tr);
  }});
}}

function updateS4() {{
  const mx   = document.getElementById('s4-mx').value;
  const my   = document.getElementById('s4-my').value;
  const cond = document.getElementById('s4-cond').value;
  const ctx  = document.getElementById('s4-ctx').value;
  const pairs = getS4Pairs(mx, my, cond, ctx);
  drawS4Scatter(pairs, mx, my);
  renderS4Table(pairs, mx, my);
}}

window.sortS4 = function(col) {{
  if (s4SortCol === col) {{ s4SortDir = -s4SortDir; }}
  else {{ s4SortCol = col; s4SortDir = (col === 'headline') ? 1 : -1; }}
  updateS4();
}};

['s4-mx','s4-my','s4-cond','s4-ctx'].forEach(id =>
  document.getElementById(id).addEventListener('change', updateS4)
);

// Custom tooltip with ~250 ms delay (half of browser default ~500 ms)
(function() {{
  const tip = document.getElementById('s4-tip');
  const svg = document.getElementById('s4-svg');
  let timer = null;
  svg.addEventListener('mousemove', function(e) {{
    const el = e.target;
    if (el.tagName === 'circle' && el.dataset.tip) {{
      clearTimeout(timer);
      const cx = e.clientX, cy = e.clientY;
      timer = setTimeout(function() {{
        tip.textContent = el.dataset.tip;
        tip.style.display = 'block';
        const tw = tip.offsetWidth, th = tip.offsetHeight;
        const vw = window.innerWidth, vh = window.innerHeight;
        tip.style.left = (cx + 14 + tw > vw ? cx - tw - 6 : cx + 14) + 'px';
        tip.style.top  = (cy + th + 10 > vh ? cy - th - 6 : cy + 10) + 'px';
      }}, 250);
    }} else {{
      clearTimeout(timer);
      tip.style.display = 'none';
    }}
  }});
  svg.addEventListener('mouseleave', function() {{
    clearTimeout(timer); tip.style.display = 'none';
  }});
}})();

updateS4();
}})();
</script>
""")


# ── Headline rankings (appended to Context and Thinking tab) ──────────────────

def section5(rows: list[dict], models: list[str], html: Html) -> None:
    sep()
    print("HEADLINE RANKINGS  (thinking_pages_asked='none', ctx=0 vs ctx=3)")
    sep()
    html.h3("Headline Rankings (thinking_pages_asked='none', ctx=0)")

    # Collect bpw at ctx=0 and ctx=3 for each (model, headline)
    bpt: dict[str, dict[str, dict[int, float]]] = {m: {} for m in models}
    for r in rows:
        if r["thinking_pages_asked"] != "none":
            continue
        m, hl, ctx, v = r["model"], r["headline"], r["context_days"], r["bits_per_token"]
        if m in bpt:
            bpt[m].setdefault(hl, {})[ctx] = v

    # All headlines present in at least one model at ctx=0
    all_headlines = sorted(
        {hl for m in models for hl, ctxs in bpt[m].items() if 0 in ctxs},
        key=lambda hl: -statistics.mean(
            bpt[m][hl][0] for m in models if hl in bpt[m] and 0 in bpt[m][hl]
        ),
    )

    def _short(m: str) -> str:
        return m.replace("deepseek-r1:", "ds-r1:")

    _DELTA_CAP = 3.0

    def _delta_bg(delta: float) -> str:
        t = min(abs(delta) / _DELTA_CAP, 1.0)
        rb = round(255 * (1 - t))
        return f"rgb(255,{rb},{rb})" if delta > 0 else f"rgb({rb},255,{rb})"

    # Build header: headline, then (bpw, Δctx) pair per model
    th_fixed = '<th>headline</th>'
    th_models = "".join(
        f'<th data-model="{_esc(m)}">{_esc(_short(m))} bpw</th>'
        f'<th data-model="{_esc(m)}">Δ ctx</th>'
        for m in models
    )

    rows_html = ""
    for hl in all_headlines:
        short = hl[:68] + "…" if len(hl) > 68 else hl
        cells = f'<td title="{_esc(hl)}">{_esc(short)}</td>'
        for m in models:
            ctxs = bpt[m].get(hl, {})
            bpw0 = ctxs.get(0)
            bpw3 = ctxs.get(3)
            bpw_str   = f"{bpw0:.2f}" if bpw0 is not None else "—"
            if bpw0 is not None and bpw3 is not None:
                d = bpw3 - bpw0
                delta_str = f"{d:+.2f}"
                bg = _delta_bg(d)
            else:
                delta_str = "—"
                bg = ""
            bg_style = f"background:{bg};" if bg else ""
            cells += (f'<td data-model="{_esc(m)}" style="text-align:right">{_esc(bpw_str)}</td>'
                      f'<td data-model="{_esc(m)}" style="text-align:right;color:#000;{bg_style}">'
                      f'{_esc(delta_str)}</td>')
        rows_html += f"<tr>{cells}</tr>\n"

    html.raw(
        f'<div style="overflow-x:auto">'
        f'<table id="hl-rank-table" style="border-collapse:collapse;font-size:0.85em;white-space:nowrap">'
        f'<thead style="position:sticky;top:0;background:#f5f5f5">'
        f'<tr>{th_fixed}{th_models}</tr></thead>'
        f'<tbody>{rows_html}</tbody></table></div>'
    )
    print(f"  {len(all_headlines)} headlines, {len(models)} models")


# ── Section 6 ─────────────────────────────────────────────────────────────────

def parse_tlp(s: str) -> list[tuple[str, float]]:
    result = []
    for part in s.split("; "):
        part = part.strip()
        if not part:
            continue
        idx = part.rfind(":")
        result.append((part[:idx], float(part[idx + 1:])))
    return result


def group_by_word(
    tokens: list[tuple[str, float]], headline: str
) -> list[tuple[str, float, list[tuple[str, float]]]]:
    """Align tokens to headline words, returning [(word, total_bits, sub_tokens)].

    Works in "flat" (space-stripped) character space to avoid BPE tokens with
    embedded spaces causing false-positive substring matches for short words like
    "A" or "a".

    The token sequence may begin mid-word (prefix-tokenization artifact).  We
    detect the byte-offset anchor where scored_flat starts inside headline_flat,
    then derive each word's exact range in scored_flat from its known position in
    headline_flat.  Words whose range is entirely before the anchor get an empty
    placeholder; words that start before the anchor but end after it get the
    partial tokens that fall within their range.
    """
    import re as _re
    chunks = _re.findall(r"\S+", headline)
    scored_text = "".join(tok for tok, _ in tokens)

    # Strip spaces for positional arithmetic; BPE spaces live at token starts.
    scored_flat   = scored_text.replace(" ", "")
    headline_flat = headline.replace(" ", "")

    # Locate where scored_flat begins within headline_flat.
    anchor = headline_flat.find(scored_flat)
    if anchor == -1:
        # Can't align — fall back to one group per token.
        return [(tok, b, [(tok, b)]) for tok, b in tokens]

    # Word start positions in headline_flat.
    word_starts: list[int] = []
    pos = 0
    for chunk in chunks:
        word_starts.append(pos)
        pos += len(chunk)

    # Cumulative flat-position end for each token (in scored_flat coordinates).
    tok_ends_flat: list[int] = []
    fp = 0
    for tok, _ in tokens:
        fp += len(tok.replace(" ", ""))
        tok_ends_flat.append(fp)

    groups: list[tuple[str, float, list[tuple[str, float]]]] = []
    ti = 0

    for i, chunk in enumerate(chunks):
        # This word's range in scored_flat (may be negative for fully-missing words).
        word_start_s = word_starts[i] - anchor
        word_end_s   = word_start_s + len(chunk)

        if word_end_s <= 0:
            # Entire word precedes the token stream — pure placeholder.
            groups.append((chunk, 0.0, []))
            continue

        # Consume tokens whose flat-end falls within this word's range.
        sub: list[tuple[str, float]] = []
        while ti < len(tokens):
            tok_end = tok_ends_flat[ti]
            if tok_end <= max(word_start_s, 0):
                ti += 1   # token is entirely before this word (shouldn't happen)
                continue
            tok, bits = tokens[ti]
            sub.append((tok, bits))
            ti += 1
            if tok_ends_flat[ti - 1] >= word_end_s:
                break

        total = sum(b for _, b in sub)
        groups.append((chunk, total, sub))

    # Any leftover tokens go into the last group.
    while ti < len(tokens):
        tok, bits = tokens[ti]
        if groups:
            word, total, sub = groups[-1]
            groups[-1] = (word + tok, total + bits, sub + [(tok, bits)])
        else:
            groups.append((tok, bits, [(tok, bits)]))
        ti += 1

    return groups


def section6(rows: list[dict], models: list[str], ref_model: str, html: Html) -> None:
    sep()
    print("SECTION 6 — TOKEN-LEVEL BREAKDOWN")
    if _use_color:
        gradient = "".join(f"{_bits_color(b)}{b:>3.0f}b{RESET}" for b in range(0, 21, 1))
        print(f"  Color key (0–20 bits): {gradient}")
    caveat = (
        "Note: terminal colors are per-token; HTML colors are per-word (sum of sub-token bits), "
        "making cross-model comparison more meaningful. "
        "Summary figure is bits per word (bpw = total bits / word count), comparable across tokenizers."
    )
    print(f"  {caveat}")
    sep()
    html.raw('<div class="sticky-header">')
    html.h2("Section 6 — Word-level and Token-level", sid="s6")
    gradient = "".join(
        f'<span style="color:rgb{_bits_rgb(b)};font-weight:bold">{b:.0f}b </span>'
        for b in range(0, 21, 1)
    )
    html._add(
        f'<p style="margin:.3em 0 0"><span style="font-family:monospace">{gradient}</span><br>'
        f'Cell background &amp; border = word-level surprise (sum of sub-token bits), comparable across tokenizers.<br>'
        f'Sub-token text = per-token surprise. Hover a word for exact bits. Use the sidebar to filter.</p>'
    )
    html.raw('</div>')

    conditions    = sorted(set(r["thinking_pages_asked"] for r in rows))
    ctx_days_list = sorted(set(r["context_days"]   for r in rows))
    html.set_sidebar_dims(models, conditions, ctx_days_list)

    # Build lookup: (model, condition, ctx_days) -> {headline: row}
    by_key: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        key = (r["model"], r["thinking_pages_asked"], r["context_days"])
        by_key.setdefault(key, {})[r["headline"]] = r

    all_headlines = sorted(set(r["headline"] for r in rows))

    def sort_key(h: str) -> float:
        r = by_key.get((ref_model, "none", 0), {}).get(h)
        return -(r["bits"] / max(1, len(h.split()))) if r else 0.0
    headlines = sorted(all_headlines, key=sort_key)

    for hl in headlines:
        print(hl)
        n_words = max(1, len(hl.split()))
        html._add('<div class="hl-group">')
        html._add(f'<p class="hl-heading">{_esc(hl)}</p>')

        flat_rows = []
        for m in models:
            for cond in conditions:
                for ctx in ctx_days_list:
                    r = by_key.get((m, cond, ctx), {}).get(hl)
                    if r is None:
                        continue
                    tokens = parse_tlp(r["token_logprobs"])
                    bpw    = r["bits"] / n_words
                    if cond == "none" and ctx == 0:
                        colored = " ".join(f"{_bits_color(b)}{tok}{RESET}({b:.1f})" for tok, b in tokens)
                        print(f"  {m:25s} ({bpw:.2f} bpw): {colored}")
                    flat_rows.append((m, ctx, cond, bpw, tokens))

        if flat_rows:
            html.token_table(hl, flat_rows)

        html._add('</div>')
        print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    rows      = load()
    models    = sorted(set(r["model"] for r in rows))
    ref_model = models[0]
    html      = Html()

    sections = [
        (section1, (rows, html)),
        (section3, (rows, html, models)),
        (section4, (rows, models, ref_model, html)),
        (section6, (rows, models, ref_model, html)),
    ]
    for i, (fn, args) in enumerate(sections):
        tab_id = f"tab-s{i + 1}"
        display = "" if i == 0 else ' style="display:none"'
        html.raw(f'<div class="tab-section" id="{tab_id}"{display}>')
        fn(*args)
        html.raw('</div>')

    html.write(HTML_OUT)


if __name__ == "__main__":
    main()
