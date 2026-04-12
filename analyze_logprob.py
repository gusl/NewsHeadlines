#!/usr/bin/env python3
"""Analyze logprob experiment results.

Sections:
  1. Dataset overview
  2. Condition comparison (reference model, all context days pooled)
  3. Context window effects (mean bpt by model/condition/ctx_days)
  4. Model comparison (condition='none' only)
  5. Headline-level analysis (per-model rankings, none/ctx=0)
  6. Token-level breakdown (condition='none', ctx=0, all models)

Outputs to terminal (ANSI color) and logprob_analysis.html.
"""

import colorsys
import csv
import html as _html_lib
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DATA     = Path("/Users/gusl/my-drive/Projects/NewsHeadlines_data/logprob_results.csv")
HTML_OUT = Path("/Users/gusl/my-drive/Projects/NewsHeadlines_data/logprob_analysis.html")

COND_ORDER = ["none", "minimal", "better", "superforecasting"]
_BITS_MAX  = 25.0   # bits value that saturates to full red

# ── Color helpers (shared by terminal and HTML) ────────────────────────────────

def _bits_rgb(bits: float) -> tuple[int, int, int]:
    """Map bits → rainbow RGB: blue (unsurprising) → red (surprising)."""
    t   = max(0.0, min(bits / _BITS_MAX, 1.0))
    hue = (1.0 - t) * 240.0 / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)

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
                    model_rows: list[tuple[str, float, list[tuple[str, float]] | None]],
                    show_heading: bool = True,
                    condition: str = "",
                    ctx: int = 0) -> None:
        """Render one headline as a word-aligned table.

        Columns = words; rows = models.  Each cell shows the sub-tokens that
        model used for that word (colored individually) plus the word-level
        total bits at the bottom.  Background tint and top border reflect the
        word-level color so different tokenizations of the same word still
        share the same hue.
        """
        import re as _re
        words = _re.findall(r'\S+', headline)

        # Build per-model word groups; fall back gracefully on missing data
        grouped: list[tuple[str, float, list[tuple[str, float, list[tuple[str, float]]]]]] = []
        for model_name, bpt, tokens in model_rows:
            if tokens is None:
                grouped.append((model_name, bpt, []))
            else:
                grouped.append((model_name, bpt, group_by_word(tokens, headline)))

        # Header row: one <th> per word
        ths = '<th>bpw</th>' + "".join(f'<th>{_esc(w)}</th>' for w in words)

        # Body rows
        body_rows = []
        for model_name, bpt, word_groups in grouped:
            cells = [f'<td class="mname" data-bpw="{bpt:.4f}">{_esc(model_name)}<br><span style="color:#999;font-weight:normal">{bpt:.2f} bpw</span></td>']
            if not word_groups:
                cells += [f'<td><em>—</em></td>'] * len(words)
            else:
                for _word, total_bits, sub in word_groups:
                    if not sub:
                        cells.append('<td class="missing-word"><div class="cell-bits">—</div></td>')
                        continue
                    ri, gi, bi = _bits_rgb(total_bits)
                    bg    = f"rgba({ri},{gi},{bi},0.12)"
                    border= f"rgb({ri},{gi},{bi})"
                    style = f'style="background:{bg};border-top:3px solid {border}"'
                    sub_tip = " | ".join(f"{t}:{tb:.1f}b" for t, tb in sub)
                    # Individual token spans colored by their own bits; full info in every tooltip
                    tok_spans = "·".join(
                        f'<span style="color:rgb{_bits_rgb(tb)}" title="{_esc(sub_tip)}">{_esc(t)}</span>'
                        for t, tb in sub
                    )
                    cells.append(
                        f'<td {style} title="{_esc(sub_tip)}">'
                        f'<div class="cell-toks">{tok_spans}</div>'
                        f'<div class="cell-bits">{total_bits:.1f}b</div>'
                        f'</td>'
                    )
            body_rows.append(
                f'<tr data-model="{_esc(model_name)}"'
                f' data-condition="{_esc(condition)}"'
                f' data-context="{ctx}">'
                + "".join(cells) + "</tr>"
            )

        html_str = (
            (f'<p class="hl-heading">{_esc(headline)}</p>' if show_heading else '')
            + f'<table class="no-sort token-table">'
            f'<thead><tr>{ths}</tr></thead>'
            f'<tbody>{"".join(body_rows)}</tbody>'
            f'</table>'
        )
        self._add(html_str)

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
.dim-order-item { display: block; margin: .25em 0; cursor: grab; user-select: none;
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
                        padding: 0 1em 1em; box-sizing: border-box; margin: 0; }
/* Sticky section heading — top: 0 is the top of the scrollable pane */
.tab-section > h2:first-of-type { position: sticky; top: 0; z-index: 150;
  background: #fff; margin: 0 0 .5em; padding: .4em 0; border-bottom: 1px solid #ccc; }
/* Sticky header block (h2 + legend) used by §6 */
.sticky-header { position: sticky; top: 0; z-index: 150; background: #fff;
  padding-bottom: .4em; border-bottom: 1px solid #ccc; margin-bottom: .5em; }
.sticky-header h2 { margin: 0 0 .2em; padding: .4em 0 0; border: none; }
"""
        # Build sidebar HTML
        def _cb_group(title: str, cls: str, items: list, val_fn=str) -> str:
            checks = "\n".join(
                f'<label title="{_esc(val_fn(v))}">'
                f'<input type="checkbox" class="{cls}" value="{_esc(val_fn(v))}" checked> '
                f'{_esc(val_fn(v))}</label>'
                for v in items
            )
            return (
                f'<div class="sidebar-section">'
                f'<div class="sidebar-title"><span>{_esc(title)}</span>'
                f'<button class="sidebar-btn btn-all" data-group="{cls}">all</button>'
                f'<button class="sidebar-btn btn-none" data-group="{cls}">none</button>'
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
                + _cb_group("Models",     "filter-model", self._sidebar_models)
                + _cb_group("Conditions", "filter-cond",  self._sidebar_conds)
                + f'<div class="sidebar-section">'
                  f'<div class="sidebar-title"><span>Context days</span>'
                  f'<button class="sidebar-btn btn-all" data-group="filter-ctx">all</button>'
                  f'<button class="sidebar-btn btn-none" data-group="filter-ctx">none</button>'
                  f'</div>'
                  f'{ctx_checks}'
                  f'</div>'
                + '<div class="sidebar-section">'
                  '<div class="sidebar-title"><span>§6 Dim Order</span></div>'
                  '<div id="dim-order-list">'
                  '<label class="dim-order-item" data-dim="condition" draggable="true">condition</label>'
                  '<label class="dim-order-item" data-dim="ctx" draggable="true">ctx</label>'
                  '<label class="dim-order-item" data-dim="model" draggable="true">model</label>'
                  '</div>'
                  '<div style="font-size:.7em;color:#888;margin-top:.3em">top = outer &middot; bottom = rows</div>'
                  '</div>'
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

        // Show/hide model rows within token tables
        document.querySelectorAll('.token-table tbody tr[data-model]').forEach(tr => {
            tr.style.display = activeModels.has(tr.dataset.model) ? '' : 'none';
        });

        // Show/hide token-wrap divs based on whether any row inside is visible
        // (works regardless of current dim order)
        document.querySelectorAll('.token-wrap').forEach(wrap => {
            const rows = [...wrap.querySelectorAll('tr[data-model]')];
            const anyVisible = rows.some(tr =>
                activeModels.has(tr.dataset.model) &&
                activeConds.has(tr.dataset.condition) &&
                activeCtx.has(tr.dataset.context)
            );
            wrap.style.display = anyVisible ? '' : 'none';
        });

        // Hide hl-group when all its token-wraps are hidden
        document.querySelectorAll('.hl-group').forEach(group => {
            const anyVisible = [...group.querySelectorAll('.token-wrap')].some(w => w.style.display !== 'none');
            group.style.display = anyVisible ? '' : 'none';
        });
        // Show/hide dim-outer-wrap: check its own key against active filters, then inner wraps
        document.querySelectorAll('.dim-outer-wrap').forEach(outer => {
            const dim = outer.dataset.dim, val = outer.dataset.val;
            let keyActive = true;
            if (dim === 'model')     keyActive = activeModels.has(val);
            else if (dim === 'condition') keyActive = activeConds.has(val);
            else if (dim === 'ctx')  keyActive = activeCtx.has(val);
            const anyInner = keyActive &&
                [...outer.querySelectorAll('.token-wrap')].some(w => w.style.display !== 'none');
            outer.style.display = anyInner ? '' : 'none';
        });
    }

    document.querySelectorAll('.filter-model, .filter-cond, .filter-ctx').forEach(cb => {
        cb.addEventListener('change', applyFilters);
    });

    document.querySelectorAll('.btn-all').forEach(btn => {
        btn.addEventListener('click', function () {
            document.querySelectorAll('.' + this.dataset.group).forEach(cb => { cb.checked = true; });
            applyFilters();
        });
    });
    document.querySelectorAll('.btn-none').forEach(btn => {
        btn.addEventListener('click', function () {
            document.querySelectorAll('.' + this.dataset.group).forEach(cb => { cb.checked = false; });
            applyFilters();
        });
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

// ── Section 6 token-table column sort (bpw or per-word bits) ─────────────────
function attachTokenTableSort(table) {
    const ths = [...table.querySelectorAll('thead th')];
    ths.forEach((th, col) => {
        th.addEventListener('click', () => {
            const tbody = table.querySelector('tbody');
            if (!tbody) return;
            const rows = [...tbody.querySelectorAll('tr')];
            const asc = !th.classList.contains('sorted-asc');
            ths.forEach(h => h.classList.remove('sorted-asc', 'sorted-desc'));
            th.classList.add(asc ? 'sorted-asc' : 'sorted-desc');
            rows.sort((a, b) => {
                let av, bv;
                if (col === 0) {
                    av = parseFloat(a.cells[0]?.dataset.bpw) || 0;
                    bv = parseFloat(b.cells[0]?.dataset.bpw) || 0;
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

// ── Section 6 dimension reordering ───────────────────────────────────────────
function currentDimOrder() {
    return [...document.querySelectorAll('#dim-order-list .dim-order-item')]
        .map(el => el.dataset.dim);
}

function regroupSection6(dims) {
    const [dim0, dim1, dim2] = dims;
    const getDimVal = (tr, dim) => dim === 'ctx' ? tr.dataset.context : tr.dataset[dim];
    const fmtLabel = (dim, val) => {
        if (dim === 'ctx') return val === '0' ? 'ctx=no context' : `ctx=${val} day${val === '1' ? '' : 's'}`;
        return `${dim}=${val}`;
    };

    document.querySelectorAll('.hl-group').forEach(group => {
        const allRows = [...group.querySelectorAll('.token-table tbody tr[data-model]')];
        if (!allRows.length) return;
        const origThead = group.querySelector('.token-table thead');
        if (!origThead) return;

        // Remove existing wrappers (keep .hl-heading)
        group.querySelectorAll('.token-wrap, .dim-outer-wrap').forEach(w => w.remove());

        // Stable ordering: sort by (dim0_val, dim1_val, dim2_val)
        const dimOrder = {};
        const allDimVals = (dim) => {
            const seen = new Set(); const out = [];
            for (const tr of allRows) { const v = getDimVal(tr, dim); if (!seen.has(v)) { seen.add(v); out.push(v); } }
            return out;
        };
        const d0vals = allDimVals(dim0), d1vals = allDimVals(dim1);

        // Group by (dim0_val, dim1_val)
        const outerMap = new Map();
        for (const v of d0vals) outerMap.set(v, new Map());
        for (const v of d0vals) for (const v1 of d1vals) outerMap.get(v).set(v1, []);
        for (const tr of allRows) {
            const k0 = getDimVal(tr, dim0), k1 = getDimVal(tr, dim1);
            outerMap.get(k0)?.get(k1)?.push(tr);
        }

        // Rebuild DOM
        for (const [k0, innerMap] of outerMap) {
            const outerDiv = document.createElement('div');
            outerDiv.className = 'dim-outer-wrap';
            outerDiv.dataset.dim = dim0;
            outerDiv.dataset.val = k0;
            const outerLabel = document.createElement('div');
            outerLabel.className = 'wrap-label wrap-label-outer';
            outerLabel.textContent = fmtLabel(dim0, k0);
            outerDiv.appendChild(outerLabel);

            let hasAnyInner = false;
            for (const [k1, rows] of innerMap) {
                if (!rows.length) continue;
                hasAnyInner = true;

                // Update mname cells to show dim2 label
                rows.forEach(tr => {
                    const mname = tr.querySelector('td.mname');
                    if (mname) {
                        const val = getDimVal(tr, dim2);
                        const bpw = parseFloat(mname.dataset.bpw);
                        const display = dim2 === 'ctx'
                            ? (val === '0' ? 'no context' : `${val}d`)
                            : val;
                        mname.innerHTML = `${display}<br><span style="color:#999;font-weight:normal">${bpw.toFixed(2)} bpw</span>`;
                    }
                });

                const wrap = document.createElement('div');
                wrap.className = 'token-wrap';
                // Keep all 3 data attrs from first row (for applyFilters)
                wrap.dataset.condition = rows[0].dataset.condition;
                wrap.dataset.context   = rows[0].dataset.context;
                wrap.dataset.model     = rows[0].dataset.model;

                const innerLabel = document.createElement('div');
                innerLabel.className = 'wrap-label';
                innerLabel.textContent = fmtLabel(dim1, k1);
                wrap.appendChild(innerLabel);

                const table = document.createElement('table');
                table.className = 'no-sort token-table';
                table.appendChild(origThead.cloneNode(true));
                const tbody = document.createElement('tbody');
                rows.forEach(r => tbody.appendChild(r));
                table.appendChild(tbody);
                attachTokenTableSort(table);

                wrap.appendChild(table);
                outerDiv.appendChild(wrap);
            }
            if (hasAnyInner) group.appendChild(outerDiv);
        }
    });
    applyFilters();
}

// ── Dim-order drag-and-drop ───────────────────────────────────────────────────
(function () {
    const list = document.getElementById('dim-order-list');
    if (!list) return;
    let dimDragSrc = null;

    const clearDimIndicators = () =>
        list.querySelectorAll('.drag-before, .drag-after')
            .forEach(el => el.classList.remove('drag-before', 'drag-after'));

    list.querySelectorAll('.dim-order-item').forEach(item => {
        item.addEventListener('dragstart', e => {
            dimDragSrc = item;
            e.dataTransfer.effectAllowed = 'move';
        });
        item.addEventListener('dragover', e => {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
            if (item === dimDragSrc) return;
            clearDimIndicators();
            const rect = item.getBoundingClientRect();
            item.classList.add(e.clientY < rect.top + rect.height / 2 ? 'drag-before' : 'drag-after');
        });
        item.addEventListener('dragleave', () => item.classList.remove('drag-before', 'drag-after'));
        item.addEventListener('drop', e => {
            e.preventDefault();
            if (!dimDragSrc || dimDragSrc === item) { clearDimIndicators(); return; }
            const before = item.classList.contains('drag-before');
            clearDimIndicators();
            list.insertBefore(dimDragSrc, before ? item : item.nextSibling);
            regroupSection6(currentDimOrder());
        });
        item.addEventListener('dragend', () => { clearDimIndicators(); dimDragSrc = null; });
    });
})();

// ── Tab switching ─────────────────────────────────────────────────────────────
(function () {
    const btns = document.querySelectorAll('.tab-btn');
    btns.forEach(btn => {
        btn.addEventListener('click', function () {
            btns.forEach(b => b.classList.remove('active'));
            this.classList.add('active');
            document.querySelectorAll('.tab-section').forEach(s => {
                s.style.display = s.id === this.dataset.tab ? '' : 'none';
            });
            const pane = document.querySelector('.content-with-sidebar');
            if (pane) pane.scrollTop = 0;
        });
    });
})();
"""
        tab_bar_html = (
            '<div class="tab-bar">'
            '<button class="tab-btn active" data-tab="tab-s1">Dataset Overview</button>'
            '<button class="tab-btn" data-tab="tab-s2">Condition Comparison</button>'
            '<button class="tab-btn" data-tab="tab-s3">Context Window Effects</button>'
            '<button class="tab-btn" data-tab="tab-s4">Model Comparison</button>'
            '<button class="tab-btn" data-tab="tab-s5">Headline-Level Analysis</button>'
            '<button class="tab-btn" data-tab="tab-s6">Word &amp; Token Level</button>'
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
        r["bits_per_token"] = float(r["bits_per_token"])
        r["bits"]           = float(r["bits"])
        r["context_days"]   = int(r["context_days"])
    return rows


# ── Section 1 ─────────────────────────────────────────────────────────────────

def section1(rows: list[dict], html: Html) -> None:
    sep()
    print("SECTION 1 — DATASET OVERVIEW")
    sep()
    html.h2("Section 1 — Dataset Overview", sid="s1")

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
        conds = sorted(set(r["condition_name"] for r in mrows))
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
    html.h2(f"Section 2 — Condition Comparison ({ref_model}, all context days pooled)", sid="s2")

    tl            = [r for r in rows if r["model"] == ref_model]
    baseline_mean = statistics.mean(r["bits_per_token"] for r in tl if r["condition_name"] == "none")

    tbl = []
    for cond in COND_ORDER:
        vals = [r["bits_per_token"] for r in tl if r["condition_name"] == cond]
        if not vals:
            continue
        m   = statistics.mean(vals)
        med = statistics.median(vals)
        delta = m - baseline_mean
        tbl.append([cond, str(len(vals)), f"{m:.3f}", f"{med:.3f}", f"{delta:+.3f}"])

    table(["condition", "N", "mean bpw", "median bpw", "Δ vs none"], tbl)
    html.table(["condition", "N", "mean bpw", "median bpw", "Δ vs none"], tbl,
               row_attrs=[{"data-condition": row[0]} for row in tbl])
    print()
    best = min(tbl, key=lambda r: float(r[2]))
    msg  = f"Lowest mean bpw: condition='{best[0]}' at {best[2]} bpw  (Δ={best[4]})"
    print(f"  {msg}")
    html.p(msg)
    print()


# ── Section 3 ─────────────────────────────────────────────────────────────────

def section3(rows: list[dict], html: Html) -> None:
    sep()
    print("SECTION 3 — CONTEXT WINDOW EFFECTS  (mean bpw by model / condition / ctx_days)")
    sep()
    html.h2("Section 3 — Context Window Effects (mean bpw by model / condition / ctx_days)", sid="s3")

    groups: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["model"], r["condition_name"])][r["context_days"]].append(r["bits_per_token"])

    ctx_list   = [0, 1, 2, 3]
    header     = ["model", "condition"] + [f"ctx={c}" for c in ctx_list] + ["Δ (3-0)"]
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
    html.table(header, tbl,
               row_attrs=[{"data-model": row[0], "data-condition": row[1]} for row in tbl])
    print()
    if best_key:
        msg = (f"Largest context benefit: model='{best_key[0]}' condition='{best_key[1]}' "
               f"(bpw drops {best_delta:+.3f} from ctx=0 to ctx=3)")
        print(f"  {msg}")
        html.p(msg)
    print()


# ── Section 4 ─────────────────────────────────────────────────────────────────

def section4(rows: list[dict], models: list[str], ref_model: str, html: Html) -> None:
    sep()
    print("SECTION 4 — MODEL COMPARISON  (condition='none' only)")
    sep()
    html.h2("Section 4 — Model Comparison (condition='none' only)", sid="s4")

    none_rows = [r for r in rows if r["condition_name"] == "none"]
    by_model  = {m: [r for r in none_rows if r["model"] == m] for m in models}

    # Mean bpt at ctx=0
    print("  Mean bpt at context_days=0:")
    html.h3("Mean bpw at context_days=0")
    tbl = []
    for m in models:
        vals     = [r["bits_per_token"] for r in by_model[m] if r["context_days"] == 0]
        mean_bpt = statistics.mean(vals) if vals else float("nan")
        tbl.append([m, str(len(vals)), f"{mean_bpt:.3f}"])
    table(["model", "N", "mean bpw"], tbl)
    html.table(["model", "N", "mean bpw"], tbl,
               row_attrs=[{"data-model": m} for m in models])
    print()

    # Per-headline means
    headlines = sorted(set(r["headline"] for r in none_rows))
    by_hl: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in models}
    for r in none_rows:
        by_hl[r["model"]][r["headline"]].append(r["bits_per_token"])

    # Pearson r correlation matrix
    short = [m.replace("deepseek-r1:", "ds-r1:") for m in models]
    corr: dict[tuple[int, int], float] = {}
    for i, m1 in enumerate(models):
        for j, m2 in enumerate(models):
            if i == j:
                corr[(i, j)] = 1.0
            elif (j, i) in corr:
                corr[(i, j)] = corr[(j, i)]
            else:
                shared    = [h for h in headlines if by_hl[m1][h] and by_hl[m2][h]]
                m1_means  = [statistics.mean(by_hl[m1][h]) for h in shared]
                m2_means  = [statistics.mean(by_hl[m2][h]) for h in shared]
                corr[(i, j)] = pearson(m1_means, m2_means) if shared else float("nan")

    print("  Pearson r (per-headline mean bpw, condition='none'):")
    html.h3("Pearson r correlation matrix (per-headline mean bpw, condition='none')")
    corr_header = [""] + short
    corr_tbl    = [[s] + [f"{corr[(i, j)]:.3f}" for j in range(len(models))]
                   for i, s in enumerate(short)]
    table(corr_header, corr_tbl)
    html.table(corr_header, corr_tbl)
    print()

    # Top-5 disagreements: ref vs each other model
    other_models = [m for m in models if m != ref_model]
    for other in other_models:
        ref_hl   = by_hl[ref_model]
        shared   = [h for h in headlines if ref_hl[h] and by_hl[other][h]]
        ref_m    = [statistics.mean(ref_hl[h]) for h in shared]
        other_m  = [statistics.mean(by_hl[other][h]) for h in shared]
        diffs    = sorted(
            zip([abs(r - o) for r, o in zip(ref_m, other_m)], shared, ref_m, other_m),
            reverse=True,
        )
        title = f"Top 5 disagreements ({ref_model} vs {other})"
        print(f"  {title}:")
        html._add(f'<div class="model-block" data-model="{_esc(other)}">')
        html.h3(title)
        tbl = []
        for diff, h, r_bpt, o_bpt in diffs[:5]:
            short_h = h[:50] + "…" if len(h) > 50 else h
            tbl.append([short_h, f"{r_bpt:.2f}", f"{o_bpt:.2f}", f"{diff:.2f}"])
        table(["headline", ref_model[:12], other[:12], "|Δ|"], tbl)
        html.table(["headline", ref_model, other, "|Δ|"], tbl)
        html._add('</div>')
        print()


# ── Section 5 ─────────────────────────────────────────────────────────────────

def section5(rows: list[dict], models: list[str], html: Html) -> None:
    sep()
    print("SECTION 5 — HEADLINE-LEVEL ANALYSIS  (condition='none', ctx=0)")
    sep()
    html.h2("Section 5 — Headline-Level Analysis (condition='none', ctx=0)", sid="s5")

    bpt0: dict[str, dict[str, float]] = {m: {} for m in models}
    for r in rows:
        if r["condition_name"] == "none" and r["context_days"] == 0:
            bpt0[r["model"]][r["headline"]] = r["bits_per_token"]

    def ctx_delta(model: str, headline: str) -> float:
        v0 = [r["bits_per_token"] for r in rows
              if r["headline"] == headline and r["model"] == model
              and r["condition_name"] == "none" and r["context_days"] == 0]
        v3 = [r["bits_per_token"] for r in rows
              if r["headline"] == headline and r["model"] == model
              and r["condition_name"] == "none" and r["context_days"] == 3]
        return (v3[0] - v0[0]) if v0 and v3 else float("nan")

    # Per-model rankings
    for m in models:
        ranked = sorted(bpt0[m].items(), key=lambda x: -x[1])
        title  = f"Headline ranking — {m} (none / ctx=0)"
        print(f"  {title}")
        html._add(f'<div class="model-block" data-model="{_esc(m)}">')
        html.h3(title)
        tbl = []
        for rank, (hl, bpt) in enumerate(ranked, 1):
            d     = ctx_delta(m, hl)
            short = hl[:62] + "…" if len(hl) > 62 else hl
            tbl.append([str(rank), f"{bpt:.2f}",
                        f"{d:+.2f}" if not math.isnan(d) else "—", short])
        table(["#", "bpw", "Δ ctx(3-0)", "headline"], tbl)
        html.table(["#", "bpw", "Δ ctx(3-0)", "headline"], tbl)
        html._add('</div>')
        print()

    # Context benefit per model
    print("  Context benefit by model (none condition, ctx=0→3, top-5 drops per model):")
    html.h3("Context benefit by model (none, ctx=0→3, top-5 drops)")
    for m in models:
        headlines_m = list(bpt0[m].keys())
        deltas      = sorted(
            [(ctx_delta(m, hl), hl) for hl in headlines_m if not math.isnan(ctx_delta(m, hl))]
        )
        print(f"    {m}")
        html._add(f'<div class="model-block" data-model="{_esc(m)}">')
        html.h3(m)
        tbl = []
        for d, hl in deltas[:5]:
            short = hl[:58] + "…" if len(hl) > 58 else hl
            tbl.append([short, f"{d:+.2f}"])
        table(["headline", "Δ bpw (ctx 3-0)"], tbl)
        html.table(["headline", "Δ bpw (ctx 3-0)"], tbl)
        html._add('</div>')
        print()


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
        gradient = "".join(f"{_bits_color(b)}{b:>3.0f}b{RESET}" for b in range(0, 26, 2))
        print(f"  Color key (0–25 bits): {gradient}")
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
        for b in range(0, 26, 1)
    )
    html._add(
        f'<p style="margin:.3em 0 0"><span style="font-family:monospace">{gradient}</span><br>'
        f'Cell background &amp; border = word-level surprise (sum of sub-token bits), comparable across tokenizers.<br>'
        f'Sub-token text = per-token surprise. Hover a word for exact bits. Use the sidebar to filter.</p>'
    )
    html.raw('</div>')

    conditions    = sorted(set(r["condition_name"] for r in rows))
    ctx_days_list = sorted(set(r["context_days"]   for r in rows))
    html.set_sidebar_dims(models, conditions, ctx_days_list)

    # Build lookup: (model, condition, ctx_days) -> {headline: row}
    by_key: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        key = (r["model"], r["condition_name"], r["context_days"])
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

        for cond in conditions:
            for ctx in ctx_days_list:
                model_rows = []
                has_any = False
                for m in models:
                    r = by_key.get((m, cond, ctx), {}).get(hl)
                    if r is None:
                        model_rows.append((m, 0.0, None))
                    else:
                        has_any = True
                        tokens = parse_tlp(r["token_logprobs"])
                        bpw    = r["bits"] / n_words
                        if cond == "none" and ctx == 0:
                            colored = " ".join(f"{_bits_color(b)}{tok}{RESET}({b:.1f})" for tok, b in tokens)
                            print(f"  {m:25s} ({bpw:.2f} bpw): {colored}")
                        model_rows.append((m, bpw, tokens))

                if not has_any:
                    continue

                ctx_label = "no context" if ctx == 0 else f"{ctx} day{'s' if ctx != 1 else ''}"
                label = (f"condition={cond} · ctx={ctx_label}"
                         if len(conditions) > 1 else f"ctx={ctx_label}")
                html._add(f'<div class="token-wrap" data-condition="{_esc(cond)}" data-context="{ctx}">')
                html._add(f'<div class="wrap-label">{_esc(label)}</div>')
                html.token_table(hl, model_rows, show_heading=False, condition=cond, ctx=ctx)
                html._add('</div>')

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
        (section2, (rows, ref_model, html)),
        (section3, (rows, html)),
        (section4, (rows, models, ref_model, html)),
        (section5, (rows, models, html)),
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
