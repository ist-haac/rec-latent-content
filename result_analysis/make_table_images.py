"""
Generate SVG (or PNG/PDF) versions of the H1-H4 result tables (Top@10 and Top@20) shown in index.html.

Reads docs/ML1M_{hp}.csv and docs/DBBOOK_{hp}.csv, rebuilds the same tables as the
web page (best values highlighted, significance stars, effect size and CI rows) and
renders each table as a single image/page with headless Google Chrome.
Also renders the Borda counts (docs/borda_*.csv) as docs/borda_top{k}.svg.
SVG output is converted from the (vector) PDF with pdftocairo (brew install poppler).

Usage (from the repository root):
    python3 result_analysis/make_table_images.py [--format svg|png|pdf] [--out docs]
"""
import argparse
import csv
import math
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / 'docs'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
PDFTOCAIRO = 'pdftocairo'
PAGE_WIDTH = 1600  # CSS px
PNG_SCALE = 3  # device pixel ratio of the PNGs

HYPOTHESES = {
    'h1': 'H1: Improvement from Aspect Names',
    'h2': 'H2: Improvement from Aspect Interpretations',
    'h3': 'H3: Improvement from Aspect Manifestations',
    'h4': 'H4: Improvement from Aspect Names, Interpretations and Manifestations',
}
CUTOFFS = [10, 20]
MODELS = ['VBPR', 'MMGCN', 'SLMRec', 'LATTICE', 'FREEDOM', 'DRAGON', 'SMORE', 'PGL', 'MSCA']

METRICS = {
    'Accuracy': {'precision': 'Precision', 'recall': 'Recall', 'ndcg': 'nDCG', 'hit': 'HitRate'},
    'Beyond Accuracy': {'epc': 'EPC', 'gini': '1-Gini'},
}
METRIC_KEYS = [m for group in METRICS.values() for m in group]

CONFIGS_STR = {
    'genres': 'G', 'plot': 'P', 'aspect': 'A',
    'definition': 'I', 'manifestation': 'M',
    'genres_plot': 'GP', 'aspect_definition_manifestation': 'AIM',
}
GROUP_DICT = {
    'genres': ['genres', 'genres+aspect', 'genres+definition', 'genres+manifestation'],
    'plot': ['plot', 'plot+aspect', 'plot+definition', 'plot+manifestation'],
    'genres_plot': ['genres_plot', 'genres_plot+aspect', 'genres_plot+definition',
                    'genres_plot+manifestation', 'genres_plot+aspect_definition_manifestation'],
}
LEGEND_CONFIGS = {
    'all': '<b>G</b> denotes <b>Genres</b>, <b>P</b> denotes <b>Plots</b>',
    'h1': '<b>A</b> denotes <b>Aspect Names</b>',
    'h2': '<b>I</b> denotes <b>Aspect Interpretations</b>',
    'h3': '<b>M</b> denotes <b>Aspect Manifestations</b>',
    'h4': '<b>A, I, M</b> denote, respectively, <b>Aspect Names, Aspect Interpretations</b>, '
          'and <b>Aspect Manifestations</b>',
}

CSS = """
* { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
html, body { background: #fff; }
body { font-family: 'Fira Sans', 'Helvetica Neue', Arial, sans-serif; margin: 0; padding: 20px;
       width: PAGE_WIDTHpx; box-sizing: border-box; color: #222; }
h1 { font-size: 18px; margin: 0 0 4px 0; color: #0c5460; }
.legend { font-size: 11px; margin-bottom: 8px; }
.legend-box { display: inline-block; width: 14px; height: 10px; border: 1px solid #999;
              vertical-align: middle; margin: 0 4px 0 10px; }
table { width: 100%; text-align: center; border-collapse: collapse; font-size: 12px; }
th { background-color: #e7f1f2; color: #0c5460; padding: 5px 3px; border: 1px solid #555; font-weight: 600; }
td { padding: 3px 3px; border: 1px solid #ddd; }
.dataset-header { font-size: 12px; }
.model-col { background-color: #e9ecef; font-weight: bold; font-size: 13px; }
.config-col { background-color: #f8f9fa; font-weight: bold; }
.model-row-first td { border-top: 3px double #555; }
.model-row-last td { border-bottom: 3px double #555; }
.group-separator td { border-bottom: 2px solid #555; }
.best-ml1m { background-color: #cce5ff; font-weight: bold; }
.best-dbbook { background-color: #ffe6cc; font-weight: bold; }
.es-ci-row td { font-size: 10px; color: #666; background-color: #f9f9f9; }
.es-ci-row td.model-col { font-size: 13px; color: #222; background-color: #e9ecef; }
""".replace("PAGE_WIDTH", str(PAGE_WIDTH))


def parse_value(v):
    """Same semantics as parseCSV in index.html: numeric strings -> float, else keep the string."""
    if v == '':
        return ''
    try:
        return float(v)
    except ValueError:
        return v


def load_csv(path):
    with open(path, newline='') as f:
        return [{k: parse_value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def is_num(v):
    return isinstance(v, float) and not math.isnan(v)


def filter_df(df, model, group):
    return [r for r in df if r['model'] == model and r['config'] in GROUP_DICT[group]]


def best_values(rows, k):
    best = {}
    for m in METRIC_KEYS:
        col = f'{m}@{k}'
        values = [r[col] for r in rows if is_num(r.get(col))]
        if values:
            best[col] = max(values)
    return best


def shorten_config(config):
    return ''.join(CONFIGS_STR.get(p, p) for p in config.split('+'))


def format_value(value, pval):
    if not is_num(value):
        return '-'
    out = f'{value:.4f}'
    if isinstance(pval, str) and pval:
        out += '★' * len(pval.replace('(', '').replace(')', ''))
    return out


def format_es(value):
    if not is_num(value) or value == 0.0:
        return ''
    return f'{value:.4f}'


def format_ci(value):
    if value in (None, ''):
        return ''
    parts = str(value).split(';')
    return f'[{parts[0]},{parts[1]}]' if len(parts) == 2 else str(value)


def with_fallback(row, prev, col, empty):
    val = row.get(col)
    if empty(val) and prev is not None:
        val = prev.get(col)
    return val


def metric_cells(row, prev, k, kind):
    cells = []
    for m in METRIC_KEYS:
        if m == 'gini':
            cells.append('<td></td>')
            continue
        if kind == 'es':
            val = with_fallback(row, prev, f'{m}@{k}_es', lambda v: not is_num(v) or v == 0.0)
            cells.append(f'<td>{format_es(val)}</td>')
        else:
            val = with_fallback(row, prev, f'{m}@{k}_ci', lambda v: v in (None, ''))
            cells.append(f'<td>{format_ci(val)}</td>')
    return ''.join(cells)


def create_table(ml1m, dbbook, k, hp):
    groups_order = ['genres_plot'] if hp == 'h4' else ['genres', 'plot', 'genres_plot']
    n_metrics = len(METRIC_KEYS)

    html = ['<table><thead>']
    html.append('<tr><th rowspan="3">Model</th><th rowspan="3">Config</th>'
                f'<th colspan="{n_metrics}" class="dataset-header">ML1MA - Top@{k}</th>'
                f'<th colspan="{n_metrics}" class="dataset-header">DBbook - Top@{k}</th></tr>')
    html.append('<tr>' + ''.join(f'<th colspan="{len(ms)}">{mt}</th>'
                                 for _ in range(2) for mt, ms in METRICS.items()) + '</tr>')
    html.append('<tr>' + ''.join(f'<th>{name}</th>'
                                 for _ in range(2) for ms in METRICS.values() for name in ms.values()) + '</tr>')
    html.append('</thead>')

    for model in MODELS:
        # Collect (group_idx, index_in_group, n_in_group, ml1m_row, dbbook_row, best_ml, best_db) for the model
        entries = []
        for g_idx, group in enumerate(groups_order):
            ml_rows = filter_df(ml1m, model, group)
            db_rows = filter_df(dbbook, model, group)
            best_ml, best_db = best_values(ml_rows, k), best_values(db_rows, k)
            for i, ml_row in enumerate(ml_rows):
                db_row = next((r for r in db_rows if r['config'] == ml_row['config']), None)
                if db_row is not None:
                    entries.append((g_idx, i, len(ml_rows), ml_row, db_row, best_ml, best_db))
        if not entries:
            continue

        total_rows = sum(3 if '+' in e[3]['config'] else 1 for e in entries)
        html.append('<tbody>')
        row_in_model = 0
        prev_ml = prev_db = None
        prev_group = None
        for g_idx, i, n_in_group, ml_row, db_row, best_ml, best_db in entries:
            if g_idx != prev_group:
                prev_ml = prev_db = None
                prev_group = g_idx
            is_last_in_group = i == n_in_group - 1
            is_not_last_group = g_idx < len(groups_order) - 1
            augmented = '+' in ml_row['config']

            classes = []
            if row_in_model == 0:
                classes.append('model-row-first')
            if is_last_in_group and is_not_last_group and not augmented:
                classes.append('group-separator')
            if row_in_model == total_rows - 1:
                classes.append('model-row-last')
            html.append(f'<tr class="{" ".join(classes)}">')
            if row_in_model == 0:
                html.append(f'<td rowspan="{total_rows}" class="model-col">{model}</td>')
            html.append(f'<td class="config-col">{shorten_config(ml_row["config"])}</td>')
            for row, best, cls in ((ml_row, best_ml, 'best-ml1m'), (db_row, best_db, 'best-dbbook')):
                for m in METRIC_KEYS:
                    col = f'{m}@{k}'
                    value = row.get(col)
                    is_best = is_num(value) and value == best.get(col)
                    attr = f' class="{cls}"' if is_best else ''
                    html.append(f'<td{attr}>{format_value(value, row.get(f"{col}_pval"))}</td>')
            html.append('</tr>')
            row_in_model += 1

            if augmented:
                html.append('<tr class="es-ci-row"><td></td>'
                            + metric_cells(ml_row, prev_ml, k, 'es')
                            + metric_cells(db_row, prev_db, k, 'es') + '</tr>')
                row_in_model += 1
                ci_classes = ['es-ci-row']
                if row_in_model == total_rows - 1:
                    ci_classes.append('model-row-last')
                elif is_last_in_group and is_not_last_group:
                    ci_classes.append('group-separator')
                html.append(f'<tr class="{" ".join(ci_classes)}"><td></td>'
                            + metric_cells(ml_row, prev_ml, k, 'ci')
                            + metric_cells(db_row, prev_db, k, 'ci') + '</tr>')
                row_in_model += 1

            prev_ml, prev_db = ml_row, db_row
        html.append('</tbody>')

    html.append('</table>')
    return ''.join(html)


def build_page(hp, k):
    ml1m = load_csv(DOCS / f'ML1M_{hp}.csv')
    dbbook = load_csv(DOCS / f'DBBOOK_{hp}.csv')
    legend = (
        '<div class="legend">'
        '<span class="legend-box" style="background:#cce5ff"></span>Best for ML1MA'
        '<span class="legend-box" style="background:#ffe6cc"></span>Best for DBbook'
        '&nbsp;&nbsp;★ p&lt;0.05, ★★ p&lt;0.01, ★★★ p&lt;0.001 (Bonferroni-Holm). '
        'Rows below each augmented configuration: effect size (Rank-Biserial Correlation) and 95% CI. '
        f'Config: {LEGEND_CONFIGS["all"]} and {LEGEND_CONFIGS[hp]}.'
        '</div>'
    )
    return ('<!doctype html><html><head><meta charset="utf-8">'
            '<link href="https://fonts.googleapis.com/css?family=Fira+Sans:400,600,700" rel="stylesheet">'
            f'<style>{CSS}</style></head><body>'
            f'<h1>{HYPOTHESES[hp]} &mdash; Top@{k}</h1>{legend}'
            f'{create_table(ml1m, dbbook, k, hp)}</body></html>')


CHROME_FLAGS = ['--headless', '--disable-gpu', '--hide-scrollbars', '--virtual-time-budget=5000']
MEASURE_JS = ('<script>window.addEventListener("load", () => document.body.setAttribute('
              '"data-height", Math.ceil(document.documentElement.scrollHeight)));</script>')


def chrome(*args, capture=False):
    return subprocess.run([CHROME, *CHROME_FLAGS, *args], check=True, capture_output=True,
                          text=True).stdout if capture else \
        subprocess.run([CHROME, *CHROME_FLAGS, *args], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def measure_height(html_path):
    """Render the page once and read back its full height, so the output is never split."""
    dom = chrome(f'--window-size={PAGE_WIDTH},1000', '--dump-dom', html_path.as_uri(), capture=True)
    return int(re.search(r'data-height="(\d+)"', dom).group(1))


def render(html_path, out_path, fmt):
    height = measure_height(html_path)
    if fmt == 'png':
        chrome(f'--window-size={PAGE_WIDTH},{height}', f'--force-device-scale-factor={PNG_SCALE}',
               f'--screenshot={out_path}', html_path.as_uri())
        return
    # One page exactly as large as the table
    html = html_path.read_text(encoding='utf-8').replace(
        '</style>', f'@page {{ size: {PAGE_WIDTH}px {height + 2}px; margin: 0; }}</style>')
    html_path.write_text(html, encoding='utf-8')
    pdf_path = out_path if fmt == 'pdf' else html_path.with_suffix('.pdf')
    chrome('--no-pdf-header-footer', f'--print-to-pdf={pdf_path}', html_path.as_uri())
    if fmt == 'svg':
        subprocess.run([PDFTOCAIRO, '-svg', str(pdf_path), str(out_path)], check=True)


BORDA_SCOPES = {'overall': 'Overall (ML1MA + DBbook)', 'ml1m': 'ML1MA', 'dbbook': 'DBbook'}
BORDA_CSS = """
.borda { display: flex; justify-content: space-around; gap: 20px; }
.borda h2 { font-size: 15px; text-align: center; margin: 0 0 6px 0; }
.borda table { width: 440px; font-size: 13px; }
.borda td { padding: 5px 3px; border: 1px solid #999; }
.borda tr:nth-child(even) td { background-color: #f8f9fa; }
.borda tr.rank-1 td { background-color: #eafbc4; }
.borda tr.rank-2 td { background-color: #f1fed6; }
.borda tr.rank-3 td { background-color: #f7fee7; }
"""


def build_borda_page(k):
    tables = []
    for scope, title in BORDA_SCOPES.items():
        with open(DOCS / f'borda_{scope}_{k}.csv', newline='') as f:
            rows = list(csv.DictReader(f))
        body = ''.join(f'<tr class="{f"rank-{i + 1}" if i < 3 else ""}"><td>{r["rank"]}</td>'
                       f'<td>{shorten_config(r["config"])}</td><td>{r[f"borda_{scope}"]}</td></tr>'
                       for i, r in enumerate(rows))
        tables.append(f'<div><h2>{title}</h2><table><tr><th>Rank</th><th>Configuration</th>'
                      f'<th>Borda Count</th></tr>{body}</table></div>')
    return ('<!doctype html><html><head><meta charset="utf-8">'
            '<link href="https://fonts.googleapis.com/css?family=Fira+Sans:400,600,700" rel="stylesheet">'
            f'<style>{CSS}{BORDA_CSS}</style></head><body>'
            f'<h1>Borda Counts &mdash; Top@{k}</h1><div class="borda">{"".join(tables)}</div></body></html>')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--format', choices=['svg', 'png', 'pdf'], default='svg')
    parser.add_argument('--out', default=str(DOCS), help='output folder (default: docs/)')
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        pages = {f'table_{hp}_top{k}': build_page(hp, k) for hp in HYPOTHESES for k in CUTOFFS}
        pages.update({f'borda_top{k}': build_borda_page(k) for k in CUTOFFS})
        for name, html in pages.items():
            html_path = Path(tmp) / f'{name}.html'
            html_path.write_text(html.replace('</body>', MEASURE_JS + '</body>'), encoding='utf-8')
            out_path = out_dir / f'{name}.{args.format}'
            render(html_path, out_path, args.format)
            print(f'Written {out_path}')


if __name__ == '__main__':
    main()
