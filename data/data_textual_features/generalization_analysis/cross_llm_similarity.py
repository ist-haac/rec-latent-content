
import argparse
import datetime
import hashlib
import math
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, wilcoxon
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent

DATASETS = {
    'ml1m': {
        'extractions_dir': DATA_DIR / 'extractions_and_plots_MOVIES' / 'out_movie_ALL',
        'item_ids': DATA_DIR.parent / 'aspect_extraction' / 'movie_id_ALL_MOVIES.csv',
        'plot_embeddings': DATA_DIR / 'embeddings_output_ml1m' / 'embeddings_plot',
        'plots_dir': DATA_DIR / 'extractions_and_plots_MOVIES' / 'plots',
        'plot_file_key': 'imdbId',  # plot files are named <imdbId>.txt
    },
    'dbbook': {
        'extractions_dir': DATA_DIR / 'extractions_and_plots_BOOKS' / 'out_book_ALL',
        'item_ids': DATA_DIR.parent / 'aspect_extraction' / 'book_id_ALL_BOOKS.csv',
        'plot_embeddings': DATA_DIR / 'embeddings_output_dbbook' / 'embeddings_plot',
        'plots_dir': DATA_DIR / 'extractions_and_plots_BOOKS' / 'plots',
        'plot_file_key': 'item_id',  # plot files are named <item_id>.txt
    },
}

LLMS = ['qwen3:30b-a3b', 'gemma3:27b', 'gpt-oss:20b']

LEVELS = {
    'aspect': 'Aspect Names',
    'definition': 'Interpretations',
    'manifestation': 'Manifestations',
}

MIN_ASPECTS, MAX_ASPECTS = 3, 5  
BASELINES = ['random', 'genre_exact', 'plot_1nn']
HR_CUTOFFS = [10, 20]  

EMBEDDING_MODEL = 'nomic-ai/nomic-embed-text-v1.5'  
RUN_TAG = 'noprefix'
EMBEDDINGS_DIR = BASE_DIR / 'embeddings'
RESULTS_DIR = BASE_DIR / 'results'


# ======================================================================
# Data loading
# ======================================================================

def load_items(item_ids_path):
    """Load the items with their genre sets."""
    items = pd.read_csv(item_ids_path)
    items['genre_set'] = items['genres'].apply(lambda x: set(str(x).split('|')))
    print(f"Loaded {len(items)} items from {item_ids_path.name}")
    return items


def load_extractions(extractions_dir, llm, item_ids):
    """Load the valid extractions of one LLM, restricted to the given items."""
    df = pd.read_csv(extractions_dir / llm / 'out_all.csv', sep=';')
    n_rows = len(df)
    df = df[df['item_id'].isin(item_ids)]
    df = df[df['error'].isna()]
    df = df.dropna(subset=list(LEVELS.keys()))
    
    df = df.reset_index(drop=True)
    print(f"  {llm}: {n_rows} rows in out_all.csv -> {len(df)} rows for {df['item_id'].nunique()} items")
    return df


def exclude_items(items, extractions, out_dir):
    """Keep the items with a valid extraction and MIN_ASPECTS-MAX_ASPECTS aspects in every LLM.

    The excluded items are saved in excluded_items.csv.
    """
    excluded = []
    for llm in LLMS:
        missing = sorted(set(items['item_id']) - set(extractions[llm]['item_id']))
        excluded += [{'item_id': iid, 'llm': llm, 'reason': 'missing extraction', 'n_aspects': 0}
                     for iid in missing]
        k = extractions[llm].groupby('item_id').size()
        malformed = k[(k < MIN_ASPECTS) | (k > MAX_ASPECTS)]
        excluded += [{'item_id': iid, 'llm': llm, 'reason': f'number of aspects outside {MIN_ASPECTS}-{MAX_ASPECTS}',
                      'n_aspects': int(n)} for iid, n in malformed.items()]
        if missing or len(malformed):
            print(f"  {llm}: {len(missing)} items without a valid extraction, "
                  f"{len(malformed)} items with a number of aspects outside {MIN_ASPECTS}-{MAX_ASPECTS}")
    pd.DataFrame(excluded, columns=['item_id', 'llm', 'reason', 'n_aspects']).to_csv(
        out_dir / 'excluded_items.csv', index=False)
    excluded_ids = {row['item_id'] for row in excluded}
    print(f"  Items used: {len(items) - len(excluded_ids)}/{len(items)} ({len(excluded_ids)} excluded)")
    return items[~items['item_id'].isin(excluded_ids)].reset_index(drop=True)


# ======================================================================
# Embeddings (with cache)
# ======================================================================

def get_device():
    if torch.backends.mps.is_available():
        return 'mps'
    if torch.cuda.is_available():
        return 'cuda:0'
    return 'cpu'


class Embedder:
    """Lazily loads the SentenceTransformer model only if some embedding is missing from the cache."""

    def __init__(self, model_name):
        self.model_name = model_name
        self.model = None

    def encode(self, texts):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            device = get_device()
            print(f"\nLoading embedding model {self.model_name} on {device}")
            self.model = SentenceTransformer(self.model_name, trust_remote_code=True, device=device)
        return self.model.encode(texts, batch_size=16, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=True)


def get_embeddings(df, dataset, llm, level, embedder):
    """L2-normalized embeddings (one row per row of df) for a level, from the cache if still valid."""
    cache_dir = EMBEDDINGS_DIR / RUN_TAG / dataset / llm.replace(':', '_')
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_path = cache_dir / f'{level}.npy'
    meta_path = cache_dir / f'{level}_meta.csv'

    meta = df[['item_id', level]].rename(columns={level: 'text'})
    meta['text'] = meta['text'].astype(str)

    if npy_path.exists() and meta_path.exists():
        cached_meta = pd.read_csv(meta_path, keep_default_na=False)
        if (len(cached_meta) == len(meta)
                and (cached_meta['item_id'].values == meta['item_id'].values).all()
                and (cached_meta['text'].values == meta['text'].values).all()):
            print(f"  [cache] {dataset} | {llm} | {level}")
            return np.load(npy_path)
        print(f"  [cache invalid, recomputing] {dataset} | {llm} | {level}")

    print(f"  [encode] {dataset} | {llm} | {level} ({len(meta)} texts)")
    emb = embedder.encode(meta['text'].tolist())
    np.save(npy_path, emb)
    meta.to_csv(meta_path, index=False)
    return emb


# ======================================================================
# Similarity between extractions
# ======================================================================

def matched_mean_lsa(emb_a, emb_b):
    """Matched mean between two sets of normalized embeddings, solving the linear assignment problem."""
    sim = emb_a @ emb_b.T
    rows, cols = linear_sum_assignment(sim, maximize=True)
    return sim[rows, cols].sum() / min(emb_a.shape[0], emb_b.shape[0])


def _assignment_indices(k_a, k_b):
    """All one-to-one matchings of min(k_a, k_b) pairs between k_a rows and k_b columns, as flat indices
    into a (k_a x k_b) similarity matrix: array (n_matchings, min(k_a, k_b))."""
    k_a, k_b = int(k_a), int(k_b)
    if k_a <= k_b:
        return np.array([[a * k_b + perm[a] for a in range(k_a)] for perm in permutations(range(k_b), k_a)])
    return np.array([[perm[b] * k_b + b for b in range(k_b)] for perm in permutations(range(k_a), k_b)])


def matched_mean_matrix(item_emb_a, item_emb_b, max_bytes=256 * 2**20, max_matchings=1000):
    """Item x item matrix of matched means (rows: LLM A, cols: LLM B).

    Exact and vectorized: items are grouped by number of aspects and, since items have few aspects,
    the optimal one-to-one matching is found by evaluating all the possible matchings for many pairs
    of items at once. If the possible matchings are more than max_matchings, the pairs are solved one
    at a time with a linear assignment solver (same result).
    """
    k_a = np.array([e.shape[0] for e in item_emb_a])
    k_b = np.array([e.shape[0] for e in item_emb_b])
    matrix = np.zeros((len(item_emb_a), len(item_emb_b)), dtype=np.float32)

    for ka in np.unique(k_a):
        rows = np.flatnonzero(k_a == ka)
        emb_rows = np.stack([item_emb_a[i] for i in rows]).astype(np.float32)          # (n_rows, ka, d)
        for kb in np.unique(k_b):
            cols = np.flatnonzero(k_b == kb)
            if math.perm(int(max(ka, kb)), int(min(ka, kb))) > max_matchings:
                for i in rows:
                    for j in cols:
                        matrix[i, j] = matched_mean_lsa(item_emb_a[i], item_emb_b[j])
                continue
            emb_cols = np.stack([item_emb_b[j] for j in cols]).astype(np.float32)      # (n_cols, kb, d)
            flat_cols = emb_cols.reshape(-1, emb_cols.shape[-1]).T                      # (d, n_cols * kb)
            idx = _assignment_indices(ka, kb)
            n_pairs = min(ka, kb)
            # rows per chunk, so that the (chunk, n_cols, n_matchings, n_pairs) tensor fits in max_bytes
            chunk = max(1, int(max_bytes // (4 * len(cols) * len(idx) * n_pairs)))
            for start in range(0, len(rows), chunk):
                block = emb_rows[start:start + chunk]
                sim = block.reshape(-1, block.shape[-1]) @ flat_cols                    # (c * ka, n_cols * kb)
                sim = sim.reshape(len(block), ka, len(cols), kb).transpose(0, 2, 1, 3)
                sim = sim.reshape(len(block), len(cols), ka * kb)
                total = sim[..., idx].sum(axis=-1).max(axis=-1)                         # (c, n_cols)
                matrix[np.ix_(rows[start:start + chunk], cols)] = total / n_pairs
    return matrix


# ======================================================================
# Baselines and retrieval
# ======================================================================

def duplicate_plot_mask(items, plots_dir, plot_file_key):
    """[i, j] True if items i and j (i != j) have an identical plot, i.e., they are copies of the same item."""
    hashes = []
    for key in items[plot_file_key]:
        text = (plots_dir / f'{key}.txt').read_text(encoding='utf-8').strip()
        hashes.append(hashlib.md5(text.encode('utf-8')).hexdigest())
    hashes = np.array(hashes)
    mask = hashes[:, None] == hashes[None, :]
    np.fill_diagonal(mask, False)
    return mask


def genre_exact_mask(genre_sets):
    """[i, j] True if item j has exactly the same set of genres as item i."""
    ids = {}
    codes = np.array([ids.setdefault(frozenset(g), len(ids)) for g in genre_sets])
    return codes[:, None] == codes[None, :]


def nearest_plot_mask(plot_dir, item_ids, cand_mask):
    """[i, j] True if item j is the candidate item with the most similar plot to item i (nomic plot embeddings)."""
    emb = np.stack([np.load(plot_dir / f'{iid}.npy') for iid in item_ids]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb @ emb.T
    sim[~cand_mask] = -np.inf
    mask = np.zeros(sim.shape, dtype=bool)
    mask[np.arange(len(item_ids)), sim.argmax(axis=1)] = True
    return mask


def masked_baseline(matrix, mask):
    """Per-item mean similarity with the items selected by mask (NaN if none).

    Comparisons A->B and B->A of item i with item j are averaged.
    """
    sym = (matrix.astype(np.float64) + matrix.T.astype(np.float64)) / 2.0
    counts = mask.sum(axis=1)
    sums = np.where(mask, sym, 0.0).sum(axis=1)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def retrieval_ranks(matrix, cand_mask):
    """Rank (1 = best) of the same item, A->B (rows) and B->A (columns), among the candidate items.

    Ties are resolved optimistically (the same item is ranked before all items with an equal score).
    """
    diag = np.diag(matrix)
    rank_a2b = (cand_mask & (matrix > diag[:, None])).sum(axis=1) + 1
    rank_b2a = (cand_mask.T & (matrix > diag[None, :])).sum(axis=0) + 1
    return rank_a2b, rank_b2a


def retrieval_metrics(ranks, n_candidates):
    """AUC (fraction of the competitors ranked below the same item) and HitRate@k."""
    metrics = {'auc': (1.0 - (ranks - 1) / n_candidates).mean()}
    for k in HR_CUTOFFS:
        metrics[f'hr@{k}'] = (ranks <= k).mean()
    return metrics


def chance_retrieval(n_candidates):
    """Expected metrics when the same item is at a uniformly random position among n_candidates + 1."""
    positions = n_candidates + 1
    chance = {'auc': 0.5}
    for k in HR_CUTOFFS:
        chance[f'hr@{k}'] = float(np.mean(np.minimum(k, positions) / positions))
    return chance


# ======================================================================
# Statistics
# ======================================================================

def rank_biserial(x, y):
    """Matched-pairs rank-biserial correlation (as in the paper)."""
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return np.nan
    ranks = rankdata(np.abs(d))
    return (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()


def paired_test(x, y):
    """One-sided Wilcoxon signed-rank test x > y, ignoring NaN pairs."""
    x, y = np.asarray(x), np.asarray(y)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    return wilcoxon(x, y, alternative='greater').pvalue, rank_biserial(x, y), int(mask.sum())


def holm_correction(p_values):
    """Bonferroni-Holm adjusted p-values (family-wise error rate)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running_max = max(running_max, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running_max
    return adjusted


def add_holm_columns(summary_df):
    """Holm correction over all the (pair, level, baseline) tests of a dataset."""
    cols = [f'matched_mean_vs_{bl}_p' for bl in BASELINES]
    adjusted = holm_correction(summary_df[cols].values.ravel()).reshape(len(summary_df), len(cols))
    for j, col in enumerate(cols):
        summary_df[f'{col}_holm'] = adjusted[:, j]
    return summary_df


# ======================================================================
# Analysis
# ======================================================================

def save_duplicates_info(items, dup_mask, out_dir):
    """Save the groups of copies (identical plots) and print how many items are involved."""
    rows = []
    for i in np.flatnonzero(dup_mask.any(axis=1)):
        copies = np.flatnonzero(dup_mask[i])
        rows.append({'item_id': items['item_id'].iloc[i], 'title': items['title'].iloc[i], 'n_copies': len(copies),
                     'copies_item_ids': ' | '.join(str(items['item_id'].iloc[j]) for j in copies)})
    pd.DataFrame(rows, columns=['item_id', 'title', 'n_copies', 'copies_item_ids']).to_csv(
        out_dir / 'duplicate_plots.csv', index=False)
    print(f"  Items with an identical plot (copies, never compared as different items): {len(rows)}")


def analyze_dataset(dataset, embedder):
    cfg = DATASETS[dataset]
    print(f"\n{'=' * 70}\nDATASET: {dataset}\n{'=' * 70}")
    out_dir = RESULTS_DIR / RUN_TAG / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_items(cfg['item_ids'])
    extractions = {llm: load_extractions(cfg['extractions_dir'], llm, items['item_id']) for llm in LLMS}
    items = exclude_items(items, extractions, out_dir)
    item_ids = items['item_id'].tolist()

    # comparison sets
    dup_mask = duplicate_plot_mask(items, cfg['plots_dir'], cfg['plot_file_key'])
    save_duplicates_info(items, dup_mask, out_dir)
    cand_mask = ~np.eye(len(item_ids), dtype=bool) & ~dup_mask  
    masks = {
        'random': cand_mask,
        'genre_exact': cand_mask & genre_exact_mask(items['genre_set'].tolist()),
        'plot_1nn': nearest_plot_mask(cfg['plot_embeddings'], item_ids, cand_mask),
    }
    print(f"  Genre baseline: {(masks['genre_exact'].sum(axis=1) > 0).sum()}/{len(item_ids)} items with at least "
          f"one other item with the same genres")
    n_candidates = np.concatenate([cand_mask.sum(axis=1)] * 2)  
    chance = chance_retrieval(n_candidates)

    
    item_emb = {}
    for llm in LLMS:
        df = extractions[llm]
        positions = df.groupby('item_id', sort=False).indices
        item_emb[llm] = {}
        for level in LEVELS:
            emb = get_embeddings(df, dataset, llm, level, embedder)
            item_emb[llm][level] = [emb[positions[iid]] for iid in item_ids]

    per_item_rows, summary_rows = [], []
    for (a, b), level in tqdm([(p, l) for p in combinations(LLMS, 2) for l in LEVELS], desc=f"{dataset} similarity"):
        matrix = matched_mean_matrix(item_emb[a][level], item_emb[b][level])
        same = np.diag(matrix)
        baselines = {bl: masked_baseline(matrix, mask) for bl, mask in masks.items()}
        rank_a2b, rank_b2a = retrieval_ranks(matrix, cand_mask)

        per_item_rows.append(pd.DataFrame({
            'dataset': dataset, 'pair': f'{a} vs {b}', 'level': LEVELS[level], 'item_id': item_ids,
            'same_matched_mean': same,
            **{f'{bl}_matched_mean': values for bl, values in baselines.items()},
            'rank_a2b': rank_a2b, 'rank_b2a': rank_b2a,
        }))

        row = {'dataset': dataset, 'pair': f'{a} vs {b}', 'level': LEVELS[level], 'n_items': len(item_ids),
               'matched_mean_same_mean': same.mean()}
        for bl, values in baselines.items():
            p, rbc, n_tested = paired_test(same, values)
            row.update({f'matched_mean_{bl}_mean': np.nanmean(values), f'matched_mean_vs_{bl}_p': p,
                        f'matched_mean_vs_{bl}_rbc': rbc, f'matched_mean_{bl}_n_items': n_tested})
        ranks = np.concatenate([rank_a2b, rank_b2a])
        row.update({f'matched_mean_retrieval_{m}': v for m, v in retrieval_metrics(ranks, n_candidates).items()})
        row.update({f'retrieval_chance_{m}': v for m, v in chance.items()})
        summary_rows.append(row)

    summary_df = add_holm_columns(pd.DataFrame(summary_rows))
    pd.concat(per_item_rows, ignore_index=True).to_csv(out_dir / 'per_item_similarity.csv', index=False)
    summary_df.to_csv(out_dir / 'summary.csv', index=False)
    print(f"\nResults saved in: {out_dir}")
    return summary_df


def print_summary(summary_df):
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(f"\n{'=' * 70}\nAGREEMENT (Same vs baselines, matched mean)\n{'=' * 70}")
    cols = (['dataset', 'pair', 'level', 'matched_mean_same_mean']
            + [f'matched_mean_{bl}_mean' for bl in BASELINES]
            + [c for bl in BASELINES for c in (f'matched_mean_vs_{bl}_p_holm', f'matched_mean_vs_{bl}_rbc')])
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f'{x:.4g}'))

    print(f"\n{'=' * 70}\nRETRIEVAL (both directions)\n{'=' * 70}")
    metrics = ['auc'] + [f'hr@{k}' for k in HR_CUTOFFS]
    cols = (['dataset', 'pair', 'level'] + [f'matched_mean_retrieval_{m}' for m in metrics]
            + [f'retrieval_chance_{m}' for m in metrics])
    print(summary_df[cols].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description='Cross-LLM agreement of latent narrative extractions')
    parser.add_argument('--dataset', choices=['ml1m', 'dbbook', 'all'], default='all')
    args = parser.parse_args()

    embedder = Embedder(EMBEDDING_MODEL)
    datasets = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    summary_df = pd.concat([analyze_dataset(d, embedder) for d in datasets], ignore_index=True)

    if args.dataset == 'all':
        out_dir = RESULTS_DIR / RUN_TAG
        summary_df.to_csv(out_dir / 'summary_all.csv', index=False)
        with open(out_dir / 'RUN_INFO.txt', 'w') as f:
            f.write(f"Datetime: {datetime.datetime.now()}\n")
            f.write(f"Embedding model: {EMBEDDING_MODEL}\n")
            f.write(f"LLMs: {LLMS}\n")
            f.write(f"Levels: {LEVELS}\n")
            f.write(f"Aspects per item: {MIN_ASPECTS}-{MAX_ASPECTS}\n")

    print_summary(summary_df)


if __name__ == '__main__':
    main()
