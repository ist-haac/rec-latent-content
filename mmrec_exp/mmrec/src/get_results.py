import os
import argparse
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np

from utils.metrics import metrics_dict
from utils.metrics_per_user import metrics_user_dict
from config import get_models

# Constants
DEFAULT_METRICS = ['recall', 'ndcg', 'precision', 'hit']
DEFAULT_TOPK = [10, 20]
TRAIN_LABEL = 0
TEST_LABEL = 2
SEPARATOR = '\t'


def _create_boolean_recommendation_matrix(
    pos_items: List[List[int]],
    topk_index: np.ndarray
) -> np.ndarray:
    """Create boolean matrix indicating if recommended items are in positive items."""
    bool_rec_matrix = [
        [item in pos_item_list for item in rec_items]
        for pos_item_list, rec_items in zip(pos_items, topk_index)
    ]
    return np.asarray(bool_rec_matrix)


def calculate_metrics_per_user(
    pos_items: List[List[int]],
    pos_len_list: np.ndarray,
    topk_index: np.ndarray,
    metrics: List[str] = None,
    topk: List[int] = None,
    item_popularity_counts: Optional[Dict[int, int]] = None,
    num_users: Optional[int] = None
) -> pd.DataFrame:
    """
    Calculate per-user metrics (not averaged).

    Args:
        pos_items: List of lists containing positive item IDs for each user
        pos_len_list: Array of positive item counts per user
        topk_index: Array of recommended item IDs (num_users, K)
        metrics: List of metric names to calculate
        topk: List of K values to evaluate at
        item_popularity_counts: Item interaction counts (required for EPC)
        num_users: Total number of users (required for EPC)

    Returns:
        DataFrame with columns: [user_id, recall@10, recall@20, ..., ndcg@10, ...]
    """
    if metrics is None:
        metrics = DEFAULT_METRICS
    if topk is None:
        topk = DEFAULT_TOPK

    bool_rec_matrix = _create_boolean_recommendation_matrix(pos_items, topk_index)
    n_users = len(pos_len_list)
    results = {'user_id': list(range(n_users))}

    for metric_name in metrics:
        metric_func = metrics_user_dict[metric_name.lower()]

        if metric_name.lower() == 'epc':
            if item_popularity_counts is None or num_users is None:
                raise ValueError("item_popularity_counts and num_users required for EPC metric")
            per_user_scores = metric_func(topk_index, bool_rec_matrix, item_popularity_counts, num_users)
        else:
            per_user_scores = metric_func(bool_rec_matrix, pos_len_list)

        # Extract scores for each K
        for k in topk:
            results[f'{metric_name}@{k}'] = per_user_scores[:, k - 1]

    return pd.DataFrame(results)


def compute_item_popularity_counts(
    data_path: str,
    dataset_name: str,
    inter_file_name: str
) -> Dict[int, int]:
    """
    Compute item popularity counts from training data.

    Args:
        data_path: Path to data directory
        dataset_name: Name of dataset
        inter_file_name: Name of interaction file

    Returns:
        Dictionary mapping item_id -> count (number of interactions)
    """
    inter_file_path = os.path.join(data_path, dataset_name, inter_file_name)
    df = pd.read_csv(inter_file_path, sep=SEPARATOR)

    # Filter training interactions only
    train_df = df[df['x_label'] == TRAIN_LABEL].copy()
    item_counts = train_df.groupby('itemID').size().to_dict()

    print(f"Computed item interaction counts from {len(train_df)} training interactions")
    print(f"  Items with counts: {len(item_counts)}")

    return item_counts


def load_test_ground_truth(
    data_path: str,
    dataset_name: str,
    inter_file_name: str,
    rec_user_ids: Optional[np.ndarray] = None
) -> Tuple[Optional[List[List[int]]], Optional[np.ndarray], Optional[List[int]], Optional[int]]:
    """
    Load test set interactions to get ground truth positive items for each user.

    Args:
        data_path: Path to data directory
        dataset_name: Name of dataset
        inter_file_name: Name of interaction file
        rec_user_ids: User IDs from recommendations file in their original order

    Returns:
        pos_items: List of lists with positive item IDs for each user
        pos_len_list: Array of positive item counts per user
        user_ids: List of user IDs in the test set
        num_items: Total number of unique items in the dataset
    """
    inter_file_path = os.path.join(data_path, dataset_name, inter_file_name)
    df = pd.read_csv(inter_file_path, sep=SEPARATOR)

    num_items = df['itemID'].nunique()

    # Filter test interactions only
    test_df = df[df['x_label'] == TEST_LABEL].copy()
    if len(test_df) == 0:
        return None, None, None, None

    print(f"Loaded test set: {len(test_df)} interactions")
    print(f"Total unique items in catalog: {num_items}")

    # Group by user to get positive items
    grouped = test_df.groupby('userID')['itemID'].apply(list).to_dict()

    # Use recommendation user order if provided, otherwise sort
    user_ids = rec_user_ids if rec_user_ids is not None else sorted(grouped.keys())

    # Create pos_items list matching user IDs from recommendations
    pos_items = [grouped.get(uid, []) for uid in user_ids]
    pos_len_list = np.array([len(items) for items in pos_items])

    return pos_items, pos_len_list, user_ids, num_items



def load_recommendations(rec_file_path: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load the recommendation CSV file.

    Args:
        rec_file_path: Path to recommendation file

    Returns:
        rec_df: DataFrame with columns ['id', 'top_0', 'top_1', ..., 'top_K']
        topk_index: Array of shape (num_users, K) with recommended item IDs
        user_ids: Array of user IDs
    """
    rec_df = pd.read_csv(rec_file_path, sep=SEPARATOR)
    print(f"Loaded recommendations: {len(rec_df)} users")

    # Extract recommendation columns (top_0, top_1, ..., top_K)
    top_cols = [col for col in rec_df.columns if col.startswith('top_')]
    topk_index = rec_df[top_cols].values
    user_ids = rec_df['id'].values

    return rec_df, topk_index, user_ids



def calculate_metrics(
    pos_items: List[List[int]],
    pos_len_list: np.ndarray,
    topk_index: np.ndarray,
    metrics: List[str] = None,
    topk: List[int] = None,
    num_items: Optional[int] = None,
    item_popularity_counts: Optional[Dict[int, int]] = None,
    num_users: Optional[int] = None
) -> Dict[str, float]:
    """
    Calculate evaluation metrics.

    Args:
        pos_items: List of lists with ground truth positive items for each user
        pos_len_list: Array of positive item counts per user
        topk_index: Array (num_users, K) with recommended items
        metrics: List of metric names to calculate
        topk: List of K values to evaluate at
        num_items: Total number of items in catalog (required for Gini)
        item_popularity_counts: Dictionary of item interaction counts (required for EPC)
        num_users: Total number of users (required for EPC)

    Returns:
        Dictionary with metric@K as keys and scores as values
    """
    if metrics is None:
        metrics = DEFAULT_METRICS
    if topk is None:
        topk = DEFAULT_TOPK

    bool_rec_matrix = _create_boolean_recommendation_matrix(pos_items, topk_index)

    print(f"Boolean recommendation matrix shape: {bool_rec_matrix.shape}")
    print(f"Number of users: {len(pos_len_list)}")

    # Calculate each metric
    result_list = []
    for metric in metrics:
        metric_func = metrics_dict[metric.lower()]

        # Handle metrics with different signatures
        if metric.lower() == 'gini':
            if num_items is None:
                raise ValueError(f"num_items is required for {metric} metric")
            result = metric_func(topk_index, num_items)
        elif metric.lower() == 'epc':
            if item_popularity_counts is None or num_users is None:
                raise ValueError("item_popularity_counts and num_users required for EPC metric")
            result = metric_func(topk_index, bool_rec_matrix, item_popularity_counts, num_users)
        else:
            result = metric_func(bool_rec_matrix, pos_len_list)

        result_list.append(result)

    # Format results for each K
    metric_dict = {}
    for metric, values in zip(metrics, result_list):
        for k in topk:
            key = f'{metric}@{k}'
            metric_dict[key] = round(values[k - 1], 4)

    return metric_dict



def format_results(metric_dict: Dict[str, float], topk: List[int] = None) -> str:
    """
    Format results in a table similar to the log output.

    Args:
        metric_dict: Dictionary with metric@K keys and scores
        topk: List of K values to display

    Returns:
        Formatted table string
    """
    if topk is None:
        topk = DEFAULT_TOPK

    metrics_order = ['ndcg', 'precision', 'recall', 'hit']

    output = "\n@k"
    for metric in metrics_order:
        output += f"\t{metric[:6]}"

    for k in topk:
        output += f"\n{k}"
        for metric in metrics_order:
            key = f'{metric}@{k}'
            output += f"\t{metric_dict.get(key, 'N/A')}"

    return output



def _get_best_recommendation_file(
    experiment_dir: str,
    model: str,
    dataset_name: str,
    mm_feat_config: str
) -> str:
    """Get the path to the best recommendation file based on results."""
    rec_file_dir = f"{experiment_dir}/{model}/RESULTS/{dataset_name}/{mm_feat_config}/recs"
    results_file = rec_file_dir.replace('/recs', '/results.csv')

    df_best_results = pd.read_csv(results_file)
    best_idx = df_best_results.iloc[0]['best_test_idx']

    # Find the recommendation file for the best test index
    rec_files = [
        f for f in os.listdir(rec_file_dir)
        if all(s in f for s in ['.csv', model, dataset_name, f"idx{best_idx}"])
    ]

    if len(rec_files) != 1:
        raise ValueError(
            f"Expected exactly 1 recommendation file, found {len(rec_files)} in: {rec_file_dir}"
        )

    return f"{rec_file_dir}/{rec_files[0]}"


def _save_results(
    metric_dict: Dict[str, float],
    per_user_df: pd.DataFrame,
    rec_file_dir: str
) -> None:
    """Save aggregated and per-user results to CSV files."""
    results_dir = rec_file_dir.replace('/recs', '')

    # Save per-user results
    per_user_csv_path = f"{results_dir}/results_per_user.csv"
    per_user_df.to_csv(per_user_csv_path, index=False)

    # Save aggregated results
    experiment_results_path = f"{results_dir}/experiment_results.csv"
    pd.DataFrame([metric_dict]).to_csv(experiment_results_path, index=False)


def main(
    model: str,
    mm_feat_config: str,
    dataset_name: str,
    experiment_dir: str,
    data_dir: str
) -> None:
    """
    Calculate and save evaluation metrics for a specific model and dataset configuration.

    Args:
        model: Model name (e.g., 'VBPR')
        mm_feat_config: Multimodal feature config name (e.g., 'plot', 'plot+manifestation')
        dataset_name: Dataset name (e.g., 'processed_movielens_1m_fold_0')
        experiment_dir: Experiment results folder path
        data_dir: Folder containing the dataset (e.g., 'data_ml1m')
    """
    # Setup paths
    data_path = f'../{data_dir}'
    inter_file_name = f"{dataset_name}.inter"
    rec_file = _get_best_recommendation_file(experiment_dir, model, dataset_name, mm_feat_config)
    rec_file_dir = os.path.dirname(rec_file)

    # Configuration
    metrics = ['recall', 'ndcg', 'precision', 'hit', 'epc', 'gini']
    topk = [10, 20]

    print("=" * 60)
    print("RECALCULATING METRICS FROM SAVED RECOMMENDATIONS")
    print("=" * 60)
    print(f"\nDataset: {dataset_name}")
    print(f"Recommendation file: {rec_file}")
    print()

    # Load data
    print("Loading recommendations...")
    rec_df, topk_index, rec_user_ids = load_recommendations(rec_file)

    print("\nLoading test ground truth...")
    pos_items, pos_len_list, test_user_ids, num_items = load_test_ground_truth(
        data_path, dataset_name, inter_file_name, rec_user_ids=rec_user_ids
    )

    print("\nComputing item popularity counts from training data...")
    item_popularity_counts = compute_item_popularity_counts(data_path, dataset_name, inter_file_name)

    # Verify user alignment
    if len(test_user_ids) != len(rec_user_ids):
        raise ValueError(
            f"User count mismatch: {len(test_user_ids)} test users vs "
            f"{len(rec_user_ids)} recommendation users"
        )

    print(f"\nTest users: {len(test_user_ids)}")
    print(f"Recommendation users: {len(rec_user_ids)}")
    print("# Test users == # Recommendation users: OK")

    # Calculate metrics
    per_user_df = calculate_metrics_per_user(
        pos_items,
        pos_len_list,
        topk_index,
        metrics=['recall', 'ndcg', 'precision', 'hit', 'epc'],
        topk=topk,
        item_popularity_counts=item_popularity_counts,
        num_users=len(test_user_ids)
    )

    metric_dict = calculate_metrics(
        pos_items,
        pos_len_list,
        topk_index,
        metrics=metrics,
        topk=topk,
        num_items=num_items,
        item_popularity_counts=item_popularity_counts,
        num_users=len(test_user_ids)
    )

    # Save and display results
    _save_results(metric_dict, per_user_df, rec_file_dir)

    print("\n" + "=" * 60)
    print("RESULTS:")
    print("=" * 60)
    print(format_results(metric_dict, topk))


def _get_dataset_config(dataset: str) -> Tuple[str, str, str]:
    """Get dataset-specific configuration."""
    dataset_configs = {
        'ML1M': (
            'data_ml1m',
            'processed_movielens_1m_fold_',
            'original_ids_movielens_1m_fold_'
        ),
        'DBBOOK': (
            'data_dbbook',
            'processed_dbbook_fold_',
            'original_ids_dbbook_fold_'
        )
    }
    return dataset_configs[dataset]


def _process_fold_results(
    experiment_dir: str,
    model: str,
    dataset_name: str,
    conf: str,
    fold: int,
    data_dir: str,
    original_id_inter: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Process results for a single fold and configuration."""
    # Load experiment results
    results_path = f"{experiment_dir}/{model}/RESULTS/{dataset_name}/{conf}/experiment_results.csv"
    df = pd.read_csv(results_path)

    # Create fold result with config and fold info
    fold_result = {'config': conf, 'fold': fold}
    fold_result.update(df.iloc[0].to_dict())

    # Load and map per-user results
    per_user_csv_path = f"{experiment_dir}/{model}/RESULTS/{dataset_name}/{conf}/results_per_user.csv"
    original_ids_path = f"../{data_dir}/{dataset_name}/{original_id_inter}{fold}.inter"

    per_user_df_mapped = None
    if os.path.exists(per_user_csv_path):
        per_user_df = pd.read_csv(per_user_csv_path)
        per_user_df_cols = list(per_user_df.columns)

        original_ids_df = pd.read_csv(original_ids_path, sep=SEPARATOR)
        user_mapping = original_ids_df[['userID', 'originalUserID']].drop_duplicates()

        per_user_df_mapped = per_user_df.merge(user_mapping, left_on='user_id', right_on='userID')
        per_user_df_mapped = per_user_df_mapped[['originalUserID'] + per_user_df_cols]

    return pd.DataFrame([fold_result]), per_user_df_mapped


def _aggregate_and_save_results(
    config_results: Dict[str, List[pd.DataFrame]],
    all_fold_results: List[Dict],
    per_user_by_config: Dict[str, List[pd.DataFrame]],
    experiment_dir: str,
    model: str
) -> None:
    """Aggregate results across folds and save to CSV files."""
    # Compute mean results for each configuration
    summary_results = []
    for conf, dfs_list in config_results.items():
        combined_df = pd.concat(dfs_list, ignore_index=True)
        # Only compute mean for numeric columns
        mean_results = combined_df.select_dtypes(include=[np.number]).mean()

        result_dict = {'config': conf}
        result_dict.update(mean_results.to_dict())
        summary_results.append(result_dict)

    final_df = pd.DataFrame(summary_results)
    cols = ['config'] + [col for col in final_df.columns if col != 'config']
    final_df = final_df[cols]

    # Create dataframe with individual fold results
    all_folds_df = pd.DataFrame(all_fold_results)
    metric_cols = [col for col in all_folds_df.columns if col not in ['config', 'fold']]
    all_folds_df = all_folds_df[['config', 'fold'] + metric_cols]
    all_folds_df = all_folds_df.sort_values(['config', 'fold']).reset_index(drop=True)

    # Aggregate per-user results across folds
    user_results_dir = f"{experiment_dir}/{model}/RESULTS/users_results"
    os.makedirs(user_results_dir, exist_ok=True)

    for conf, per_user_dfs in per_user_by_config.items():
        combined_per_user = pd.concat(per_user_dfs, ignore_index=True)
        metric_columns = [
            col for col in combined_per_user.columns
            if col not in ['originalUserID', 'user_id']
        ]
        averaged_per_user = combined_per_user.groupby('originalUserID')[metric_columns].mean().reset_index()
        averaged_per_user = averaged_per_user.sort_values('originalUserID').reset_index(drop=True)

        per_user_output_path = f"{user_results_dir}/{conf}.csv"
        averaged_per_user.to_csv(per_user_output_path, index=False)

    # Save aggregated and individual fold results
    results_base_path = f"{experiment_dir}/{model}/RESULTS"
    metrics_accuracy = [f"{x}@{k}" for k in [10, 20] for x in ['recall', 'ndcg', 'precision', 'hit']]
    metrics_beyond = [f"{x}@{k}" for k in [10, 20] for x in ['epc', 'gini']]

    final_df[['config'] + metrics_accuracy].to_csv(
        f"{results_base_path}/k_fold_averaged_results.csv", index=False
    )
    all_folds_df[['config'] + metrics_accuracy].to_csv(
        f"{results_base_path}/k_fold_single_results.csv", index=False
    )

    final_df[['config'] + metrics_beyond].to_csv(
        f"{results_base_path}/k_fold_averaged_results_beyond.csv", index=False
    )
    all_folds_df[['config'] + metrics_beyond].to_csv(
        f"{results_base_path}/k_fold_single_results_beyond.csv", index=False
    )


def run_cross_validation(experiment_dir: str, dataset: str, model_name: Optional[str] = None) -> None:
    """
    Run 5-fold cross-validation evaluation for models.

    Args:
        experiment_dir: Experiment results directory
        dataset: Dataset name ('ML1M' or 'DBBOOK')
        model_name: Specific model to evaluate (None for all models)
    """
    data_dir, data_name, original_id_inter = _get_dataset_config(dataset)
    models = [model_name] if model_name is not None else get_models()

    for model in models:
        config_results = {}
        all_fold_results = []
        per_user_by_config = {}

        # Process each fold
        for fold in range(5):
            dataset_name = f'{data_name}{fold}'
            results_path = os.path.join(experiment_dir, model, 'RESULTS', dataset_name)

            configs = [
                conf for conf in os.listdir(results_path)
                if os.path.isdir(os.path.join(results_path, conf))
            ]

            for conf in configs:
                # Run main evaluation
                main(
                    model=model,
                    mm_feat_config=conf,
                    dataset_name=dataset_name,
                    experiment_dir=experiment_dir,
                    data_dir=data_dir
                )

                # Process and store results
                fold_df, per_user_df_mapped = _process_fold_results(
                    experiment_dir, model, dataset_name, conf, fold, data_dir, original_id_inter
                )

                # Store config results
                if conf not in config_results:
                    config_results[conf] = []
                config_results[conf].append(fold_df)

                # Store individual fold results
                all_fold_results.append(fold_df.iloc[0].to_dict())

                # Store per-user results
                if per_user_df_mapped is not None:
                    if conf not in per_user_by_config:
                        per_user_by_config[conf] = []
                    per_user_by_config[conf].append(per_user_df_mapped)

        # Aggregate and save all results
        _aggregate_and_save_results(
            config_results, all_fold_results, per_user_by_config, experiment_dir, model
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calculate recommendation evaluation metrics')

    parser.add_argument(
        '--model', '-m',
        type=str,
        default=None,
        help='Model name (if not specified, evaluates all models)'
    )
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        choices=['ML1M', 'DBBOOK'],
        required=True,
        help='Dataset name (ML1M or DBBOOK)'
    )
    parser.add_argument(
        '--folder', '-f',
        type=str,
        required=True,
        help='Experiment results directory'
    )

    args = parser.parse_args()

    run_cross_validation(
        experiment_dir=args.folder,
        dataset=args.dataset,
        model_name=args.model
    )