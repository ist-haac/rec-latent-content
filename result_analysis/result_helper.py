import pandas as pd
import os
from scipy import stats
import warnings
import numpy as np


baseline = ["genres", "plot", "genres_plot"]
aspect = ["genres+aspect", "plot+aspect", "genres_plot+aspect"]
interpretation = ["genres+interpretation", "plot+interpretation", "genres_plot+interpretation"]
manifestation = ["genres+manifestation", "plot+manifestation", "genres_plot+manifestation"]
aspect_interpretation_manifestation = ['genres_plot+aspect_interpretation_manifestation']

def interleave(base, aug):
    return [item for pair in zip(base, aug) for item in pair]

order = {
    'h1': interleave(baseline, aspect),
    'h2': interleave(baseline, interpretation),
    'h3': interleave(baseline, manifestation),
    'h4': ['genres_plot'] + aspect_interpretation_manifestation,
    'all_hp': baseline + aspect + interpretation + manifestation + aspect_interpretation_manifestation,
    'borda_hidden_aspects': aspect + interpretation + manifestation
}


accuracy_metrics = ['recall', 'precision', 'ndcg', 'hit']
beyond_metrics = ['gini','epc']

accuracy_metrics_at_k = [f"{m}@{k}" for k in [10, 20] for m in accuracy_metrics]    
metrics_at_k = [f"{m}@{k}" for k in [10, 20] for m in accuracy_metrics+beyond_metrics]    


def load_results(model, group, dataset=None, K=[10,20]):
    folder = f"{dataset}"
    df_avg_accuracy = pd.read_csv(f"{folder}/{model}/RESULTS/k_fold_averaged_results.csv")        
    df_avg_accuracy_beyond = pd.read_csv(f"{folder}/{model}/RESULTS/k_fold_averaged_results_beyond.csv")

    # Reverse Gini index = 1- Gini
    for k in K:
        df_avg_accuracy_beyond[f'gini@{k}'] = 1.0 - df_avg_accuracy_beyond[f'gini@{k}']

    df_avg_accuracy = df_avg_accuracy[df_avg_accuracy['config'].isin(order[group])]
    df_avg_accuracy_beyond = df_avg_accuracy_beyond[df_avg_accuracy_beyond['config'].isin(order[group])]
    
    # Sort
    df_avg_accuracy['config'] = pd.Categorical(df_avg_accuracy['config'], categories=order[group], ordered=True)
    df_avg_accuracy = df_avg_accuracy.sort_values('config')
    df_avg_accuracy = df_avg_accuracy[['config'] + [f"{m}@{k}" for k in K for m in accuracy_metrics]]

    df_avg_accuracy_beyond['config'] = pd.Categorical(df_avg_accuracy_beyond['config'], categories=order[group], ordered=True)
    df_avg_accuracy_beyond = df_avg_accuracy_beyond.sort_values('config')
    df_avg_accuracy_beyond = df_avg_accuracy_beyond[['config'] + [f"{m}@{k}" for k in K for m in beyond_metrics]]    

    return df_avg_accuracy, df_avg_accuracy_beyond




def borda_count(models, K=[10, 20], hp='all_hp'):
    """
    Computes Borda count rankings for configs across all models.
    Uses configurations from order['all_hp'] and accuracy_metrics for k in K.

    Returns:
        df_ml1m : Borda count for ML1M dataset
        df_dbbook : Borda count for DBBOOK dataset
        df_overall : Borda count combining both datasets
    """

    datasets = ['ML1M', 'DBBOOK']
    overall_metrics = [f"{m}@{k}" for m in accuracy_metrics for k in K]

    borda_ml1m = {}
    borda_dbbook = {}
    borda_overall = {}
    
    
    for dataset in datasets:
        for model in models:
            df_avg_accuracy, _ = load_results(model=model, group=hp, dataset=dataset, K=K)

            configs = df_avg_accuracy['config'].tolist()

            # Compute borda count for each metric
            # Sort ascending=True means lowest value gets rank 0, highest gets rank n-1
            # For accuracy metrics (higher is better), this gives more points to better configs
            for metric in overall_metrics:
                ranked = df_avg_accuracy.sort_values(metric, ascending=True)['config'].tolist()
                for points, config in enumerate(ranked):
                    if dataset == 'ML1M':
                        borda_ml1m[config] = borda_ml1m.get(config, 0) + points
                    else:  # DBBOOK
                        borda_dbbook[config] = borda_dbbook.get(config, 0) + points
                    # Overall combines both datasets
                    borda_overall[config] = borda_overall.get(config, 0) + points

    def to_df(borda_dict, score_col):
        df = pd.DataFrame(list(borda_dict.items()), columns=['config', score_col])
        df = df.sort_values(score_col, ascending=False).reset_index(drop=True)
        df['rank'] = df[score_col].rank(ascending=False, method='min').astype(int)
        return df

    df_ml1m = to_df(borda_ml1m, 'borda_ml1m')
    df_dbbook = to_df(borda_dbbook, 'borda_dbbook')
    df_overall = to_df(borda_overall, 'borda_overall')

    return {
        'ml1m': df_ml1m,
        'dbbook': df_dbbook, 
        'overall': df_overall
    }    





config_name_mapping = {
    'genres': 'G',
    'plot': 'P',
    
    'genres+aspect': 'GA',
    'genres+interpretation': 'GI',
    'genres+manifestation': 'GM',
    
    'plot+aspect': 'PA',
    'plot+interpretation': 'PI',
    'plot+manifestation': 'PM',

    'genres_plot': 'GP',
    'genres_plot+aspect': 'GPA',
    'genres_plot+interpretation': 'GPI',
    'genres_plot+manifestation': 'GPM',
    'genres_plot+aspect_interpretation_manifestation': 'GPAIM',
}




def format_df(df_models):
    """
    Format metric columns by combining value and p-value into strings like '0.20898(***)'.
    Returns a DataFrame with only ['model', 'config'] + accuracy_metrics_at_k columns.
    """
    df = df_models.copy()
    for m in metrics_at_k:
        df[m] = (
            df[m].round(5).astype(str) +
            df[f'{m}_pval'].fillna('').astype(str)
        )
    return df[['dataset', 'model', 'config'] + metrics_at_k]


def display_results(df,
                dataset,
                model,
                group):
    """
    Style a formatted DataFrame.
    """
    df = df[(df['model'] == model) & (df['dataset'] == dataset) & (df['config'].isin(order[group]))].copy()
    df['config'] = df['config'].astype(str).map(config_name_mapping).fillna(df['config'].astype(str))
    return df


