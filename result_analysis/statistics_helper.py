from scipy import stats
import pingouin as pg
import numpy as np
import pandas as pd
import warnings
import re

from result_helper import load_results, order


comparison_set_dict = {
    'h1': [
        ["genres", "genres+aspect"],
        ["plot", "plot+aspect"],
        ["genres_plot", "genres_plot+aspect"]
    ],
    'h2': [
        ["genres", "genres+interpretation"],
        ["plot", "plot+interpretation"],
        ["genres_plot", "genres_plot+interpretation"],
    ],
    'h3': [
        ["genres", "genres+manifestation"],
        ["plot", "plot+manifestation"],
        ["genres_plot", "genres_plot+manifestation"],
    ],
    'h4': [
        ["genres_plot", "genres_plot+aspect_interpretation_manifestation"],
    ],

}

accuracy_metrics = ['precision', 'recall', 'ndcg', 'hit']
beyond_metrics = ['epc', 'gini']

accuracy_metrics_at_k = [f"{m}@{k}" for k in [10, 20] for m in accuracy_metrics]    
metrics_at_k = [f"{m}@{k}" for k in [10, 20] for m in accuracy_metrics+beyond_metrics]    


def hashtag(p):    
    return ("(***)" if p < 0.001 else
             "(**)" if p < 0.01 else
             "(*)" if p < 0.05 else "")



def format_p_values(values, n_hypotheses=-1):
    """
    Formats p-values with significance indicators after applying Bonferroni-Holm correction.

    Parameters:
        values (float, list): The p-value(s) to format.
        n_hypotheses (int, optional): Total number of hypotheses being tested. Defaults to 18.

    Returns:
        str or list: Formatted p-value(s) with significance indicators:
                    (***) for p < 0.001
                    (**) for p < 0.005
                    (*) for p < 0.05
    """
    if n_hypotheses < 0:
        raise ValueError("n_hypotheses < 0")

    
    print(f"Applying Bonferroni-Holm correction with n_hypotheses = {n_hypotheses}")
    
    def apply_bonferroni_holm(p_values, n_hyp):
        """
        Apply Bonferroni-Holm correction to a set of p-values.
        Args:
            p_values (float, list, tuple, np.ndarray): The p-values to apply
            n_hyp: Total number of hypotheses being tested
        """
        p_array = np.array(p_values, dtype=float)

        # Sort p-values
        sorted_indices = np.argsort(p_array)

        # Apply Bonferroni-Holm
        adj_p = np.ones_like(p_array)
        for i, idx in enumerate(sorted_indices):
            adjustment = n_hyp - i
            adj_p[idx] = min(p_array[idx] * adjustment, 1.0)
            #####!
            # adj_p[idx] = p_array[idx] * adjustment

        return adj_p    


    def format_single_p(adj_p):
        """
        Format a single p-value with significance indicators.
        """
        return np.array([f"{adj_p} " + hashtag(adj_p), hashtag(adj_p)])


    if isinstance(values, list):
        # Handle multiple p-values
        adjusted_p_values = apply_bonferroni_holm(values, n_hypotheses)

        # Format each p-value
        formatted = np.array([format_single_p(adj_p) for p, adj_p in zip(values, adjusted_p_values)])
        return formatted
    else:
        # Single p-value, apply standard Bonferroni
        adjusted_p = min(values * n_hypotheses, 1.0)
        return format_single_p(adjusted_p)



def wilcoxon(models, datasets=['ML1M', 'DBBOOK'], K=[10, 20], hp=None):
    """
    Compare two models using paired t-tests across multiple metrics.
    """
    if hp is None:
        raise AttributeError("hp is None")
        
    def MP_RBC(x, y):
        """
        Matched-pairs rank biserial correlation (Kerby 2014)
        https://journals.sagepub.com/doi/full/10.2466/11.IT.3.1 
        """
        diff = x - y
        diff = diff[diff != 0]
        r = stats.rankdata(abs(diff))
        rsum = r.sum()
        r_plus = np.sum((diff > 0) * r)
        r_minus = np.sum((diff < 0) * r)
        
        mp_RBC = (r_plus / rsum - r_minus / rsum)
        return mp_RBC

    def mean_diff(x, y, axis):
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)


    results = []
    df_models = []

    for dataset in datasets:
        for model in models:
            folder = f"{dataset}"
            df_model_acc, df_model_bey = load_results(model=model, dataset=dataset, group=hp, K=K)
            df_model = df_model_acc.merge(df_model_bey, left_on='config', right_on='config', how='inner')
            df_model['model'] = model
            df_model['dataset'] = dataset

            for metric in metrics_at_k:
                df_model[f'{metric}_pval'] = ''
                df_model[f'{metric}_es'] = np.nan
                df_model[f'{metric}_ci'] = ''
                df_model[f'{metric}_impr'] = np.nan

            df_models.append(df_model)

            for comparison in comparison_set_dict[hp]:
                config_a, config_b = comparison[0], comparison[1]

                            
                df_a = pd.read_csv(f"{folder}/{model}/RESULTS/users_results/{config_a}.csv")  
                df_b = pd.read_csv(f"{folder}/{model}/RESULTS/users_results/{config_b}.csv") 

                # Verify same users
                assert (df_a['originalUserID'] == df_b['originalUserID']).all(), "User IDs don't match!"                

                for metric in metrics_at_k:

                    if 'gini' in metric:
                        continue

                    value_a = df_model.loc[df_model['config'] == config_a, metric].values[0]
                    value_b = df_model.loc[df_model['config'] == config_b, metric].values[0]

                    scores_a = df_a[metric].values
                    scores_b = df_b[metric].values

                    mean_a = scores_a.mean()
                    mean_b = scores_b.mean()

                    
                    # Wilcox SCYPY
                    wilcox_result = stats.wilcoxon(scores_a, scores_b)                    
                    p_val = wilcox_result.pvalue
                    
                    # Matched-pairs rank biserial correlation (Kerby 2014)
                    # https://journals.sagepub.com/doi/full/10.2466/11.IT.3.1
                    mp_rbc = MP_RBC(scores_a, scores_b)                

                    # Confidence interval
                    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
                    ci_mean_diff = stats.bootstrap(
                        data=(scores_a, scores_b),
                        statistic=mean_diff,
                        vectorized=True, # Speedup: processes all resamples at once
                        paired=True,
                        n_resamples=10000,
                        confidence_level=0.95,
                        random_state=42
                    )

                    results.append({
                        'model': model,
                        'dataset': dataset,
                        'metric': metric,                    
                        'a': config_a,
                        'b': config_b,
                        'value_a': value_a,
                        'value_b': value_b,
                        'mean_a': mean_a,
                        'mean_b': mean_b,
                        'p_value': p_val,
                        'MP_RBC': mp_rbc,                         
                        'ci_low': ci_mean_diff.confidence_interval.low,
                        'ci_high': ci_mean_diff.confidence_interval.high,
                    })                


    df = pd.DataFrame(results)    

    formatted_p_values = format_p_values(values=list(df['p_value']), n_hypotheses=len(df))
 
    df['adj_p_value'] = formatted_p_values[:, 0]
    df['hashtag'] = formatted_p_values[:, 1]

    df_models = pd.concat(df_models)

    for idx, row in df.iterrows():
        model = row['model']
        dataset = row['dataset']
        stat_metric = row['metric']
        config_a = row['a']
        config_b = row['b']

        mask_stats = (
            (df['model'] == model) &
            (df['dataset'] == dataset) &
            (df['b'] == config_b) &
            (df['metric'] == stat_metric)
        )

        # Define which config is better (all metrics: higher is better)
        b_is_better = row['value_b'] > row['value_a']

        # Determine which config gets the stats (the better one)
        better_config = config_b if b_is_better else config_a

        # Create mask for the better config
        mask_model = (
            (df_models['model'] == model) &
            (df_models['dataset'] == dataset) &
            (df_models['config'] == better_config)
        )

        # Add stats to the better config (no inversion - always baseline - augmented)
        hashtag = df.loc[mask_stats, 'hashtag'].values[0]
        power = df.loc[mask_stats, 'MP_RBC'].values[0]
        low_ci = df.loc[mask_stats, 'ci_low'].values[0]
        high_ci = df.loc[mask_stats, 'ci_high'].values[0]

        df_models.loc[mask_model, f"{stat_metric}_pval"] = hashtag  # P-value
        df_models.loc[mask_model, f"{stat_metric}_es"] = power    # Effect size (baseline - augmented)
        df_models.loc[mask_model, f"{stat_metric}_ci"] = f"{low_ci:.3f};{high_ci:.3f}"    # Confidence interval 95%        

    return df, df_models



