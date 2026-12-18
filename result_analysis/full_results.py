import pandas as pd
from result_helper import load_results, borda_count, format_df, display_results
from statistics_helper import wilcoxon



def main():

    # Statistics
    # Wilcoxon signed-rank test
    #
    # For each model calculate p-values and full statistics 
    # (e.g., Effect size (Rank biserial correlation) and 95% Confidence Interval for the mean difference)
    # Export results to .csv files, for each HP

    # Note: Calculating p-values and complete statistics can take several minutes 

    # Outputs:
    #   results_{hp}.csv 
    #       will contain a table with results values along with p-value indicators (*, **, ***)
    #   comparison_results_{hp}.csv 
    #       will contain, for each comparison (baseline vs augmented, e.g., P vs P+M) 
    #       the result values, p-value indicators, Effect size and 95% confidence interval for the mean difference
    
    models = ['VBPR', 'MMGCN', 'SLMRec', 'LATTICE', 'FREEDOM', 'SMORE', 'DRAGON', 'PGL', 'MSCA']
    results = {}
    for hp in [f'h{i}' for i in range(1, 5)]:
        df_comparisons, df = wilcoxon(models=models, hp=hp)    
        results[hp] = df
        df.to_csv(f'results_{hp}.csv', index=False)
        df_comparisons.to_csv(f'comparison_results_{hp}.csv', index=False)


    # Calculate Borda counts for each cutoff k in {10, 20}
    # Export counts in .csv format, for each cutoff
    borda = {}
    for k in [10, 20]:
        borda[k] = borda_count(models, K=[k])
        print(f"Borda top@{k}")
        borda[k]['overall'].to_csv(f'borda_overall_{k}.csv', index=False)        
        borda[k]['ml1m'].to_csv(f'borda_ml1m_{k}.csv', index=False)        
        borda[k]['dbbook'].to_csv(f'borda_dbbook_{k}.csv', index=False)


if __name__ == "__main__":  
    main()


    