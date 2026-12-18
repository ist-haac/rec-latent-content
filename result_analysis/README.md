# Result Analysis

This directory contains scripts and tools for analyzing experimental results, computing statistics, and generating visualizations.

## Files

- **result_helper.py**: Helper functions for loading and processing experimental results.
- **statistics_helper.py**: Statistical analysis utilities (significance tests, confidence intervals, etc.).
- **full_results.py**: Main script to perform statistical analysis (significance tests, confidence intervals, etc.). Run with: 
    ```bash
    python full_results.py
    ```

    For each hypothesis $\in \{H1, H2, H3, H4\}$, this script generates a CSV file with all results. After execution, the complete results can be visualized using the `display_results.ipynb` notebook.

- **results_plot.py**: Plotting utilities for visualizing experimental results.
- **display_results.ipynb**: Jupyter notebook for result visualization. **Note**: Before using this notebook, you must run `python full_results.py` to calculate the statistical analysis and generate the CSV files with all experiment results.

## Output Files
After running `python full_results.py`, the following files are created:
- `results_h*.csv`: Results for each hypothesis (for each dataset, metric, cutoff $k \in \{10, 20\}$).
- `borda_*.csv`: Borda count rankings for different cutoff values (cutoff $k \in \{10, 20\}$), datasets, and overall.
