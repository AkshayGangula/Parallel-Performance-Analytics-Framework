# ==========================================
# File: merge/correlation_analysis.py
# ==========================================

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from config import CSV_OUTPUT_DIR, PLOT_OUTPUT_DIR

def run_correlation_analysis():
    """
    Analyze cross-metric correlations in merged zoom metrics.
    Saves correlation matrix as CSV, heatmap, and logs top 3 correlations.
    """
    input_path = os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv")
    if not os.path.exists(input_path):
        print(f"[Correlation] File not found: {input_path}")
        return

    df = pd.read_csv(input_path)

    metric_cols = [
        'mean_mem_dur',
        'stall_mean',
        'mean_kernel_dur',
        'mean_sync_dur',
        'runtime_avg_duration'
    ]

    df_corr = df[metric_cols].corr()

    # Save correlation matrix as CSV
    corr_csv_path = os.path.join(CSV_OUTPUT_DIR, "metric_correlation_matrix.csv")
    df_corr.to_csv(corr_csv_path)
    print(f"[Correlation] Matrix saved to {corr_csv_path}")

    # Save heatmap
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(df_corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Metric Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, "correlation_matrix_heatmap.png"))
    plt.close()
    print("[Correlation] Heatmap saved.")

    # Identify top 3 strongest non-self correlations
    upper = df_corr.where(~np.tril(np.ones(df_corr.shape)).astype(bool))
    pairs = (
        upper.stack()
        .reset_index()
        .rename(columns={'level_0': 'Metric A', 'level_1': 'Metric B', 0: 'Correlation'})
    )
    top3 = pairs.reindex(pairs['Correlation'].abs().sort_values(ascending=False).index).head(3)

    # Log top correlations
    log_path = os.path.join("results/logs", "zoom_in_analysis_summary.txt")
    with open(log_path, 'a') as f:
        f.write("=== Top 3 Metric Correlations (Zoom Bins) ===\n")
        for _, row in top3.iterrows():
            f.write(f"{row['Metric A']} vs {row['Metric B']}: {row['Correlation']:.3f}\n")
        f.write("\n")

