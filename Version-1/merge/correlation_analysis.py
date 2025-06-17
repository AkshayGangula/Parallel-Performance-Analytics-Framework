# merge/correlation_analysis.py

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from config import CSV_OUTPUT_DIR, PLOT_OUTPUT_DIR

def run_correlation_analysis():
    """
    Load zoomed-in metrics (memory copy, stall, kernel, sync, runtime),
    compute correlation matrix, and save plots.
    """
    print("[Correlation] Loading zoom-in CSVs...")

    memcopy_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_zoom_bins.csv"))
    stall_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv"))
    kernel_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_duration_zoom_bins.csv"))
    sync_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "sync_metrics_zoom_bins.csv"))
    runtime_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_api_zoom_bins.csv"))

    # Merge on [time_bin, rank]
    merged_df = (
        memcopy_df
        .merge(stall_df, on=['time_bin', 'rank'], how='inner')
        .merge(kernel_df, on=['time_bin', 'rank'], how='inner')
        .merge(sync_df, on=['time_bin', 'rank'], how='inner')
        .merge(runtime_df, on=['time_bin', 'rank'], how='inner')
    )

    merged_path = os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv")
    merged_df.to_csv(merged_path, index=False)

    print("[Correlation] Computing correlation matrix...")

    # Select key variability columns explicitly
    variability_cols = [
        'std_mem_bytes',    # from memory copy
        'stall_std',        # from memory stall
        'std_kernel_dur',   # from kernel
        'std_sync_dur',     # from sync
        'runtime_avg_duration'  # from runtime
    ]

    corr_matrix = merged_df[variability_cols].corr()

    corr_csv = os.path.join(CSV_OUTPUT_DIR, "metric_correlation_matrix.csv")
    corr_matrix.to_csv(corr_csv)

    print("[Correlation] Plotting heatmap...")
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Between Zoomed Metrics (Including Stall)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, "metric_correlation_heatmap.png"))
    plt.close()
