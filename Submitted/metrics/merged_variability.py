# ==========================================
# File: metrics/merged_variability.py
# ==========================================

import pandas as pd
from config import TOP_K

def compute_merged_variability(mem_stats, stall_stats, sync_stats, kernel_stats, runtime_stats):
    """
    Merge per-bin metrics and compute variability scores.

    Returns:
        merged_df (pd.DataFrame): Full per-bin merged metrics
        top_bins (List[int]): Top bins with highest total variability
        corr_matrix (pd.DataFrame): Correlation matrix across variability sources
    """

    merged = (
        mem_stats
        .merge(stall_stats, on=['bin', 'rank'], how='outer')
        .merge(sync_stats, on=['bin', 'rank'], how='outer')
        .merge(kernel_stats, on=['bin', 'rank'], how='outer')
        .merge(runtime_stats, on=['bin', 'rank'], how='outer')
        .fillna(0)
    )

    merged['total_var'] = (
        merged['std_mem_bytes'] +
        merged['stall_std'] +
        merged['std_sync_dur'] +
        merged['std_kernel_dur']
    )

    bin_variability = merged.groupby('bin')['total_var'].sum().reset_index()
    top_bins = bin_variability.nlargest(TOP_K, 'total_var')['bin'].tolist()

    corr_matrix = merged[[ 
        'std_mem_bytes', 'stall_std', 'std_sync_dur', 'std_kernel_dur', 'runtime_avg_duration'
    ]].corr()

    return merged, top_bins, corr_matrix

