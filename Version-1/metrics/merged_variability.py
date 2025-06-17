# ==========================================
# File: metrics/merged_variability.py (Updated for Parallel)
# ==========================================

import pandas as pd

def compute_merged_variability(mem_stats, stall_stats, sync_stats, kernel_stats, runtime_stats):
    """
    Merge per-bin metrics (including memory stall) and compute variability scores.

    Parameters:
        mem_stats (pd.DataFrame): Memory copy stats
        stall_stats (pd.DataFrame): Memory stall stats (new)
        sync_stats (pd.DataFrame): Synchronization stats
        kernel_stats (pd.DataFrame): Kernel stats
        runtime_stats (pd.DataFrame): Runtime API stats

    Returns:
        merged_df (pd.DataFrame): Merged per-bin metrics
        top_bins (List[int]): Top bins with highest total variability
        corr_matrix (pd.DataFrame): Correlation matrix across variability sources
    """

    # Merge all metric DataFrames on time_bin and rank
    merged = (
        mem_stats
        .merge(stall_stats, on=['time_bin', 'rank'], how='outer')
        .merge(sync_stats, on=['time_bin', 'rank'], how='outer')
        .merge(kernel_stats, on=['time_bin', 'rank'], how='outer')
        .merge(runtime_stats, on=['time_bin', 'rank'], how='outer')
        .fillna(0)
    )

    # Create 'total_var' column including stall variability
    merged['total_var'] = (
        merged['std_mem_bytes'] +
        merged['stall_std'] +
        merged['std_sync_dur'] +
        merged['std_kernel_dur']
    )

    # Select top bins globally (ignoring rank)
    N_TOP = 5
    bin_variability = merged.groupby('time_bin')['total_var'].sum().reset_index()
    top_bins = bin_variability.nlargest(N_TOP, 'total_var')['time_bin'].tolist()

    # Correlation matrix among sources
    corr_matrix = merged[[ 
        'std_mem_bytes', 'stall_std', 'std_sync_dur', 'std_kernel_dur', 'runtime_avg_duration'
    ]].corr()

    return merged, top_bins, corr_matrix