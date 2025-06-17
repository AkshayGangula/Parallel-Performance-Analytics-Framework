# ==========================================
# File: metrics/memory_stall.py
# ==========================================

import pandas as pd
from utils.time_binning import assign_bins

def compute_memory_stall(trace_data, bin_edges, rank, zoom_bins):
    """
    Memory stall analysis:
    - For each top bin:
        - Filter MEMCPY and KERNEL events in that bin
        - Join on shared streamId
        - Compute stall = start_kernel - end_memcpy (where start_kernel > end_memcpy)
    - Return per-bin stall_mean and stall_std

    Parameters:
        trace_data: dict with keys CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_KERNEL
        bin_edges: array of bin edges (np.linspace)
        rank: rank ID for tagging
        zoom_bins: list of int, time_bin indices to analyze

    Returns:
        DataFrame with [time_bin, rank, stall_mean, stall_std]
    """
    memcpy_df = trace_data['CUPTI_ACTIVITY_KIND_MEMCPY']
    kernel_df = trace_data['CUPTI_ACTIVITY_KIND_KERNEL']

    # Assign bins (if not already assigned)
    memcpy_df = assign_bins(memcpy_df, bin_edges)
    kernel_df = assign_bins(kernel_df, bin_edges)

    if zoom_bins is None:
        zoom_bins = sorted(memcpy_df['time_bin'].dropna().unique())


    result_rows = []

    for b in zoom_bins:
        memcpy_bin = memcpy_df[memcpy_df['time_bin'] == b]
        kernel_bin = kernel_df[kernel_df['time_bin'] == b]

        # Only consider streamIds that appear in both
        common_streams = set(memcpy_bin['streamId']).intersection(kernel_bin['streamId'])
        if not common_streams:
            continue

        memcpy_bin = memcpy_bin[memcpy_bin['streamId'].isin(common_streams)]
        kernel_bin = kernel_bin[kernel_bin['streamId'].isin(common_streams)]

        # Merge on streamId
        merged = pd.merge(memcpy_bin, kernel_bin, on='streamId', suffixes=('_memcpy', '_kernel'))

        # Compute valid stalls: kernel starts after memcpy ends
        merged = merged[merged['end_memcpy'] <= merged['start_kernel']]
        merged['stall_duration'] = merged['start_kernel'] - merged['end_memcpy']

        if not merged.empty:
            row = {
                'time_bin': b,
                'rank': rank,
                'stall_mean': merged['stall_duration'].mean(),
                'stall_std': merged['stall_duration'].std()
            }
            result_rows.append(row)

    if result_rows:
        result_df = pd.DataFrame(result_rows)
    else:
        result_df = pd.DataFrame(columns=['time_bin', 'rank', 'stall_mean', 'stall_std'])

    return result_df


def get_zoom_in_metrics(df_stall, bin_list):
    zoomed = df_stall[df_stall['bin'].isin(bin_list)].copy()
    # Ensure deviceId is kept
    fields = ['start', 'end', 'stall_duration', 'bin', 'deviceId']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]
