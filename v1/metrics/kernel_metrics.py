# metrics/kernel_metrics.py

import pandas as pd

def compute_kernel_stats(df_kernel, rank):
    """
    Compute kernel execution statistics per time bin.

    Parameters:
        df_kernel (pd.DataFrame): DataFrame with kernel launch events, must have 'start', 'end', 'time_bin'

    Returns:
        pd.DataFrame: kernel execution metrics per bin
    """
    if 'duration' not in df_kernel.columns:
        df_kernel['duration'] = df_kernel['end'] - df_kernel['start']

    kernel_stats = (
        df_kernel
        .groupby('time_bin')
        .agg(
            count_kernel=('duration', 'count'),
            mean_kernel_dur=('duration', 'mean'),
            std_kernel_dur=('duration', 'std')
        )
        .reset_index()
    )
    kernel_stats['rank'] = rank
    return kernel_stats

# --- kernel_metrics.py ---
def get_zoom_in_metrics(df_kernel, bin_list):
    zoomed = df_kernel[df_kernel['bin'].isin(bin_list)].copy()
    zoomed['duration'] = zoomed['end'] - zoomed['start']
    # Ensure demangledName is kept
    fields = ['start', 'end', 'duration', 'bin', 'deviceId', 'demangledName']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]
