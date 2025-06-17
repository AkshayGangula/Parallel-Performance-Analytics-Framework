# metrics/sync_metrics.py

import pandas as pd

def compute_sync_stats(df_sync, rank):
    """
    Compute synchronization event statistics per time bin.

    Parameters:
        df_sync (pd.DataFrame): DataFrame with sync events, must have 'start', 'end', 'time_bin'

    Returns:
        pd.DataFrame: synchronization event metrics per bin
    """
    if 'duration' not in df_sync.columns:
        df_sync['duration'] = df_sync['end'] - df_sync['start']

    sync_stats = (
        df_sync
        .groupby('time_bin')
        .agg(
            count_sync=('duration', 'count'),
            mean_sync_dur=('duration', 'mean'),
            std_sync_dur=('duration', 'std')
        )
        .reset_index()
    )
    sync_stats['rank'] = rank
    return sync_stats

def get_zoom_in_metrics(df_sync, bin_list):
    zoomed = df_sync[df_sync['bin'].isin(bin_list)].copy()
    zoomed['duration'] = zoomed['end'] - zoomed['start']
    # Ensure syncType is kept
    fields = ['start', 'end', 'duration', 'bin', 'deviceId', 'syncType']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]
