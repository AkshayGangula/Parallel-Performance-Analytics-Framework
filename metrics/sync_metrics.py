import pandas as pd

def compute_sync_stats(df_sync, rank):
    """
    Compute synchronization event statistics per time bin.

    Parameters:
        df_sync (pd.DataFrame): DataFrame with sync events, must have 'start', 'end', 'bin'

    Returns:
        pd.DataFrame: synchronization event metrics per bin
    """
    if 'duration' not in df_sync.columns:
        df_sync['duration'] = df_sync['end'] - df_sync['start']

    assert 'bin' in df_sync.columns, "'bin' column missing in df_sync"

    sync_stats = (
        df_sync
        .groupby('bin')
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
    fields = ['start', 'end', 'duration', 'bin', 'deviceId', 'syncType']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]

