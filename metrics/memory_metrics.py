# metrics/memory_metrics.py

import pandas as pd

def compute_memcpy_stats(df_memcpy, rank):
    """
    Compute memory copy statistics per bin.

    Parameters:
        df_memcpy (pd.DataFrame): DataFrame with memcpy events 
        rank (int): MPI rank identifier

    Returns:
        pd.DataFrame: per-bin memory copy metrics
    """
    if 'duration' not in df_memcpy.columns:
        df_memcpy['duration'] = df_memcpy['end'] - df_memcpy['start']

    assert 'bin' in df_memcpy.columns, "'bin' column missing in df_memcpy"

    mem_stats = (
        df_memcpy
        .groupby('bin')
        .agg(
            count_mem=('duration', 'count'),
            sum_bytes=('bytes', 'sum'),
            mean_mem_dur=('duration', 'mean'),
            std_mem_bytes=('bytes', 'std')
        )
        .reset_index()
    )
    mem_stats['rank'] = rank
    return mem_stats

def get_zoom_in_metrics(df_memcpy, bin_list):
    """
    Extract zoom-in level fields from memcpy events for selected bins.

    Parameters:
        df_memcpy (pd.DataFrame): Full memcpy event DataFrame
        bin_list (list): List of bin indices to filter on

    Returns:
        pd.DataFrame: zoomed-in event-level records
    """
    zoomed = df_memcpy[df_memcpy['bin'].isin(bin_list)].copy()
    zoomed['duration'] = zoomed['end'] - zoomed['start']

    # Ensure required fields are present
    fields = ['start', 'end', 'duration', 'bin', 'bytes', 'deviceId', 'copyKind']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'

    return zoomed[fields]

