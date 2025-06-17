# metrics/memory_metrics.py

import pandas as pd

def compute_memcpy_stats(df_memcpy, rank):
    """
    Compute memory copy statistics per time bin.

    Parameters:
        df_memcpy (pd.DataFrame): DataFrame with memcpy events, must have 'start', 'end', 'bytes', 'time_bin'

    Returns:
        pd.DataFrame: memory copy metrics per bin
    """
    # Ensure 'duration' column exists
    if 'duration' not in df_memcpy.columns:
        df_memcpy.loc[:,'duration'] = df_memcpy['end'] - df_memcpy['start']

    # --- MODIFIED: Changed groupby column back to 'time_bin' ---
    # The assign_bins function creates a column named 'time_bin', so we must use that name.
    mem_stats = (
        df_memcpy
        .groupby('time_bin')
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
    NOTE: This function is no longer used by the main zoom_in_analysis workflow
    as of the MemoryError fix. The filtering is now done at the data loading stage.
    This is kept for potential future use or alternative analyses.
    """
    # Note: The 'bin' column name is correct here, as it is used differently
    # in the zoom_in_analysis function.
    zoomed = df_memcpy[df_memcpy['bin'].isin(bin_list)].copy()

    zoomed.loc[:, 'duration'] = zoomed['end'] - zoomed['start']
    
    fields = ['start', 'end', 'duration', 'bin', 'bytes', 'deviceId', 'copyKind']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]

