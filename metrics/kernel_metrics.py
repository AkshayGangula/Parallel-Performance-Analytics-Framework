# ==========================================
# File: metrics/kernel_metrics.py
# ==========================================
import pandas as pd

def compute_kernel_stats(df_kernel, rank):
    """
    Compute kernel execution stats per bin:
    - Count of kernel launches
    - Mean and std of kernel durations
    """
    if 'duration' not in df_kernel.columns:
        df_kernel['duration'] = df_kernel['end'] - df_kernel['start']

    assert 'bin' in df_kernel.columns, "'bin' column missing in df_kernel"

    kernel_stats = (
        df_kernel
        .groupby('bin')
        .agg(
            count_kernel=('duration', 'count'),
            mean_kernel_dur=('duration', 'mean'),
            std_kernel_dur=('duration', 'std')
        )
        .reset_index()
    )
    kernel_stats['rank'] = rank
    return kernel_stats

def get_zoom_in_metrics(df_kernel, bin_list):
    """
    Extract zoom-in kernel event records for selected bins.
    Ensures required fields like deviceId and demangledName are preserved.
    """
    if 'bin' not in df_kernel.columns and 'time_bin' in df_kernel.columns:
        df_kernel['bin'] = df_kernel['time_bin']

    zoomed = df_kernel[df_kernel['bin'].isin(bin_list)].copy()
    zoomed['duration'] = zoomed['end'] - zoomed['start']

    assert 'deviceId' in zoomed.columns, "deviceId missing in kernel data"
    assert 'demangledName' in zoomed.columns, "demangledName missing in kernel data"

    fields = ['start', 'end', 'duration', 'bin', 'deviceId', 'demangledName']
    return zoomed[fields]

