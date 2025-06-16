# ==========================================
# File: merge/zoom_merge.py
# ==========================================

import os
import pandas as pd
import time
import psutil
from config import CSV_OUTPUT_DIR
from metrics.memory_stall import compute_memory_stall
from metrics.memory_metrics import compute_memcpy_stats, get_zoom_in_metrics as get_memcpy_zoom_in_metrics
from metrics.kernel_metrics import compute_kernel_stats, get_zoom_in_metrics as get_kernel_zoom_in_metrics
from metrics.sync_metrics import compute_sync_stats, get_zoom_in_metrics as get_sync_zoom_in_metrics
from metrics.runtime_metrics import compute_runtime_stats, get_zoom_in_metrics as get_runtime_zoom_in_metrics
from utils.loader import load_single_table
from utils.time_binning import assign_bins

def zoom_in_analysis(db_paths, top_bins, bin_edges):
    """
    Compute zoom-level metrics and extract zoomed event data for selected top bins.
    Saves both per-bin summary metrics and per-event records for insight and plotting.
    Logs memory usage and processing time.
    """
    zoom_memcpy_stats = []
    zoom_stall_stats = []
    zoom_kernel_stats = []
    zoom_sync_stats = []
    zoom_runtime_stats = []

    zoom_memcpy_events = []
    zoom_kernel_events = []
    zoom_sync_events = []
    zoom_runtime_events = []

    os.makedirs("results/logs", exist_ok=True)
    log_path = os.path.join("results/logs", "zoom_in_analysis_log.txt")
    log_lines = []

    t0 = time.time()
    process = psutil.Process()

    for rank, db_path in enumerate(db_paths):
        print(f"[Zoom] Rank {rank}: Processing {db_path}")
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        # Load raw trace tables
        memcpy_df = load_single_table(db_path, 'CUPTI_ACTIVITY_KIND_MEMCPY')
        kernel_df = load_single_table(db_path, 'CUPTI_ACTIVITY_KIND_KERNEL')
        sync_df = load_single_table(db_path, 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION')
        runtime_df = load_single_table(db_path, 'CUPTI_ACTIVITY_KIND_RUNTIME')
        strings_df = load_single_table(db_path, 'StringIds')

        # Assign bins to all event tables
        memcpy_df = assign_bins(memcpy_df, bin_edges)
        kernel_df = assign_bins(kernel_df, bin_edges)
        sync_df = assign_bins(sync_df, bin_edges)
        runtime_df = assign_bins(runtime_df, bin_edges)

        # Filter to top bins
        memcpy_zoom = memcpy_df[memcpy_df['bin'].isin(top_bins)].copy()
        kernel_zoom = kernel_df[kernel_df['bin'].isin(top_bins)].copy()
        sync_zoom = sync_df[sync_df['bin'].isin(top_bins)].copy()
        runtime_zoom = runtime_df[runtime_df['bin'].isin(top_bins)].copy()

        # Per-bin metrics
        zoom_memcpy_stats.append(compute_memcpy_stats(memcpy_zoom, rank))
        zoom_stall_stats.append(compute_memory_stall(
            {'CUPTI_ACTIVITY_KIND_MEMCPY': memcpy_df, 'CUPTI_ACTIVITY_KIND_KERNEL': kernel_df},
            bin_edges,
            rank,
            zoom_bins=top_bins
        ))
        zoom_kernel_stats.append(compute_kernel_stats(kernel_zoom, rank))
        zoom_sync_stats.append(compute_sync_stats(sync_zoom, rank))
        zoom_runtime_stats.append(compute_runtime_stats(runtime_zoom, rank, string_ids=strings_df))

        # Per-event zoomed records
        zoom_memcpy_events.append(get_memcpy_zoom_in_metrics(memcpy_df, top_bins))
        zoom_kernel_events.append(get_kernel_zoom_in_metrics(kernel_df, top_bins))
        zoom_sync_events.append(get_sync_zoom_in_metrics(sync_df, top_bins))
        zoom_runtime_events.append(get_runtime_zoom_in_metrics(runtime_df, top_bins, id_to_name=dict(zip(strings_df['id'], strings_df['value']))))

        # Memory and row usage logs
        mem_after = process.memory_info().rss / (1024 * 1024)
        delta_mem = mem_after - mem_before
        log_lines.append(f"[Zoom][Rank {rank}] Memory Δ: {delta_mem:+.2f} MB")
        log_lines.append(f"[Zoom][Rank {rank}] Rows: memcpy={len(memcpy_zoom)}, kernel={len(kernel_zoom)}, sync={len(sync_zoom)}, runtime={len(runtime_zoom)}")

    # Merge across ranks
    pd.concat(zoom_memcpy_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_zoom_bins.csv"), index=False)
    pd.concat(zoom_stall_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv"), index=False)
    pd.concat(zoom_kernel_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_duration_zoom_bins.csv"), index=False)
    pd.concat(zoom_sync_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "sync_metrics_zoom_bins.csv"), index=False)
    pd.concat(zoom_runtime_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_api_zoom_bins.csv"), index=False)

    # Save raw event-level records for insight and drill-down
    pd.concat(zoom_memcpy_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_kernel_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_sync_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "sync_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_runtime_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_events_zoom_bins.csv"), index=False)

    total_time = time.time() - t0
    log_lines.append(f"[Zoom] Total time: {total_time:.2f} seconds")

    with open(log_path, 'a') as f:
        f.write('\n'.join(log_lines) + '\n\n')

    print(f"[Zoom] Zoom-in completed in {total_time:.2f} seconds. Log saved.")

