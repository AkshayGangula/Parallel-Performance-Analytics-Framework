# ==========================================
# File: driver.py
# Parallel Performance Analytics Framework 
# ==========================================

from mpi4py import MPI
import os
import sqlite3
import pandas as pd
import time
import csv
import logging

from config import DB_PATHS, CSV_OUTPUT_DIR, PLOT_OUTPUT_DIR, BIN_WIDTH, TOP_K

from utils.time_binning import generate_time_bins, assign_bins
from utils.loader import load_trace_tables
from visualization.plotting import visualize_all
from analysis.insight import generate_insight_summary

from metrics.memory_metrics import compute_memcpy_stats
from metrics.memory_stall import compute_memory_stall
from metrics.kernel_metrics import compute_kernel_stats
from metrics.runtime_metrics import compute_runtime_stats
from metrics.sync_metrics import compute_sync_stats
from metrics.merged_variability import compute_merged_variability

from merge.zoom_merge import zoom_in_analysis
from merge.correlation_analysis import run_correlation_analysis

logging.basicConfig(level=logging.INFO, format='[Rank %(process)d] [%(levelname)s] %(message)s')

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Prepare result folders on rank 0
if rank == 0:
    os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)

comm.Barrier()

total_start_time = time.time()

# Phase 1: Load database and trace data
t_db_start = time.time()

try:
    logging.info(f"Connecting to database for rank {rank}...")
    conn = sqlite3.connect(DB_PATHS[rank])
    trace_data = load_trace_tables(conn)
except Exception as e:
    logging.error(f"Failed to load database for rank {rank}: {e}")
    raise
finally:
    conn.close()

t_db_end = time.time()
logging.info(f"Database loaded in {t_db_end - t_db_start:.2f} seconds.")

# Phase 2: Time range + bin generation
t_bin_start = time.time()

logging.info("Determining local time range...")
local_start = min(
    trace_data['memcpy']['start'].min(),
    trace_data['sync']['start'].min(),
    trace_data['kernel']['start'].min(),
    trace_data['runtime']['start'].min()
)
local_end = max(
    trace_data['memcpy']['end'].max(),
    trace_data['sync']['end'].max(),
    trace_data['kernel']['end'].max(),
    trace_data['runtime']['end'].max()
)

all_starts = comm.gather(local_start, root=0)
all_ends = comm.gather(local_end, root=0)

if rank == 0:
    global_start = min(all_starts)
    global_end = max(all_ends)
    bin_edges = generate_time_bins(global_start, global_end, BIN_WIDTH)
else:
    bin_edges = None

bin_edges = comm.bcast(bin_edges, root=0)

# Assign time bins to all event types
logging.info("Assigning bins to events...")
for key in ['memcpy', 'sync', 'kernel', 'runtime']:
    trace_data[key] = assign_bins(trace_data[key], bin_edges)

t_bin_end = time.time()
logging.info(f"Time binning completed in {t_bin_end - t_bin_start:.2f} seconds.")

# Phase 3: Metric computation (local)
logging.info("Computing local metrics...")
t0_coarse = time.time()

mem_stats = compute_memcpy_stats(trace_data['memcpy'], rank)
stall_stats = compute_memory_stall(
    {
        'CUPTI_ACTIVITY_KIND_MEMCPY': trace_data['memcpy'],
        'CUPTI_ACTIVITY_KIND_KERNEL': trace_data['kernel']
    },
    bin_edges,
    rank=rank,
    zoom_bins=None
)
sync_stats = compute_sync_stats(trace_data['sync'], rank)
kernel_stats = compute_kernel_stats(trace_data['kernel'], rank)
runtime_stats = compute_runtime_stats(trace_data['runtime'], string_ids=trace_data['lookup_strings'], rank=rank)

t1_coarse = time.time()
logging.info(f"Local coarse metrics computed in {t1_coarse - t0_coarse:.2f} seconds.")

# Phase 4: Gather metrics from all ranks
logging.info("Gathering metrics at rank 0...")
all_mem_stats = comm.gather(mem_stats, root=0)
all_stall_stats = comm.gather(stall_stats, root=0)
all_sync_stats = comm.gather(sync_stats, root=0)
all_kernel_stats = comm.gather(kernel_stats, root=0)
all_runtime_stats = comm.gather(runtime_stats, root=0)

# Phase 5: Rank 0 continues with global processing
if rank == 0:
    logging.info("Merging gathered metrics...")

    mem_df = pd.concat(all_mem_stats, ignore_index=True)
    stall_df = pd.concat(all_stall_stats, ignore_index=True)
    sync_df = pd.concat(all_sync_stats, ignore_index=True)
    kernel_df = pd.concat(all_kernel_stats, ignore_index=True)
    runtime_df = pd.concat(all_runtime_stats, ignore_index=True)

    merged_df, top_bins, corr_matrix = compute_merged_variability(
        mem_df, stall_df, sync_df, kernel_df, runtime_df
    )

    merged_csv_path = os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv")
    merged_df.to_csv(merged_csv_path, index=False)
    logging.info(f"Merged metrics saved to {merged_csv_path}")
    logging.info(f"Top {TOP_K} high-variability bins selected: {top_bins}")

    # Phase 6: Zoom-in analysis for top bins
    logging.info("Zoom-in analysis starting...")
    t0_zoom = time.time()

    zoom_in_analysis(DB_PATHS, top_bins, bin_edges)

    t1_zoom = time.time()
    logging.info(f"Zoom-in analysis completed in {t1_zoom - t0_zoom:.2f} seconds.")

    # Phase 7: Correlation + insight
    logging.info("Correlation and insight generation starting...")
    t_corr_start = time.time()

    run_correlation_analysis()
    generate_insight_summary()

    t_corr_end = time.time()
    logging.info(f"Correlation + insight finished in {t_corr_end - t_corr_start:.2f} seconds.")

    # Phase 8: Visualization
    logging.info("Generating visualization plots...")
    t_plot_start = time.time()

    merged_zoom_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv"))
    visualize_all(merged_zoom_df, top_bins)

    t_plot_end = time.time()
    logging.info(f"Visualization completed in {t_plot_end - t_plot_start:.2f} seconds.")

    # Phase 9: Timing summary
    logging.info("Saving timing results...")
    total_end_time = time.time()
    total_runtime = total_end_time - total_start_time

    timing_data = {
        "db_load_time_sec": round(t_db_end - t_db_start, 2),
        "binning_time_sec": round(t_bin_end - t_bin_start, 2),
        "coarse_metric_time_sec": round(t1_coarse - t0_coarse, 2),
        "zoom_analysis_time_sec": round(t1_zoom - t0_zoom, 2),
        "correlation_insight_time_sec": round(t_corr_end - t_corr_start, 2),
        "plotting_time_sec": round(t_plot_end - t_plot_start, 2),
        "total_framework_time_sec": round(total_runtime, 2)
    }

    timing_csv_path = os.path.join(CSV_OUTPUT_DIR, "framework_timing_parallel.csv")
    write_header = not os.path.exists(timing_csv_path)

    with open(timing_csv_path, mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=timing_data.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(timing_data)

    logging.info(f"Timing results saved to {timing_csv_path}")

    # Phase 10: Basic I/O logging 
    output_file_count = len(os.listdir(CSV_OUTPUT_DIR)) + len(os.listdir(PLOT_OUTPUT_DIR))
    logging.info(f"Estimated number of result files written: {output_file_count}")
    logging.info(f"Full parallel framework executed in {total_runtime:.2f} seconds.")

comm.Barrier()

if rank == 0:
    logging.info("Parallel framework execution complete!")

