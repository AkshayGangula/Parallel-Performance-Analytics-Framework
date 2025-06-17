# ==========================================
# File: main.py
# Parallel Performance Analytics Framework
# ==========================================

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

# Configure logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# Step 0: Prepare output folders
os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
os.makedirs("results/logs", exist_ok=True)

# Measure full framework time
total_start_time = time.time()

try:
    logging.info("Connecting to database...")
    conn = sqlite3.connect(DB_PATHS[0])  # Start with first database
    trace_data = load_trace_tables(conn)
except Exception as e:
    logging.error(f"Failed to load database: {e}")
    raise
finally:
    conn.close()

# Step 1: Determine global time range and bin edges
logging.info("Determining global time range and bin edges...")
global_start = min(
    trace_data['memcpy']['start'].min(),
    trace_data['sync']['start'].min(),
    trace_data['kernel']['start'].min(),
    trace_data['runtime']['start'].min()
)
global_end = max(
    trace_data['memcpy']['end'].max(),
    trace_data['sync']['end'].max(),
    trace_data['kernel']['end'].max(),
    trace_data['runtime']['end'].max()
)
bin_edges = generate_time_bins(global_start, global_end, BIN_WIDTH)

# Step 2: Assign bins to events
logging.info("Assigning bins to events...")
for key in ['memcpy', 'sync', 'kernel', 'runtime']:
    trace_data[key] = assign_bins(trace_data[key], bin_edges)

# Step 3: Compute coarse metrics
logging.info("Computing coarse metrics...")
t0_coarse = time.time()

mem_stats = compute_memcpy_stats(trace_data['memcpy'])
stall_stats = compute_memory_stall(
    {
        'CUPTI_ACTIVITY_KIND_MEMCPY': trace_data['memcpy'],
        'CUPTI_ACTIVITY_KIND_KERNEL': trace_data['kernel']
    },
    bin_edges,
    rank=0,
    zoom_bins=None
)
sync_stats = compute_sync_stats(trace_data['sync'])
kernel_stats = compute_kernel_stats(trace_data['kernel'])
runtime_stats = compute_runtime_stats(trace_data['runtime'], string_ids=trace_data['lookup_strings'])

t1_coarse = time.time()
logging.info(f"Coarse metrics computed in {t1_coarse - t0_coarse:.2f} seconds.")

# Step 4: Merge coarse metrics and find top-K high variability bins
logging.info("Merging metrics and selecting top-K bins...")
merged_df, top_bins, corr_matrix = compute_merged_variability(
    mem_stats, stall_stats, sync_stats, kernel_stats, runtime_stats,
)

merged_csv_path = os.path.join(CSV_OUTPUT_DIR, "merged_metrics.csv")
merged_df.to_csv(merged_csv_path, index=False)
logging.info(f"Merged metrics saved to {merged_csv_path}")

logging.info(f"Top {TOP_K} high-variability bins selected: {top_bins}")

# Step 5: Perform zoom-in analysis
logging.info("Zoom-in analysis starting...")
t0_zoom = time.time()

zoom_in_analysis(DB_PATHS, top_bins, bin_edges)

t1_zoom = time.time()
logging.info(f"Zoom-in analysis completed in {t1_zoom - t0_zoom:.2f} seconds.")

# Step 6: Correlation matrix and plotting
logging.info("Correlation analysis starting...")
run_correlation_analysis()

# Step 7: Generate insight summary
logging.info("Generating insight summary...")
generate_insight_summary()

# Step 8: Visualization
logging.info("Generating visualization plots...")
merged_zoom_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv"))
visualize_all(merged_zoom_df, top_bins)

# Step 9: Save timing results
logging.info("Saving timing results...")
total_end_time = time.time()
total_runtime = total_end_time - total_start_time

# Save timing results to CSV
timing_data = {
    "coarse_metric_time_sec": round(t1_coarse - t0_coarse, 2),
    "zoom_analysis_time_sec": round(t1_zoom - t0_zoom, 2),
    "total_framework_time_sec": round(total_runtime, 2)
}

timing_csv_path = os.path.join(CSV_OUTPUT_DIR, "framework_timing.csv")
write_header = not os.path.exists(timing_csv_path)

with open(timing_csv_path, mode='a', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=timing_data.keys())
    if write_header:
        writer.writeheader()
    writer.writerow(timing_data)

logging.info(f"Timing results saved to {timing_csv_path}")
logging.info(f"Full framework executed in {total_runtime:.2f} seconds.")