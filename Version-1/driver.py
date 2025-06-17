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

# Rich library for enhanced CLI visuals
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn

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

# ==========================================
# Setup Rich and Logging (with fixes)
# ==========================================
# FIX 1: Force terminal for color output
console = Console(force_terminal=True) 
logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)]
)

# ==========================================
# MPI Setup
# ==========================================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Step 0: Prepare output folders (only rank 0)
if rank == 0:
    console.print(Panel.fit("[bold white] Parallel Performance Analytics Framework [/bold white]"))
    os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)

comm.Barrier()

# Measure full framework time
total_start_time = time.time()

try:
    # FIX 2: Add rank back to the logging message
    logging.info(f"Connecting to database for rank {rank}...")
    conn = sqlite3.connect(DB_PATHS[rank])
    trace_data = load_trace_tables(conn)
except Exception as e:
    logging.error(f"Failed to load database for rank {rank}: {e}")
    raise
finally:
    conn.close()

# Step 1: Determine global time range and bin edges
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

# Step 2: Assign bins to events
logging.info("Assigning time bins to events...")
for key in ['memcpy', 'sync', 'kernel', 'runtime']:
    trace_data[key] = assign_bins(trace_data[key], bin_edges)

# Step 3: Compute local metrics

# Rank 0 starts a status spinner
if rank == 0:
    status = console.status("[bold green]Performing coarse-grained analysis...", spinner="dots")
    status.start()

t0_coarse = time.time()
mem_stats = compute_memcpy_stats(trace_data['memcpy'], rank)
stall_stats = compute_memory_stall(
    {'CUPTI_ACTIVITY_KIND_MEMCPY': trace_data['memcpy'], 'CUPTI_ACTIVITY_KIND_KERNEL': trace_data['kernel']},
    bin_edges, rank=rank, zoom_bins=None
)
sync_stats = compute_sync_stats(trace_data['sync'], rank)
kernel_stats = compute_kernel_stats(trace_data['kernel'], rank)
runtime_stats = compute_runtime_stats(trace_data['runtime'], string_ids=trace_data['lookup_strings'], rank=rank)
t1_coarse = time.time()

# This log message is fine for all ranks to print
logging.info(f"Local coarse metrics computed in {t1_coarse - t0_coarse:.2f} seconds.")

# After gathering metrics, rank 0 will stop the spinner in the next section of the code.

# Step 4: Gather metrics at rank 0
logging.info("Gathering all metrics at rank 0...")
all_mem_stats = comm.gather(mem_stats, root=0)
all_stall_stats = comm.gather(stall_stats, root=0)
all_sync_stats = comm.gather(sync_stats, root=0)
all_kernel_stats = comm.gather(kernel_stats, root=0)
all_runtime_stats = comm.gather(runtime_stats, root=0)

# ==========================================
# Rank 0: Merge, Analyze, and Visualize
# ==========================================
if rank == 0:
    status.stop()
    logging.info("Merging gathered metrics...")
    mem_df = pd.concat(all_mem_stats, ignore_index=True)
    stall_df = pd.concat(all_stall_stats, ignore_index=True)
    sync_df = pd.concat(all_sync_stats, ignore_index=True)
    kernel_df = pd.concat(all_kernel_stats, ignore_index=True)
    runtime_df = pd.concat(all_runtime_stats, ignore_index=True)

    merged_df, top_bins, corr_matrix = compute_merged_variability(
        mem_df, stall_df, sync_df, kernel_df, runtime_df
    )

    merged_csv_path = os.path.join(CSV_OUTPUT_DIR, "merged_metrics.csv")
    merged_df.to_csv(merged_csv_path, index=False)
    logging.info(f"Merged metrics saved to {merged_csv_path}")
    logging.info(f"Top {TOP_K} high-variability bins selected: {top_bins}")

    # Step 6: Zoom-in analysis
    t0_zoom = time.time()
    with console.status(f"[bold green]Performing zoom-in analysis on bins {top_bins}...", spinner="dots"):
        zoom_in_analysis(DB_PATHS, top_bins, bin_edges)
    t1_zoom = time.time()
    logging.info(f"Zoom-in analysis completed in {t1_zoom - t0_zoom:.2f} seconds.")

    # Step 7: Correlation + Insight
    logging.info("Running correlation analysis...")
    run_correlation_analysis()
    logging.info("Generating insight summary...")
    generate_insight_summary()

    # Step 8: Visualization
    logging.info("Generating visualization plots...")
    merged_zoom_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "merged_zoom_metrics.csv"))
    visualize_all(merged_zoom_df, top_bins)

    # Step 9: Save and display timing results
    total_end_time = time.time()
    total_runtime = total_end_time - total_start_time

    timing_data = {
        "coarse_metric_time_sec": round(t1_coarse - t0_coarse, 2),
        "zoom_analysis_time_sec": round(t1_zoom - t0_zoom, 2),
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

    # Create and print summary table
    summary_table = Table(title="[bold]✅ Framework Execution Summary[/bold]")
    summary_table.add_column("Metric", style="cyan", no_wrap=True)
    summary_table.add_column("Value", style="magenta")
    summary_table.add_row("Coarse-Grained Analysis Time", f"{timing_data['coarse_metric_time_sec']:.2f} s")
    summary_table.add_row("Zoom-In Analysis Time", f"{timing_data['zoom_analysis_time_sec']:.2f} s")
    summary_table.add_row("[bold]Total Framework Time[/bold]", f"[bold]{timing_data['total_framework_time_sec']:.2f} s[/bold]")
    summary_table.add_row("Top Bins Identified", f"[green]{', '.join(map(str, top_bins))}[/green]")
    console.print(summary_table)

# Final Barrier before exiting
comm.Barrier()

if rank == 0:
    logging.info("Parallel framework execution complete!")