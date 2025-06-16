# ============================================
# Memory Stall Computation and Cross-bin Insight
# ============================================

import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

# --- Setup: Fix Python path and load config ---
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CSV_OUTPUT_DIR, PLOT_OUTPUT_DIR

# --- Config ---
BIN_ID = 19957
ranks = ['rank_0', 'rank_1', 'rank_2', 'rank_3']

# --- Paths ---
base_csv_path = os.path.join(CSV_OUTPUT_DIR, f"bin{BIN_ID}")
base_plot_path = os.path.join(PLOT_OUTPUT_DIR, f"bin{BIN_ID}")
base_log_path = os.path.join("logs")
log_file_path = os.path.join(base_log_path, f"bin{BIN_ID}.txt")

# Create necessary directories
os.makedirs(base_csv_path, exist_ok=True)
os.makedirs(base_plot_path, exist_ok=True)
os.makedirs(base_log_path, exist_ok=True)

# --- Compute memory stalls per rank ---
def compute_memory_stall(memcpy_df, kernel_df):
    stalls = []

    # Sort events to allow efficient linear scan
    memcpy_df = memcpy_df.sort_values(by="end")
    kernel_df = kernel_df.sort_values(by="start")

    # Group by (streamId, deviceId)
    memcpy_groups = memcpy_df.groupby(["streamId", "deviceId"])
    kernel_groups = kernel_df.groupby(["streamId", "deviceId"])

    common_keys = set(memcpy_groups.groups.keys()) & set(kernel_groups.groups.keys())

    for key in common_keys:
        memcpy_events = memcpy_groups.get_group(key)
        kernel_events = kernel_groups.get_group(key)

        kernel_times = kernel_events["start"].values
        k_idx = 0  # Optimization: move k_idx outside memcpy loop

        for _, memcpy_row in memcpy_events.iterrows():
            memcpy_end = memcpy_row["end"]

            while k_idx < len(kernel_times) and kernel_times[k_idx] < memcpy_end:
                k_idx += 1

            if k_idx < len(kernel_times):
                stall = kernel_times[k_idx] - memcpy_end
                if stall > 0:
                    stalls.append(stall)

    return stalls

# --- Step 1: Single-bin Memory Stall Analysis ---
rank_stall_data = {}

for rank in ranks:
    rank_dir = os.path.join(base_csv_path, rank)
    memcpy_path = os.path.join(rank_dir, f"memcpy_bin{BIN_ID}.csv")
    kernel_path = os.path.join(rank_dir, f"kernel_bin{BIN_ID}.csv")

    if os.path.exists(memcpy_path) and os.path.exists(kernel_path):
        memcpy_df = pd.read_csv(memcpy_path)
        kernel_df = pd.read_csv(kernel_path)

        stalls = compute_memory_stall(memcpy_df, kernel_df)
        rank_stall_data[rank] = stalls
    else:
        rank_stall_data[rank] = []

# Create DataFrame for stalls
stall_df = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in rank_stall_data.items()]))

print("\n Stall Data Shape:", stall_df.shape)
print(stall_df.head())

# --- Step 2: Plot Single-bin Memory Stall Boxplot ---
available_ranks = [rank for rank in ranks if rank in stall_df.columns and stall_df[rank].dropna().size > 0]

if available_ranks:
    plt.figure(figsize=(10, 6), dpi=150)
    stall_df.boxplot(column=available_ranks)
    plt.title(f"Memory Stall Distribution Across Ranks (Bin {BIN_ID})", fontsize=14)
    plt.ylabel("Memory Stall (nanoseconds)", fontsize=12)
    plt.xlabel("MPI Rank", fontsize=12)
    plt.grid(True)
    plt.tight_layout()

    output_plot_path = os.path.join(base_plot_path, f"memory_stall_boxplot_bin{BIN_ID}.png")
    plt.savefig(output_plot_path)
    plt.close()

    print(f" Memory stall boxplot saved to {output_plot_path}")
else:
    print(" No valid memory stalls found for any rank. Skipping boxplot.")

# --- Step 3: Compute Stall Statistics Per Rank ---
stall_stats = []

for rank in ranks:
    if rank in stall_df.columns:
        stall_series = stall_df[rank].dropna()
        if not stall_series.empty:
            stats = {
                "rank": rank,
                "stall_mean_ns": stall_series.mean(),
                "stall_median_ns": stall_series.median(),
                "stall_std_ns": stall_series.std(),
                "stall_max_ns": stall_series.max()
            }
        else:
            stats = {key: None for key in ["rank", "stall_mean_ns", "stall_median_ns", "stall_std_ns", "stall_max_ns"]}
            stats["rank"] = rank
    else:
        stats = {key: None for key in ["rank", "stall_mean_ns", "stall_median_ns", "stall_std_ns", "stall_max_ns"]}
        stats["rank"] = rank

    stall_stats.append(stats)

stall_stats_df = pd.DataFrame(stall_stats)

# Save stall statistics
stall_stats_csv_path = os.path.join(base_csv_path, f"memory_stall_statistics_bin{BIN_ID}.csv")
stall_stats_df.to_csv(stall_stats_csv_path, index=False)

print(f" Memory stall statistics saved to {stall_stats_csv_path}")

# --- Step 4: Save Worst Rank Info to Log ---
with open(log_file_path, "w") as logf:
    if not stall_stats_df['stall_mean_ns'].isnull().all():
        worst_rank_row = stall_stats_df.loc[stall_stats_df['stall_mean_ns'].idxmax()]
        logf.write(f" Rank with worst average stall: {worst_rank_row['rank']}\n")
        logf.write(f"   - Mean Stall: {worst_rank_row['stall_mean_ns']:.2f} ns\n")
        logf.write(f"   - Median Stall: {worst_rank_row['stall_median_ns']:.2f} ns\n")
        logf.write(f"   - Std Dev: {worst_rank_row['stall_std_ns']:.2f} ns\n")
        logf.write(f"   - Max Stall: {worst_rank_row['stall_max_ns']:.2f} ns\n")
    else:
        logf.write(" No valid stalls found to compute worst rank.\n")

print(f" Log summary saved to {log_file_path}")

# --- Step 5: Cross-bin Memory Stall Trend Plot (Aggregated File Version) ---
print("\ Starting cross-bin memory stall trend plot...")

# Load the already-aggregated stall file
memory_stall_zoom_path = os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv")
stall_zoom_df = pd.read_csv(memory_stall_zoom_path)

# Check correct columns (time_bin, rank, stall_mean, stall_std)
assert 'time_bin' in stall_zoom_df.columns and 'stall_mean' in stall_zoom_df.columns, "Missing columns in zoom file!"

# Rename for consistency
stall_zoom_df = stall_zoom_df.rename(columns={'time_bin': 'bin_id', 'stall_mean': 'stall_mean_ns'})

# Now bin_id vs stall_mean_ns is ready
bin_avg_stall = stall_zoom_df.groupby('bin_id')['stall_mean_ns'].mean().reset_index()
bin_avg_stall = bin_avg_stall.sort_values(by="bin_id")

# Identify top 2 highest stall bins
top_bins = bin_avg_stall.nlargest(2, 'stall_mean_ns')

# Plotting
plt.figure(figsize=(10, 6), dpi=150)
plt.plot(bin_avg_stall['bin_id'], bin_avg_stall['stall_mean_ns'], marker='o', label='Average Stall')
plt.scatter(top_bins['bin_id'], top_bins['stall_mean_ns'], color='red', label='Top Stall Bins')

for idx, row in top_bins.iterrows():
    plt.text(row['bin_id'], row['stall_mean_ns'] + 1e5, f"Bin {int(row['bin_id'])}", ha='center', va='bottom', fontsize=9, color='red')

plt.xlabel('Bin ID', fontsize=12)
plt.ylabel('Average Memory Stall (ns)', fontsize=12)
plt.title('Cross-bin Average Memory Stall Trend (Highlight Top Bins)', fontsize=14)
plt.grid(True)
plt.legend()
plt.tight_layout()

# Save plot
output_trend_plot_path = os.path.join(PLOT_OUTPUT_DIR, "cross_bin_stall_trend.png")
os.makedirs(os.path.dirname(output_trend_plot_path), exist_ok=True)
plt.savefig(output_trend_plot_path)
plt.close()

print(f" Cross-bin stall trend plot saved to {output_trend_plot_path}")

