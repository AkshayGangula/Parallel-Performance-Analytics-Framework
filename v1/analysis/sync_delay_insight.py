# File: analysis/sync_delay_analysis.py

import sys
import os
import pandas as pd

# Fix path for config.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CSV_OUTPUT_DIR, BIN_WIDTH

def extract_top_sync_bins(top_k=5):
    """
    Analyze synchronization variability and extract top bins with highest sync delay variability.
    """
    # Load merged coarse metrics
    merged_metrics_path = os.path.join(CSV_OUTPUT_DIR, "merged_metrics.csv")
    merged_df = pd.read_csv(merged_metrics_path)

    # Select only needed columns
    if 'std_sync_dur' not in merged_df.columns:
        raise ValueError("std_sync_dur not found in merged metrics CSV.")

    # Group by time_bin and compute total std_sync_dur
    sync_variability = (
        merged_df.groupby('time_bin')['std_sync_dur']
        .sum()
        .reset_index()
        .sort_values(by='std_sync_dur', ascending=False)
    )

    # Pick top-K bins
    top_bins = sync_variability.head(top_k)

    print("\nTop Sync Delay Variability Bins:")
    print(top_bins)

    # Save results
    output_path = os.path.join(CSV_OUTPUT_DIR, "top_sync_delay_bins.csv")
    top_bins.to_csv(output_path, index=False)
    print(f"\n[Done] Top sync delay bins saved to: {output_path}")

if __name__ == "__main__":
    extract_top_sync_bins(top_k=5)

