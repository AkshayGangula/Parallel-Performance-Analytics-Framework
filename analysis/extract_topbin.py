# ==========================================
# Extract Multiple Bins for Memory Stall Analysis
# ==========================================

import sys
import os
import sqlite3
import pandas as pd

# Fix path for config.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATHS, CSV_OUTPUT_DIR, BIN_WIDTH

# === Bins to Extract ===
bin_indices = [10141, 13325, 18878, 19957, 42333]  # You can add more later easily!

# Main activity tables
activity_tables = {
    'kernel': 'CUPTI_ACTIVITY_KIND_KERNEL',
    'memcpy': 'CUPTI_ACTIVITY_KIND_MEMCPY',
    'sync': 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION',
    'runtime': 'CUPTI_ACTIVITY_KIND_RUNTIME'
}

# Important ENUM tables (only needed once per DB technically)
enum_tables = [
    'ENUM_CUDA_MEMCPY_OPER',
    'ENUM_CUDA_MEM_KIND',
    'ENUM_CUDA_KERNEL_LAUNCH_TYPE',
    'ENUM_CUPTI_SYNC_TYPE',
    'ENUM_CUPTI_STREAM_TYPE'
]

# === Extraction Loop for All Bins ===
for bin_index in bin_indices:
    bin_start = bin_index * BIN_WIDTH
    bin_end = (bin_index + 1) * BIN_WIDTH

    output_root = os.path.join(CSV_OUTPUT_DIR, f"bin{bin_index}_per_rank")
    os.makedirs(output_root, exist_ok=True)

    print(f"\n🚀 Starting extraction for Bin {bin_index}")

    for db_path in DB_PATHS:
        rank_name = os.path.splitext(os.path.basename(db_path))[0]  # e.g., rank_0
        output_dir = os.path.join(output_root, rank_name)
        os.makedirs(output_dir, exist_ok=True)

        print(f"  ➔ Extracting from {db_path} -> {output_dir}")
        conn = sqlite3.connect(db_path)

        # Extract activity tables
        for label, table in activity_tables.items():
            query = f"""
            SELECT *
            FROM {table}
            WHERE start BETWEEN {bin_start} AND {bin_end}
            """
            df = pd.read_sql_query(query, conn)
            df.to_csv(os.path.join(output_dir, f"{label}_bin{bin_index}.csv"), index=False)
            print(f"     Extracted {label}")

        # Extract StringIds (for name mapping)
        df_stringids = pd.read_sql_query("SELECT * FROM StringIds", conn)
        df_stringids.to_csv(os.path.join(output_dir, "stringids.csv"), index=False)
        print("     Extracted StringIds")

        # Extract ENUM tables
        for enum_table in enum_tables:
            df_enum = pd.read_sql_query(f"SELECT * FROM {enum_table}", conn)
            df_enum.to_csv(os.path.join(output_dir, f"{enum_table}.csv"), index=False)
            print(f"     Extracted {enum_table}")

        conn.close()
        print(f"  🏁 Finished {rank_name}")

print("\n🎯 All bin extractions completed successfully!")

