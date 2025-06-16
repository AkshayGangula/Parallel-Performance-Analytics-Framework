# ==========================================
# File: loader.py
# ==========================================
import pandas as pd
import sqlite3

def load_trace_tables(conn):
    """
    Load raw CUPTI event tables from a SQLite connection.
    Also loads lookup tables like StringIds and TARGET_INFO_GPU.
    DOES NOT assign time bins yet — only raw tables.
    """
    df_memcpy = pd.read_sql_query("""
        SELECT start, end, bytes, deviceId, streamId, copyKind, correlationId
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
    """, conn)

    df_sync = pd.read_sql_query("""
        SELECT start, end, deviceId, streamId, syncType, correlationId
        FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
    """, conn)

    df_kernel = pd.read_sql_query("""
        SELECT start, end, deviceId, correlationId, demangledName, streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL
    """, conn)

    df_runtime = pd.read_sql_query("""
        SELECT start, end, nameId
        FROM CUPTI_ACTIVITY_KIND_RUNTIME
    """, conn)

    df_strings = pd.read_sql_query("SELECT id, value FROM StringIds", conn)
    df_gpu = pd.read_sql_query("SELECT id AS deviceId, name AS gpuName FROM TARGET_INFO_GPU", conn)

    return {
        'memcpy': df_memcpy,
        'sync': df_sync,
        'kernel': df_kernel,
        'runtime': df_runtime,
        'lookup_strings': df_strings,
        'lookup_gpu': df_gpu
    }

def load_single_table(db_path, table_name):
    """
    Load a single table from SQLite file (for zoom_merge, fast loading).
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df
