"""Shared configuration for PyData 2026 benchmark suite."""

from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PARQUET_DIR = DATA_DIR / "parquet"
RESULTS_DIR = BASE_DIR / "results"

# --- Dataset sizes (tune for your hardware) ---
NUM_CUSTOMERS = 50_000
NUM_ORDERS = 1_000_000
NUM_EVENTS = 2_000_000
SEED = 42

# --- Database paths ---
SQLITE_PATH = DATA_DIR / "bench.db"
DUCKDB_PATH = DATA_DIR / "bench.duckdb"

# --- PostgreSQL (optional — skipped if unavailable) ---
PG_CONFIG = {
    "dbname": "pydata_bench",
    "user": "postgres",
    "password": "bench",
    "host": "localhost",
    "port": 5432,
}

# --- Benchmark settings ---
WARMUP_RUNS = 1
BENCH_RUNS = 5
