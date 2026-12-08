"""Load generated Parquet data into SQLite, DuckDB, and (optionally) PostgreSQL.

Measures ingestion time and resulting storage size for each engine.
Parquet is included as the baseline (files already exist from generate_data.py).
"""

import json
import os
import shutil
import sqlite3
import time

import duckdb
import pandas as pd
from rich.console import Console
from rich.table import Table

from config import (
    DATA_DIR, DUCKDB_PATH, PARQUET_DIR, PG_CONFIG,
    RESULTS_DIR, SQLITE_PATH,
)

console = Console()

TABLES = ["customers", "orders", "order_items", "events"]


def _dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total


def _fmt_size(nbytes):
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


# ---- Parquet (already on disk) --------------------------------------------

def measure_parquet():
    size = _dir_size(PARQUET_DIR)
    return 0.0, size


# ---- SQLite ---------------------------------------------------------------

SQLITE_SCHEMAS = {
    "customers": """
        CREATE TABLE customers (
            customer_id  INTEGER PRIMARY KEY,
            name         TEXT,
            email        TEXT,
            city         TEXT,
            state        TEXT,
            signup_date  TEXT
        )
    """,
    "orders": """
        CREATE TABLE orders (
            order_id      INTEGER PRIMARY KEY,
            customer_id   INTEGER,
            order_date    TEXT,
            status        TEXT,
            total_amount  REAL
        )
    """,
    "order_items": """
        CREATE TABLE order_items (
            item_id       INTEGER PRIMARY KEY,
            order_id      INTEGER,
            product_name  TEXT,
            category      TEXT,
            quantity       INTEGER,
            unit_price    REAL,
            total_price   REAL
        )
    """,
    "events": """
        CREATE TABLE events (
            event_id         INTEGER PRIMARY KEY,
            customer_id      INTEGER,
            event_type       TEXT,
            event_timestamp  TEXT,
            page             TEXT,
            session_id       TEXT
        )
    """,
}

SQLITE_INDEXES = [
    "CREATE INDEX idx_orders_customer ON orders(customer_id)",
    "CREATE INDEX idx_orders_date ON orders(order_date)",
    "CREATE INDEX idx_items_order ON order_items(order_id)",
    "CREATE INDEX idx_items_category ON order_items(category)",
    "CREATE INDEX idx_events_customer ON events(customer_id)",
    "CREATE INDEX idx_events_type ON events(event_type)",
]


def ingest_sqlite():
    if SQLITE_PATH.exists():
        SQLITE_PATH.unlink()

    t0 = time.perf_counter()
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-512000")

    for table in TABLES:
        conn.execute(SQLITE_SCHEMAS[table])
        df = pd.read_parquet(PARQUET_DIR / f"{table}.parquet")
        n_cols = len(df.columns)
        safe_chunk = max(1, 32000 // n_cols)
        df.to_sql(table, conn, if_exists="append", index=False, method="multi", chunksize=safe_chunk)

    for idx_sql in SQLITE_INDEXES:
        conn.execute(idx_sql)

    conn.execute("ANALYZE")
    conn.commit()
    conn.close()
    elapsed = time.perf_counter() - t0
    size = os.path.getsize(SQLITE_PATH)
    return elapsed, size


# ---- DuckDB ---------------------------------------------------------------

def ingest_duckdb():
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()

    t0 = time.perf_counter()
    conn = duckdb.connect(str(DUCKDB_PATH))

    for table in TABLES:
        pq_path = str(PARQUET_DIR / f"{table}.parquet")
        conn.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{pq_path}')")

    conn.execute("CREATE INDEX idx_orders_customer ON orders(customer_id)")
    conn.execute("CREATE INDEX idx_orders_date ON orders(order_date)")
    conn.execute("CREATE INDEX idx_items_order ON order_items(order_id)")
    conn.execute("CREATE INDEX idx_events_customer ON events(customer_id)")

    conn.close()
    elapsed = time.perf_counter() - t0

    size = os.path.getsize(DUCKDB_PATH)
    wal = DUCKDB_PATH.with_suffix(".duckdb.wal")
    if wal.exists():
        size += os.path.getsize(wal)
    return elapsed, size


# ---- PostgreSQL (optional) ------------------------------------------------

def ingest_postgres():
    try:
        import psycopg2
        conn = psycopg2.connect(**PG_CONFIG)
    except Exception as e:
        return None, None

    from io import StringIO

    t0 = time.perf_counter()
    cur = conn.cursor()

    pg_schemas = {
        "customers": """
            CREATE TABLE customers (
                customer_id  INTEGER PRIMARY KEY,
                name         TEXT,
                email        TEXT,
                city         TEXT,
                state        TEXT,
                signup_date  DATE
            )
        """,
        "orders": """
            CREATE TABLE orders (
                order_id      INTEGER PRIMARY KEY,
                customer_id   INTEGER REFERENCES customers(customer_id),
                order_date    DATE,
                status        TEXT,
                total_amount  NUMERIC(12,2)
            )
        """,
        "order_items": """
            CREATE TABLE order_items (
                item_id       INTEGER PRIMARY KEY,
                order_id      INTEGER REFERENCES orders(order_id),
                product_name  TEXT,
                category      TEXT,
                quantity       INTEGER,
                unit_price    NUMERIC(10,2),
                total_price   NUMERIC(10,2)
            )
        """,
        "events": """
            CREATE TABLE events (
                event_id         INTEGER PRIMARY KEY,
                customer_id      INTEGER REFERENCES customers(customer_id),
                event_type       TEXT,
                event_timestamp  TIMESTAMP,
                page             TEXT,
                session_id       TEXT
            )
        """,
    }

    pg_indexes = [
        "CREATE INDEX idx_pg_orders_customer ON orders(customer_id)",
        "CREATE INDEX idx_pg_orders_date ON orders(order_date)",
        "CREATE INDEX idx_pg_items_order ON order_items(order_id)",
        "CREATE INDEX idx_pg_items_category ON order_items(category)",
        "CREATE INDEX idx_pg_events_customer ON events(customer_id)",
        "CREATE INDEX idx_pg_events_type ON events(event_type)",
    ]

    for table in TABLES:
        cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
    conn.commit()

    for table in TABLES:
        cur.execute(pg_schemas[table])
        df = pd.read_parquet(PARQUET_DIR / f"{table}.parquet")
        buf = StringIO()
        df.to_csv(buf, index=False, header=False, sep="\t")
        buf.seek(0)
        cur.copy_from(buf, table, sep="\t", null="", columns=list(df.columns))

    for idx_sql in pg_indexes:
        cur.execute(idx_sql)

    cur.execute("ANALYZE")
    conn.commit()

    cur.execute("""
        SELECT pg_total_relation_size(c.oid)
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind = 'r'
    """)
    size = sum(row[0] for row in cur.fetchall())
    cur.close()
    conn.close()

    elapsed = time.perf_counter() - t0
    return elapsed, size


# ---- Main -----------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    console.rule("[bold]Ingestion Benchmark")
    results = {}

    # Parquet (baseline)
    console.print("\n[cyan]Parquet[/] — files already on disk")
    elapsed, size = measure_parquet()
    results["parquet"] = {"time_s": elapsed, "size_bytes": size}
    console.print(f"  Size: {_fmt_size(size)}")

    # SQLite
    console.print("\n[cyan]SQLite[/] — loading …")
    elapsed, size = ingest_sqlite()
    results["sqlite"] = {"time_s": round(elapsed, 2), "size_bytes": size}
    console.print(f"  Time: {elapsed:.1f}s  |  Size: {_fmt_size(size)}")

    # DuckDB
    console.print("\n[cyan]DuckDB[/] — loading …")
    elapsed, size = ingest_duckdb()
    results["duckdb"] = {"time_s": round(elapsed, 2), "size_bytes": size}
    console.print(f"  Time: {elapsed:.1f}s  |  Size: {_fmt_size(size)}")

    # PostgreSQL
    console.print("\n[cyan]PostgreSQL[/] — attempting connection …")
    elapsed, size = ingest_postgres()
    if elapsed is not None:
        results["postgresql"] = {"time_s": round(elapsed, 2), "size_bytes": size}
        console.print(f"  Time: {elapsed:.1f}s  |  Size: {_fmt_size(size)}")
    else:
        console.print("  [yellow]Skipped[/] — PostgreSQL not available")

    # Summary table
    console.print()
    table = Table(title="Ingestion Summary")
    table.add_column("Engine", style="bold")
    table.add_column("Time", justify="right")
    table.add_column("Size", justify="right")
    for eng, r in results.items():
        t = "—" if r["time_s"] == 0 else f"{r['time_s']:.1f}s"
        table.add_row(eng, t, _fmt_size(r["size_bytes"]))
    console.print(table)

    out_path = RESULTS_DIR / "ingestion.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
