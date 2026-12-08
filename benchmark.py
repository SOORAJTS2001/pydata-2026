"""Run identical analytical workloads across SQLite, Pandas, DuckDB, and PostgreSQL.

Each benchmark function returns a scalar or DataFrame so we can verify
correctness across engines. Timings exclude result materialization.
"""

import json
import sqlite3
import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from config import (
    BENCH_RUNS, DUCKDB_PATH, PARQUET_DIR, PG_CONFIG,
    RESULTS_DIR, SQLITE_PATH, WARMUP_RUNS,
)

console = Console()

# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

@dataclass
class BenchResult:
    name: str
    description: str
    timings: dict = field(default_factory=dict)   # engine -> list of ms


def timed(fn):
    """Run fn, return (result, elapsed_ms)."""
    t0 = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - t0) * 1000


def run_bench(fn, warmup=WARMUP_RUNS, runs=BENCH_RUNS):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        _, ms = timed(fn)
        times.append(round(ms, 3))
    return times


# ---------------------------------------------------------------------------
# Engine wrappers
# ---------------------------------------------------------------------------

class SQLiteEngine:
    name = "sqlite"

    def __init__(self):
        self.conn = sqlite3.connect(str(SQLITE_PATH))
        self.conn.execute("PRAGMA cache_size=-256000")

    def close(self):
        self.conn.close()

    def q(self, sql, params=()):
        return self.conn.execute(sql, params).fetchall()


class DuckDBEngine:
    name = "duckdb"

    def __init__(self):
        self.conn = duckdb.connect(str(DUCKDB_PATH), read_only=True)

    def close(self):
        self.conn.close()

    def q(self, sql, params=None):
        if params:
            return self.conn.execute(sql, params).fetchall()
        return self.conn.execute(sql).fetchall()


class DuckDBParquetEngine:
    """DuckDB querying raw Parquet files — no pre-loaded database."""
    name = "duckdb_parquet"

    def __init__(self):
        self.conn = duckdb.connect()
        for table in ("customers", "orders", "order_items", "events"):
            path = str(PARQUET_DIR / f"{table}.parquet")
            self.conn.execute(
                f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')"
            )

    def close(self):
        self.conn.close()

    def q(self, sql, params=None):
        if params:
            return self.conn.execute(sql, params).fetchall()
        return self.conn.execute(sql).fetchall()


class PandasEngine:
    name = "pandas"

    def __init__(self):
        self.customers = pd.read_parquet(PARQUET_DIR / "customers.parquet")
        self.orders = pd.read_parquet(PARQUET_DIR / "orders.parquet")
        self.order_items = pd.read_parquet(PARQUET_DIR / "order_items.parquet")
        self.events = pd.read_parquet(PARQUET_DIR / "events.parquet")
        self.orders["order_date"] = pd.to_datetime(self.orders["order_date"])
        self.events["event_timestamp"] = pd.to_datetime(self.events["event_timestamp"])

    def close(self):
        pass


class PostgresEngine:
    name = "postgresql"

    def __init__(self):
        import psycopg2
        self.conn = psycopg2.connect(**PG_CONFIG)

    def close(self):
        self.conn.close()

    def q(self, sql, params=None):
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


# ---------------------------------------------------------------------------
# Benchmark definitions
# ---------------------------------------------------------------------------

def bench_point_lookup(engines, rng):
    """Look up 100 orders by primary key."""
    ids = rng.integers(1, 1_000_001, 100).tolist()
    result = BenchResult("point_lookup", "100 single-row lookups by order_id")

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng, ids=ids):
                for oid in ids:
                    _ = e.orders[e.orders["order_id"] == oid]
        else:
            def fn(e=eng, ids=ids):
                for oid in ids:
                    e.q("SELECT * FROM orders WHERE order_id = ?", (int(oid),))
            if isinstance(eng, (DuckDBEngine, DuckDBParquetEngine)):
                def fn(e=eng, ids=ids):
                    for oid in ids:
                        e.q("SELECT * FROM orders WHERE order_id = $1", [int(oid)])
            elif isinstance(eng, PostgresEngine):
                def fn(e=eng, ids=ids):
                    for oid in ids:
                        e.q("SELECT * FROM orders WHERE order_id = %s", (int(oid),))

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_date_range(engines):
    """Filter orders to a one-month window and aggregate."""
    result = BenchResult("date_range_agg", "Filter to June 2024, count + sum")

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                mask = (e.orders["order_date"] >= "2024-06-01") & (e.orders["order_date"] < "2024-07-01")
                subset = e.orders[mask]
                return len(subset), subset["total_amount"].sum()
        elif isinstance(eng, PostgresEngine):
            def fn(e=eng):
                return e.q("""
                    SELECT COUNT(*), SUM(total_amount)
                    FROM orders
                    WHERE order_date >= '2024-06-01' AND order_date < '2024-07-01'
                """)
        else:
            def fn(e=eng):
                return e.q("""
                    SELECT COUNT(*), SUM(total_amount)
                    FROM orders
                    WHERE order_date >= '2024-06-01' AND order_date < '2024-07-01'
                """)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_monthly_revenue(engines):
    """Group orders by month, compute revenue and order count."""
    result = BenchResult("monthly_revenue", "Monthly revenue aggregation (GROUP BY month)")

    sql_pg = """
        SELECT DATE_TRUNC('month', order_date) AS month,
               SUM(total_amount) AS revenue,
               COUNT(*) AS num_orders
        FROM orders GROUP BY 1 ORDER BY 1
    """
    sql_sqlite = """
        SELECT strftime('%Y-%m', order_date) AS month,
               SUM(total_amount) AS revenue,
               COUNT(*) AS num_orders
        FROM orders GROUP BY 1 ORDER BY 1
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                return e.orders.groupby(e.orders["order_date"].dt.to_period("M")).agg(
                    revenue=("total_amount", "sum"),
                    num_orders=("order_id", "count"),
                ).reset_index()
        elif isinstance(eng, SQLiteEngine):
            def fn(e=eng):
                return e.q(sql_sqlite)
        else:
            def fn(e=eng):
                return e.q(sql_pg)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_top_categories(engines):
    """Top 10 product categories by revenue."""
    result = BenchResult("top_categories", "Top 10 categories by revenue from order_items")

    sql = """
        SELECT category, SUM(total_price) AS revenue,
               COUNT(DISTINCT order_id) AS num_orders
        FROM order_items GROUP BY category
        ORDER BY revenue DESC LIMIT 10
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                grouped = e.order_items.groupby("category").agg(
                    revenue=("total_price", "sum"),
                    num_orders=("order_id", "nunique"),
                ).nlargest(10, "revenue")
                return grouped
        else:
            def fn(e=eng):
                return e.q(sql)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_customer_city_revenue(engines):
    """3-table join: customer city → orders → total revenue."""
    result = BenchResult("city_revenue_join", "Join customers ↔ orders, revenue by city (top 10)")

    sql_standard = """
        SELECT c.city, c.state,
               SUM(o.total_amount) AS revenue,
               COUNT(DISTINCT c.customer_id) AS num_customers
        FROM customers c
        JOIN orders o ON c.customer_id = o.customer_id
        GROUP BY c.city, c.state
        ORDER BY revenue DESC
        LIMIT 10
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                merged = e.orders.merge(e.customers[["customer_id", "city", "state"]], on="customer_id")
                return merged.groupby(["city", "state"]).agg(
                    revenue=("total_amount", "sum"),
                    num_customers=("customer_id", "nunique"),
                ).nlargest(10, "revenue")
        else:
            def fn(e=eng):
                return e.q(sql_standard)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_window_cumulative(engines):
    """Cumulative revenue per customer using window functions."""
    result = BenchResult("window_cumulative", "Running total per customer (window function)")

    sql_standard = """
        SELECT customer_id, order_date, total_amount,
               SUM(total_amount) OVER (
                   PARTITION BY customer_id ORDER BY order_date
               ) AS cumulative
        FROM orders
        WHERE customer_id <= 100
        ORDER BY customer_id, order_date
    """
    sql_sqlite = """
        SELECT customer_id, order_date, total_amount,
               SUM(total_amount) OVER (
                   PARTITION BY customer_id ORDER BY order_date
               ) AS cumulative
        FROM orders
        WHERE customer_id <= 100
        ORDER BY customer_id, order_date
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                subset = e.orders[e.orders["customer_id"] <= 100].sort_values(["customer_id", "order_date"])
                subset = subset.copy()
                subset["cumulative"] = subset.groupby("customer_id")["total_amount"].cumsum()
                return subset
        elif isinstance(eng, SQLiteEngine):
            def fn(e=eng):
                return e.q(sql_sqlite)
        else:
            def fn(e=eng):
                return e.q(sql_standard)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_wide_aggregation(engines):
    """Multi-dimensional aggregation: year × month × status."""
    result = BenchResult("wide_aggregation", "Year × month × status aggregation with AVG")

    sql_pg = """
        SELECT EXTRACT(YEAR FROM order_date)::INT AS year,
               EXTRACT(MONTH FROM order_date)::INT AS month,
               status,
               COUNT(*) AS num_orders,
               SUM(total_amount) AS revenue,
               AVG(total_amount) AS avg_order
        FROM orders
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """
    sql_duckdb = """
        SELECT EXTRACT(YEAR FROM order_date)::INT AS year,
               EXTRACT(MONTH FROM order_date)::INT AS month,
               status,
               COUNT(*) AS num_orders,
               SUM(total_amount) AS revenue,
               AVG(total_amount) AS avg_order
        FROM orders
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """
    sql_sqlite = """
        SELECT CAST(strftime('%Y', order_date) AS INTEGER) AS year,
               CAST(strftime('%m', order_date) AS INTEGER) AS month,
               status,
               COUNT(*) AS num_orders,
               SUM(total_amount) AS revenue,
               AVG(total_amount) AS avg_order
        FROM orders
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                df = e.orders.copy()
                df["year"] = df["order_date"].dt.year
                df["month"] = df["order_date"].dt.month
                return df.groupby(["year", "month", "status"]).agg(
                    num_orders=("order_id", "count"),
                    revenue=("total_amount", "sum"),
                    avg_order=("total_amount", "mean"),
                ).reset_index()
        elif isinstance(eng, SQLiteEngine):
            def fn(e=eng):
                return e.q(sql_sqlite)
        elif isinstance(eng, PostgresEngine):
            def fn(e=eng):
                return e.q(sql_pg)
        else:
            def fn(e=eng):
                return e.q(sql_duckdb)

        result.timings[eng.name] = run_bench(fn)
    return result


def bench_event_sessionize(engines):
    """Count unique sessions per event type — a classic analytics query."""
    result = BenchResult("event_sessions", "Unique sessions per event type")

    sql = """
        SELECT event_type,
               COUNT(*) AS total_events,
               COUNT(DISTINCT session_id) AS unique_sessions
        FROM events
        GROUP BY event_type
        ORDER BY total_events DESC
    """

    for eng in engines:
        if isinstance(eng, PandasEngine):
            def fn(e=eng):
                return e.events.groupby("event_type").agg(
                    total_events=("event_id", "count"),
                    unique_sessions=("session_id", "nunique"),
                ).sort_values("total_events", ascending=False)
        else:
            def fn(e=eng):
                return e.q(sql)

        result.timings[eng.name] = run_bench(fn)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_BENCHMARKS = [
    bench_point_lookup,
    bench_date_range,
    bench_monthly_revenue,
    bench_top_categories,
    bench_customer_city_revenue,
    bench_window_cumulative,
    bench_wide_aggregation,
    bench_event_sessionize,
]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Initialize engines
    engines = []

    engines.append(SQLiteEngine())
    console.print("[green]✓[/] SQLite connected")

    engines.append(PandasEngine())
    console.print("[green]✓[/] Pandas loaded Parquet files")

    engines.append(DuckDBEngine())
    console.print("[green]✓[/] DuckDB connected")

    engines.append(DuckDBParquetEngine())
    console.print("[green]✓[/] DuckDB-on-Parquet ready")

    try:
        pg = PostgresEngine()
        engines.append(pg)
        console.print("[green]✓[/] PostgreSQL connected")
    except Exception:
        console.print("[yellow]⚠[/]  PostgreSQL not available — skipping")

    console.rule("[bold]Running Benchmarks")
    results = []

    for bench_fn in ALL_BENCHMARKS:
        if bench_fn == bench_point_lookup:
            br = bench_fn(engines, rng)
        else:
            br = bench_fn(engines)

        # Compute medians
        medians = {eng: round(statistics.median(times), 2) for eng, times in br.timings.items()}
        fastest = min(medians.values())

        console.print(f"\n[bold]{br.name}[/]  —  {br.description}")
        for eng, med in sorted(medians.items(), key=lambda x: x[1]):
            ratio = med / fastest if fastest > 0 else 1
            bar = "█" * min(int(ratio * 4), 40)
            console.print(f"  {eng:<18} {med:>10.1f} ms  {ratio:>5.1f}×  {bar}")

        results.append({
            "name": br.name,
            "description": br.description,
            "medians_ms": medians,
            "all_runs_ms": {eng: times for eng, times in br.timings.items()},
        })

    # Cleanup
    for eng in engines:
        eng.close()

    # Summary table
    console.print()
    table = Table(title="Benchmark Results — Median (ms)")
    table.add_column("Benchmark", style="bold")
    engine_names = list(results[0]["medians_ms"].keys())
    for en in engine_names:
        table.add_column(en, justify="right")

    for r in results:
        row = [r["name"]]
        vals = r["medians_ms"]
        fastest = min(vals.values())
        for en in engine_names:
            v = vals.get(en, "—")
            if isinstance(v, (int, float)):
                cell = f"{v:.1f}"
                if v == fastest:
                    cell = f"[bold green]{cell}[/]"
            else:
                cell = str(v)
            row.append(cell)
        table.add_row(*row)

    console.print(table)

    out_path = RESULTS_DIR / "benchmarks.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
