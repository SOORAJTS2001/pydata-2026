"""Demonstrate common data-architecture anti-patterns with measurements.

Anti-pattern 1: CSV as an interchange format
Anti-pattern 2: Reading everything into pandas for every query
Anti-pattern 3: Row-oriented storage for analytical workloads

Produces results/anti_patterns.json and console output.
"""

import json
import os
import statistics
import tempfile
import time

import duckdb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from config import PARQUET_DIR, RESULTS_DIR

console = Console()
RUNS = 3


def timed(fn, runs=RUNS):
    fn()  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 2), result


# ---------------------------------------------------------------------------
# Anti-pattern 1: CSV as interchange format
# ---------------------------------------------------------------------------

def csv_vs_parquet():
    console.rule("[bold]Anti-pattern 1: CSV as interchange format")
    console.print("Writing the same data as CSV and Parquet, then comparing.\n")

    results = {}

    for table_name in ["orders", "order_items", "events"]:
        pq_path = PARQUET_DIR / f"{table_name}.parquet"
        df = pd.read_parquet(pq_path)
        n_rows = len(df)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, f"{table_name}.csv")

            # Write CSV
            t0 = time.perf_counter()
            df.to_csv(csv_path, index=False)
            csv_write_ms = (time.perf_counter() - t0) * 1000

            csv_size = os.path.getsize(csv_path)
            pq_size = os.path.getsize(pq_path)

            # Write Parquet
            pq_tmp = os.path.join(tmp, f"{table_name}.parquet")
            t0 = time.perf_counter()
            df.to_parquet(pq_tmp, index=False)
            pq_write_ms = (time.perf_counter() - t0) * 1000

            # Read CSV
            csv_read_ms, _ = timed(lambda p=csv_path: pd.read_csv(p), runs=RUNS)

            # Read Parquet
            pq_read_ms, _ = timed(lambda p=pq_path: pd.read_parquet(p), runs=RUNS)

            # DuckDB direct read
            dk_csv_ms, _ = timed(
                lambda p=csv_path: duckdb.execute(f"SELECT COUNT(*) FROM read_csv_auto('{p}')").fetchall(),
                runs=RUNS,
            )
            dk_pq_ms, _ = timed(
                lambda p=str(pq_path): duckdb.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchall(),
                runs=RUNS,
            )

        ratio_size = csv_size / pq_size
        ratio_read = csv_read_ms / pq_read_ms

        results[table_name] = {
            "rows": n_rows,
            "csv_size_mb": round(csv_size / 1e6, 1),
            "parquet_size_mb": round(pq_size / 1e6, 1),
            "size_ratio": round(ratio_size, 1),
            "csv_write_ms": round(csv_write_ms, 1),
            "parquet_write_ms": round(pq_write_ms, 1),
            "csv_read_pandas_ms": csv_read_ms,
            "parquet_read_pandas_ms": pq_read_ms,
            "read_ratio": round(ratio_read, 1),
            "duckdb_csv_ms": dk_csv_ms,
            "duckdb_parquet_ms": dk_pq_ms,
        }

    # Summary table
    table = Table(title="CSV vs Parquet")
    table.add_column("Table", style="bold")
    table.add_column("Rows", justify="right")
    table.add_column("CSV Size", justify="right")
    table.add_column("Parquet Size", justify="right")
    table.add_column("Size Ratio", justify="right", style="red")
    table.add_column("CSV Read", justify="right")
    table.add_column("Parquet Read", justify="right")
    table.add_column("Read Ratio", justify="right", style="red")

    for name, r in results.items():
        table.add_row(
            name,
            f"{r['rows']:,}",
            f"{r['csv_size_mb']} MB",
            f"{r['parquet_size_mb']} MB",
            f"{r['size_ratio']}×",
            f"{r['csv_read_pandas_ms']:.0f} ms",
            f"{r['parquet_read_pandas_ms']:.0f} ms",
            f"{r['read_ratio']}×",
        )
    console.print(table)

    # DuckDB direct comparison
    console.print("\n[bold]DuckDB reading CSV vs Parquet directly:[/]")
    dk_table = Table()
    dk_table.add_column("Table", style="bold")
    dk_table.add_column("CSV → DuckDB", justify="right")
    dk_table.add_column("Parquet → DuckDB", justify="right")
    dk_table.add_column("Speedup", justify="right", style="green")
    for name, r in results.items():
        speedup = r["duckdb_csv_ms"] / r["duckdb_parquet_ms"] if r["duckdb_parquet_ms"] > 0 else 0
        dk_table.add_row(
            name,
            f"{r['duckdb_csv_ms']:.0f} ms",
            f"{r['duckdb_parquet_ms']:.0f} ms",
            f"{speedup:.1f}×",
        )
    console.print(dk_table)

    return results


# ---------------------------------------------------------------------------
# Anti-pattern 2: Full pandas reload for every query
# ---------------------------------------------------------------------------

def reload_vs_persistent():
    console.rule("[bold]Anti-pattern 2: Reloading data for every query")
    console.print("Comparing: load-then-query (pandas) vs persistent engine (DuckDB).\n")

    query_desc = "Monthly revenue aggregation on orders"

    # Pandas: load + query each time
    def pandas_reload():
        df = pd.read_parquet(PARQUET_DIR / "orders.parquet")
        df["order_date"] = pd.to_datetime(df["order_date"])
        return df.groupby(df["order_date"].dt.to_period("M"))["total_amount"].sum()

    # Pandas: already loaded
    orders = pd.read_parquet(PARQUET_DIR / "orders.parquet")
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    def pandas_warm():
        return orders.groupby(orders["order_date"].dt.to_period("M"))["total_amount"].sum()

    # DuckDB: query Parquet directly (no pre-load)
    pq_path = str(PARQUET_DIR / "orders.parquet")

    def duckdb_parquet():
        return duckdb.execute(f"""
            SELECT DATE_TRUNC('month', order_date), SUM(total_amount)
            FROM read_parquet('{pq_path}')
            GROUP BY 1 ORDER BY 1
        """).fetchall()

    reload_ms, _ = timed(pandas_reload)
    warm_ms, _ = timed(pandas_warm)
    dk_ms, _ = timed(duckdb_parquet)

    table = Table(title="Reload vs Persistent Query")
    table.add_column("Approach", style="bold")
    table.add_column("Time (ms)", justify="right")
    table.add_column("Note")

    table.add_row("Pandas (reload each time)", f"{reload_ms:.0f}", "Reads Parquet + aggregates")
    table.add_row("Pandas (pre-loaded)", f"{warm_ms:.0f}", "DataFrame already in memory")
    table.add_row("DuckDB on Parquet", f"{dk_ms:.0f}", "[green]No reload, no pre-load[/]")
    console.print(table)

    return {
        "query": query_desc,
        "pandas_reload_ms": reload_ms,
        "pandas_warm_ms": warm_ms,
        "duckdb_parquet_ms": dk_ms,
    }


# ---------------------------------------------------------------------------
# Anti-pattern 3: Unnecessary data copying
# ---------------------------------------------------------------------------

def unnecessary_copies():
    console.rule("[bold]Anti-pattern 3: Copying data between systems")
    console.print("How much time is spent moving data vs actually querying it?\n")

    pq_path = str(PARQUET_DIR / "orders.parquet")
    query = "Monthly revenue"

    # Approach A: Parquet → pandas → query
    def via_pandas():
        df = pd.read_parquet(PARQUET_DIR / "orders.parquet")
        df["order_date"] = pd.to_datetime(df["order_date"])
        return df.groupby(df["order_date"].dt.to_period("M"))["total_amount"].sum()

    # Approach B: Parquet → DuckDB table → query
    def via_duckdb_copy():
        conn = duckdb.connect()
        conn.execute(f"CREATE TABLE orders AS SELECT * FROM read_parquet('{pq_path}')")
        result = conn.execute("""
            SELECT DATE_TRUNC('month', order_date), SUM(total_amount)
            FROM orders GROUP BY 1 ORDER BY 1
        """).fetchall()
        conn.close()
        return result

    # Approach C: DuckDB reads Parquet directly — no copy
    def via_duckdb_direct():
        return duckdb.execute(f"""
            SELECT DATE_TRUNC('month', order_date), SUM(total_amount)
            FROM read_parquet('{pq_path}')
            GROUP BY 1 ORDER BY 1
        """).fetchall()

    a_ms, _ = timed(via_pandas)
    b_ms, _ = timed(via_duckdb_copy)
    c_ms, _ = timed(via_duckdb_direct)

    table = Table(title="Data Copying Overhead")
    table.add_column("Approach", style="bold")
    table.add_column("Time (ms)", justify="right")
    table.add_column("Data copies", justify="center")

    table.add_row("Parquet → pandas → query", f"{a_ms:.0f}", "1 (into RAM)")
    table.add_row("Parquet → DuckDB table → query", f"{b_ms:.0f}", "1 (into DuckDB)")
    table.add_row("[green]Parquet → DuckDB direct[/]", f"[green]{c_ms:.0f}[/]", "[green]0[/]")
    console.print(table)

    return {
        "query": query,
        "pandas_load_query_ms": a_ms,
        "duckdb_copy_query_ms": b_ms,
        "duckdb_direct_ms": c_ms,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    console.print("\n[bold]Demonstrating Common Data Architecture Anti-Patterns[/]\n")

    results = {}
    results["csv_vs_parquet"] = csv_vs_parquet()
    console.print()
    results["reload_vs_persistent"] = reload_vs_persistent()
    console.print()
    results["unnecessary_copies"] = unnecessary_copies()

    out_path = RESULTS_DIR / "anti_patterns.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[green]Results saved to {out_path}[/]")


if __name__ == "__main__":
    main()
