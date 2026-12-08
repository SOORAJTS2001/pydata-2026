"""Scale test: run key benchmarks at increasing dataset sizes.

Reveals crossover points — where column-oriented engines overtake row-oriented
ones, and where pandas starts to struggle.

Uses in-memory databases for clean comparison (no I/O noise).
"""

import json
import sqlite3
import statistics
import time

import duckdb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from config import RESULTS_DIR, SEED

console = Console()

SCALE_SIZES = [10_000, 50_000, 100_000, 500_000, 1_000_000, 2_000_000]
BENCH_RUNS = 3

# ---------------------------------------------------------------------------
# Fast inline data generator (no Parquet I/O for the scale test)
# ---------------------------------------------------------------------------

CATEGORIES = [
    "Electronics", "Clothing", "Home & Kitchen", "Books",
    "Sports & Outdoors", "Health & Beauty", "Office Supplies",
    "Toys & Games", "Pet Supplies", "Garden",
]

STATUSES = ["completed", "shipped", "pending", "cancelled"]
STATUS_P = [0.82, 0.10, 0.05, 0.03]

CITIES = [
    "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
    "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
    "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte",
    "Indianapolis", "San Francisco", "Seattle", "Denver", "Nashville",
]


def make_dataset(rng, n_orders):
    n_customers = max(1000, n_orders // 20)

    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1, dtype=np.int32),
        "city": rng.choice(CITIES, n_customers),
    })

    customer_ids = rng.zipf(1.5, n_orders).clip(1, n_customers).astype(np.int32)
    start = np.datetime64("2024-01-01")
    days = (np.datetime64("2025-12-31") - start).astype(int)
    order_dates = start + rng.integers(0, days, n_orders).astype("timedelta64[D]")

    orders = pd.DataFrame({
        "order_id": np.arange(1, n_orders + 1, dtype=np.int32),
        "customer_id": customer_ids,
        "order_date": order_dates,
        "status": rng.choice(STATUSES, n_orders, p=STATUS_P),
        "total_amount": np.round(rng.lognormal(3.5, 1.0, n_orders).clip(5, 2000), 2),
    })

    items_per = rng.choice([1, 2, 3, 4, 5], n_orders, p=[0.15, 0.30, 0.30, 0.15, 0.10])
    n_items = items_per.sum()
    order_items = pd.DataFrame({
        "item_id": np.arange(1, n_items + 1, dtype=np.int32),
        "order_id": np.repeat(orders["order_id"].values, items_per).astype(np.int32),
        "category": rng.choice(CATEGORIES, n_items),
        "quantity": rng.integers(1, 5, n_items, dtype=np.int16),
        "total_price": np.round(rng.lognormal(3.0, 0.8, n_items).clip(3, 500), 2),
    })

    return customers, orders, order_items


# ---------------------------------------------------------------------------
# Benchmark functions (each takes a "runner" closure)
# ---------------------------------------------------------------------------

def timed(fn, runs=BENCH_RUNS):
    fn()  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 2)


def bench_at_size(n_orders, rng):
    """Run all benchmarks at a given dataset size, return dict of results."""
    customers, orders, order_items = make_dataset(rng, n_orders)
    n_items = len(order_items)
    results = {"n_orders": n_orders, "n_items": n_items}

    # --- SQLite (in-memory) ---
    sq = sqlite3.connect(":memory:")
    sq.execute("PRAGMA cache_size=-256000")
    customers.to_sql("customers", sq, index=False)
    orders.to_sql("orders", sq, index=False)
    order_items.to_sql("order_items", sq, index=False)
    sq.execute("CREATE UNIQUE INDEX idx_o_pk ON orders(order_id)")
    sq.execute("CREATE INDEX idx_o_cust ON orders(customer_id)")
    sq.execute("CREATE INDEX idx_o_date ON orders(order_date)")
    sq.execute("CREATE INDEX idx_oi_order ON order_items(order_id)")
    sq.execute("CREATE INDEX idx_oi_cat ON order_items(category)")

    # --- DuckDB (in-memory) ---
    dk = duckdb.connect()
    dk.register("_cust_df", customers)
    dk.execute("CREATE TABLE customers AS SELECT * FROM _cust_df")
    dk.register("_orders_df", orders)
    dk.execute("CREATE TABLE orders AS SELECT * FROM _orders_df")
    dk.register("_items_df", order_items)
    dk.execute("CREATE TABLE order_items AS SELECT * FROM _items_df")
    dk.execute("CREATE INDEX idx_dk_o_pk ON orders(order_id)")

    # --- Pandas ---
    pd_orders = orders.copy()
    pd_orders["order_date"] = pd.to_datetime(pd_orders["order_date"])
    pd_customers = customers.copy()
    pd_items = order_items.copy()

    # ===== Benchmark 1: Point lookup (100 IDs) =====
    ids = rng.integers(1, n_orders + 1, 100).tolist()

    results["point_lookup"] = {
        "sqlite": timed(lambda: [sq.execute("SELECT * FROM orders WHERE order_id=?", (i,)).fetchall() for i in ids]),
        "duckdb": timed(lambda: [dk.execute("SELECT * FROM orders WHERE order_id=$1", [int(i)]).fetchall() for i in ids]),
        "pandas": timed(lambda: [pd_orders[pd_orders["order_id"] == i] for i in ids]),
    }

    # ===== Benchmark 2: Monthly revenue aggregation =====
    results["monthly_revenue"] = {
        "sqlite": timed(lambda: sq.execute("""
            SELECT strftime('%Y-%m', order_date), SUM(total_amount), COUNT(*)
            FROM orders GROUP BY 1 ORDER BY 1
        """).fetchall()),
        "duckdb": timed(lambda: dk.execute("""
            SELECT DATE_TRUNC('month', order_date), SUM(total_amount), COUNT(*)
            FROM orders GROUP BY 1 ORDER BY 1
        """).fetchall()),
        "pandas": timed(lambda: pd_orders.groupby(pd_orders["order_date"].dt.to_period("M")).agg(
            revenue=("total_amount", "sum"), count=("order_id", "count")
        )),
    }

    # ===== Benchmark 3: Join — city revenue =====
    results["city_revenue_join"] = {
        "sqlite": timed(lambda: sq.execute("""
            SELECT c.city, SUM(o.total_amount) AS revenue
            FROM customers c JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.city ORDER BY revenue DESC LIMIT 10
        """).fetchall()),
        "duckdb": timed(lambda: dk.execute("""
            SELECT c.city, SUM(o.total_amount) AS revenue
            FROM customers c JOIN orders o ON c.customer_id = o.customer_id
            GROUP BY c.city ORDER BY revenue DESC LIMIT 10
        """).fetchall()),
        "pandas": timed(lambda: pd_orders.merge(pd_customers[["customer_id", "city"]], on="customer_id")
                        .groupby("city")["total_amount"].sum().nlargest(10)),
    }

    # ===== Benchmark 4: Wide aggregation =====
    results["wide_aggregation"] = {
        "sqlite": timed(lambda: sq.execute("""
            SELECT CAST(strftime('%Y', order_date) AS INT),
                   CAST(strftime('%m', order_date) AS INT),
                   status, COUNT(*), SUM(total_amount), AVG(total_amount)
            FROM orders GROUP BY 1,2,3 ORDER BY 1,2,3
        """).fetchall()),
        "duckdb": timed(lambda: dk.execute("""
            SELECT EXTRACT(YEAR FROM order_date)::INT,
                   EXTRACT(MONTH FROM order_date)::INT,
                   status, COUNT(*), SUM(total_amount), AVG(total_amount)
            FROM orders GROUP BY 1,2,3 ORDER BY 1,2,3
        """).fetchall()),
        "pandas": timed(lambda: (
            pd_orders.assign(year=pd_orders["order_date"].dt.year, month=pd_orders["order_date"].dt.month)
            .groupby(["year", "month", "status"])
            .agg(n=("order_id", "count"), rev=("total_amount", "sum"), avg=("total_amount", "mean"))
        )),
    }

    # ===== Benchmark 5: Top categories (order_items) =====
    results["top_categories"] = {
        "sqlite": timed(lambda: sq.execute("""
            SELECT category, SUM(total_price) AS revenue
            FROM order_items GROUP BY category ORDER BY revenue DESC LIMIT 10
        """).fetchall()),
        "duckdb": timed(lambda: dk.execute("""
            SELECT category, SUM(total_price) AS revenue
            FROM order_items GROUP BY category ORDER BY revenue DESC LIMIT 10
        """).fetchall()),
        "pandas": timed(lambda: pd_items.groupby("category")["total_price"].sum().nlargest(10)),
    }

    sq.close()
    dk.close()
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    console.rule("[bold]Scale Test — Crossover Analysis")
    console.print(f"Sizes: {', '.join(f'{s:,}' for s in SCALE_SIZES)} orders\n")

    all_results = []
    for size in SCALE_SIZES:
        console.print(f"[cyan]Testing {size:>10,} orders …[/]", end=" ")
        t0 = time.perf_counter()
        r = bench_at_size(size, rng)
        elapsed = time.perf_counter() - t0
        all_results.append(r)
        console.print(f"[green]done[/] ({elapsed:.1f}s)")

    # Summary tables per benchmark
    benchmarks = ["point_lookup", "monthly_revenue", "city_revenue_join", "wide_aggregation", "top_categories"]
    engines = ["sqlite", "duckdb", "pandas"]

    for bname in benchmarks:
        console.print()
        table = Table(title=f"Scale: {bname.replace('_', ' ').title()} (median ms)")
        table.add_column("Orders", style="bold", justify="right")
        for eng in engines:
            table.add_column(eng, justify="right")
        table.add_column("DuckDB speedup", justify="right", style="green")

        for r in all_results:
            vals = r[bname]
            speedup = vals["sqlite"] / vals["duckdb"] if vals["duckdb"] > 0 else 0
            row = [f"{r['n_orders']:,}"]
            for eng in engines:
                row.append(f"{vals[eng]:.1f}")
            row.append(f"{speedup:.1f}×")
            table.add_row(*row)
        console.print(table)

    out_path = RESULTS_DIR / "scale_test.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    console.print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
