"""Generate a synthetic e-commerce dataset for benchmarking.

Produces four Parquet files: customers, orders, order_items, events.
All randomness is seeded for reproducibility.
"""

import time
import numpy as np
import pandas as pd
from config import PARQUET_DIR, NUM_CUSTOMERS, NUM_ORDERS, NUM_EVENTS, SEED

# ---------------------------------------------------------------------------
# Reference data
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
    "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan",
    "Joseph", "Jessica", "Thomas", "Sarah", "Christopher", "Karen", "Charles",
    "Lisa", "Daniel", "Nancy", "Matthew", "Betty", "Anthony", "Sandra",
    "Mark", "Margaret", "Donald", "Ashley", "Steven", "Dorothy", "Andrew",
    "Kimberly", "Paul", "Emily", "Joshua", "Donna",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark",
    "Ramirez", "Lewis", "Robinson", "Walker", "Young", "Allen", "King",
    "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores",
]

CITIES = [
    ("New York", "NY"), ("Los Angeles", "CA"), ("Chicago", "IL"),
    ("Houston", "TX"), ("Phoenix", "AZ"), ("Philadelphia", "PA"),
    ("San Antonio", "TX"), ("San Diego", "CA"), ("Dallas", "TX"),
    ("San Jose", "CA"), ("Austin", "TX"), ("Jacksonville", "FL"),
    ("Fort Worth", "TX"), ("Columbus", "OH"), ("Charlotte", "NC"),
    ("Indianapolis", "IN"), ("San Francisco", "CA"), ("Seattle", "WA"),
    ("Denver", "CO"), ("Nashville", "TN"), ("Oklahoma City", "OK"),
    ("Portland", "OR"), ("Las Vegas", "NV"), ("Memphis", "TN"),
    ("Louisville", "KY"), ("Baltimore", "MD"), ("Milwaukee", "WI"),
    ("Albuquerque", "NM"), ("Tucson", "AZ"), ("Mesa", "AZ"),
]

PRODUCTS = [
    ("Wireless Headphones", "Electronics", 79.99),
    ("USB-C Cable", "Electronics", 12.99),
    ("Bluetooth Speaker", "Electronics", 49.99),
    ("Phone Case", "Electronics", 19.99),
    ("Power Bank", "Electronics", 34.99),
    ("Laptop Stand", "Electronics", 44.99),
    ("Webcam HD", "Electronics", 69.99),
    ("Mechanical Keyboard", "Electronics", 89.99),
    ("Cotton T-Shirt", "Clothing", 24.99),
    ("Denim Jeans", "Clothing", 59.99),
    ("Running Shoes", "Clothing", 89.99),
    ("Winter Jacket", "Clothing", 129.99),
    ("Baseball Cap", "Clothing", 19.99),
    ("Wool Socks", "Clothing", 14.99),
    ("Coffee Maker", "Home & Kitchen", 79.99),
    ("Cutting Board", "Home & Kitchen", 24.99),
    ("Cast Iron Skillet", "Home & Kitchen", 39.99),
    ("Kitchen Scale", "Home & Kitchen", 29.99),
    ("Dish Towel Set", "Home & Kitchen", 16.99),
    ("Python Cookbook", "Books", 44.99),
    ("Data Science Handbook", "Books", 39.99),
    ("SQL Performance Guide", "Books", 34.99),
    ("Clean Code", "Books", 29.99),
    ("Yoga Mat", "Sports & Outdoors", 29.99),
    ("Water Bottle", "Sports & Outdoors", 19.99),
    ("Resistance Bands", "Sports & Outdoors", 14.99),
    ("Hiking Backpack", "Sports & Outdoors", 79.99),
    ("Sunscreen SPF 50", "Health & Beauty", 14.99),
    ("Hair Dryer", "Health & Beauty", 39.99),
    ("Electric Toothbrush", "Health & Beauty", 49.99),
    ("Notebook Set", "Office Supplies", 12.99),
    ("Ballpoint Pens", "Office Supplies", 8.99),
    ("Desk Organizer", "Office Supplies", 24.99),
    ("Sticky Notes", "Office Supplies", 6.99),
    ("Board Game Classic", "Toys & Games", 29.99),
    ("Puzzle 1000pc", "Toys & Games", 19.99),
    ("Card Game", "Toys & Games", 14.99),
    ("Dog Food Premium", "Pet Supplies", 49.99),
    ("Cat Toy Set", "Pet Supplies", 12.99),
    ("Pet Bed", "Pet Supplies", 39.99),
    ("Plant Pot Set", "Garden", 24.99),
    ("Garden Gloves", "Garden", 14.99),
    ("Seed Starter Kit", "Garden", 19.99),
]

ORDER_STATUSES = ["completed", "shipped", "pending", "cancelled"]
STATUS_WEIGHTS = [0.82, 0.10, 0.05, 0.03]

EVENT_TYPES = ["page_view", "add_to_cart", "search", "purchase", "remove_from_cart"]
EVENT_WEIGHTS = [0.55, 0.18, 0.15, 0.09, 0.03]

PAGES = [
    "/", "/products", "/product/detail", "/cart", "/checkout",
    "/account", "/search", "/category/electronics", "/category/clothing",
    "/category/home", "/category/books", "/deals", "/about",
]

# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def generate_customers(rng, n):
    first = rng.choice(FIRST_NAMES, n)
    last = rng.choice(LAST_NAMES, n)
    city_idx = rng.integers(0, len(CITIES), n)

    names = np.array([f"{f} {l}" for f, l in zip(first, last)])
    emails = np.array(
        [f"{f.lower()}.{l.lower()}{i}@example.com" for i, (f, l) in enumerate(zip(first, last))]
    )

    start = np.datetime64("2022-01-01")
    days = (np.datetime64("2024-12-31") - start).astype(int)
    signup_dates = start + rng.integers(0, days, n).astype("timedelta64[D]")

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1, dtype=np.int32),
        "name": names,
        "email": emails,
        "city": [CITIES[i][0] for i in city_idx],
        "state": [CITIES[i][1] for i in city_idx],
        "signup_date": signup_dates,
    })


def generate_orders(rng, n, num_customers):
    # Power-law customer distribution: some customers order much more
    customer_ids = rng.zipf(1.5, n).clip(1, num_customers).astype(np.int32)

    start = np.datetime64("2024-01-01")
    days = (np.datetime64("2025-12-31") - start).astype(int)
    order_dates = start + rng.integers(0, days, n).astype("timedelta64[D]")

    statuses = rng.choice(ORDER_STATUSES, n, p=STATUS_WEIGHTS)

    return pd.DataFrame({
        "order_id": np.arange(1, n + 1, dtype=np.int32),
        "customer_id": customer_ids,
        "order_date": order_dates,
        "status": statuses,
    })


def generate_order_items(rng, orders):
    n_orders = len(orders)
    items_per_order = rng.choice([1, 2, 3, 4, 5], n_orders, p=[0.15, 0.30, 0.30, 0.15, 0.10])
    total_items = items_per_order.sum()

    order_ids = np.repeat(orders["order_id"].values, items_per_order)
    product_idx = rng.integers(0, len(PRODUCTS), total_items)

    product_names = np.array([PRODUCTS[i][0] for i in product_idx])
    categories = np.array([PRODUCTS[i][1] for i in product_idx])
    base_prices = np.array([PRODUCTS[i][2] for i in product_idx])

    # ±20 % price variance
    unit_prices = np.round(base_prices * rng.uniform(0.8, 1.2, total_items), 2)
    quantities = rng.choice([1, 2, 3, 4], total_items, p=[0.55, 0.28, 0.12, 0.05]).astype(np.int16)
    total_prices = np.round(unit_prices * quantities, 2)

    items = pd.DataFrame({
        "item_id": np.arange(1, total_items + 1, dtype=np.int32),
        "order_id": order_ids.astype(np.int32),
        "product_name": product_names,
        "category": categories,
        "quantity": quantities,
        "unit_price": unit_prices,
        "total_price": total_prices,
    })
    return items


def backfill_order_totals(orders, items):
    totals = items.groupby("order_id")["total_price"].sum().reset_index()
    totals.columns = ["order_id", "total_amount"]
    orders = orders.merge(totals, on="order_id", how="left")
    orders["total_amount"] = orders["total_amount"].round(2)
    return orders


def generate_events(rng, n, num_customers):
    customer_ids = rng.zipf(1.3, n).clip(1, num_customers).astype(np.int32)

    start = np.datetime64("2024-01-01T00:00")
    seconds_range = int((np.datetime64("2025-12-31T23:59") - start) / np.timedelta64(1, "s"))
    timestamps = start + rng.integers(0, seconds_range, n).astype("timedelta64[s]")

    event_types = rng.choice(EVENT_TYPES, n, p=EVENT_WEIGHTS)
    pages = rng.choice(PAGES, n)

    session_ids = np.array([f"sess_{x:012x}" for x in rng.integers(0, 2**48, n)])

    return pd.DataFrame({
        "event_id": np.arange(1, n + 1, dtype=np.int32),
        "customer_id": customer_ids,
        "event_type": event_types,
        "event_timestamp": timestamps,
        "page": pages,
        "session_id": session_ids,
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(SEED)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic e-commerce dataset …\n")
    t_total = time.perf_counter()

    # Customers
    t0 = time.perf_counter()
    customers = generate_customers(rng, NUM_CUSTOMERS)
    customers.to_parquet(PARQUET_DIR / "customers.parquet", index=False)
    print(f"  customers     {NUM_CUSTOMERS:>12,} rows  ({time.perf_counter() - t0:.1f}s)")

    # Orders (without totals yet)
    t0 = time.perf_counter()
    orders = generate_orders(rng, NUM_ORDERS, NUM_CUSTOMERS)
    print(f"  orders        {NUM_ORDERS:>12,} rows  ({time.perf_counter() - t0:.1f}s)  (totals pending)")

    # Order items
    t0 = time.perf_counter()
    items = generate_order_items(rng, orders)
    items.to_parquet(PARQUET_DIR / "order_items.parquet", index=False)
    n_items = len(items)
    print(f"  order_items   {n_items:>12,} rows  ({time.perf_counter() - t0:.1f}s)")

    # Back-fill order totals and save
    t0 = time.perf_counter()
    orders = backfill_order_totals(orders, items)
    orders.to_parquet(PARQUET_DIR / "orders.parquet", index=False)
    print(f"  orders totals backfilled          ({time.perf_counter() - t0:.1f}s)")

    # Events
    t0 = time.perf_counter()
    events = generate_events(rng, NUM_EVENTS, NUM_CUSTOMERS)
    events.to_parquet(PARQUET_DIR / "events.parquet", index=False)
    print(f"  events        {NUM_EVENTS:>12,} rows  ({time.perf_counter() - t0:.1f}s)")

    elapsed = time.perf_counter() - t_total
    print(f"\nDone — {NUM_CUSTOMERS + NUM_ORDERS + n_items + NUM_EVENTS:,} total rows in {elapsed:.1f}s")
    print(f"Parquet files in {PARQUET_DIR}/")


if __name__ == "__main__":
    main()
