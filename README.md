# Where Should Your Data Live?

**PostgreSQL vs SQLite vs Parquet vs DuckDB — a practical benchmark**

Companion code for the PyData 2026 talk. Runs identical analytical and transactional workloads across four storage engines on a synthetic e-commerce dataset (5.8M rows) and measures where each one wins — and where it falls apart.

![Relative performance heatmap](results/relative_heatmap.png)

## Key findings

- **Row vs column orientation matters more than the specific database.** SQLite does point lookups in 1.6 ms; DuckDB does them in 72 ms. But DuckDB aggregates in 9 ms where SQLite takes 716 ms.
- **The performance gap grows with data size.** DuckDB's speedup over SQLite goes from 3× at 10K rows to 121× at 2M rows.
- **Parquet files are a database you don't have to manage.** 7× smaller than PostgreSQL, queryable by DuckDB with zero ETL.
- **CSV as interchange is an anti-pattern.** DuckDB reads Parquet 100–200× faster than CSV.

## Quick start

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (generate → ingest → benchmark → scale test → anti-patterns → charts)
python run_all.py
```

The pipeline takes about 3 minutes on a modern laptop. Results go into `results/`.

## What's included

| File | Purpose |
|---|---|
| `config.py` | Dataset sizes, paths, benchmark settings |
| `generate_data.py` | Generates synthetic e-commerce Parquet files |
| `ingest.py` | Loads Parquet data into SQLite, DuckDB, and PostgreSQL |
| `benchmark.py` | Runs 8 query benchmarks across all engines |
| `scale_test.py` | Reruns key benchmarks at 10K → 2M rows to show crossover points |
| `anti_patterns.py` | Demonstrates CSV vs Parquet and unnecessary data copies |
| `visualize.py` | Generates presentation-ready PNG charts from results |
| `run_all.py` | Orchestrates the full pipeline end-to-end |
| `presentation.html` | Reveal.js slide deck (open in a browser) |

## Engines tested

| Engine | Role | Version tested |
|---|---|---|
| **SQLite** | Embedded row store | 3.x (stdlib) |
| **PostgreSQL** | Server row store (optional — skipped if unavailable) | 16 |
| **DuckDB** | Embedded column store | 1.x |
| **Pandas + Parquet** | In-memory DataFrame | 2.x |
| **DuckDB on Parquet** | Column store querying raw files | 1.x |

## Configuration

Edit `config.py` to change dataset sizes or PostgreSQL credentials:

```python
NUM_CUSTOMERS = 50_000
NUM_ORDERS = 1_000_000
NUM_EVENTS = 2_000_000
```

PostgreSQL is optional. If it's not running, the pipeline skips it automatically.

## Sample results

<details>
<summary>Storage size</summary>

![Storage size comparison](results/storage_size.png)
</details>

<details>
<summary>Ingestion time</summary>

![Ingestion time comparison](results/ingestion_time.png)
</details>

<details>
<summary>DuckDB speedup at scale</summary>

![DuckDB speedup grows with data size](results/scale_speedup.png)
</details>

<details>
<summary>Query time vs data size</summary>

![Query time scaling](results/scale_lines.png)
</details>

<details>
<summary>CSV vs Parquet anti-pattern</summary>

![CSV vs Parquet](results/csv_vs_parquet.png)
</details>

## License

MIT
