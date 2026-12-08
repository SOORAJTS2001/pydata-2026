"""Generate presentation-ready comparison charts from benchmark results.

Reads ingestion.json and benchmarks.json produced by earlier pipeline steps,
outputs PNG charts into results/.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from config import RESULTS_DIR

# ---------------------------------------------------------------------------
# Palette — validated categorical (light mode, from dataviz spec)
# ---------------------------------------------------------------------------
ENGINE_COLORS = {
    "sqlite":         "#257de0",
    "pandas":         "#f47230",
    "duckdb":         "#00b894",
    "duckdb_parquet": "#f2a600",
    "postgresql":     "#ee7fac",
    "parquet":        "#6a4ce2",
}

ENGINE_LABELS = {
    "sqlite":         "SQLite",
    "pandas":         "Pandas\n(Parquet)",
    "duckdb":         "DuckDB",
    "duckdb_parquet": "DuckDB\non Parquet",
    "postgresql":     "PostgreSQL",
    "parquet":        "Parquet\n(files)",
}

CHART_BG   = "#ffffff"
TEXT_PRI   = "#191919"
TEXT_SEC   = "#666666"
GRIDLINE   = "#e7e7e7"
BASELINE   = "#c2c2c2"


def _style_ax(ax, title, ylabel=None):
    ax.set_title(title, fontsize=14, fontweight="bold", color=TEXT_PRI, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=TEXT_SEC)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=TEXT_SEC, labelsize=9)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.5)
    ax.set_axisbelow(True)


def plot_storage_size(ingestion, out_dir):
    """Bar chart: storage size per engine."""
    engines = [e for e in ingestion if e != "parquet"]
    engines = ["parquet"] + engines

    labels = [ENGINE_LABELS.get(e, e) for e in engines]
    sizes_mb = [ingestion[e]["size_bytes"] / 1e6 for e in engines]
    colors = [ENGINE_COLORS.get(e, "#aaaaaa") for e in engines]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    bars = ax.bar(labels, sizes_mb, color=colors, width=0.55,
                  edgecolor=CHART_BG, linewidth=2)

    for bar, val in zip(bars, sizes_mb):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sizes_mb) * 0.02,
                f"{val:.0f} MB", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=TEXT_PRI)

    _style_ax(ax, "Storage Size by Engine", "Size (MB)")
    ax.set_ylim(0, max(sizes_mb) * 1.18)
    fig.tight_layout()
    fig.savefig(out_dir / "storage_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ingestion_time(ingestion, out_dir):
    """Bar chart: ingestion time per engine (excludes parquet — already on disk)."""
    engines = [e for e in ingestion if ingestion[e]["time_s"] > 0]
    if not engines:
        return

    labels = [ENGINE_LABELS.get(e, e) for e in engines]
    times = [ingestion[e]["time_s"] for e in engines]
    colors = [ENGINE_COLORS.get(e, "#aaaaaa") for e in engines]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    bars = ax.bar(labels, times, color=colors, width=0.5,
                  edgecolor=CHART_BG, linewidth=2)

    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(times) * 0.02,
                f"{val:.1f}s", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=TEXT_PRI)

    _style_ax(ax, "Ingestion Time by Engine", "Time (seconds)")
    ax.set_ylim(0, max(times) * 1.2)
    fig.tight_layout()
    fig.savefig(out_dir / "ingestion_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_bars(benchmarks, out_dir):
    """Grouped horizontal bar chart: each benchmark, all engines side by side."""
    if not benchmarks:
        return

    all_engines = []
    for b in benchmarks:
        for e in b["medians_ms"]:
            if e not in all_engines:
                all_engines.append(e)

    n_benchmarks = len(benchmarks)
    n_engines = len(all_engines)
    bar_h = 0.7 / n_engines

    fig, ax = plt.subplots(figsize=(11, max(5, n_benchmarks * 1.1)))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    y_positions = np.arange(n_benchmarks)

    for i, eng in enumerate(all_engines):
        vals = [b["medians_ms"].get(eng, 0) for b in benchmarks]
        offsets = y_positions + (i - n_engines / 2 + 0.5) * bar_h
        color = ENGINE_COLORS.get(eng, "#aaaaaa")
        label = ENGINE_LABELS.get(eng, eng).replace("\n", " ")
        bars = ax.barh(offsets, vals, height=bar_h * 0.88, color=color,
                       label=label, edgecolor=CHART_BG, linewidth=1)

        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_width() + max(max(b["medians_ms"].values()) for b in benchmarks) * 0.01,
                        bar.get_y() + bar.get_height() / 2,
                        f"{val:.0f}", ha="left", va="center", fontsize=7, color=TEXT_SEC)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([b["name"].replace("_", " ").title() for b in benchmarks])
    ax.invert_yaxis()

    _style_ax(ax, "Benchmark Results — Median Query Time", "Time (ms)")
    ax.xaxis.grid(True, color=GRIDLINE, linewidth=0.5)
    ax.yaxis.grid(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9,
              labelcolor=TEXT_SEC)
    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_bars.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_relative_heatmap(benchmarks, out_dir):
    """Heatmap: each cell = ratio to fastest engine for that benchmark."""
    if not benchmarks:
        return

    all_engines = []
    for b in benchmarks:
        for e in b["medians_ms"]:
            if e not in all_engines:
                all_engines.append(e)

    bench_names = [b["name"].replace("_", " ").title() for b in benchmarks]
    n_b = len(benchmarks)
    n_e = len(all_engines)
    data = np.zeros((n_b, n_e))

    for i, b in enumerate(benchmarks):
        vals = b["medians_ms"]
        fastest = min(vals.values()) if vals else 1
        for j, eng in enumerate(all_engines):
            v = vals.get(eng, 0)
            data[i, j] = v / fastest if fastest > 0 else 1

    fig, ax = plt.subplots(figsize=(max(6, n_e * 1.5), max(4, n_b * 0.7)))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    # Sequential blue ramp (light end to dark end)
    from matplotlib.colors import LinearSegmentedColormap
    seq_colors = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0f4a96"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", seq_colors)

    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=1)

    ax.set_xticks(range(n_e))
    ax.set_xticklabels([ENGINE_LABELS.get(e, e).replace("\n", " ") for e in all_engines],
                       fontsize=9, color=TEXT_SEC)
    ax.set_yticks(range(n_b))
    ax.set_yticklabels(bench_names, fontsize=9, color=TEXT_SEC)

    for i in range(n_b):
        for j in range(n_e):
            val = data[i, j]
            text_color = "#ffffff" if val > np.median(data) else TEXT_PRI
            ax.text(j, i, f"{val:.1f}×", ha="center", va="center",
                    fontsize=9, fontweight="bold", color=text_color)

    ax.set_title("Relative Performance (× slowdown vs fastest)",
                 fontsize=14, fontweight="bold", color=TEXT_PRI, pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors=TEXT_SEC)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(out_dir / "relative_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scale_lines(scale_data, out_dir):
    """Line chart: query time vs dataset size for each engine — one subplot per benchmark."""
    if not scale_data:
        return

    benchmarks = [k for k in scale_data[0] if k not in ("n_orders", "n_items")]
    engines = ["sqlite", "duckdb", "pandas"]
    n_bench = len(benchmarks)

    cols = 2
    rows = (n_bench + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3.5))
    fig.patch.set_facecolor(CHART_BG)
    axes_flat = axes.flatten()

    sizes = [r["n_orders"] for r in scale_data]
    size_labels = [f"{s // 1000}K" if s < 1_000_000 else f"{s // 1_000_000}M" for s in sizes]

    for idx, bname in enumerate(benchmarks):
        ax = axes_flat[idx]
        ax.set_facecolor(CHART_BG)

        for eng in engines:
            vals = [r[bname][eng] for r in scale_data]
            color = ENGINE_COLORS.get(eng, "#aaaaaa")
            label = ENGINE_LABELS.get(eng, eng).replace("\n", " ")
            ax.plot(range(len(sizes)), vals, color=color, linewidth=2,
                    marker="o", markersize=6, label=label, zorder=3)

        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels(size_labels, fontsize=8, color=TEXT_SEC)
        ax.set_xlabel("Orders", fontsize=9, color=TEXT_SEC)
        _style_ax(ax, bname.replace("_", " ").title(), "Time (ms)")
        ax.legend(fontsize=8, frameon=False, labelcolor=TEXT_SEC)

    for idx in range(len(benchmarks), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("How Query Time Scales with Data Size",
                 fontsize=16, fontweight="bold", color=TEXT_PRI, y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "scale_lines.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scale_speedup(scale_data, out_dir):
    """Line chart: DuckDB speedup over SQLite as data grows."""
    if not scale_data:
        return

    benchmarks = [k for k in scale_data[0] if k not in ("n_orders", "n_items")]
    sizes = [r["n_orders"] for r in scale_data]
    size_labels = [f"{s // 1000}K" if s < 1_000_000 else f"{s // 1_000_000}M" for s in sizes]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)

    colors_cycle = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for idx, bname in enumerate(benchmarks):
        speedups = []
        for r in scale_data:
            sq = r[bname]["sqlite"]
            dk = r[bname]["duckdb"]
            speedups.append(sq / dk if dk > 0 else 0)

        color = colors_cycle[idx % len(colors_cycle)]
        label = bname.replace("_", " ").title()
        ax.plot(range(len(sizes)), speedups, color=color, linewidth=2.5,
                marker="o", markersize=7, label=label, zorder=3)
        ax.text(len(sizes) - 1 + 0.15, speedups[-1], f"{speedups[-1]:.0f}×",
                fontsize=9, fontweight="bold", color=color, va="center")

    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(size_labels, fontsize=10, color=TEXT_SEC)
    ax.set_xlabel("Number of Orders", fontsize=11, color=TEXT_SEC)
    ax.axhline(y=1, color=BASELINE, linewidth=1, linestyle="--", zorder=1)

    _style_ax(ax, "DuckDB Speedup Over SQLite — Grows With Data", "Speedup (×)")
    ax.legend(fontsize=9, frameon=False, labelcolor=TEXT_SEC, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "scale_speedup.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_csv_vs_parquet(anti_data, out_dir):
    """Side-by-side bars: CSV vs Parquet file size and read time."""
    csv_data = anti_data.get("csv_vs_parquet", {})
    if not csv_data:
        return

    tables = list(csv_data.keys())
    n = len(tables)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor(CHART_BG)

    x = np.arange(n)
    w = 0.32

    # Size comparison
    ax1.set_facecolor(CHART_BG)
    csv_sizes = [csv_data[t]["csv_size_mb"] for t in tables]
    pq_sizes = [csv_data[t]["parquet_size_mb"] for t in tables]
    bars1 = ax1.bar(x - w/2, csv_sizes, w, color="#ec4647", label="CSV", edgecolor=CHART_BG, linewidth=2)
    bars2 = ax1.bar(x + w/2, pq_sizes, w, color="#00b894", label="Parquet", edgecolor=CHART_BG, linewidth=2)
    for bar, val in zip(bars1, csv_sizes):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}", ha="center", fontsize=9, fontweight="bold", color=TEXT_PRI)
    for bar, val in zip(bars2, pq_sizes):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{val:.0f}", ha="center", fontsize=9, fontweight="bold", color=TEXT_PRI)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tables, fontsize=9)
    _style_ax(ax1, "File Size (MB)", "MB")
    ax1.legend(fontsize=9, frameon=False, labelcolor=TEXT_SEC)

    # DuckDB query time comparison
    ax2.set_facecolor(CHART_BG)
    csv_reads = [csv_data[t]["duckdb_csv_ms"] for t in tables]
    pq_reads = [csv_data[t]["duckdb_parquet_ms"] for t in tables]
    bars3 = ax2.bar(x - w/2, csv_reads, w, color="#ec4647", label="CSV", edgecolor=CHART_BG, linewidth=2)
    bars4 = ax2.bar(x + w/2, pq_reads, w, color="#00b894", label="Parquet", edgecolor=CHART_BG, linewidth=2)
    for bar, val in zip(bars3, csv_reads):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(csv_reads) * 0.03,
                f"{val:.0f}", ha="center", fontsize=9, fontweight="bold", color=TEXT_PRI)
    for i, (bar, val) in enumerate(zip(bars4, pq_reads)):
        speedup = csv_reads[i] / val if val > 0 else 0
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(csv_reads) * 0.03,
                f"{val:.1f}\n({speedup:.0f}×)", ha="center", fontsize=8, fontweight="bold",
                color=ENGINE_COLORS["duckdb"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(tables, fontsize=9)
    _style_ax(ax2, "DuckDB Query Time (ms)", "ms")
    ax2.legend(fontsize=9, frameon=False, labelcolor=TEXT_SEC)

    fig.suptitle("Anti-Pattern: CSV as Interchange Format",
                 fontsize=14, fontweight="bold", color=TEXT_PRI)
    fig.tight_layout()
    fig.savefig(out_dir / "csv_vs_parquet.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.unicode_minus": False,
    })

    # Load results
    ingestion_path = RESULTS_DIR / "ingestion.json"
    bench_path = RESULTS_DIR / "benchmarks.json"
    scale_path = RESULTS_DIR / "scale_test.json"
    anti_path = RESULTS_DIR / "anti_patterns.json"

    if ingestion_path.exists():
        with open(ingestion_path) as f:
            ingestion = json.load(f)
        plot_storage_size(ingestion, RESULTS_DIR)
        plot_ingestion_time(ingestion, RESULTS_DIR)
        print(f"  ✓ Storage & ingestion charts saved")
    else:
        print(f"  ⚠ {ingestion_path} not found — run ingest.py first")

    if bench_path.exists():
        with open(bench_path) as f:
            benchmarks = json.load(f)
        plot_benchmark_bars(benchmarks, RESULTS_DIR)
        plot_relative_heatmap(benchmarks, RESULTS_DIR)
        print(f"  ✓ Benchmark charts saved")
    else:
        print(f"  ⚠ {bench_path} not found — run benchmark.py first")

    if scale_path.exists():
        with open(scale_path) as f:
            scale_data = json.load(f)
        plot_scale_lines(scale_data, RESULTS_DIR)
        plot_scale_speedup(scale_data, RESULTS_DIR)
        print(f"  ✓ Scale test charts saved")
    else:
        print(f"  ⚠ {scale_path} not found — run scale_test.py first")

    if anti_path.exists():
        with open(anti_path) as f:
            anti_data = json.load(f)
        plot_csv_vs_parquet(anti_data, RESULTS_DIR)
        print(f"  ✓ Anti-pattern charts saved")
    else:
        print(f"  ⚠ {anti_path} not found — run anti_patterns.py first")

    print(f"\nAll charts in {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
