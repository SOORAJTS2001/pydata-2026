"""Orchestrate the full benchmark pipeline: generate → ingest → benchmark → visualize."""

import subprocess
import sys
import time

from rich.console import Console

console = Console()

STEPS = [
    ("generate_data.py",  "Generating synthetic dataset"),
    ("ingest.py",         "Loading data into engines"),
    ("benchmark.py",      "Running benchmark queries"),
    ("scale_test.py",     "Running scale test (crossover analysis)"),
    ("anti_patterns.py",  "Demonstrating anti-patterns"),
    ("visualize.py",      "Generating comparison charts"),
]


def run_step(script, description):
    console.rule(f"[bold]{description}")
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, script],
        cwd=str(__import__("pathlib").Path(__file__).parent),
    )
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        console.print(f"\n[red bold]FAILED[/] — {script} exited with code {result.returncode}")
        sys.exit(1)
    console.print(f"\n[green]✓[/] {description} ({elapsed:.1f}s)\n")


def main():
    console.print("\n[bold]PyData 2026 — Full Benchmark Pipeline[/]\n")
    total_t0 = time.perf_counter()

    for script, desc in STEPS:
        run_step(script, desc)

    total = time.perf_counter() - total_t0
    console.rule("[bold green]Pipeline complete")
    console.print(f"\nTotal time: {total:.0f}s")
    console.print("Results in results/")
    console.print("Charts:  results/*.png")
    console.print("Data:    results/*.json\n")


if __name__ == "__main__":
    main()
