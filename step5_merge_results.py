"""Merge per-graph benchmark CSVs into one results table and export Power BI-friendly tables.

Usage:
    python step5_merge_results.py

Inputs : results/bench_*.csv (files containing "_run1_" are superseded runs and are skipped),
         results/alt_ablation_results.csv
Outputs: benchmark_results.csv, alt_ablation_results.csv   (used by step4_plot_results.py)
         powerbi/fact_benchmark.csv, powerbi/fact_ablation.csv, powerbi/dim_graph.csv
"""
from __future__ import annotations
import csv
import shutil
from pathlib import Path
from sp import loaders
from sp.graph import Graph

RESULTS = Path("results")
POWERBI = Path("powerbi")

# Order in which graphs appear in tables and plots.
GRAPH_ORDER = ["toronto", "gta", "dimacs-ny-d", "snap-slashdot", "random-er"]
GRAPH_INFO = {
    # graph name -> (pkl file stem, type, source, weight)
    "toronto": ("toronto", "Road", "OpenStreetMap (OSMnx)", "Length (m)"),
    "gta": ("gta", "Road", "OpenStreetMap (OSMnx)", "Length (m)"),
    "dimacs-ny-d": ("dimacs-ny-d", "Road", "9th DIMACS Challenge", "Distance"),
    "snap-slashdot": ("snap", "Social", "Stanford SNAP", "Unit"),
    "random-er": ("random", "Random", "Synthetic Erdos-Renyi", "Unit"),
}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rows: list[dict] = []
    for p in sorted(RESULTS.glob("bench_*.csv")):
        if "_run1_" in p.name:
            continue
        rows.extend(read_rows(p))
    if not rows:
        raise SystemExit("No results/bench_*.csv files found. Run step3_benchmark.py first.")

    # Median-based break-even: robust to the rare multi-second timing outliers seen on a laptop.
    dijk_med = {(r["graph"], r["trip_length"]): float(r["median_ms"]) for r in rows if r["algorithm"] == "Dijkstra"}
    for r in rows:
        saved = dijk_med[(r["graph"], r["trip_length"])] - float(r["median_ms"])
        prep = float(r["prep_ms"])
        r["breakeven_median"] = round(prep / saved, 1) if prep > 0 and saved > 0 else ""
        r["graph_type"] = GRAPH_INFO.get(r["graph"], ("", "Other", "", ""))[1]

    order = {g: i for i, g in enumerate(GRAPH_ORDER)}
    buckets = {"all": 0, "short": 1, "medium": 2, "long": 3}
    algs = {"Dijkstra": 0, "Bidirectional": 1, "A*": 2, "ALT (k=8)": 3}
    rows.sort(key=lambda r: (order.get(r["graph"], 99), buckets.get(r["trip_length"], 9), algs.get(r["algorithm"], 9)))

    write_rows(Path("benchmark_results.csv"), rows)
    write_rows(POWERBI / "fact_benchmark.csv", rows)
    print(f"benchmark_results.csv: {len(rows)} rows")

    ab = RESULTS / "alt_ablation_results.csv"
    if ab.exists():
        shutil.copyfile(ab, "alt_ablation_results.csv")
        shutil.copyfile(ab, POWERBI / "fact_ablation.csv")
        print("alt_ablation_results.csv copied")

    dim = []
    for name in GRAPH_ORDER:
        stem, gtype, source, weight = GRAPH_INFO[name]
        pkl = loaders.PROCESSED / f"{stem}.pkl"
        if not pkl.exists():
            continue
        g = Graph.load(pkl)
        dim.append({
            "graph": name, "graph_type": gtype, "source": source, "weight": weight,
            "nodes": g.n, "arcs": g.m, "avg_out_degree": round(g.m / g.n, 2),
            "has_coords": bool(g.coords), "directed": g.directed, "sort_order": order[name],
        })
    write_rows(POWERBI / "dim_graph.csv", dim)
    print(f"powerbi/dim_graph.csv: {len(dim)} graphs")


if __name__ == "__main__":
    main()
