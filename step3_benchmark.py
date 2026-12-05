from __future__ import annotations
import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path
from sp import loaders
from sp.alt import alt_search, build_alt_index
from sp.astar import astar, compute_max_speed
from sp.bidirectional import bidirectional_dijkstra, build_reverse_adjacency
from sp.dijkstra import dijkstra
from sp.graph import Graph


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def summarize_metrics(
    graph_name: str,
    n_nodes: int,
    alg_name: str,
    trip_bucket: str,
    records: list[dict],
    prep_ms: float,
    mem_mb: float,
    dijk_mean_ms: float,
    dijk_median_ms: float,
) -> dict:
    count = len(records)
    passed = sum(1 for r in records if r["ok"])
    settled_vals = [r["settled"] for r in records]
    heap_vals = [r["heap_ops"] for r in records]
    time_vals = [r["ms"] for r in records]

    mean_ms = statistics.mean(time_vals) if time_vals else 0.0
    med_ms = statistics.median(time_vals) if time_vals else 0.0
    p95_ms = percentile(time_vals, 95.0)
    speedup = (dijk_mean_ms / mean_ms) if mean_ms > 0 else 0.0
    speedup_med = (dijk_median_ms / med_ms) if med_ms > 0 else 0.0

    saved_per_q = dijk_mean_ms - mean_ms
    breakeven_q = (prep_ms / saved_per_q) if (prep_ms > 0 and saved_per_q > 0) else 0.0

    return {
        "graph": graph_name,
        "nodes": n_nodes,
        "trip_length": trip_bucket,
        "pairs": count,
        "algorithm": alg_name,
        "status": "PASS" if passed == count else "FAIL",
        "prep_ms": round(prep_ms, 2),
        "memory_mb": round(mem_mb, 3),
        "avg_settled": round(statistics.mean(settled_vals), 2) if settled_vals else 0.0,
        "avg_heap_ops": round(statistics.mean(heap_vals), 2) if heap_vals else 0.0,
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(med_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "speedup_vs_dijkstra": round(speedup, 3),
        "speedup_median": round(speedup_med, 3),
        "breakeven_queries": round(breakeven_q, 1),
    }


def run_single_alg(g: Graph, pairs: list[tuple[int, int]], fn, ref_dists: list[float], return_path: bool) -> list[dict]:
    records = []
    for (s, t), ref_d in zip(pairs, ref_dists):
        t0 = time.perf_counter()
        res = fn(g, s, t, return_path=return_path)
        ms = (time.perf_counter() - t0) * 1e3

        ok = math.isclose(res.distance, ref_d, rel_tol=1e-9, abs_tol=1e-9)
        if ok and return_path and res.path:
            plen = sum(dict(g.adj[a])[b] for a, b in zip(res.path, res.path[1:]))
            ok = math.isclose(plen, ref_d, rel_tol=1e-9, abs_tol=1e-9)

        records.append({
            "ok": ok,
            "distance": res.distance,
            "settled": res.settled,
            "heap_ops": res.heap_ops,
            "ms": ms,
        })
    return records


def sample_connected_pairs(g: Graph, num_pairs: int, seed: int) -> tuple[list[tuple[int, int]], list[dict]]:
    rng = random.Random(seed)
    pairs = []
    dijk_records = []
    attempts = 0
    max_attempts = num_pairs * 20

    while len(pairs) < num_pairs and attempts < max_attempts:
        attempts += 1
        s, t = rng.randrange(g.n), rng.randrange(g.n)
        if s == t:
            continue
        t0 = time.perf_counter()
        res = dijkstra(g, s, t, return_path=True)
        ms = (time.perf_counter() - t0) * 1e3
        if math.isinf(res.distance):
            continue
        pairs.append((s, t))
        dijk_records.append({
            "ok": True,
            "distance": res.distance,
            "settled": res.settled,
            "heap_ops": res.heap_ops,
            "ms": ms,
        })
    return pairs, dijk_records


def assign_trip_buckets(distances: list[float]) -> list[str]:
    if not distances:
        return []
    q1 = percentile(distances, 33.33)
    q2 = percentile(distances, 66.67)
    buckets = []
    for d in distances:
        if d <= q1:
            buckets.append("short")
        elif d <= q2:
            buckets.append("medium")
        else:
            buckets.append("long")
    return buckets


def benchmark_graph(
    g: Graph,
    num_pairs: int,
    seed: int,
    return_path: bool,
    run_alt_ablation: bool,
    ablation_pairs: int,
) -> tuple[list[dict], list[dict]]:
    print(f"\n=== {g.name} (n={g.n:,}, target_pairs={num_pairs}) ===")
    pairs, sample_records = sample_connected_pairs(g, num_pairs, seed)
    ref_dists = [r["distance"] for r in sample_records]
    # Re-time Dijkstra under exactly the same conditions as the other algorithms
    # (the sampling pass also absorbs warm-up effects).
    dijk_records = run_single_alg(g, pairs, dijkstra, ref_dists, return_path)
    buckets = assign_trip_buckets(ref_dists)

    has_coords = bool(getattr(g, "coords", None)) and any(c is not None for c in g.coords)

    # Preprocessing
    t0 = time.perf_counter()
    rev_adj = build_reverse_adjacency(g)
    prep_bidir = (time.perf_counter() - t0) * 1e3

    if has_coords:
        t0 = time.perf_counter()
        vmax = compute_max_speed(g)
        prep_astar = (time.perf_counter() - t0) * 1e3
    else:
        vmax = 1.0
        prep_astar = 0.0

    t0 = time.perf_counter()
    alt_idx_8 = build_alt_index(g, num_landmarks=8, selection="farthest", seed=seed)
    prep_alt8 = (time.perf_counter() - t0) * 1e3

    print(
        f"  Preprocessing: Bidir={prep_bidir:.1f} ms | "
        f"A*={'skipped (no coords)' if not has_coords else f'{prep_astar:.1f} ms (vmax={vmax:.2f})'} | "
        f"ALT(k=8)={prep_alt8:.1f} ms ({alt_idx_8.memory_mb:.2f} MB)"
    )

    alg_runs: list[tuple[str, list[dict], float, float]] = [
        ("Dijkstra", dijk_records, 0.0, 0.0),
        (
            "Bidirectional",
            run_single_alg(g, pairs, lambda gr, s, t, return_path=False: bidirectional_dijkstra(gr, s, t, return_path=return_path, reverse_adj=rev_adj), ref_dists, return_path),
            prep_bidir,
            0.0,
        ),
    ]

    if has_coords:
        alg_runs.append((
            "A*",
            run_single_alg(g, pairs, lambda gr, s, t, return_path=False: astar(gr, s, t, return_path=return_path, max_speed=vmax), ref_dists, return_path),
            prep_astar,
            0.0,
        ))

    alg_runs.append((
        "ALT (k=8)",
        run_single_alg(g, pairs, lambda gr, s, t, return_path=False: alt_search(gr, s, t, index=alt_idx_8, return_path=return_path), ref_dists, return_path),
        prep_alt8,
        alt_idx_8.memory_mb,
    ))

    main_rows: list[dict] = []
    # Overall + short / medium / long breakdown
    for bucket in ("all", "short", "medium", "long"):
        idxs = list(range(len(pairs))) if bucket == "all" else [i for i, b in enumerate(buckets) if b == bucket]
        if not idxs:
            continue
        dijk_sub = [dijk_records[i] for i in idxs]
        dijk_mean = statistics.mean(r["ms"] for r in dijk_sub)
        dijk_median = statistics.median(r["ms"] for r in dijk_sub)

        for alg_name, recs, prep_ms, mem_mb in alg_runs:
            sub_recs = [recs[i] for i in idxs]
            row = summarize_metrics(g.name, g.n, alg_name, bucket, sub_recs, prep_ms, mem_mb, dijk_mean, dijk_median)
            main_rows.append(row)
            if bucket == "all":
                print(
                    f"  [{row['status']}] {alg_name:<14} | settled={row['avg_settled']:>9,.1f} | "
                    f"heap={row['avg_heap_ops']:>9,.1f} | mean={row['mean_ms']:>6.2f} ms "
                    f"(med={row['median_ms']:>5.2f}, p95={row['p95_ms']:>6.2f}) | {row['speedup_vs_dijkstra']:.2f}x mean, "
                    f"{row['speedup_median']:.2f}x median"
                )

    ablation_rows: list[dict] = []
    if run_alt_ablation:
        sub_pairs = pairs[:ablation_pairs]
        sub_refs = ref_dists[:ablation_pairs]
        dijk_ab_mean = statistics.mean(r["ms"] for r in dijk_records[:ablation_pairs])
        print(f"  Running ALT landmark ablation on {len(sub_pairs)} pairs (k=4,8,16,32; farthest vs random)...")

        for k in (4, 8, 16, 32):
            # Farthest-point selection
            t0 = time.perf_counter()
            idx_f = build_alt_index(g, num_landmarks=k, selection="farthest", seed=seed)
            p_ms = (time.perf_counter() - t0) * 1e3
            recs = run_single_alg(g, sub_pairs, lambda gr, s, t, return_path=False: alt_search(gr, s, t, index=idx_f, return_path=False), sub_refs, False)
            ablation_rows.append({
                "graph": g.name,
                "nodes": g.n,
                "k": k,
                "selection": "farthest",
                "seed": seed,
                "prep_ms": round(p_ms, 2),
                "memory_mb": round(idx_f.memory_mb, 3),
                "avg_settled": round(statistics.mean(r["settled"] for r in recs), 2),
                "avg_heap_ops": round(statistics.mean(r["heap_ops"] for r in recs), 2),
                "mean_ms": round(statistics.mean(r["ms"] for r in recs), 4),
                "speedup_vs_dijkstra": round(dijk_ab_mean / statistics.mean(r["ms"] for r in recs), 3),
            })

            # Random selection across 3 seeds
            for r_seed in (11, 22, 33):
                t0 = time.perf_counter()
                idx_r = build_alt_index(g, num_landmarks=k, selection="random", seed=r_seed)
                p_ms = (time.perf_counter() - t0) * 1e3
                recs = run_single_alg(g, sub_pairs, lambda gr, s, t, return_path=False: alt_search(gr, s, t, index=idx_r, return_path=False), sub_refs, False)
                ablation_rows.append({
                    "graph": g.name,
                    "nodes": g.n,
                    "k": k,
                    "selection": "random",
                    "seed": r_seed,
                    "prep_ms": round(p_ms, 2),
                    "memory_mb": round(idx_r.memory_mb, 3),
                    "avg_settled": round(statistics.mean(r["settled"] for r in recs), 2),
                    "avg_heap_ops": round(statistics.mean(r["heap_ops"] for r in recs), 2),
                    "mean_ms": round(statistics.mean(r["ms"] for r in recs), 4),
                    "speedup_vs_dijkstra": round(dijk_ab_mean / statistics.mean(r["ms"] for r in recs), 3),
                })

    return main_rows, ablation_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", required=True, help="Cached graph names in data/processed/")
    ap.add_argument("--pairs", type=int, default=1000, help="Number of query pairs per graph (proposal: 1000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--return-path", action="store_true", help="Also reconstruct and verify full paths")
    ap.add_argument("--alt-ablation", action="store_true", help="Run k=4,8,16,32 farthest vs random sweep")
    ap.add_argument("--ablation-pairs", type=int, default=200, help="Pairs used per setting in ALT ablation")
    ap.add_argument("--csv", default="benchmark_results.csv", help="Output CSV path for main results")
    ap.add_argument("--ablation-csv", default="alt_ablation_results.csv", help="Output CSV path for ALT sweep")
    args = ap.parse_args()

    all_main: list[dict] = []
    all_ablation: list[dict] = []

    for name in args.graphs:
        pkl_path = loaders.PROCESSED / f"{name}.pkl"
        if not pkl_path.exists():
            print(f"[SKIP] {pkl_path} not found. Run step1_load_graphs.py first.")
            continue
        g = Graph.load(pkl_path)
        m_rows, a_rows = benchmark_graph(
            g,
            num_pairs=args.pairs,
            seed=args.seed,
            return_path=args.return_path,
            run_alt_ablation=args.alt_ablation,
            ablation_pairs=args.ablation_pairs,
        )
        all_main.extend(m_rows)
        all_ablation.extend(a_rows)

    write_csv(Path(args.csv), all_main)
    print(f"\nSaved main benchmark results to {args.csv}")
    if all_ablation:
        write_csv(Path(args.ablation_csv), all_ablation)
        print(f"Saved ALT landmark ablation results to {args.ablation_csv}")


if __name__ == "__main__":
    main()
