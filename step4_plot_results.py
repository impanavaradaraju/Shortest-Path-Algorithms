from __future__ import annotations
import argparse
import csv
import heapq
import random
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sp import loaders
from sp.alt import build_alt_index
from sp.astar import compute_max_speed, haversine_m
from sp.bidirectional import build_reverse_adjacency
from sp.dijkstra import INF
from sp.graph import Graph

COLORS = {
    "Dijkstra": "#4C78A8",
    "Bidirectional": "#F58518",
    "A*": "#54A24B",
    "ALT (k=8)": "#E45756",
}
PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _grid(n: int, w: float, h: float, max_cols: int = 3):
    """Lay out n subplots in rows of at most max_cols; hide unused axes; return a flat list."""
    cols = min(n, max_cols)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False)
    flat = list(axes.flatten())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat


def plot_overall_bars(rows: list[dict], metric: str, ylabel: str, title: str, out_path: Path, show_speedup: bool = False, log: bool = True) -> None:
    sub = [r for r in rows if r.get("trip_length", "all") == "all"]
    if not sub:
        return

    graphs = list(dict.fromkeys(r["graph"] for r in sub))
    algs = list(dict.fromkeys(r["algorithm"] for r in sub))
    lookup = {(r["graph"], r["algorithm"]): r for r in sub}

    x = np.arange(len(graphs))
    width = 0.8 / max(len(algs), 1)

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for i, alg in enumerate(algs):
        vals = [float(lookup[(g, alg)][metric]) if (g, alg) in lookup else 0.0 for g in graphs]
        offset = (i - (len(algs) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=alg, color=COLORS.get(alg, PALETTE[i % len(PALETTE)]))

        for j, bar in enumerate(bars):
            h = bar.get_height()
            if h == 0.0 and (graphs[j], alg) not in lookup:
                continue
            if show_speedup and (graphs[j], alg) in lookup:
                sp = float(lookup[(graphs[j], alg)]["speedup_median"])
                txt = f"{h:.1f}\n({sp:.2f}x)"
            else:
                txt = f"{h:,.0f}" if h >= 100 else f"{h:.1f}"
            ax.annotate(txt, xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    labels = [f"{g}\n(n={int(next(r['nodes'] for r in sub if r['graph'] == g)):,})" for g in graphs]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=True)
    if log:
        ax.set_yscale("log")
        ax.margins(y=0.25)
    else:
        ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_trip_length_breakdown(rows: list[dict], out_path: Path) -> None:
    sub = [r for r in rows if r.get("trip_length") in ("short", "medium", "long")]
    if not sub:
        return

    graphs = list(dict.fromkeys(r["graph"] for r in sub))
    algs = list(dict.fromkeys(r["algorithm"] for r in sub))
    buckets = ["short", "medium", "long"]

    fig, axes = _grid(len(graphs), 5.8, 4.6)
    x = np.arange(len(buckets))
    width = 0.8 / max(len(algs), 1)

    for g_idx, g in enumerate(graphs):
        ax = axes[g_idx]
        g_rows = [r for r in sub if r["graph"] == g]
        lookup = {(r["trip_length"], r["algorithm"]): float(r["avg_settled"]) for r in g_rows}

        for i, alg in enumerate(algs):
            vals = [lookup.get((b, alg), 0.0) for b in buckets]
            offset = (i - (len(algs) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width * 0.9, label=alg, color=COLORS.get(alg, PALETTE[i % len(PALETTE)]))

        ax.set_xticks(x)
        ax.set_xticklabels(["Short (Bottom 33%)", "Medium (Middle 33%)", "Long (Top 33%)"])
        ax.set_title(f"{g}: Settled Nodes by Trip Length", fontweight="bold")
        ax.set_ylabel("Average Settled Nodes")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_amortization(rows: list[dict], out_path: Path, max_queries: int = 250) -> None:
    sub = [r for r in rows if r.get("trip_length", "all") == "all"]
    if not sub:
        return

    by_graph: dict[str, list[dict]] = defaultdict(list)
    for r in sub:
        by_graph[r["graph"]].append(r)

    graphs = list(by_graph.keys())
    fig, axes = _grid(len(graphs), 6.0, 4.6)
    q = np.arange(0, max_queries + 1)

    for idx, g in enumerate(graphs):
        ax = axes[idx]
        g_rows = by_graph[g]
        dijk = next((r for r in g_rows if r["algorithm"] == "Dijkstra"), None)

        for i, r in enumerate(g_rows):
            prep = float(r["prep_ms"])
            ms_q = float(r["median_ms"])
            total_s = (prep + q * ms_q) / 1000.0
            alg = r["algorithm"]
            ax.plot(q, total_s, linewidth=2.2, label=alg, color=COLORS.get(alg, PALETTE[i % len(PALETTE)]))

            if dijk is not None and alg != "Dijkstra":
                diff_ms = float(dijk["median_ms"]) - ms_q
                if diff_ms > 0 and prep > 0:
                    be_q = prep / diff_ms
                    if 0 < be_q <= max_queries:
                        be_s = (prep + be_q * ms_q) / 1000.0
                        ax.scatter([be_q], [be_s], color=COLORS.get(alg, PALETTE[i % len(PALETTE)]), zorder=5, s=45)
                        ax.annotate(f"Break-even: ~{be_q:.0f} queries", xy=(be_q, be_s),
                                    xytext=(8, -14 - 13 * i), textcoords="offset points", fontsize=8.5, fontweight="bold")

        ax.set_title(f"{g} (n={int(g_rows[0]['nodes']):,})", fontweight="bold")
        ax.set_xlabel("Number of Queries")
        ax.set_ylabel("Cumulative Time: Prep + Queries (s, median query)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True)

    fig.suptitle("Preprocessing Amortization & Break-Even vs. Dijkstra (median query times)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_alt_ablation(ab_rows: list[dict], out_path: Path) -> None:
    if not ab_rows:
        return
    graphs = list(dict.fromkeys(r["graph"] for r in ab_rows))
    ks = [4, 8, 16, 32]

    fig, axes = plt.subplots(2, len(graphs), figsize=(6.0 * len(graphs), 8.2), squeeze=False)
    for g_idx, g in enumerate(graphs):
        g_rows = [r for r in ab_rows if r["graph"] == g]

        f_settled = [next((float(r["avg_settled"]) for r in g_rows if int(r["k"]) == k and r["selection"] == "farthest"), np.nan) for k in ks]
        f_prep = [next((float(r["prep_ms"]) for r in g_rows if int(r["k"]) == k and r["selection"] == "farthest"), np.nan) for k in ks]

        r_settled_mean, r_settled_std = [], []
        r_prep_mean = []
        for k in ks:
            r_sub = [r for r in g_rows if int(r["k"]) == k and r["selection"] == "random"]
            if r_sub:
                r_settled_mean.append(np.mean([float(r["avg_settled"]) for r in r_sub]))
                r_settled_std.append(np.std([float(r["avg_settled"]) for r in r_sub]))
                r_prep_mean.append(np.mean([float(r["prep_ms"]) for r in r_sub]))
            else:
                r_settled_mean.append(np.nan)
                r_settled_std.append(0.0)
                r_prep_mean.append(np.nan)

        ax1 = axes[0][g_idx]
        ax1.plot(ks, f_settled, marker="o", linewidth=2.2, color="#E45756", label="Farthest-Point Selection")
        ax1.errorbar(ks, r_settled_mean, yerr=r_settled_std, marker="s", linestyle="--", linewidth=2.0,
                     capsize=4, color="#4C78A8", label="Random Selection (mean ± std)")
        ax1.set_xticks(ks)
        ax1.set_xlabel("Number of Landmarks (k)")
        ax1.set_ylabel("Average Settled Nodes")
        ax1.set_title(f"{g}: Search Space vs. Landmark Count (k)", fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(frameon=True)

        ax2 = axes[1][g_idx]
        ax2.plot(ks, f_prep, marker="o", linewidth=2.2, color="#54A24B", label="Farthest-Point Prep (ms)")
        ax2.plot(ks, r_prep_mean, marker="s", linestyle="--", linewidth=2.0, color="#F58518", label="Random Prep (ms)")
        ax2.set_xticks(ks)
        ax2.set_xlabel("Number of Landmarks (k)")
        ax2.set_ylabel("Preprocessing Time (ms)")
        ax2.set_title(f"{g}: Preprocessing Cost vs. Landmark Count (k)", fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _trace_search_nodes(g: Graph, s: int, t: int):
    """Run all 4 algorithms on a single (s, t) pair and record the exact sets of settled nodes."""
    # 1. Dijkstra
    dist = {s: 0.0}
    parent = {s: -1}
    heap = [(0.0, s)]
    settled_dijk = []
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        settled_dijk.append(u)
        if u == t:
            break
        for v, w in g.adj[u]:
            nd = d + w
            if nd < dist.get(v, INF):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    path = []
    cur = t
    while cur != -1 and cur in parent:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    # 2. Bidirectional
    rev_adj = build_reverse_adjacency(g)
    dist_f, dist_b = {s: 0.0}, {t: 0.0}
    heap_f, heap_b = [(0.0, s)], [(0.0, t)]
    best = INF
    settled_bidir = []
    while heap_f and heap_b:
        while heap_f and heap_f[0][0] != dist_f.get(heap_f[0][1], INF):
            heapq.heappop(heap_f)
        while heap_b and heap_b[0][0] != dist_b.get(heap_b[0][1], INF):
            heapq.heappop(heap_b)
        if not heap_f or not heap_b or best <= heap_f[0][0] + heap_b[0][0]:
            break
        if heap_f[0][0] <= heap_b[0][0]:
            d, u = heapq.heappop(heap_f)
            settled_bidir.append(u)
            if u in dist_b and d + dist_b[u] < best:
                best = d + dist_b[u]
            for v, w in g.adj[u]:
                nd = d + w
                if nd < dist_f.get(v, INF):
                    dist_f[v] = nd
                    heapq.heappush(heap_f, (nd, v))
                    if v in dist_b and nd + dist_b[v] < best:
                        best = nd + dist_b[v]
        else:
            d, u = heapq.heappop(heap_b)
            settled_bidir.append(u)
            if u in dist_f and dist_f[u] + d < best:
                best = dist_f[u] + d
            for v, w in rev_adj[u]:
                nd = d + w
                if nd < dist_b.get(v, INF):
                    dist_b[v] = nd
                    heapq.heappush(heap_b, (nd, v))
                    if v in dist_f and dist_f[v] + nd < best:
                        best = dist_f[v] + nd

    # 3. A*
    vmax = compute_max_speed(g)
    t_lon, t_lat = g.coords[t]
    g_sc = {s: 0.0}
    heap_a = [(haversine_m(g.coords[s][1], g.coords[s][0], t_lat, t_lon) / vmax, 0.0, s)]
    settled_astar = []
    while heap_a:
        f, gv, u = heapq.heappop(heap_a)
        if gv > g_sc[u]:
            continue
        settled_astar.append(u)
        if u == t:
            break
        for v, w in g.adj[u]:
            ng = gv + w
            if ng < g_sc.get(v, INF):
                g_sc[v] = ng
                hv = haversine_m(g.coords[v][1], g.coords[v][0], t_lat, t_lon) / vmax
                heapq.heappush(heap_a, (ng + hv, ng, v))

    # 4. ALT (k=8)
    idx = build_alt_index(g, num_landmarks=8, selection="farthest", seed=42)
    def h_alt(u: int) -> float:
        b = 0.0
        for i in range(len(idx.landmarks)):
            d1 = idx.from_landmark[i][t] - idx.from_landmark[i][u]
            if d1 > b and idx.from_landmark[i][t] < INF and idx.from_landmark[i][u] < INF:
                b = d1
            d2 = idx.to_landmark[i][u] - idx.to_landmark[i][t]
            if d2 > b and idx.to_landmark[i][u] < INF and idx.to_landmark[i][t] < INF:
                b = d2
        return b

    g_alt = {s: 0.0}
    heap_alt = [(h_alt(s), 0.0, s)]
    settled_alt = []
    while heap_alt:
        f, gv, u = heapq.heappop(heap_alt)
        if gv > g_alt[u]:
            continue
        settled_alt.append(u)
        if u == t:
            break
        for v, w in g.adj[u]:
            ng = gv + w
            if ng < g_alt.get(v, INF):
                g_alt[v] = ng
                heapq.heappush(heap_alt, (ng + h_alt(v), ng, v))

    return path, {
        "Dijkstra": settled_dijk,
        "Bidirectional": settled_bidir,
        "A*": settled_astar,
        "ALT (k=8)": settled_alt,
    }


def plot_toronto_search_area(out_path: Path, seed: int = 42) -> None:
    tor_pkl = loaders.PROCESSED / "toronto.pkl"
    if not tor_pkl.exists():
        print("[SKIP] toronto.pkl not found; skipping search-area map.")
        return

    g = Graph.load(tor_pkl)
    if not getattr(g, "coords", None):
        return

    # Pick a long trip across Toronto (west-to-east / south-to-north) for visual clarity
    rng = random.Random(seed)
    best_pair = (0, 1)
    best_span = -1.0
    for _ in range(200):
        u, v = rng.randrange(g.n), rng.randrange(g.n)
        span = haversine_m(g.coords[u][1], g.coords[u][0], g.coords[v][1], g.coords[v][0])
        if span > best_span:
            best_span = span
            best_pair = (u, v)

    s, t = best_pair
    path, settled_map = _trace_search_nodes(g, s, t)

    all_lons = [c[0] for c in g.coords]
    all_lats = [c[1] for c in g.coords]
    path_lons = [g.coords[u][0] for u in path]
    path_lats = [g.coords[u][1] for u in path]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for ax, (alg, nodes) in zip(axes_flat, settled_map.items()):
        ax.scatter(all_lons, all_lats, s=0.4, color="#D8DCE3", alpha=0.6, rasterized=True)
        s_lons = [g.coords[u][0] for u in nodes]
        s_lats = [g.coords[u][1] for u in nodes]
        ax.scatter(s_lons, s_lats, s=2.2, color=COLORS[alg], alpha=0.65, label=f"Settled ({len(nodes):,} nodes)", rasterized=True)
        if path:
            ax.plot(path_lons, path_lats, color="#111111", linewidth=1.8, label="Shortest Path")
        ax.scatter([g.coords[s][0]], [g.coords[s][1]], color="#00AA00", s=55, zorder=6, edgecolors="black", label="Start")
        ax.scatter([g.coords[t][0]], [g.coords[t][1]], color="#FF0000", s=55, zorder=6, edgecolors="black", label="Destination")
        ax.set_title(f"{alg} — {len(nodes):,} Settled Nodes", fontweight="bold")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        ax.set_aspect(1.0 / np.cos(np.radians(43.65)))
        ax.grid(True, linestyle=":", alpha=0.35)

    fig.suptitle("Toronto Road Network: Search-Space Footprint by Algorithm", fontweight="bold", fontsize=13, y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmark_results.csv")
    ap.add_argument("--ablation-csv", default="alt_ablation_results.csv")
    ap.add_argument("--out-dir", default="plots")
    ap.add_argument("--max-queries", type=int, default=250)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_csv(Path(args.csv))
    ab_rows = load_csv(Path(args.ablation_csv))

    if rows:
        plot_overall_bars(rows, "avg_settled", "Average Settled Nodes (log scale)",
                          "Search Space Comparison: Average Settled Nodes per Query",
                          out_dir / "settled_nodes.png")
        plot_overall_bars(rows, "median_ms", "Median Query Latency (ms / query, log scale)",
                          "Runtime Comparison: Median Query Latency & Median Speedup vs. Dijkstra",
                          out_dir / "query_latency.png", show_speedup=True)
        plot_overall_bars(rows, "avg_heap_ops", "Average Heap Operations (Pushes + Pops, log scale)",
                          "Priority Queue Overhead: Total Heap Operations per Query",
                          out_dir / "heap_operations.png")
        plot_trip_length_breakdown(rows, out_dir / "trip_length_settled.png")
        plot_amortization(rows, out_dir / "amortization_breakeven.png", max_queries=args.max_queries)

    if ab_rows:
        plot_alt_ablation(ab_rows, out_dir / "alt_landmark_ablation.png")

    plot_toronto_search_area(out_dir / "toronto_search_area.png")
    print(f"Saved plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
