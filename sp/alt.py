from __future__ import annotations
import heapq
import random
import sys
from dataclasses import dataclass
from .dijkstra import INF, SearchResult, dijkstra_all


@dataclass
class ALTIndex:
    """Precomputed landmark distance tables for the ALT algorithm."""
    landmarks: list[int]
    from_landmark: list[list[float]]  # dist(L, v) for each landmark L
    to_landmark: list[list[float]]    # dist(v, L) for each landmark L
    selection: str = "farthest"

    @property
    def memory_bytes(self) -> int:
        """Approximate memory footprint in bytes of the landmark distance tables."""
        total = sys.getsizeof(self.landmarks) + sys.getsizeof(self.from_landmark) + sys.getsizeof(self.to_landmark)
        for row in self.from_landmark:
            total += sys.getsizeof(row) + len(row) * 24
        for row in self.to_landmark:
            total += sys.getsizeof(row) + len(row) * 24
        return total

    @property
    def memory_mb(self) -> float:
        return self.memory_bytes / (1024.0 * 1024.0)


def _build_reverse_graph(graph):
    class _RevGraph:
        def __init__(self, n, adj):
            self.n = n
            self.adj = adj

    rev_adj = [[] for _ in range(graph.n)]
    for u, neighbors in enumerate(graph.adj):
        for v, w in neighbors:
            rev_adj[v].append((u, w))
    return _RevGraph(graph.n, rev_adj)


def build_alt_index(
    graph,
    num_landmarks: int = 8,
    selection: str = "farthest",
    seed: int = 42,
) -> ALTIndex:
    """
    Select landmarks via 'farthest' (farthest-point sampling) or 'random' sampling,
    and precompute forward/backward shortest-path distances using dijkstra_all.
    """
    if selection not in ("farthest", "random"):
        raise ValueError(f"Unsupported landmark selection method: {selection!r}. Use 'farthest' or 'random'.")

    n = graph.n
    if n == 0 or num_landmarks <= 0:
        return ALTIndex([], [], [], selection=selection)

    rev_graph = _build_reverse_graph(graph)
    rng = random.Random(seed)
    k = min(num_landmarks, n)

    landmarks: list[int] = []
    from_landmark: list[list[float]] = []
    to_landmark: list[list[float]] = []

    if selection == "random":
        chosen = rng.sample(range(n), k)
        for lm in chosen:
            landmarks.append(lm)
            d_from_map = dijkstra_all(graph, lm)
            d_to_map = dijkstra_all(rev_graph, lm)
            from_landmark.append([d_from_map.get(v, INF) for v in range(n)])
            to_landmark.append([d_to_map.get(v, INF) for v in range(n)])
        return ALTIndex(landmarks, from_landmark, to_landmark, selection=selection)

    # Farthest-point sampling
    min_dist_to_landmarks = [INF] * n
    next_lm = rng.randrange(n)

    for _ in range(k):
        landmarks.append(next_lm)

        d_from_map = dijkstra_all(graph, next_lm)
        d_to_map = dijkstra_all(rev_graph, next_lm)

        d_from = [d_from_map.get(v, INF) for v in range(n)]
        d_to = [d_to_map.get(v, INF) for v in range(n)]

        from_landmark.append(d_from)
        to_landmark.append(d_to)

        best_node = None
        best_score = -1.0
        for v in range(n):
            if v in landmarks:
                continue
            d_combined = min(d_from[v], d_to[v])
            if d_combined < min_dist_to_landmarks[v]:
                min_dist_to_landmarks[v] = d_combined
            if min_dist_to_landmarks[v] < INF and min_dist_to_landmarks[v] > best_score:
                best_score = min_dist_to_landmarks[v]
                best_node = v

        if best_node is None:
            remaining = [v for v in range(n) if v not in landmarks]
            if not remaining:
                break
            next_lm = rng.choice(remaining)
        else:
            next_lm = best_node

    return ALTIndex(landmarks, from_landmark, to_landmark, selection=selection)


def alt_search(
    graph,
    source: int,
    target: int,
    index: ALTIndex | None = None,
    return_path: bool = False,
    num_landmarks: int = 8,
    selection: str = "farthest",
    seed: int = 42,
) -> SearchResult:
    """
    Exact ALT (A*, Landmarks, and Triangle Inequality) shortest-path search.
    Pass a prebuilt `ALTIndex` for fast repeated queries on the same graph.
    """
    if source == target:
        return SearchResult(
            distance=0.0,
            path=[source] if return_path else None,
            settled=1,
            heap_pushes=1,
            heap_pops=1,
        )

    if index is None:
        index = build_alt_index(graph, num_landmarks=num_landmarks, selection=selection, seed=seed)

    from_lm = index.from_landmark
    to_lm = index.to_landmark
    num_lm = len(index.landmarks)

    def heuristic(u: int) -> float:
        best = 0.0
        for i in range(num_lm):
            d_lt = from_lm[i][target]
            d_lu = from_lm[i][u]
            if d_lt < INF and d_lu < INF:
                diff1 = d_lt - d_lu
                if diff1 > best:
                    best = diff1

            d_ul = to_lm[i][u]
            d_tl = to_lm[i][target]
            if d_ul < INF and d_tl < INF:
                diff2 = d_ul - d_tl
                if diff2 > best:
                    best = diff2
        return best

    adj = graph.adj
    g_score = {source: 0.0}
    parent = {source: -1} if return_path else None

    heap = [(heuristic(source), 0.0, source)]
    pushes, pops, settled = 1, 0, 0

    while heap:
        f, g, u = heapq.heappop(heap)
        pops += 1
        if g > g_score[u]:
            continue
        settled += 1
        if u == target:
            path = None
            if return_path:
                path, x = [], target
                while x != -1:
                    path.append(x)
                    x = parent[x]
                path.reverse()
            return SearchResult(g, path, settled, pushes, pops)

        for v, w in adj[u]:
            ng = g + w
            if ng < g_score.get(v, INF):
                g_score[v] = ng
                if parent is not None:
                    parent[v] = u
                heapq.heappush(heap, (ng + heuristic(v), ng, v))
                pushes += 1

    return SearchResult(INF, None, settled, pushes, pops)
