from __future__ import annotations
import heapq
import math
from .dijkstra import INF, SearchResult

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two (lat, lon) degree coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda * 0.5) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _detect_coord_metric(coords):
    """Return a straight-line distance function appropriate for the coordinate scale.

    Coordinates are stored as (x, y) = (lon, lat) by the loaders.
    """
    valid = [c for c in coords if c is not None]
    if not valid:
        return None
    # Geographic degrees (lon, lat) have all coordinates within [-180, 180] x [-90, 90]
    if all(-180.0 <= c[0] <= 180.0 and -90.0 <= c[1] <= 90.0 for c in valid):
        return lambda a, b: haversine_m(a[1], a[0], b[1], b[0])
    return lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])


def compute_max_speed(graph) -> float:
    """
    Compute the maximum effective speed (straight_line_dist / edge_weight) across all edges.
    Dividing straight-line distance by max_speed guarantees an admissible, consistent
    heuristic on both distance graphs (max_speed ~ 1.0) and travel-time graphs.
    """
    coords = getattr(graph, "coords", None)
    if not coords:
        return 1.0
    dist_fn = _detect_coord_metric(coords)
    if dist_fn is None:
        return 1.0

    max_speed = 0.0
    for u, neighbors in enumerate(graph.adj):
        cu = coords[u]
        if cu is None:
            continue
        for v, w in neighbors:
            cv = coords[v]
            if cv is None or w <= 0.0:
                continue
            speed = dist_fn(cu, cv) / w
            if speed > max_speed:
                max_speed = speed

    return max_speed if max_speed > 0.0 else 1.0


def astar(
    graph,
    source: int,
    target: int,
    return_path: bool = False,
    max_speed: float | None = None,
) -> SearchResult:
    """
    Exact A* shortest path using straight-line distance heuristic.
    Falls back to h(v) = 0 (Dijkstra) if the graph has no node coordinates.
    """
    if source == target:
        return SearchResult(
            distance=0.0,
            path=[source] if return_path else None,
            settled=1,
            heap_pushes=1,
            heap_pops=1,
        )

    coords = getattr(graph, "coords", None)
    dist_fn = _detect_coord_metric(coords) if coords else None

    if dist_fn is not None and coords[target] is not None:
        scale = 1.0 / (max_speed if max_speed is not None else compute_max_speed(graph))
        t_coord = coords[target]

        def heuristic(u: int) -> float:
            cu = coords[u]
            return dist_fn(cu, t_coord) * scale if cu is not None else 0.0
    else:
        def heuristic(u: int) -> float:
            return 0.0

    adj = graph.adj
    g_score = {source: 0.0}
    parent = {source: -1} if return_path else None

    h0 = heuristic(source)
    heap = [(h0, 0.0, source)]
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
