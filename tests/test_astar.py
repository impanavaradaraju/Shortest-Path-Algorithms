import math
import random
from sp.astar import astar, compute_max_speed, haversine_m
from sp.dijkstra import INF, dijkstra


class DummyGraph:
    def __init__(self, n, edges, coords=None):
        self.n = n
        self.adj = [[] for _ in range(n)]
        self.coords = coords
        for u, v, w in edges:
            self.adj[u].append((v, w))


def test_astar_trivial_same_node():
    g = DummyGraph(3, [(0, 1, 5.0)], coords=[(0.0, 0.0), (0.0, 0.01), (0.0, 0.02)])
    res = astar(g, 1, 1, return_path=True)
    assert res.distance == 0.0
    assert res.path == [1]


def test_astar_unreachable():
    g = DummyGraph(
        4,
        [(0, 1, 10.0), (2, 3, 10.0)],
        coords=[(0.0, 0.0), (0.0, 0.001), (1.0, 1.0), (1.0, 1.001)],
    )
    res = astar(g, 0, 3, return_path=True)
    assert res.distance == INF
    assert res.path is None


def test_astar_geographic_distance_weights():
    coords = [  # (lon, lat), matching the loaders
        (-79.3800, 43.6500),
        (-79.3800, 43.6550),
        (-79.3700, 43.6500),
        (-79.3700, 43.6550),
    ]

    def hv(a, b):
        return haversine_m(a[1], a[0], b[1], b[0])

    edges = [
        (0, 1, hv(coords[0], coords[1])),
        (1, 3, hv(coords[1], coords[3])),
        (0, 2, hv(coords[0], coords[2]) * 1.5),
        (2, 3, hv(coords[2], coords[3]) * 1.5),
    ]
    g = DummyGraph(4, edges, coords=coords)
    ref = dijkstra(g, 0, 3, return_path=True)
    res = astar(g, 0, 3, return_path=True)

    assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
    assert res.path == ref.path
    assert res.settled <= ref.settled


def test_astar_travel_time_weights_with_max_speed():
    coords = [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (100.0, 80.0)]
    # Edge weights are travel times (seconds) with varying speeds
    edges = [
        (0, 1, 5.0),   # speed = 20 m/s
        (1, 2, 4.0),   # speed = 25 m/s (max speed)
        (0, 3, 6.0),
        (3, 2, 6.0),
    ]
    g = DummyGraph(4, edges, coords=coords)
    vmax = compute_max_speed(g)
    assert math.isclose(vmax, 25.0, rel_tol=1e-9)

    ref = dijkstra(g, 0, 2, return_path=True)
    res = astar(g, 0, 2, return_path=True, max_speed=vmax)
    assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
    assert res.path == ref.path


def test_astar_without_coords_fallback():
    g = DummyGraph(4, [(0, 1, 2.0), (1, 2, 3.0), (0, 2, 10.0)], coords=None)
    ref = dijkstra(g, 0, 2, return_path=True)
    res = astar(g, 0, 2, return_path=True)
    assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
    assert res.path == ref.path


def test_astar_random_planar_graphs():
    rng = random.Random(123)
    n = 30
    coords = [(rng.uniform(0, 1000), rng.uniform(0, 1000)) for _ in range(n)]
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.15:
                dist = math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])
                edges.append((u, v, dist * rng.uniform(1.0, 1.4)))

    g = DummyGraph(n, edges, coords=coords)
    vmax = compute_max_speed(g)
    for _ in range(25):
        s, t = rng.randrange(n), rng.randrange(n)
        ref = dijkstra(g, s, t)
        res = astar(g, s, t, max_speed=vmax)
        assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
