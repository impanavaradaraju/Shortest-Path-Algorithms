import math
import random
from sp.alt import alt_search, build_alt_index
from sp.dijkstra import INF, dijkstra


class DummyGraph:
    def __init__(self, n, edges):
        self.n = n
        self.adj = [[] for _ in range(n)]
        for u, v, w in edges:
            self.adj[u].append((v, w))


def test_alt_trivial_same_node():
    g = DummyGraph(3, [(0, 1, 4.0), (1, 2, 6.0)])
    idx = build_alt_index(g, num_landmarks=2)
    res = alt_search(g, 2, 2, index=idx, return_path=True)
    assert res.distance == 0.0
    assert res.path == [2]


def test_alt_unreachable():
    g = DummyGraph(4, [(0, 1, 3.0), (2, 3, 5.0)])
    idx = build_alt_index(g, num_landmarks=2)
    res = alt_search(g, 0, 3, index=idx, return_path=True)
    assert res.distance == INF
    assert res.path is None


def test_alt_directed_asymmetric_graph():
    # Directed cycle with asymmetric edge weights
    edges = [
        (0, 1, 2.0),
        (1, 2, 3.0),
        (2, 3, 4.0),
        (3, 0, 20.0),
        (0, 2, 10.0),
    ]
    g = DummyGraph(4, edges)
    idx = build_alt_index(g, num_landmarks=2)

    for s in range(4):
        for t in range(4):
            ref = dijkstra(g, s, t, return_path=True)
            res = alt_search(g, s, t, index=idx, return_path=True)
            assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
            if res.path is not None:
                plen = sum(dict(g.adj[a])[b] for a, b in zip(res.path, res.path[1:]))
                assert math.isclose(plen, ref.distance, rel_tol=1e-9)


def test_alt_auto_builds_index_if_none():
    g = DummyGraph(5, [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 3.0), (3, 4, 4.0)])
    res = alt_search(g, 0, 4, return_path=True)
    assert res.distance == 10.0
    assert res.path == [0, 1, 2, 3, 4]


def test_alt_random_directed_graphs():
    rng = random.Random(99)
    n = 40
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.12:
                edges.append((u, v, rng.uniform(1.0, 50.0)))

    g = DummyGraph(n, edges)
    idx = build_alt_index(g, num_landmarks=6, seed=7)

    for _ in range(30):
        s, t = rng.randrange(n), rng.randrange(n)
        ref = dijkstra(g, s, t, return_path=True)
        res = alt_search(g, s, t, index=idx, return_path=True)
        assert math.isclose(res.distance, ref.distance, rel_tol=1e-9)
        assert res.settled <= ref.settled
