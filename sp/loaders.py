from __future__ import annotations
import gzip
import random
import urllib.request
from pathlib import Path
from .graph import Graph, build_graph

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

GTA_PLACES = [
    "Toronto, Ontario, Canada", "Mississauga, Ontario, Canada", "Brampton, Ontario, Canada",
    "Markham, Ontario, Canada", "Vaughan, Ontario, Canada", "Richmond Hill, Ontario, Canada",
    "Oakville, Ontario, Canada", "Pickering, Ontario, Canada", "Ajax, Ontario, Canada",
]

# Legacy University of Rome (diag/dis) servers are frequently offline (404);
# include active fallbacks (such as Packt/GitHub mirrors) and SSL-safe download handling.
DIMACS_URLS = [
    "https://www.diag.uniroma1.it/challenge9/data/USA-road-{kind}/USA-road-{kind}.{region}.{ext}.gz",
    "http://www.dis.uniroma1.it/challenge9/data/USA-road-{kind}/USA-road-{kind}.{region}.{ext}.gz",
]
DIMACS_UNCOMPRESSED_FALLBACKS = {
    ("NY", "d", "gr"): "https://raw.githubusercontent.com/TrainingByPackt/CPP-Data-Structures-and-Algorithm-Design-Principles/master/Lesson6/Activity14/USA-road-d.NY.gr",
}

SNAP_URL = "https://snap.stanford.edu/data/soc-Slashdot0811.txt.gz"


def _download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
            out.write(resp.read())
    except Exception as e:
        if dest.exists():
            dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download failed ({e}). Download it manually from {url} and save it as {dest}"
        ) from e
    return dest


def _download_dimacs_asset(region: str, kind: str, ext: str) -> Path:
    dest = RAW / f"USA-road-{kind}.{region}.{ext}.gz"
    if dest.exists():
        return dest

    last_err = None
    for template in DIMACS_URLS:
        url = template.format(kind=kind, region=region, ext=ext)
        try:
            return _download(url, dest)
        except Exception as e:
            last_err = e

    # Fallback to uncompressed mirror if available and compress locally to .gz
    raw_url = DIMACS_UNCOMPRESSED_FALLBACKS.get((region.upper(), kind.lower(), ext.lower()))
    if raw_url is not None:
        raw_tmp = RAW / f"USA-road-{kind}.{region}.{ext}"
        try:
            _download(raw_url, raw_tmp)
            with raw_tmp.open("rb") as f_in, gzip.open(dest, "wb") as f_out:
                f_out.write(f_in.read())
            raw_tmp.unlink(missing_ok=True)
            return dest
        except Exception as e:
            last_err = e

    raise RuntimeError(
        f"All DIMACS mirrors failed for USA-road-{kind}.{region}.{ext}.gz ({last_err}). "
        f"Download it manually (e.g., from a 9th DIMACS Challenge mirror) and save it as {dest}"
    )


def load_osmnx(name: str, places) -> Graph:
    import osmnx as ox

    print(f"  querying OpenStreetMap for {places} (this can take a few minutes)")
    G = ox.graph_from_place(places, network_type="drive", simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)
    ids = {osm_id: i for i, osm_id in enumerate(G.nodes)}
    coords = [(G.nodes[o]["x"], G.nodes[o]["y"]) for o in ids]          # (lon, lat)
    edges = [(ids[u], ids[v], float(d["length"])) for u, v, d in G.edges(data=True)]  # metres
    return build_graph(name, len(ids), edges, coords, directed=True)


def parse_dimacs_gr(path: Path):
    n, edges = 0, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("p"):
                n = int(line.split()[2])
            elif line.startswith("a"):
                _, u, v, w = line.split()
                edges.append((int(u) - 1, int(v) - 1, float(w)))
    return n, edges


def parse_dimacs_co(path: Path, n: int):
    coords = [(0.0, 0.0)] * n
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("v"):
                _, i, x, y = line.split()
                coords[int(i) - 1] = (int(x) / 1e6, int(y) / 1e6)       # (lon, lat)
    return coords


def load_dimacs(region: str, kind: str) -> Graph:
    """region: 'NY' or 'FLA'; kind: 'd' (distance) or 't' (travel time)."""
    gr = _download_dimacs_asset(region, kind, "gr")
    n, edges = parse_dimacs_gr(gr)
    try:
        co = _download_dimacs_asset(region, "d", "co")
        coords = parse_dimacs_co(co, n)
    except RuntimeError as e:
        # The .co mirrors are frequently offline; the graph is still usable
        # for Dijkstra / Bidirectional / ALT (A* needs coordinates and is skipped).
        print(f"  WARNING: coordinates unavailable, continuing without them ({e})")
        coords = None
    g = build_graph(f"dimacs-{region.lower()}-{kind}", n, edges, coords, directed=True)
    return g.largest_component()


def load_snap() -> Graph:
    path = _download(SNAP_URL, RAW / "soc-Slashdot0811.txt.gz")
    ids, edges = {}, []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            a, b = line.split()
            for x in (a, b):
                if x not in ids:
                    ids[x] = len(ids)
            edges.append((ids[a], ids[b], 1.0))
    g = build_graph("snap-slashdot", len(ids), edges, None, directed=False)  # treated as undirected, unit weights
    return g.largest_component()


# NOTE: the seed must differ from the benchmark query seed (42); with the same seed the
# benchmark would draw exactly the (u, v) pairs used to create edges, so every query
# pair would be adjacent (distance 1).
def make_random_like(ref: Graph, seed: int = 2026) -> Graph:
    rng = random.Random(seed)
    n, m = ref.n, ref.m // 2
    seen = set()
    while len(seen) < m:
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v:
            seen.add((min(u, v), max(u, v)))
    g = build_graph("random-er", n, [(u, v, 1.0) for u, v in seen], None, directed=False)
    return g.largest_component()
