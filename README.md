# Fast & Exact Shortest Paths: Dijkstra vs Bidirectional vs A\* vs ALT

**DS8001 Course Project (Group 24)**: Maheshwar Dhongadi Rajendra Sha, Impana Varadaraju

Navigation apps must answer "what is the shortest route from A to B?" thousands of times per second. **Dijkstra's algorithm** always finds the correct answer, but it searches outward in every direction and wastes most of its work. This project implements four **exact** shortest-path algorithms from scratch in Python. It then measures how much work each one saves on real road networks (Toronto, Greater Toronto Area, New York) and on two contrasting non-road graphs (a social network and a random graph).

All four algorithms return the *same* shortest path; they differ only in how much of the graph they explore to find it. Every answer is checked against NetworkX, and all 62 benchmark configurations matched.

---

## Research questions

| # | Question | Where it is answered |
|---|---|---|
| **Q1** | How do the four algorithms compare in **settled nodes**, **heap operations** and **query time**? | `settled_nodes.png`, `heap_operations.png`, `query_latency.png`, `toronto_search_area.png` |
| **Q2** | What **preprocessing time** and **memory** does ALT need, and after how many queries does it **pay off** (break-even)? | `amortization_breakeven.png`, `alt_landmark_ablation.png` |
| **Q3** | How do **graph size**, **graph type** (road vs. non-road) and **trip length** (short/medium/long) affect performance? | `trip_length_settled.png`, the results table below |

### Key terms
- **Settled nodes:** how many nodes (intersections) the algorithm had to finalise before it could stop. This is the hardware-independent measure of work; lower is better.
- **Heap operations:** pushes and pops on the priority queue, i.e. the algorithm's bookkeeping work.
- **Query time:** wall-clock milliseconds per query. We report the **median**, because a laptop occasionally produces multi-second outliers (sleep, background tasks) that distort the mean.
- **Speedup:** Dijkstra's median time ÷ the algorithm's median time.
- **Preprocessing:** one-time work done before any query, e.g. ALT computing landmark distances.
- **Break-even:** preprocessing time ÷ time saved per query, i.e. the number of queries after which the setup has paid for itself.

---

## Key results

Settled nodes are averages; times and speedups are **medians**. All numbers come from `benchmark_results.csv`.

| Graph | Nodes | Trips | Algorithm | Avg settled | Median ms | Speedup | Prep | Break-even |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **Toronto** (road) | 27,320 | 1,000 | Dijkstra | 13,494 | 59.6 | 1.00× | — | — |
| | | | Bidirectional | 9,988 | 55.3 | 1.08× | 0.05 s | 13 |
| | | | A\* | 3,284 | 33.3 | 1.79× | 0.25 s | 9 |
| | | | **ALT (k=8)** | **1,220** | **14.1** | **4.23×** | 2.1 s (13 MB) | 45 |
| **GTA** (road) | 71,125 | 1,000 | Dijkstra | 35,239 | 158.5 | 1.00× | — | — |
| | | | Bidirectional | 26,764 | 148.7 | 1.07× | 0.22 s | 23 |
| | | | A\* | 8,642 | 87.7 | 1.81× | 0.54 s | 8 |
| | | | **ALT (k=8)** | **2,732** | **31.4** | **5.05×** | 5.0 s (36 MB) | 40 |
| **New York, DIMACS** (road) | 264,346 | 200 | Dijkstra | 136,366 | 489.6 | 1.00× | — | — |
| | | | Bidirectional | 89,126 | 663.5 | 0.74× | 0.64 s | never |
| | | | **ALT (k=8)** | **10,338** | **130.0** | **3.77×** | 22.4 s (132 MB) | 62 |
| **Slashdot** (social) | 77,360 | 300 | Dijkstra | 38,301 | 664.7 | 1.00× | — | — |
| | | | **Bidirectional** | **69** | **2.1** | **311×** | 0.57 s | 1 |
| | | | ALT (k=8) | 15,521 | 829.7 | 0.80× | 17.2 s | never |
| **Random ER** (synthetic) | 77,360 | 300 | Dijkstra | 36,394 | 212.1 | 1.00× | — | — |
| | | | **Bidirectional** | **132** | **0.8** | **274×** | 0.25 s | 1 |
| | | | ALT (k=8) | 11,223 | 379.4 | 0.56× | 6.5 s | never |

A\* was not run on New York because the DIMACS coordinate files are no longer downloadable (see [Limitations](#limitations)).

### What the results say
- **Q1 (road maps):** ALT explores **11–13× fewer nodes** than Dijkstra and is **3.8–5× faster**. A\* explores about 4× fewer nodes and is about 1.8× faster. Bidirectional saves only a quarter to a third of the nodes, and that barely shows in time (it is even slower on New York).
- **Q2:** ALT's setup (16 full Dijkstra runs for 8 landmarks) costs 2–22 s and 13–132 MB, but on road maps it **pays for itself after 40–62 queries**. Farthest-point landmarks beat random landmarks, and more landmarks give diminishing returns (k = 4 → 32 cuts the search 2.7–4× but costs 8–10× more setup).
- **Q3:**
  - **Size:** ALT's advantage grows with the map (4.2× on Toronto → 5.0× on GTA).
  - **Trip length:** ALT helps most on short and medium trips (4.0–5.0× on Toronto and GTA) and is still 2.6–3.4× faster on long trips.
  - **Type:** this is where the winner flips. On the social and random graphs, **Bidirectional is ~300× faster** and ALT is *slower* than Dijkstra. These graphs have no geography and very short hop distances, so two small searches meet almost immediately, while landmarks give no useful sense of direction.

**Conclusion:** there is no single best algorithm. Use **ALT for road networks** and **Bidirectional Dijkstra for small-world graphs** (social or random networks).

---

## Algorithms

All four algorithms share one `Graph` structure and one binary-heap priority queue (`heapq`, lazy deletion), so the comparison is fair.

| Algorithm | File | Idea | Preprocessing |
|---|---|---|---|
| **Dijkstra** | `sp/dijkstra.py` | Expand the closest unsettled node until the target is settled (early exit). Baseline. | none |
| **Bidirectional Dijkstra** | `sp/bidirectional.py` | Search forward from the source and backward from the target; stop when μ ≤ top_f + top_b (the correct stopping rule). | build the reverse graph |
| **A\*** | `sp/astar.py` | Dijkstra guided by a lower bound h(v): great-circle (haversine) distance to the target ÷ v_max. Dividing by v_max keeps h consistent on any edge weighting, so results stay exact. | one O(m) scan for v_max |
| **ALT** | `sp/alt.py` | A\* with landmark bounds from the triangle inequality: h(v) = max over landmarks L of d(L,t) − d(L,v) and d(v,L) − d(t,L). Landmarks are chosen by farthest-point selection (or randomly, for the ablation). | 2k full Dijkstra runs, O(k·n) memory |

---

## Datasets

| Graph | Type | Source | Weights | Notes |
|---|---|---|---|---|
| `toronto` | Road | OpenStreetMap via OSMnx | length (m) | City of Toronto drive network, largest strongly connected component |
| `gta` | Road | OpenStreetMap via OSMnx | length (m) | Toronto + Mississauga, Brampton, Markham, Vaughan, Richmond Hill, Oakville, Pickering, Ajax |
| `dimacs-ny-d` | Road | [9th DIMACS Challenge](http://www.diag.uniroma1.it/challenge9/) USA-road-d.NY | distance | No coordinates (mirrors return 404), so A\* is skipped |
| `snap` (`snap-slashdot`) | Social | [Stanford SNAP soc-Slashdot0811](https://snap.stanford.edu/data/soc-Slashdot0811.html) | unit | Treated as undirected, largest component |
| `random` (`random-er`) | Synthetic | Erdős–Rényi G(n, M) | unit | Same n and edge count as Slashdot; built with seed 2026 |

Graphs are downloaded once and cached in `data/processed/*.pkl`. The `data/` folder is git-ignored, so `step1_load_graphs.py` rebuilds it.

---

## Experimental setup
- **Query pairs:** source–target pairs are drawn uniformly at random with **seed 42**, discarding unreachable pairs. Every algorithm answers exactly the same pairs.
  - 1,000 pairs on Toronto and GTA, as proposed.
  - 300 on Slashdot and Random, and 200 on New York, because one Dijkstra query there takes about 0.5 s in Python.
- **Trip-length buckets:** pairs are split into **short / medium / long** at the 33rd and 67th percentiles of their true distance. On the unit-weight graphs, ties mean only short and long buckets appear.
- **Correctness:** every distance is compared with NetworkX (`math.isclose`, relative tolerance 1e-9), and with `--return-path` every returned path is re-walked and its length verified.
- **Timing:** Dijkstra is timed in the same pass as the other algorithms. Preprocessing is timed separately and excluded from query times.
- **ALT ablation:** k ∈ {4, 8, 16, 32} landmarks, farthest-point vs. random selection, 200 pairs, on Toronto and GTA.
- **Machine:** Intel i7-1195G7, 16 GB RAM, Windows 11, Python 3.13.7 (networkx 3.7, osmnx 2.2.0, numpy 2.5.5, matplotlib 3.11.2). Single-threaded pure Python.

---

## Setup

Requires **Python 3.11+** (tested on 3.13).

```bash
# 1. Create and activate a virtual environment
# Windows (PowerShell)
py -3 -m venv .venv
.venv\Scripts\activate
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (osmnx, networkx, numpy, matplotlib, pytest)
pip install -r requirements.txt
```

If OSMnx raises an SSL certificate error on Windows, run `pip install pip-system-certs`. In VS Code, select the `.venv` interpreter with `Ctrl+Shift+P → Python: Select Interpreter`.

---

## How to run

Run all commands from the project folder with the virtual environment active.

### 0. Unit tests (23 tests, a few seconds)
```bash
pytest
```

### 1. Download and cache the graphs (`step1_load_graphs.py`)
```bash
python step1_load_graphs.py --graphs toronto gta snap random dimacs-ny-d
```
- `random` is sized from the Slashdot graph, so load `snap` first.
- Cached graphs are skipped on re-runs; add `--force` to rebuild them.
- Toronto and GTA query OpenStreetMap and can take several minutes.

### 2. Validate Dijkstra against NetworkX (`step2_validate_dijkstra.py`)
```bash
python step2_validate_dijkstra.py --graphs toronto gta --pairs 100
```
Example output is in `step2_output.txt`.

### 3. Validate and benchmark all four algorithms (`step3_benchmark.py`)
```bash
python step3_benchmark.py --graphs toronto gta --pairs 1000 --return-path --alt-ablation --ablation-pairs 200 --csv results/bench_road.csv --ablation-csv results/alt_ablation_results.csv
python step3_benchmark.py --graphs snap        --pairs 300 --return-path --csv results/bench_snap.csv
python step3_benchmark.py --graphs random      --pairs 300 --return-path --csv results/bench_random.csv
python step3_benchmark.py --graphs dimacs-ny-d --pairs 200 --return-path --csv results/bench_ny.csv
```
- Each run prints a `[PASS]`/`[FAIL]` line per algorithm with settled nodes, heap operations and timings.
- The full runs are slow in pure Python (tens of minutes per command, longest for New York and the ablation).
- For a quick check, use `--graphs toronto --pairs 100`.

### 4. Merge results (`step5_merge_results.py`)
```bash
python step5_merge_results.py
```
This step:
- combines `results/bench_*.csv` into `benchmark_results.csv`, adding the median-based break-even and the graph type;
- copies the ablation results to `alt_ablation_results.csv`;
- writes the Power BI tables to `powerbi/`.

Files with `_run1_` in their name are superseded runs and are skipped.

### 5. Generate the plots (`step4_plot_results.py`)
```bash
python step4_plot_results.py --csv benchmark_results.csv --ablation-csv alt_ablation_results.csv --out-dir plots
```
This writes 7 PNGs to `plots/`; open them from the VS Code explorer. The Toronto map plot needs `data/processed/toronto.pkl`.

> The merge script is named `step5` and the plot script `step4` for historical reasons: run the merge **before** the plots.

---

## Outputs

### Plots (`plots/`)
| File | What it shows | Answers |
|---|---|---|
| `toronto_search_area.png` | One Toronto trip solved by each algorithm; every dot is an explored intersection. **The one-picture summary of the project.** | Q1 |
| `settled_nodes.png` | Average settled nodes per algorithm and graph (log scale) | Q1, Q3 |
| `heap_operations.png` | Average heap pushes and pops (log scale) | Q1 |
| `query_latency.png` | Median query time and speedup vs. Dijkstra | Q1, Q3 |
| `amortization_breakeven.png` | Cumulative time (prep + queries) vs. number of queries; where the lines cross is the break-even point | Q2 |
| `alt_landmark_ablation.png` | ALT settled nodes and prep time for k = 4, 8, 16, 32, farthest vs. random landmarks | Q2 |
| `trip_length_settled.png` | Settled nodes for short / medium / long trips | Q3 |

### Data files
| File | Contents |
|---|---|
| `benchmark_results.csv` | One row per graph × trip length × algorithm. Columns: `graph`, `nodes`, `trip_length`, `pairs`, `algorithm`, `status` (PASS/FAIL), `prep_ms`, `memory_mb`, `avg_settled`, `avg_heap_ops`, `mean_ms`, `median_ms`, `p95_ms`, `speedup_vs_dijkstra` (mean-based), `speedup_median`, `breakeven_queries` (mean-based), `breakeven_median`, `graph_type` |
| `alt_ablation_results.csv` | ALT landmark sweep: `graph`, `k`, `selection` (farthest/random), `seed`, `prep_ms`, `memory_mb`, `avg_settled`, `avg_heap_ops`, `mean_ms`, `speedup_vs_dijkstra` |
| `results/bench_*.csv`, `results/log_*.txt` | Raw per-run outputs and console logs |
| `results/*_run1_*` | Superseded first runs, kept for transparency: `road_run1_outlier` had a laptop-sleep timing outlier, and `nonroad_run1_seedbug` used the same seed for the graph and the queries, so every query pair was adjacent |
| `powerbi/` | `fact_benchmark.csv`, `fact_ablation.csv` and `dim_graph.csv` (graph size, type, source, average degree), ready to load into Power BI |

---

## Project layout
```
sp/                         core library (all implemented from scratch)
  graph.py                  Graph: adjacency list, coords, largest component, save/load, to_networkx
  loaders.py                OSMnx, DIMACS, SNAP and random-graph loaders
  dijkstra.py               Dijkstra (early exit) + dijkstra_all (used by ALT preprocessing)
  bidirectional.py          Bidirectional Dijkstra
  astar.py                  A* with haversine/Euclidean heuristic scaled by v_max
  alt.py                    ALT: landmark selection (farthest / random) + search
tests/                      pytest suite for each algorithm (23 tests)
step1_load_graphs.py        download + cache graphs
step2_validate_dijkstra.py  Dijkstra vs NetworkX check
step3_benchmark.py          validation + benchmark + ALT ablation
step5_merge_results.py      merge CSVs, compute break-even, export Power BI tables
step4_plot_results.py       produce all plots
inspect_graph.py            helper: print basic info about the cached Toronto graph
plots/  results/  powerbi/  generated outputs (see above)
```

---

## Limitations
- **Pure Python timings:** absolute times are much slower than C++ implementations, and node-count reductions translate into smaller time speedups because ALT and A\* do more work per node. Settled nodes are the fairer, hardware-independent comparison.
- **Medians instead of means:** a few multi-second outliers appeared on the laptop, so medians are the primary timing measure. Means are still in the CSV.
- **New York without coordinates:** the DIMACS `.co` mirrors are offline, so A\* could not run there. Fewer pairs were used on the three largest or slowest graphs.
- **Not run:** the DIMACS Florida graph and the travel-time (`-t`) variants. The loaders support them (`dimacs-fla-d`, `dimacs-ny-t`, …) but they were out of the time budget.
- **Random-graph seed:** the random graph is built with seed 2026, deliberately different from the query seed 42. Using the same seed made every sampled pair adjacent.

## References
- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, 1, 269–271.
- Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Trans. SSC*, 4(2), 100–107.
- Pohl, I. (1971). Bi-directional search. *Machine Intelligence 6*, 127–140.
- Goldberg, A. V., & Harrelson, C. (2005). Computing the shortest path: A\* search meets graph theory. *SODA 2005*, 156–165.
- Bast, H., et al. (2016). Route planning in transportation networks. *Algorithm Engineering*, LNCS 9220, 19–80.
