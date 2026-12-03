# DS8001 Shortest-Path Project (Group 24)

End-to-end graph loading, exact shortest-path algorithm implementation, validation, and benchmarking pipeline comparing **Dijkstra**, **Bidirectional Dijkstra**, **A\***, and **ALT (A\*, Landmarks, and Triangle Inequality)** on real-world road networks.

## Setup (VS Code)
1. Open this folder in VS Code (`File > Open Folder`). Install the **Python** extension.
2. `Terminal > New Terminal`, then create and activate a virtual environment:
   - **macOS/Linux**: `python3.11 -m venv .venv && source .venv/bin/activate`
   - **Windows**: `py -3.11 -m venv .venv` then `.venv\Scripts\activate`
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install matplotlib numpy
   ```
   *(On Windows, if OSMnx raises an SSL certificate verification error when querying OpenStreetMap, install `pip install pip-system-certs`.)*
4. `Ctrl+Shift+P > "Python: Select Interpreter"` > choose `.venv`.

## Run Pipeline

### 0. Unit Tests
Verify all 23 unit tests across all four algorithms:
```bash
pytest
```

### 1. Load & Cache Graphs (`step1_load_graphs.py`)
Graphs are cached in `data/processed/*.pkl`; re-runs skip existing files unless `--force` is passed:
```bash
python step1_load_graphs.py --graphs toronto
python step1_load_graphs.py --graphs gta
```

### 2. Validate Baseline Dijkstra (`step2_validate_dijkstra.py`)
Verify custom Dijkstra distances and paths against NetworkX:
```bash
python step2_validate_dijkstra.py --graphs toronto gta --pairs 100
```

### 3. Validate & Benchmark All Algorithms (`step3_benchmark.py`)
Run exact distance/path validation and record preprocessing time, settled nodes, heap operations, and query latency across **Dijkstra**, **Bidirectional Dijkstra**, **A\***, and **ALT**:
```bash
python step3_benchmark.py --graphs toronto gta --pairs 100 --return-path --csv benchmark_results.csv
```

### 4. Generate Plots (`step4_plot_results.py`)
Create 300 DPI publication-ready charts in `plots/` from `benchmark_results.csv`:
```bash
python step4_plot_results.py --csv benchmark_results.csv --out-dir plots
```

## Project Layout
- `sp/graph.py` — Shared `Graph` structure used across all algorithms
- `sp/loaders.py` — OSMnx, DIMACS, SNAP, and random graph loaders
- `sp/dijkstra.py` — Baseline Dijkstra and `dijkstra_all` with settled-node and heap-operation counters
- `sp/bidirectional.py` — Bidirectional Dijkstra with reverse-adjacency graph support
- `sp/astar.py` — Exact A\* using straight-line distance (Haversine/Euclidean) scaled by maximum network speed (`compute_max_speed`)
- `sp/alt.py` — Exact ALT with farthest-point landmark selection (`build_alt_index`) and triangle-inequality lower bounds (`alt_search`)
- `step1_load_graphs.py` — Downloads and caches processed graph `.pkl` files
- `step2_validate_dijkstra.py` — Validates baseline Dijkstra against NetworkX
- `step3_benchmark.py` — Validates and benchmarks all four algorithms, exporting metrics to CSV
- `step4_plot_results.py` — Generates settled-node, latency, heap-operation, and break-even amortization plots
- `tests/` — Pytest unit test suite (`test_dijkstra.py`, `test_bidirectional.py`, `test_astar.py`, `test_alt.py`)

## Summary of Benchmark Results (100 Random Pairs)
| Graph | Nodes ($n$) | Algorithm | Prep Time (ms) | Avg Settled Nodes | Avg Heap Ops | Query Latency (ms) | Speedup vs. Dijkstra |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Toronto** | 27,320 | Dijkstra | 0.0 | 12,711.2 | 28,996.6 | 36.27 | 1.00x |
| **Toronto** | 27,320 | Bidirectional | 43.9 | 9,257.5 | 21,218.4 | 31.05 | 1.17x |
| **Toronto** | 27,320 | A\* | 119.9 | 5,411.0 | 12,926.1 | 25.27 | 1.44x |
| **Toronto** | 27,320 | **ALT ($k=8$)** | 2,714.5 | **1,104.8** | **2,672.5** | **9.80** | **3.70x** |
| **GTA** | 71,116 | Dijkstra | 0.0 | 39,259.1 | 87,858.2 | 82.03 | 1.00x |
| **GTA** | 71,116 | Bidirectional | 145.0 | 31,084.0 | 69,820.7 | 95.73 | 0.86x |
| **GTA** | 71,116 | A\* | 235.4 | 20,590.2 | 47,895.2 | 99.88 | 0.82x |
| **GTA** | 71,116 | **ALT ($k=8$)** | 2,522.0 | **3,331.7** | **7,814.2** | **30.37** | **2.70x** |
