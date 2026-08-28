# abc_eda

Algorithm to compute minimum weight dominating sets of undirected weighted networks. Adapted from Singh's and Shetgaonkar's publication, "Hybridization of Artificial Bee Colony Algorithm with Estimation of Distribution Algorithm for Minimum Weight Dominating Set Problem" published as part of the Advances in Intelligent Systems and Computing book series (AISC, volume 1270) in 2020.

This repository contains two implementations of the same algorithm:

- **`hybrid_bee_mwds.py`** — the readable Python reference (NetworkX + pandas).
  It is corrected, deterministic per-graph, and cross-checked against a
  brute-force oracle. Use it for reference, debugging, and small inputs.
- **`mwds_rust`** — a native PyO3/Rust kernel (CSR graph, incremental
  domination counts, incremental fitness, O(E + k log V) repair, Rayon
  parallelism) exposed as `mwds_rust.solve_batch`. It is the production solver
  and is cross-checked against the reference (see `BENCHMARKS.md`).

## Objective

The input carries **edge** weights only, so the minimized objective (preserved
from the original implementation) is:

```
fitness(S) = sum of edge weights incident to >=1 vertex in S  +  0.01 * |S|
```

i.e. the total incident-edge weight of the dominating set, with a small
per-vertex tiebreaker. Isolates are excluded; vertices of 2-vertex components
("doublets") are removed from the final set and reported separately, matching
the original output contract.

## Install

```bash
git clone https://github.com/jahnzh/abc_eda/
cd abc_eda
pip install -r requirements.txt          # pandas/networkx for the reference
maturin develop --release                 # build & install the native kernel
# or: maturin build --release && pip install target/wheels/mwds_rust-*.whl
```

## Usage

The scripts take a directory of edge-list CSVs as input and another directory
for output. The CSV has 3 columns `Parm1`, `Parm2`, `weight` where `Parm1` and
`Parm2` are vertices and `weight` is the edge weight (self-loops are ignored).

Native solver (recommended):
```bash
python run.py <input_dir> <output_dir> <number_of_cpus> [seed]
```

Python reference (slow; for comparison only):
```bash
python hybrid_bee_mwds.py <input_dir> <output_dir> <number_of_cpus> [seed]
```

Both write `<output_dir>/<input_dir>/<input_dir>_ds.csv` with columns
`subset_threshold, dominating_set, doublets, isolated_nodes`.

### Algorithm Parameters

Defaults live in `parameters.py`.

**Integer parameters:**
| Parameter (= default)  | Explanation  |
| ------------ | ------------ |
|  population_size = 50 |  Size of initial solution_list (width)|
|  max_trials = 30 |Depth of exploration of each individual solution   |
|  max_iterations = 768 |Number of iterations for entire algorithm (a "dynamic iteration increase" extends this while new bests appear)   |
|  onlooker_bees = 20 |  Number of bees randomly choosing a solution to explore further |
| d = 5   | Number to determine best n solutions (best_n = population_size/d)  |


**Probability parameters:**
| Parameter (= default)  | Explanation  |
| ------------ | ------------ |
|   beta = 0.2 |  Aggresiveness of solution mutations|
|  lmbda = 0.6 |Aggresiveness of probability_vector updates |
|  mu1 = 0.5  |Probability of selecting a new completely random solution during scout bee phase |
|  mu2 = 0.5    | Probability of including each node from the best solution in a new solution during scout bee phase |
| small_value = 0.05   | Initial non-zero value for probability_vector  |
| random_seed = 0   | Base RNG seed; per-graph seed = random_seed XOR crc32(graph_key)  |

## Tests & benchmarks

```bash
python -m pytest tests/ -q          # 26 tests: reference + native cross-checks
python bench/benchmark.py           # scaling, thread efficiency, quality vs reference
```
