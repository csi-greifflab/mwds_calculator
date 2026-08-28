# -*- coding: utf-8 -*-
"""Reproducible benchmarks + quality gates for the native mwds_rust kernel.

Run:  python bench/benchmark.py

Reports preprocessing, solve wall time, contract validity, thread scaling
efficiency, and solution-quality comparison against the Python reference.
Graph generation is O(E) (not O(n^2)) so 100K-vertex cases are tractable.
"""

import statistics
import sys
import time
import warnings
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
import mwds_rust  # noqa: E402

DEFAULT_CFG = dict(
    population_size=50, max_trials=30, max_iterations=30, onlooker_bees=20,
    d=5, beta=0.2, lmbda=0.6, mu1=0.5, mu2=0.5, small_value=0.05,
)
LIGHT_CFG = dict(
    population_size=20, max_trials=2, max_iterations=2, onlooker_bees=5,
    d=5, beta=0.2, lmbda=0.6, mu1=0.5, mu2=0.5, small_value=0.05,
)


def gen_fast(n, avg_deg, seed, wmin=0.3, wmax=1.0):
    """O(E) sparse Erdos-Renyi generator (avoids the O(n^2) pair loop)."""
    import random
    rng = random.Random(seed)
    target = int(avg_deg * n / 2)
    e = []
    seen = set()
    while len(e) < target:
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        e.append((f"n{i}", f"n{j}", round(rng.uniform(wmin, wmax), 3)))
    return e


def contract_valid(edges, res):
    """O(V+E) check: every non-isolate, non-doublet vertex is dominated."""
    G = nx.Graph()
    for u, v, w in edges:
        if u != v:
            G.add_edge(u, v, weight=w)
    ds = set(res.dominating_set)
    excl = set(res.isolated_nodes)
    for d in res.doublets:
        excl.update(d)
    for v in G.nodes():
        if v in excl or v in ds:
            continue
        if not any(n in ds for n in G.neighbors(v)):
            return False
    return True


def peak_rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # MB (Linux)


def bench_scaling():
    print("=== single large component: solve wall time ===")
    cases = [(1000, 5, DEFAULT_CFG), (10000, 5, LIGHT_CFG), (100000, 5, LIGHT_CFG)]
    for n, deg, cfg in cases:
        e = gen_fast(n, deg, 1)
        t = time.perf_counter()
        res = mwds_rust.solve_batch({"g": e}, cfg, seed=0, thread_count=8)["g"]
        dt = time.perf_counter() - t
        print(f"  n={n:>6} edges={len(e):>7}  wall={dt:6.2f}s  valid={contract_valid(e,res)}"
              f"  ds={len(res.dominating_set)}  peak_rss={peak_rss_mb():.0f}MB")


def bench_thread_scaling():
    print("=== thread scaling (32 x ~800-node graphs, 12 iters) ===")
    cfg = dict(population_size=40, max_trials=10, max_iterations=12, onlooker_bees=15,
               d=5, beta=0.2, lmbda=0.6, mu1=0.5, mu2=0.5, small_value=0.05)
    graphs = {f"g{s}": gen_fast(800, 5, s) for s in range(32)}
    times = {}
    for tc in (1, 2, 4, 8):
        t = time.perf_counter()
        mwds_rust.solve_batch(graphs, cfg, seed=0, thread_count=tc)
        times[tc] = time.perf_counter() - t
    eff = lambda tc: 100 * times[1] / (tc * times[tc])
    print(f"  1t={times[1]:.2f}s  2t={times[2]:.2f}s({eff(2):.0f}%)  "
          f"4t={times[4]:.2f}s({eff(4):.0f}%)  8t={times[8]:.2f}s({eff(8):.0f}%)")


def bench_quality_vs_reference():
    print("=== quality vs Python reference (20-node, 8 seeds) ===")
    import random
    import hybrid_bee_mwds as h

    def gen(n, p, seed):
        rng = random.Random(seed)
        e = []
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < p:
                    e.append((f"n{i}", f"n{j}", round(rng.uniform(0.3, 1.0), 3)))
        return e

    def fit(G, S):
        S = set(S)
        return sum(w for a, b, w in G.edges(data="weight") if a in S or b in S) + 0.01 * len(S)

    cfg = dict(population_size=20, max_trials=5, max_iterations=8, onlooker_bees=10,
               d=5, beta=0.2, lmbda=0.6, mu1=0.5, mu2=0.5, small_value=0.05)
    edges = gen(20, 0.25, 7)
    G = nx.Graph()
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    G.remove_edges_from(nx.selfloop_edges(G))
    out = Path("/tmp/mwds_bench"); out.mkdir(exist_ok=True)
    py, ru = [], []
    for s in range(8):
        p = h.stored_parameters(Path("/tmp"), out, cfg["population_size"], cfg["max_trials"],
                                 cfg["max_iterations"], cfg["onlooker_bees"], cfg["d"], cfg["beta"],
                                 lmbda=cfg["lmbda"], mu1=cfg["mu1"], mu2=cfg["mu2"],
                                 small_value=cfg["small_value"], random_seed=s)
        p.graphs = {"g": G}; p.isolates = {"g": []}; p.best_n = round(cfg["population_size"] / cfg["d"])
        nodes, _ = h.abc_eda_solve("g", G, p)
        py.append(fit(G, nodes))
        res = mwds_rust.solve_batch({"g": edges}, cfg, seed=s, thread_count=4)["g"]
        ru.append(fit(G, res.dominating_set))
    print(f"  Python best={min(py):.4f} med={statistics.median(py):.4f}")
    print(f"  Rust   best={min(ru):.4f} med={statistics.median(ru):.4f}")
    print(f"  quality matches: {min(ru) <= min(py) + 1e-9}")


if __name__ == "__main__":
    bench_scaling()
    bench_thread_scaling()
    bench_quality_vs_reference()
