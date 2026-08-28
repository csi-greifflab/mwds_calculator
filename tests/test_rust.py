# -*- coding: utf-8 -*-
"""Cross-checks for the native Rust kernel (mwds_rust).

These validate the primitives the plan gates on:
  * incremental fitness == brute fitness (add and remove paths)
  * domination-count invariant (uncovered_count == #{v: dom_count==0})
  * improve() keeps solutions dominating
  * solve_batch returns valid dominating sets, reports isolates/doublets,
    matches the brute-force optimum on tiny graphs, and is deterministic.
"""

import itertools
import random

import networkx as nx
import pytest

from tests.oracle import brute_force_optimum, edge_weight_fitness, is_dominating

mwds_rust = pytest.importorskip("mwds_rust")


def make_nx(edges):
    G = nx.Graph()
    for u, v, w in edges:
        if u != v:
            G.add_edge(u, v, weight=w)
    return G


def random_edges(n, p, seed, wmin=0.2, wmax=1.0):
    rng = random.Random(seed)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                edges.append((f"n{i}", f"n{j}", round(rng.uniform(wmin, wmax), 3)))
    return edges


SMALL_CONFIG = dict(
    population_size=10, max_trials=4, max_iterations=6, onlooker_bees=5,
    d=2, beta=0.2, lmbda=0.6, mu1=0.5, mu2=0.5, small_value=0.05,
)


# ---------------------------------------------------------------------------
# Primitive: incremental fitness == brute fitness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(3))
def test_fuzz_fitness_random_graphs(seed):
    edges = random_edges(12, 0.4, seed=seed)
    if not edges:
        pytest.skip("empty graph")
    ok = mwds_rust.fuzz_fitness(edges, seed=seed + 100, penalty=0.01, ops=2000)
    assert ok, "incremental fitness drifted from brute fitness"


def test_fuzz_fitness_dense():
    # a denser graph stresses the remove path
    edges = random_edges(10, 0.8, seed=7)
    ok = mwds_rust.fuzz_fitness(edges, seed=42, penalty=0.01, ops=5000)
    assert ok


def test_verify_fitness_on_subsets():
    edges = random_edges(8, 0.5, seed=3)
    G = make_nx(edges)
    nodes = list(G.nodes())
    rng = random.Random(123)
    for _ in range(50):
        k = rng.randint(0, len(nodes))
        sub = rng.sample(nodes, k)
        inc, brute, dom = mwds_rust.verify_fitness(edges, sub, 0.01)
        assert inc == pytest.approx(brute, abs=1e-9)
        assert dom == is_dominating(G, sub)


def test_verify_improve_keeps_dominating():
    edges = random_edges(10, 0.5, seed=11)
    bi, bb, bd, ai, ab, ad = mwds_rust.verify_improve(edges, 0.01)
    assert bd  # all-nodes is dominating
    assert bi == pytest.approx(bb, abs=1e-9)
    assert ad  # improved solution still dominating
    assert ai == pytest.approx(ab, abs=1e-9)
    assert ai <= bi  # improve must not increase fitness


# ---------------------------------------------------------------------------
# solve_batch: validity, isolates/doublets, optimality, determinism
# ---------------------------------------------------------------------------

def _solve(edges, **cfg):
    c = dict(SMALL_CONFIG)
    c.update(cfg)
    return mwds_rust.solve_batch({"g": edges}, c, 0, 1)["g"]


def test_solve_star_optimal():
    edges = [("c", f"l{i}", 1.0) for i in range(1, 6)]
    G = make_nx(edges)
    res = _solve(edges)
    assert is_dominating(G, res.dominating_set)
    opt, _ = brute_force_optimum(G)
    assert edge_weight_fitness(G, res.dominating_set) == pytest.approx(opt, abs=1e-9)
    assert res.isolated_nodes == []
    assert res.doublets == []


def test_solve_path_optimal():
    edges = [("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0),
             ("d", "e", 1.0), ("e", "f", 1.0), ("d", "f", 0.5)]
    G = make_nx(edges)
    res = _solve(edges)
    assert is_dominating(G, res.dominating_set)
    opt, _ = brute_force_optimum(G)
    assert edge_weight_fitness(G, res.dominating_set) == pytest.approx(opt, abs=1e-9)


def test_solve_isolates_and_doublets_reported():
    # 'iso' (self-loop only) -> isolate; (a,b) -> doublet; (c,d,e) -> solved
    edges = [("a", "b", 1.0), ("c", "d", 1.0), ("d", "e", 1.0),
             ("iso", "iso", 1.0)]
    res = _solve(edges)
    assert set(res.isolated_nodes) == {"iso"}
    # doublets reported as pairs
    assert any(set(d) == {"a", "b"} for d in res.doublets)
    # the dominating set covers the size-3 component and excludes iso/doublet
    assert "iso" not in res.dominating_set
    assert not ({"a", "b"} & set(res.dominating_set))
    # and it must dominate the size-3 component
    G = make_nx([("c", "d", 1.0), ("d", "e", 1.0)])
    assert is_dominating(G, res.dominating_set)


def test_solve_random_graphs_valid():
    for seed in range(5):
        edges = random_edges(14, 0.35, seed=seed)
        G = make_nx(edges)
        res = _solve(edges)
        assert is_dominating(G, res.dominating_set), f"invalid for seed {seed}"


def test_solve_determinism():
    edges = random_edges(12, 0.4, seed=1)
    r1 = _solve(edges)
    r2 = _solve(edges)
    assert sorted(r1.dominating_set) == sorted(r2.dominating_set)
    assert r1.fitness == pytest.approx(r2.fitness, abs=1e-9)


def test_solve_different_seed_independent():
    edges = random_edges(12, 0.4, seed=2)
    G = make_nx(edges)
    a = mwds_rust.solve_batch({"g": edges}, SMALL_CONFIG, 0, 1)["g"]
    b = mwds_rust.solve_batch({"g": edges}, SMALL_CONFIG, 999, 1)["g"]
    assert is_dominating(G, a.dominating_set)
    assert is_dominating(G, b.dominating_set)


# ---------------------------------------------------------------------------
# Phase 3: Rayon parallelism — determinism across thread counts and batches
# ---------------------------------------------------------------------------

def _batch_graphs(n_graphs, n=12, p=0.35):
    out = {}
    for s in range(n_graphs):
        out[f"g{s}"] = random_edges(n, p, seed=100 + s)
    return out


def test_parallel_determinism_across_thread_counts():
    graphs = _batch_graphs(6)
    ref = mwds_rust.solve_batch(graphs, SMALL_CONFIG, seed=0, thread_count=1)
    for tc in (2, 4, 8):
        got = mwds_rust.solve_batch(graphs, SMALL_CONFIG, seed=0, thread_count=tc)
        for name in graphs:
            assert sorted(got[name].dominating_set) == sorted(ref[name].dominating_set)
            assert got[name].fitness == pytest.approx(ref[name].fitness, abs=1e-9)
            assert sorted(got[name].isolated_nodes) == sorted(ref[name].isolated_nodes)


def test_parallel_multi_component_graph():
    # One graph with three disjoint size-3+ components exercises component-level
    # parallelism within a single graph.
    edges = (
        random_edges(6, 0.5, seed=1)           # component A
        + random_edges(6, 0.5, seed=2)         # component B (disjoint labels)
        + random_edges(6, 0.5, seed=3)         # component C
    )
    # ensure disjoint label namespaces
    edges = []
    for s, off in [(1, "A"), (2, "B"), (3, "C")]:
        for u, v, w in random_edges(6, 0.5, seed=s):
            edges.append((off + u, off + v, w))
    G = make_nx(edges)
    res = mwds_rust.solve_batch({"g": edges}, SMALL_CONFIG, seed=0, thread_count=4)["g"]
    assert is_dominating(G, res.dominating_set)


def test_parallel_all_valid():
    graphs = _batch_graphs(8)
    results = mwds_rust.solve_batch(graphs, SMALL_CONFIG, seed=0, thread_count=4)
    for name, edges in graphs.items():
        G = make_nx(edges)
        assert is_dominating(G, results[name].dominating_set), name
