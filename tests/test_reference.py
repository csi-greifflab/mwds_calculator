# -*- coding: utf-8 -*-
"""Correctness tests for the Python reference implementation.

These tests pin down the bug fixes (constructor args, employed-bee
replacement, improvement loop, best-solution snapshots, parameter access,
RNG determinism) and validate solution quality against a brute-force oracle.
"""

import os

import networkx as nx
import pytest

os.environ.setdefault("PYTHONHASHSEED", "0")

from tests.oracle import (  # noqa: E402
    brute_force_optimum,
    edge_weight_fitness,
    is_dominating,
)
import hybrid_bee_mwds as h  # noqa: E402


def _solve(params, key):
    graph = params.graphs[key]
    nodes, _ = h.abc_eda_solve(key, graph, params)
    return set(nodes), graph


# ---------------------------------------------------------------------------
# Loading / preprocessing contract
# ---------------------------------------------------------------------------

def test_isolates_removed(star_graph):
    params, key = star_graph
    # star has no isolates after self-loop removal
    assert params.isolates[key] == []
    assert "c" in params.graphs[key]
    assert params.graphs[key].number_of_edges() == 5


def test_isolate_and_doublet_detected(iso_doublet_graph):
    params, key = iso_doublet_graph
    # 'iso' (self-loop only) becomes an isolate and is removed from the graph
    assert "iso" in params.isolates[key]
    assert "iso" not in params.graphs[key].nodes()
    # doublet detection
    ds = h.dominating_set({key: set(params.graphs[key].nodes())}, params)
    doublets = ds.doublets[key]
    assert any(set(c) == {"a", "b"} for c in doublets)


# ---------------------------------------------------------------------------
# Validity: every result must be a dominating set
# ---------------------------------------------------------------------------

def test_star_result_is_dominating(star_graph):
    params, key = star_graph
    nodes, graph = _solve(params, key)
    assert is_dominating(graph, nodes)


def test_path_result_is_dominating(path_graph):
    params, key = path_graph
    nodes, graph = _solve(params, key)
    assert is_dominating(graph, nodes)


# ---------------------------------------------------------------------------
# Quality: agreement with brute-force optimum on tiny graphs
# ---------------------------------------------------------------------------

def test_star_finds_optimum(star_graph):
    params, key = star_graph
    nodes, graph = _solve(params, key)
    opt_fitness, _ = brute_force_optimum(graph)
    fit = edge_weight_fitness(graph, nodes)
    assert fit == pytest.approx(opt_fitness, rel=1e-9, abs=1e-9)


def test_path_finds_optimum(path_graph):
    params, key = path_graph
    nodes, graph = _solve(params, key)
    opt_fitness, _ = brute_force_optimum(graph)
    fit = edge_weight_fitness(graph, nodes)
    assert fit == pytest.approx(opt_fitness, rel=1e-9, abs=1e-9)


# ---------------------------------------------------------------------------
# Determinism: same seed -> identical result
# ---------------------------------------------------------------------------

def test_determinism_same_seed(path_graph):
    params, key = path_graph
    n1, _ = _solve(params, key)
    n2, _ = _solve(params, key)
    assert n1 == n2


def test_determinism_two_graphs(two_graphs):
    params, keys = two_graphs
    res1 = {k: set(h.abc_eda_solve(k, params.graphs[k], params)[0]) for k in keys}
    res2 = {k: set(h.abc_eda_solve(k, params.graphs[k], params)[0]) for k in keys}
    assert res1 == res2


def test_different_seed_can_differ(path_graph):
    params, key = path_graph
    g = params.graphs[key]
    a = set(h.abc_eda_solve(key, g, params)[0])
    params.random_seed = 12345
    b = set(h.abc_eda_solve(key, g, params)[0])
    # Not guaranteed to differ, but with a different seed the trajectory is
    # independent; both must remain valid.
    assert is_dominating(g, a) and is_dominating(g, b)


# ---------------------------------------------------------------------------
# Regression: the specific bugs that were fixed
# ---------------------------------------------------------------------------

def test_emp_bee_mutates_population_member(path_graph):
    """The employed-bee phase must update the population member in place.

    Before the fix, `self = deepcopy(mutation)` only rebound the local
    variable, so emp_bee_phase left every solution unchanged. Starting from
    the all-nodes solution (which is feasible but redundant), the employed
    bee's local search must be able to lower its fitness, proving the member
    is actually updated.
    """
    params, key = path_graph
    g = params.graphs[key]
    import random as _r
    _r.seed(7)
    sol = h.solution(g, params, list(g.nodes()))
    start_fitness = sol.fitness
    start_nodes = set(sol.nodes)
    sol.emp_bee_phase({n: 0.5 for n in g.nodes()})
    assert is_dominating(g, sol.nodes)
    # The member must have been updated: a strictly better solution found.
    assert sol.fitness < start_fitness or sol.nodes != start_nodes


def test_improve_removes_multiple_redundant_nodes(path_graph):
    """improve() must remove more than one redundant node when possible.

    Before the fix, redundant_nodes was emptied and the loop immediately
    iterated an empty list, so at most one redundant node was ever removed.
    Starting from the all-nodes solution on a path, several vertices are
    redundant; improve must remove more than one and stay feasible.
    """
    params, key = path_graph
    g = params.graphs[key]
    n_all = g.number_of_nodes()
    sol = h.solution(g, params, list(g.nodes()))
    all_fitness = sol.fitness
    sol.improve()
    assert is_dominating(g, sol.nodes)
    # More than one redundant node must have been removed.
    assert len(sol.nodes) < n_all - 1
    # And the improved solution must not be worse than the all-nodes start.
    assert sol.fitness <= all_fitness
