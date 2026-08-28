# -*- coding: utf-8 -*-
"""Independent brute-force oracle for the edge-weight MWDS objective.

The objective (preserved from the original implementation) is:

    fitness(S) = sum of weights of edges incident to at least one vertex in S
                + 0.01 * |S|

These helpers are reimplemented from scratch (not reusing the `solution`
class) so they can cross-check both the Python reference and the Rust kernel.
"""

import itertools
import math

import networkx as nx


def edge_weight_fitness(graph, nodes):
    """Objective value of a vertex set, independent of the solution class."""
    S = set(nodes)
    total = 0.0
    for u, v, w in graph.edges(data="weight"):
        if u in S or v in S:
            total += w
    total += 0.01 * len(S)
    return total


def is_dominating(graph, nodes):
    return nx.is_dominating_set(graph, set(nodes))


def brute_force_optimum(graph):
    """Return (optimal_fitness, optimal_set) by exhaustive enumeration.

    Only tractable for small graphs (<= ~18 vertices).
    """
    nodes = list(graph.nodes())
    n = len(nodes)
    if n > 18:
        raise ValueError("brute_force_optimum is only tractable for n<=18")
    best_fitness = math.inf
    best_set = set()
    for r in range(n + 1):
        for comb in itertools.combinations(nodes, r):
            cand = set(comb)
            if is_dominating(graph, cand):
                f = edge_weight_fitness(graph, cand)
                if f < best_fitness:
                    best_fitness = f
                    best_set = cand
    return best_fitness, best_set


def assert_valid(graph, nodes, oracle=None):
    """Assert a solution is a valid dominating set and return its fitness."""
    S = set(nodes)
    assert is_dominating(graph, S), "result is not a dominating set"
    if oracle is None:
        oracle = edge_weight_fitness
    return oracle(graph, S)
