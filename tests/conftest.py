# -*- coding: utf-8 -*-
"""Pytest fixtures: small weighted graphs + a tiny algorithm configuration."""

import os
import shutil
import tempfile
import warnings
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

# Deterministic hashing of strings across processes for reproducible runs.
os.environ.setdefault("PYTHONHASHSEED", "0")
warnings.filterwarnings("ignore")


def write_graph_csv(input_dir, name, edges):
    """Write an edge list CSV in the Parm1,Parm2,weight contract."""
    path = input_dir / f"{name}.csv"
    df = pd.DataFrame(edges, columns=["Parm1", "Parm2", "weight"])
    df.to_csv(path, index=False)
    return path


def make_params(input_dir, output_dir, **overrides):
    import hybrid_bee_mwds as h

    base = dict(
        input_dir=Path(input_dir),
        output_dir=Path(output_dir),
        population_size=10,
        max_trials=4,
        max_iterations=6,
        onlooker_bees=5,
        d=2,
        beta=0.2,
        lmbda=0.6,
        mu1=0.5,
        mu2=0.5,
        small_value=0.05,
        random_seed=0,
    )
    base.update(overrides)
    return h.stored_parameters(**base)


@pytest.fixture
def tmp_workspace(tmp_path):
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    return input_dir, output_dir


@pytest.fixture
def star_graph(tmp_workspace):
    """Star: center c dominates everything; {c} is the unique optimum."""
    input_dir, output_dir = tmp_workspace
    edges = [("c", f"l{i}", 1.0) for i in range(1, 6)]
    write_graph_csv(input_dir, "star", edges)
    params = make_params(input_dir, output_dir)
    return params, "star"


@pytest.fixture
def path_graph(tmp_workspace):
    """Path a-b-c-d-e-f with a chord d-f; multiple optima share the best fitness."""
    input_dir, output_dir = tmp_workspace
    edges = [
        ("a", "b", 1.0), ("b", "c", 1.0), ("c", "d", 1.0),
        ("d", "e", 1.0), ("e", "f", 1.0), ("d", "f", 0.5),
    ]
    write_graph_csv(input_dir, "path", edges)
    params = make_params(input_dir, output_dir)
    return params, "path"


@pytest.fixture
def iso_doublet_graph(tmp_workspace):
    """Graph with an isolate and a 2-vertex connected component (doublet).

    Isolates are removed during loading, so the solver sees only the remaining
    component; the dominating_set post-processing strips doublets.
    """
    input_dir, output_dir = tmp_workspace
    edges = [
        ("a", "b", 1.0),       # doublet (a,b)
        ("c", "d", 1.0), ("d", "e", 1.0),   # path of 3 (c,d,e)
        ("iso", "iso", 1.0),   # self-loop isolate -> removed as isolate
    ]
    write_graph_csv(input_dir, "mixed", edges)
    params = make_params(input_dir, output_dir)
    return params, "mixed"


@pytest.fixture
def two_graphs(tmp_workspace):
    """Two graphs in one input dir to exercise per-graph seeding."""
    input_dir, output_dir = tmp_workspace
    write_graph_csv(input_dir, "g1", [("a", "b", 1.0), ("b", "c", 0.5),
                                      ("c", "a", 0.7), ("c", "d", 1.0)])
    write_graph_csv(input_dir, "g2", [("x", "y", 1.0), ("y", "z", 1.0),
                                      ("z", "w", 1.0), ("y", "w", 0.3)])
    params = make_params(input_dir, output_dir)
    return params, ["g1", "g2"]
