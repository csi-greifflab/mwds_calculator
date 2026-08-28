# -*- coding: utf-8 -*-
"""Production CLI for the native mwds_rust kernel.

Python is responsible only for CSV input, configuration, and compatible
output formatting; the full ABC-EDA search (CSR graph, incremental domination
counts, incremental fitness, repair, improvement, employed/onlooker/scout/EDA
loop, Rayon parallelism) runs in Rust behind the single `solve_batch` call.

Usage:
    python run.py <input_dir> <output_dir> <number_of_cpus> [seed]

The input contract matches the reference: each <graph>.csv has columns
Parm1, Parm2, weight (undirected weighted edges; self-loops are ignored).
"""

import csv
import os
import sys
from pathlib import Path

import mwds_rust
import parameters


def read_edges(path):
    """Read an edge-list CSV into (u, v, weight) tuples. Self-loops are passed
    through: the kernel drops them from the adjacency but retains their
    endpoints as isolates (matching NetworkX). Duplicate edges collapse (last
    weight wins) inside the kernel."""
    edges = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            edges.append((row["Parm1"], row["Parm2"], float(row["weight"])))
    return edges


def fmt_list(labels):
    """Format a label list to match the reference export (single-quoted,
    comma-separated, wrapped in double quotes)."""
    inner = ", ".join("'{}'".format(x) for x in labels)
    return '"{}"'.format(inner)


def main():
    input_dir = Path(os.path.abspath(sys.argv[1]))
    output_dir = Path(os.path.abspath(sys.argv[2]))
    cpus = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else parameters.random_seed

    cfg = dict(
        population_size=parameters.population_size,
        max_trials=parameters.max_trials,
        max_iterations=parameters.max_iterations - 1,
        onlooker_bees=parameters.onlooker_bees,
        d=parameters.d,
        beta=parameters.beta,
        lmbda=parameters.lmbda,
        mu1=parameters.mu1,
        mu2=parameters.mu2,
        small_value=parameters.small_value,
    )

    graphs = {}
    for file in sorted(input_dir.iterdir()):
        if file.suffix == ".csv":
            graphs[file.stem] = read_edges(file)

    results = mwds_rust.solve_batch(graphs, cfg, seed, cpus)

    # Export in the reference format.
    out_root = output_dir / input_dir.name
    out_root.mkdir(parents=True, exist_ok=True)
    ds_path = out_root / f"{input_dir.name}_ds.csv"
    with open(ds_path, "w", newline="") as f:
        f.write("subset_threshold,dominating_set,doublets,isolated_nodes\n")
        for name in graphs:
            r = results[name]
            doublet_strs = [", ".join("'{}'".format(x) for x in comp) for comp in r.doublets]
            f.write("{},{},{},{}\n".format(
                name,
                fmt_list(r.dominating_set),
                fmt_list([]) if not doublet_strs else '"{}"'.format(", ".join(doublet_strs)),
                fmt_list(r.isolated_nodes),
            ))
    print("Finished. Output: {}".format(ds_path))


if __name__ == "__main__":
    main()
