# -*- coding: utf-8 -*-
"""End-to-end test for the native runner (run.py): CSV input -> native solve ->
reference-compatible CSV output."""

import os
import subprocess
import sys

import pytest

os.environ.setdefault("PYTHONHASHSEED", "0")


def _write(path, text):
    path.write_text(text)


def test_read_edges_passes_self_loops(tmp_path):
    import run
    p = tmp_path / "g.csv"
    _write(p, "Parm1,Parm2,weight\na,b,1.0\niso,iso,1.0\n")
    edges = run.read_edges(p)
    # self-loop is passed through so the kernel retains 'iso' as an isolate
    assert ("a", "b", 1.0) in edges
    assert ("iso", "iso", 1.0) in edges


def test_fmt_list_matches_reference():
    import run
    assert run.fmt_list(["c"]) == "\"'c'\""
    assert run.fmt_list(["a", "b"]) == "\"'a', 'b'\""
    assert run.fmt_list([]) == '""'


def test_runner_end_to_end(tmp_path):
    inp = tmp_path / "in"
    out = tmp_path / "out"
    inp.mkdir()
    _write(inp / "mixed.csv",
           "Parm1,Parm2,weight\na,b,1.0\nc,d,1.0\nd,e,1.0\niso,iso,1.0\n")
    proc = subprocess.run(
        [sys.executable, "run.py", str(inp), str(out), "2", "0"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    ds_csv = (out / "in" / "in_ds.csv").read_text()
    lines = ds_csv.strip().splitlines()
    assert lines[0] == "subset_threshold,dominating_set,doublets,isolated_nodes"
    row = lines[1].split(",", 1)[0]
    assert row == "mixed"
    # dominating set dominates the size-3 component; doublet and isolate reported
    assert "'d'" in ds_csv          # dominates {c,d,e}
    assert "'a', 'b'" in ds_csv      # doublet
    assert "'iso'" in ds_csv         # isolate
