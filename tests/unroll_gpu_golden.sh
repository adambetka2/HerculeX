#!/bin/sh
set -eu
./run.sh unroll fixture scan build
python3 - <<'PYTHON'
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "unroll")
from trace_fixture import trace_fixture

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    runs = trace_fixture(root, [("cpu", ["--no-device"]), ("device", ["--require-device"])])
    cells, pieces, metrics, _ = runs["cpu"]
    other, count, actual, _ = runs["device"]
    if sys.platform == "darwin":
        assert np.array_equal(cells, other) and pieces == count and metrics == actual
        cpu, metal = [(root / "fixture" / k / "surfels.bin").read_bytes() for k in ("cpu", "device")]
        assert cpu == metal, "Metal changed the synthetic surfel graph"
    else:
        assert len(np.intersect1d(cells, other)) / len(np.union1d(cells, other)) >= 0.995
        assert count > 0 and actual["energy"] >= 0
    print(f"{len(cells)} occupied cells, {pieces} pieces, winding energy {metrics['energy']}")
PYTHON
STITCH_GPU=1 sh tests/unroll_stitch_golden.sh
