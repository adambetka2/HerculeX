#!/bin/sh
set -eu

here=$(pwd)
if [ ! -x runtime/bin/unroll-stitch ]; then
    unroll/build.sh >/dev/null
fi

python3 - "$here" "${STITCH_GPU:-0}" <<'PY'
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

hx = Path(sys.argv[1])
gpu_env = sys.argv[2]
stitch_bin = str(hx / "runtime" / "bin" / "unroll-stitch")

SURFEL_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("score", "<f4"),
        ("cos_w", "<f4"),
        ("sin_w", "<f4"),
        ("spacing", "<f4"),
        ("theta", "<f4"),
        ("cell", "<i4"),
        ("count", "<i4"),
        ("patch", "<i4"),
        ("winding", "<i4"),
    ]
)

CX = 300.0
CY = 300.0
STRIDE = 8


def make_surfel_rows(xs, ys, zs, nxs, nys, nzs, piece_id, patch_id=0, winding=0):
    n = len(xs)
    arr = np.zeros(n, dtype=SURFEL_DTYPE)
    arr["x"] = xs
    arr["y"] = ys
    arr["z"] = zs
    arr["nx"] = nxs
    arr["ny"] = nys
    arr["nz"] = nzs
    arr["score"] = 0.9
    arr["cos_w"] = 1.0
    arr["sin_w"] = 0.0
    arr["spacing"] = 12.0
    arr["theta"] = np.arctan2(np.asarray(ys) - CY, np.asarray(xs) - CX)
    arr["cell"] = np.arange(n, dtype=np.int32)
    arr["count"] = 12
    arr["patch"] = patch_id
    arr["winding"] = winding
    pieces = np.full(n, piece_id, dtype="<i4")
    return arr, pieces


def arc_grid(radius, thetas, zs, piece_id, patch_id=0, winding=0, normal_tilt=0.0):
    tt, zz = np.meshgrid(thetas, zs)
    tt = tt.ravel()
    zz = zz.ravel()
    xs = CX + radius * np.cos(tt)
    ys = CY + radius * np.sin(tt)
    ct = np.cos(normal_tilt)
    st = np.sin(normal_tilt)
    nxs = ct * np.cos(tt) - st * np.sin(tt)
    nys = ct * np.sin(tt) + st * np.cos(tt)
    nzs = np.zeros_like(xs)
    return make_surfel_rows(xs, ys, zz, nxs, nys, nzs, piece_id, patch_id=patch_id, winding=winding)


def write_unit(unit_dir, chunks, npieces):
    unit_dir.mkdir(parents=True, exist_ok=True)
    sarr = np.concatenate([c[0] for c in chunks])
    parr = np.concatenate([c[1] for c in chunks])
    with open(unit_dir / "surfels.bin", "wb") as fh:
        fh.write(struct.pack("=qq", len(sarr), npieces))
        fh.write(sarr.tobytes())
        fh.write(parr.tobytes())


def run_stitch(tmp, name, unit_specs, extra=None):
    axis_file = tmp / "axis.json"
    axis_file.write_text(json.dumps([[0.0, CX, CY], [512.0, CX, CY]]))
    out_dir = tmp / f"out_{name}"
    cmd = [
        stitch_bin,
        "--axis",
        str(axis_file),
        "--sample",
        "SYN",
        "--scan",
        name,
        "--curl",
        "1",
        "--stride",
        str(STRIDE),
        "--voxel",
        "9.362",
        "--min-nodes",
        "40",
        "--neighbours",
        "0",
        "--out",
        str(out_dir),
    ]
    for udir, zlo, zhi in unit_specs:
        cmd.extend(["--unit", f"{udir}:{zlo}:{zhi}"])
    if extra:
        cmd.extend(extra)
    env = dict(os.environ)
    env["STITCH_GPU"] = gpu_env
    subprocess.check_call(cmd, env=env, stdout=subprocess.DEVNULL)
    return json.loads((out_dir / "record.json").read_text())


with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)

    r0 = 160.0
    th_arc = np.linspace(-2.2, -0.4, 36)
    u0 = tmp / "case1a_u0"
    u1 = tmp / "case1a_u1"
    write_unit(
        u0,
        [
            arc_grid(r0, th_arc, np.arange(16.0, 112.0, STRIDE), 0, patch_id=0),
            arc_grid(r0, th_arc, np.arange(128.0, 224.0, STRIDE), 1, patch_id=1),
        ],
        2,
    )
    write_unit(
        u1,
        [arc_grid(r0, th_arc, np.arange(48.0, 272.0, STRIDE), 0, patch_id=0)],
        1,
    )
    rec1a = run_stitch(tmp, "case1a", [(u0, 0, 240), (u1, 40, 280)])
    assert rec1a["piece_count"] == 1, f"disjoint Z-band pieces failed to merge: {rec1a}"
    assert rec1a["pieces"][0]["units_spanned"] == 2, f"expected 2 spanned units: {rec1a}"

    u0b = tmp / "case1b_u0"
    u1b = tmp / "case1b_u1"
    write_unit(
        u0b,
        [
            arc_grid(r0, th_arc, np.arange(16.0, 224.0, STRIDE), 0, patch_id=0),
            arc_grid(r0 + 4.4, th_arc, np.arange(16.0, 224.0, STRIDE), 1, patch_id=1),
        ],
        2,
    )
    write_unit(
        u1b,
        [arc_grid(r0 + 2.2, th_arc, np.arange(48.0, 272.0, STRIDE), 0, patch_id=0)],
        1,
    )
    rec1b = run_stitch(tmp, "case1b", [(u0b, 0, 240), (u1b, 40, 280)])
    assert rec1b["piece_count"] >= 2, f"overlapping (Z,theta) double layers wrongly merged: {rec1b}"

    pts_x, pts_y, pts_nx, pts_ny = [], [], [], []
    for k in range(12):
        pts_x.append(220.0 + k * STRIDE)
        pts_y.append(120.0)
        pts_nx.append(0.0)
        pts_ny.append(-1.0)
    corner_r = 12.0
    cx0, cy0 = pts_x[-1], 120.0 + corner_r
    for a in (math.radians(-52.0), math.radians(-14.0)):
        pts_x.append(cx0 + corner_r * math.cos(a))
        pts_y.append(cy0 + corner_r * math.sin(a))
        pts_nx.append(math.cos(a))
        pts_ny.append(math.sin(a))
    for k in range(1, 10):
        pts_x.append(cx0 + corner_r)
        pts_y.append(cy0 + k * STRIDE)
        pts_nx.append(1.0)
        pts_ny.append(0.0)
    gap_y0 = pts_y[-1] + 4.0 * STRIDE
    for k in range(10):
        pts_x.append(cx0 + corner_r)
        pts_y.append(gap_y0 + k * STRIDE)
        pts_nx.append(1.0)
        pts_ny.append(0.0)
    xs2, ys2, zs2, nxs2, nys2, nzs2 = [], [], [], [], [], []
    for z in np.arange(16.0, 144.0, STRIDE):
        for x, y, nx, ny in zip(pts_x, pts_y, pts_nx, pts_ny):
            xs2.append(x)
            ys2.append(y)
            zs2.append(float(z))
            nxs2.append(nx)
            nys2.append(ny)
            nzs2.append(0.0)
    u2a = tmp / "case2_u0"
    u2b = tmp / "case2_u1"
    write_unit(u2a, [make_surfel_rows(xs2, ys2, zs2, nxs2, nys2, nzs2, 0)], 1)
    tilt = math.radians(32.0)
    ct, st = math.cos(tilt), math.sin(tilt)
    xs2b, ys2b, zs2b, nxs2b, nys2b, nzs2b = [], [], [], [], [], []
    for z in np.arange(80.0, 208.0, STRIDE):
        for x, y, nx, ny in zip(pts_x, pts_y, pts_nx, pts_ny):
            xs2b.append(x)
            ys2b.append(y)
            zs2b.append(float(z))
            nxs2b.append(ct * nx - st * ny)
            nys2b.append(st * nx + ct * ny)
            nzs2b.append(0.0)
    write_unit(u2b, [make_surfel_rows(xs2b, ys2b, zs2b, nxs2b, nys2b, nzs2b, 0)], 1)
    rec2 = run_stitch(tmp, "case2", [(u2a, 0, 160), (u2b, 64, 224)])
    assert rec2["piece_count"] == 1, f"sharp bend, 4-stride gap, or 32deg seam split sheet: {rec2}"
    assert rec2["pieces"][0]["units_spanned"] == 2, f"32deg seam did not merge units: {rec2}"

    r3 = 200.0
    th3 = np.linspace(-0.6, 0.6, 30)
    z_low = np.arange(16.0, 120.0, STRIDE)
    z_mid = np.arange(64.0, 120.0, STRIDE)
    z_fold = np.arange(120.0, 200.0, STRIDE)
    chunks3b = [
        arc_grid(r3, th3, np.concatenate([z_mid, z_fold]), 0, patch_id=0),
        arc_grid(r3 + 2.4, th3, np.array([float(z_fold[0])]), 0, patch_id=0),
        arc_grid(r3 + 4.8, th3, np.array([float(z_fold[1])]), 0, patch_id=0),
        arc_grid(r3 + 7.2, th3, np.array([float(z_fold[2])]), 0, patch_id=0),
        arc_grid(r3 + 9.6, th3, z_fold[3:], 0, patch_id=0),
    ]
    u3a = tmp / "case3_u0"
    u3b = tmp / "case3_u1"
    write_unit(u3a, [arc_grid(r3, th3, z_low, 0, patch_id=0)], 1)
    write_unit(u3b, chunks3b, 1)
    rec3 = run_stitch(tmp, "case3", [(u3a, 0, 128), (u3b, 64, 216)])
    cell_cm2 = (STRIDE * 9.362e-3) ** 2 * 0.01
    clean_cm2 = len(th3) * len(z_low) * cell_cm2
    assert rec3["fold_splits"] >= 1, f"expected fold split to fire: {rec3}"
    assert rec3["piece_count"] >= 1, f"surgical fold cut discarded clean body: {rec3}"
    assert rec3["largest_cm2"] >= 0.85 * clean_cm2, (
        f"clean body was halved instead of preserved: largest={rec3['largest_cm2']:.4f} "
        f"vs clean={clean_cm2:.4f}, rec={rec3}"
    )

print(f"unroll stitch golden passed (STITCH_GPU={gpu_env})")
PY
