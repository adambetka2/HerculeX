#!/bin/sh
set -eu

here=$(pwd)
if [ ! -x runtime/bin/libunroll-stream.so ] || [ ! -x runtime/bin/unroll-stitch ]; then
    unroll/build.sh >/dev/null
fi

python3 - "$here" <<'PY'
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

hx = Path(sys.argv[1])
sys.path.insert(0, str(hx / "unroll"))
sys.path.insert(0, str(hx / "unroll" / "wsm_cuda"))

from atlas_plan import positions
from plan import ct_scroll_mask
from stream import SURFEL_DTYPE, TILE, STEP, trace_unit_tiles
from trace_stream import graph_size_ok
from wsm_model import AtlasWindingModel, load_wsm
from wsm_weights import export_checkpoint, load_safetensors

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)

    base = AtlasWindingModel().state_dict()
    model_sd = {f"winding.{k}": v.clone() for k, v in base.items()}
    model_sd["winding.atlas.backbone.down_projection.stem.convs.0.all_modules.0.weight"] = torch.zeros(1)
    model_sd["winding.atlas.backbone.mask_token"] = torch.zeros(1, 1, 480)
    model_sd["surface.decoder.weight"] = torch.ones(4, 4)
    ema_sd = {"_orig_mod.module.winding.atlas.decoder.band.bias": torch.tensor([0.75])}
    raw_pt = tmp / "fake_wsm.pt"
    torch.save({"model": model_sd, "ema": ema_sd, "opt": {"step": 1}}, raw_pt)
    st_path = tmp / "wsm-v4.safetensors"
    export_checkpoint(raw_pt, st_path, verify_sha=False)
    loaded = load_safetensors(st_path)
    assert "surface.decoder.weight" not in loaded
    assert "atlas.backbone.mask_token" not in loaded
    assert not any(".all_modules." in k for k in loaded)
    assert abs(float(loaded["atlas.decoder.band.bias"].item()) - 0.75) < 1e-6
    assert loaded["atlas.decoder.band.weight"].dtype == torch.bfloat16
    assert loaded["atlas.backbone.blocks.0.rope_embed.radii"].dtype == torch.float32
    m = load_wsm(st_path, device="cpu", fetch=False)
    with torch.inference_mode():
        b, n, e, p = m(torch.randint(0, 255, (1, 16, 16, 16), dtype=torch.uint8))
    assert tuple(b.shape) == (1, 16, 16, 16)
    assert tuple(n.shape) == (1, 3, 16, 16, 16)
    assert tuple(e.shape) == (1, 32, 16, 16, 16)
    assert tuple(p.shape) == (1, 16, 16, 16)
    assert torch.isfinite(b).all() and torch.isfinite(n).all() and torch.isfinite(e).all() and torch.isfinite(p).all()
    assert float(b.min()) >= 0.0 and float(b.max()) <= 1.0
    assert abs(float(n.norm(dim=1).mean()) - 1.0) < 1e-3
    assert abs(float(e.norm(dim=1).mean()) - 1.0) < 1e-3

    zpad = np.zeros((8, 32, 32), dtype=np.uint8)
    zpad[:, 8:24, 8:24] = 180
    mz = ct_scroll_mask(zpad)
    assert mz.shape == zpad.shape and mz[4, 16, 16] and not mz[4, 0, 0]
    air = np.full((8, 32, 32), 20, dtype=np.uint8)
    air[:, 8:24, 8:24] = 160
    ma = ct_scroll_mask(air)
    assert ma.shape == air.shape and ma[4, 16, 16] and not ma[4, 0, 0]

    axis_pts = np.array([[0.0, 112.0, 112.0], [512.0, 112.0, 112.0]], dtype=np.float64)
    axis_file = tmp / "axis.json"
    axis_file.write_text(json.dumps(axis_pts.tolist()))
    mask_l4 = np.ones((32, 16, 16), dtype=bool)
    mask_u8 = tmp / "mask.u8"
    mask_l4.astype(np.uint8).tofile(mask_u8)

    radii = (52.0, 58.0, 82.0)
    rng = np.random.default_rng(7)
    base_emb = np.zeros((3, 32), dtype=np.float32)
    base_emb[0, 0] = 1.0
    base_emb[1, 1] = 1.0
    base_emb[2, 2] = 1.0

    def synth_tile(tile_box, tile_idx):
        (z0, z1), (y0, y1), (x0, x1) = tile_box
        Tz, Ty, Tx = z1 - z0, y1 - y0, x1 - x0
        zz = np.arange(z0, z1, dtype=np.float32)[:, None, None]
        yy = np.arange(y0, y1, dtype=np.float32)[None, :, None]
        xx = np.arange(x0, x1, dtype=np.float32)[None, None, :]
        dx = xx - 112.0
        dy = yy - 112.0
        r = np.sqrt(dx * dx + dy * dy)
        rn = np.maximum(r, 1e-4)
        ang = np.arctan2(dy, dx)
        q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        q = q.astype(np.float32)
        flip_s = -1.0 if (tile_idx % 2 == 1) else 1.0
        ph_off = float(rng.uniform(-3.0, 3.0))

        band = np.zeros((Tz, Ty, Tx), dtype=np.float32)
        emb = np.zeros((32, Tz, Ty, Tx), dtype=np.float32)
        phase = np.full((Tz, Ty, Tx), ph_off, dtype=np.float32)
        best_d = np.full((Tz, Ty, Tx), 1e9, dtype=np.float32)
        for wi, rad in enumerate(radii):
            d = np.abs(r - rad)
            val = np.exp(-0.5 * (d / 1.1) ** 2).astype(np.float32)
            open_cut = np.abs(ang) < 0.45
            val = np.where(open_cut, 0.0, val)
            if wi == 1:
                gap = (ang > 1.2) & (ang < 1.5) & (zz >= 40) & (zz <= 80)
                val = np.where(gap, 0.0, val)
            val = np.broadcast_to(val, (Tz, Ty, Tx))
            band = np.maximum(band, val)
            closer = (d < best_d) & (val > 0.05)
            best_d = np.where(closer, d, best_d)
            rot = q @ base_emb[wi]
            for c in range(32):
                emb[c] = np.where(closer, rot[c], emb[c])
            phase = np.where(closer, ph_off + flip_s * float(wi), phase)
        nrm = np.zeros((3, Tz, Ty, Tx), dtype=np.float32)
        nrm[0] = np.broadcast_to(dx / rn, (Tz, Ty, Tx))
        nrm[1] = np.broadcast_to(dy / rn, (Tz, Ty, Tx))
        return (
            torch.from_numpy(band),
            torch.from_numpy(nrm),
            torch.from_numpy(emb),
            torch.from_numpy(phase),
        )

    lib_path = hx / "runtime" / "bin" / "libunroll-stream.so"
    units = [
        ("unit_0", ((0, 224), (0, 224), (0, 224))),
        ("unit_1", ((128, 352), (0, 224), (0, 224))),
    ]
    for uname, ubox in units:
        starts = [positions(lo, hi, TILE, STEP) for lo, hi in ubox]
        keys = [
            (
                (z0, min(z0 + TILE, ubox[0][1])),
                (y0, min(y0 + TILE, ubox[1][1])),
                (x0, min(x0 + TILE, ubox[2][1])),
            )
            for z0 in starts[0]
            for y0 in starts[1]
            for x0 in starts[2]
        ]
        assert len(keys) >= 8

        def tstream(ks=keys):
            for idx, k in enumerate(ks):
                yield (k, *synth_tile(k, idx))

        gdir = tmp / "graphs" / uname
        udir = tmp / "units" / uname
        trace_unit_tiles(
            tstream(),
            ubox,
            starts,
            axis_pts,
            mask_l4,
            1,
            lib_path,
            gdir,
            udir,
            "SYN",
            "SCAN",
            9.362,
            min_nodes=20,
            min_votes=4,
            use_cuda_flow=False,
        )
        sb = gdir / "surfels.bin"
        assert graph_size_ok(sb), f"bad graph size {sb}"
        raw = sb.read_bytes()
        nsurf, npieces = struct.unpack_from("=qq", raw, 0)
        assert nsurf > 500 and npieces >= 3, f"got {nsurf} surfels, {npieces} pieces"
        sarr = np.frombuffer(raw, dtype=SURFEL_DTYPE, count=nsurf, offset=16)
        parr = np.frombuffer(raw, dtype="<i4", count=nsurf, offset=16 + nsurf * 60)

        r_s = np.hypot(sarr["x"] - 112.0, sarr["y"] - 112.0)
        wrap_id = np.argmin(np.abs(r_s[:, None] - np.array(radii)[None, :]), axis=1)
        w_cont = sarr["winding"].astype(np.float64) + sarr["theta"].astype(np.float64) / (2.0 * math.pi)
        w_med = [float(np.median(w_cont[wrap_id == wi])) for wi in range(3)]
        assert abs((w_med[1] - w_med[0]) - 1.0) < 0.15, f"touching wraps misordered: {w_med}"
        assert abs((w_med[2] - w_med[0]) - 2.0) < 0.15, f"multi-wrap jump failed: {w_med}"
        p_sets = [set(parr[(wrap_id == wi) & (parr >= 0)].tolist()) for wi in range(3)]
        assert p_sets[0] and p_sets[1] and p_sets[2], f"missing wrap pieces: {p_sets}"
        assert p_sets[0].isdisjoint(p_sets[1]), f"touching wraps merged: {p_sets}"
        assert p_sets[1].isdisjoint(p_sets[2]), f"outer wrap merged: {p_sets}"

    stitched = tmp / "stitched"
    subprocess.check_call(
        [
            str(hx / "runtime" / "bin" / "unroll-stitch"),
            "--unit",
            f"{tmp / 'graphs' / 'unit_0'}:0:224",
            "--unit",
            f"{tmp / 'graphs' / 'unit_1'}:128:352",
            "--axis",
            str(axis_file),
            "--mask",
            str(mask_u8),
            "--mask-dims",
            "32,16,16",
            "--sample",
            "SYN",
            "--scan",
            "SCAN",
            "--curl",
            "1",
            "--stride",
            "8",
            "--voxel",
            "9.362",
            "--min-nodes",
            "20",
            "--neighbours",
            "4",
            "--neighbours-trust",
            "--out",
            str(stitched),
        ],
        stdout=subprocess.DEVNULL,
    )
    rec = json.loads((stitched / "record.json").read_text())
    assert len(rec["pieces"]) >= 3, f"stitch emitted too few pieces: {rec}"

print("wsm golden passed")
PY
