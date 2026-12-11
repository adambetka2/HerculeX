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
from wsm_model import AtlasSurfaceModel, canonical_frame_torch, load_wsm
from wsm_weights import export_checkpoint, has_mesh_weights, load_safetensors, save_safetensors

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)

    base = AtlasSurfaceModel().state_dict()
    model_sd = {k: v.clone() for k, v in base.items()}
    model_sd["winding.atlas.backbone.down_projection.stem.convs.0.all_modules.0.weight"] = torch.zeros(1)
    model_sd["winding.atlas.backbone.mask_token"] = torch.zeros(1, 1, 480)
    ema_sd = {
        "_orig_mod.module.winding.atlas.decoder.band.bias": torch.tensor([0.75]),
        "_orig_mod.coarse_delta.bias": torch.tensor([0.1, -0.2, 0.3]),
    }
    raw_pt = tmp / "fake_wsm.pt"
    torch.save({"model": model_sd, "ema": ema_sd, "opt": {"step": 1}}, raw_pt)
    st_path = tmp / "wsm-v4.safetensors"
    export_checkpoint(raw_pt, st_path, verify_sha=False)
    assert has_mesh_weights(st_path)
    loaded = load_safetensors(st_path)
    assert "uv_query" in loaded and "blocks.0.self_qkv.weight" in loaded
    assert "winding.atlas.backbone.mask_token" not in loaded
    assert not any(".all_modules." in k for k in loaded)
    assert abs(float(loaded["winding.atlas.decoder.band.bias"].item()) - 0.75) < 1e-6
    assert torch.allclose(loaded["coarse_delta.bias"], torch.tensor([0.1, -0.2, 0.3]), atol=1e-6)
    assert loaded["winding.atlas.decoder.band.weight"].dtype == torch.bfloat16
    assert loaded["blocks.0.self_qkv.weight"].dtype == torch.bfloat16
    assert loaded["coarse_delta.weight"].dtype == torch.float32
    assert loaded["uv_query"].dtype == torch.float32
    assert loaded["winding.atlas.backbone.blocks.0.rope_embed.radii"].dtype == torch.float32
    stale_path = tmp / "stale.safetensors"
    save_safetensors({k: v for k, v in loaded.items() if k.startswith("winding.")}, stale_path)
    assert not has_mesh_weights(stale_path)
    m = load_wsm(st_path, device="cpu", fetch=False)
    with torch.inference_mode():
        enc = m.encode_cube(torch.randint(0, 255, (1, 16, 16, 16), dtype=torch.uint8))
        assert tuple(enc["band_p"].shape) == (1, 1, 16, 16, 16)
        assert tuple(enc["normal_zyx"].shape) == (1, 3, 16, 16, 16)
        assert tuple(enc["embedding"].shape) == (1, 32, 16, 16, 16)
        assert tuple(enc["phase"].shape) == (1, 1, 16, 16, 16)
        cube_idx = torch.zeros(2, dtype=torch.long)
        anchor = torch.tensor([[8.0, 6.0, 8.0], [8.0, 10.0, 8.0]])
        frame = canonical_frame_torch(torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))
        dec = m.decode_windings(enc, cube_idx, anchor, frame)
        assert tuple(dec["pts_33"].shape) == (2, 49, 49, 3)
        assert tuple(dec["valid_33"].shape) == (2, 49, 49)
        assert torch.isfinite(dec["pts_33"]).all() and torch.isfinite(dec["valid_33"]).all()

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
        q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        q = q.astype(np.float32)
        flip_s = -1.0 if (tile_idx % 2 == 1) else 1.0
        ph_off = float(rng.uniform(-3.0, 3.0))

        G = 49
        pts_list = []
        val_list = []
        phi_list = []
        emb_list = []
        nrm_list = []
        z_lin = np.linspace(0.0, float(Tz - 1), G, dtype=np.float32)
        a_lin = np.linspace(-math.pi, math.pi, G, dtype=np.float32)
        zz, aa = np.meshgrid(z_lin, a_lin, indexing="ij")
        for wi, rad in enumerate(radii):
            gx = 112.0 + rad * np.cos(aa)
            gy = 112.0 + rad * np.sin(aa)
            gz = z0 + zz
            lx = gx - x0
            ly = gy - y0
            lz = zz
            open_cut = np.abs(aa) < 0.45
            valid = (
                (~open_cut)
                & (lx >= -2.0)
                & (lx <= Tx + 1.0)
                & (ly >= -2.0)
                & (ly <= Ty + 1.0)
            )
            if wi == 1:
                gap = (aa > 1.2) & (aa < 1.5) & (gz >= 40.0) & (gz <= 80.0)
                valid &= ~gap
            if not valid.any():
                continue
            pts = np.stack((lz, ly, lx), axis=-1).astype(np.float32)
            logits = np.where(valid, 4.0, -4.0).astype(np.float32)
            pts_list.append(pts)
            val_list.append(logits)
            phi_list.append(ph_off + flip_s * float(wi))
            emb_list.append(q @ base_emb[wi])
            a_med = float(np.arctan2(np.sin(aa[valid]).mean(), np.cos(aa[valid]).mean()))
            nrm_list.append([0.0, math.sin(a_med), math.cos(a_med)])

        if not pts_list:
            return (
                torch.empty((0, G, G, 3), dtype=torch.float32),
                torch.empty((0, G, G), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
                torch.empty((0, 32), dtype=torch.float32),
                torch.empty((0, 3, 3), dtype=torch.float32),
            )
        frames = canonical_frame_torch(torch.tensor(nrm_list, dtype=torch.float32))
        return (
            torch.from_numpy(np.stack(pts_list, axis=0)),
            torch.from_numpy(np.stack(val_list, axis=0)),
            torch.tensor(phi_list, dtype=torch.float32),
            torch.from_numpy(np.stack(emb_list, axis=0)),
            frames,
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
