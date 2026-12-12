#!/bin/sh
set -eu

here=$(pwd)
unroll/build.sh >/dev/null

python3 - "$here" <<'PY'
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

hx = Path(sys.argv[1])
sys.path.insert(0, str(hx / "unroll"))
sys.path.insert(0, str(hx / "unroll" / "wsm_cuda"))

from atlas_plan import positions
from plan import ct_scroll_mask
from stream import STEP, TILE, save_unit_meshes
from wsm_mesh import STRIDE, stitch_mesh_archives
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
        z_lin = np.linspace(0.0, float(Tz - 1), G, dtype=np.float32)
        for wi, rad in enumerate(radii):
            arc_step = 5.0 / rad
            a_center = float(math.atan2((0.5 * (y0 + y1)) - 112.0, (0.5 * (x0 + x1)) - 112.0))
            a_lin = a_center + (np.arange(G, dtype=np.float32) - 0.5 * (G - 1)) * arc_step
            zz, aa = np.meshgrid(z_lin, a_lin, indexing="ij")
            ang = np.arctan2(np.sin(aa), np.cos(aa))
            gx = 112.0 + rad * np.cos(ang)
            gy = 112.0 + rad * np.sin(ang)
            gz = z0 + zz
            lx = gx - x0
            ly = gy - y0
            lz = zz
            open_cut = np.abs(ang) < 0.45
            valid = (
                (~open_cut)
                & (lx >= -2.0)
                & (lx <= Tx + 1.0)
                & (ly >= -2.0)
                & (ly <= Ty + 1.0)
            )
            if wi == 1:
                gap = (ang > 1.2) & (ang < 1.5) & (gz >= 40.0) & (gz <= 80.0)
                valid &= ~gap
            if int(valid.sum()) < 24:
                continue
            pts = np.stack((lz, ly, lx), axis=-1).astype(np.float32)
            logits = np.where(valid, 4.0, -4.0).astype(np.float32)
            if tile_idx % 3 == 1:
                pts = pts.transpose(1, 0, 2)
                logits = logits.T
            if tile_idx % 2 == 1:
                pts = pts[::-1, ::-1].copy()
                logits = logits[::-1, ::-1].copy()
            pts_list.append(pts)
            val_list.append(logits)
            phi_list.append(ph_off + flip_s * float(wi))
            emb_list.append(q @ base_emb[wi])

        if not pts_list:
            return (
                torch.empty((0, G, G, 3), dtype=torch.float32),
                torch.empty((0, G, G), dtype=torch.float32),
                torch.empty((0,), dtype=torch.float32),
                torch.empty((0, 32), dtype=torch.float32),
            )
        return (
            torch.from_numpy(np.stack(pts_list, axis=0)),
            torch.from_numpy(np.stack(val_list, axis=0)),
            torch.tensor(phi_list, dtype=torch.float32),
            torch.from_numpy(np.stack(emb_list, axis=0)),
        )

    units = [
        ("unit_0", ((0, 224), (0, 224), (0, 224))),
        ("unit_1", ((128, 352), (0, 224), (0, 224))),
    ]
    mesh_files = []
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

        mfile = tmp / "meshes" / f"{uname}.npz"
        rfile = tmp / "units" / uname / "record.json"
        save_unit_meshes(
            tstream(),
            ubox,
            axis_pts,
            mask_l4,
            1,
            mfile,
            rfile,
            {"sample": "SYN", "volume": "SCAN", "voxel_um": 9.362, "chirality": 1},
        )
        mesh_files.append(mfile)

    pieces_dir = tmp / "pieces"
    lib_path = hx / "runtime" / "bin" / "libunroll-stream.so"
    rec = stitch_mesh_archives(
        mesh_files,
        axis_pts,
        1,
        "SYN",
        "SCAN",
        9.362,
        lib_path,
        pieces_dir,
        min_cells=40,
        min_votes=4,
    )
    assert rec["stride"] == STRIDE == 5
    assert rec["piece_count"] >= 3, f"expected >= 3 pieces, got {rec}"

    wrap_w = {0: [], 1: [], 2: []}
    wrap_pieces = {0: set(), 1: set(), 2: set()}
    for pmeta in rec["pieces"]:
        assert pmeta["stride"] == 5.0
        pdir = pieces_dir / pmeta["uuid"]
        px = np.array(Image.open(pdir / "x.tif"), dtype=np.float32)
        py = np.array(Image.open(pdir / "y.tif"), dtype=np.float32)
        phi = np.array(Image.open(pdir / "phi.tif"), dtype=np.float32)
        valid = np.isfinite(phi)
        assert valid.any()
        r_vals = np.hypot(px[valid] - 112.0, py[valid] - 112.0)
        wid = int(np.argmin(np.abs(float(np.median(r_vals)) - np.array(radii))))
        assert float(np.median(np.abs(r_vals - radii[wid]))) < 0.75, f"bad radius fit on wrap {wid}"
        wrap_w[wid].append(float(np.median(phi[valid])) / (2.0 * math.pi))
        wrap_pieces[wid].add(pmeta["uuid"])

    assert all(wrap_w[i] for i in range(3)), f"missing wraps: {wrap_w}"
    w_med = [float(np.median(wrap_w[i])) for i in range(3)]
    assert abs((w_med[1] - w_med[0]) - 1.0) < 0.25, f"touching wraps misordered: {w_med}"
    assert abs((w_med[2] - w_med[0]) - 2.0) < 0.25, f"multi-wrap jump failed: {w_med}"
    assert wrap_pieces[0].isdisjoint(wrap_pieces[1]) and wrap_pieces[1].isdisjoint(wrap_pieces[2])

    layout_dir = tmp / "layout_native"
    subprocess.check_call(
        [
            str(hx / "runtime" / "bin" / "unroll-layout"),
            "--pieces",
            str(pieces_dir),
            "--out",
            str(layout_dir),
            "--axis",
            str(axis_file),
            "--consensus-rounds",
            "2",
            "--consensus-min",
            "2.5",
            "--consensus-frac",
            "0",
            "--joint-radius",
            "48",
            "--joint-contacts",
            "10",
            "--pack-mm",
            "60",
            "--pack-tolerance",
            "0.2",
        ],
        stdout=subprocess.DEVNULL,
    )
    lstats = json.loads((layout_dir / "layout_stats.json").read_text())
    assert lstats["pieces"] >= 3 and lstats["area_cm2"] > 0.0, f"bad native layout: {lstats}"

    layout_py_dir = tmp / "layout_py"
    subprocess.check_call(
        [
            sys.executable,
            "-I",
            str(hx / "unroll" / "layout.py"),
            "--pieces",
            str(pieces_dir),
            "--out",
            str(layout_py_dir),
            "--axis",
            str(axis_file),
            "--consensus-rounds",
            "2",
            "--consensus-min",
            "2.5",
            "--consensus-frac",
            "0",
            "--joint-radius",
            "48",
            "--joint-contacts",
            "10",
            "--pack-mm",
            "60",
            "--pack-tolerance",
            "0.2",
        ],
        stdout=subprocess.DEVNULL,
    )
    pstats = json.loads((layout_py_dir / "layout_stats.json").read_text())
    assert pstats["pieces"] == lstats["pieces"], f"layout mismatch: {pstats} vs {lstats}"

print("wsm golden passed")
PY
