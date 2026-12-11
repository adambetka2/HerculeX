import argparse
import fcntl
import itertools
import json
import os
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_plan import CT, masked, positions
from trace_stream import ct_url, digest, native_log
from wsm_mesh import load_axis, make_blend_window, orient_patch_grid

TILE = 192
STEP = int(os.getenv("UNROLL_WSM_STEP", "144"))
PAD = 8


def _sample_enc_3d(vol_c, pts_zyx, padding_mode="zeros"):
    import torch
    from torch.nn import functional as F

    _c, d, h, w = vol_c.shape
    n = pts_zyx.shape[0]
    z = pts_zyx[:, 0] / max(d - 1, 1) * 2.0 - 1.0
    y = pts_zyx[:, 1] / max(h - 1, 1) * 2.0 - 1.0
    x = pts_zyx[:, 2] / max(w - 1, 1) * 2.0 - 1.0
    g = torch.stack((x, y, z), dim=-1).reshape(1, n, 1, 1, 3)
    samp = F.grid_sample(
        vol_c[None].float(), g, mode="bilinear", padding_mode=padding_mode, align_corners=True
    )
    return samp[0, :, :, 0, 0].transpose(0, 1)


def extract_tile_meshes(
    pts_zyx,
    valid_logits,
    phi_m,
    emb_m,
    origin,
    tile_shape,
    unit_box,
    axis,
    mask_l4,
    curl,
    enc_normal_zyx=None,
    enc_band_p=None,
    min_verts=24,
):
    import torch
    from torch.nn import functional as F

    if pts_zyx is None or pts_zyx.shape[0] == 0:
        return []
    oz, oy, ox = origin
    Tz, Ty, Tx = tile_shape
    e0 = [
        max(0, unit_box[0][0] - oz) if oz == unit_box[0][0] else PAD,
        max(0, unit_box[1][0] - oy) if oy == unit_box[1][0] else PAD,
        max(0, unit_box[2][0] - ox) if ox == unit_box[2][0] else PAD,
    ]
    e1 = [
        min(Tz, unit_box[0][1] - oz) if oz + Tz >= unit_box[0][1] else Tz - PAD,
        min(Ty, unit_box[1][1] - oy) if oy + Ty >= unit_box[1][1] else Ty - PAD,
        min(Tx, unit_box[2][1] - ox) if ox + Tx >= unit_box[2][1] else Tx - PAD,
    ]
    if e0[0] >= e1[0] or e0[1] >= e1[1] or e0[2] >= e1[2]:
        return []

    pts = pts_zyx.float()
    val_prob = valid_logits.float().sigmoid()
    val = val_prob >= 0.5
    if not val.any():
        return []

    m, gh, gw, _ = pts.shape
    if gh >= 2 and gw >= 2:
        v_quad = val[:, :-1, :-1] & val[:, 1:, :-1] & val[:, :-1, 1:] & val[:, 1:, 1:]
        if v_quad.any():
            e_r0 = pts[:, 1:, :-1] - pts[:, :-1, :-1]
            e_r1 = pts[:, 1:, 1:] - pts[:, :-1, 1:]
            e_c0 = pts[:, :-1, 1:] - pts[:, :-1, :-1]
            e_c1 = pts[:, 1:, 1:] - pts[:, 1:, :-1]
            lr0 = e_r0.norm(dim=-1)
            lr1 = e_r1.norm(dim=-1)
            lc0 = e_c0.norm(dim=-1)
            lc1 = e_c1.norm(dim=-1)
            nq = torch.cross(e_r0, e_c0, dim=-1)
            nlen = nq.norm(dim=-1)
            good_q = (
                v_quad
                & (lr0 >= 1.2)
                & (lr0 <= 11.5)
                & (lr1 >= 1.2)
                & (lr1 <= 11.5)
                & (lc0 >= 1.2)
                & (lc0 <= 11.5)
                & (lc1 >= 1.2)
                & (lc1 <= 11.5)
                & (nlen > 0.5)
            )
            if enc_normal_zyx is not None:
                q_mid = 0.25 * (
                    pts[:, :-1, :-1] + pts[:, 1:, :-1] + pts[:, :-1, 1:] + pts[:, 1:, 1:]
                )
                n_enc = F.normalize(
                    _sample_enc_3d(enc_normal_zyx, q_mid.reshape(-1, 3)).reshape(m, gh - 1, gw - 1, 3),
                    dim=-1,
                    eps=1e-6,
                )
                n_qu = nq / nlen.clamp_min(1e-6).unsqueeze(-1)
                good_q &= (n_qu * n_enc).sum(dim=-1).abs() >= 0.50
                if enc_band_p is not None:
                    q_bp = _sample_enc_3d(enc_band_p[None], q_mid.reshape(-1, 3)).reshape(m, gh - 1, gw - 1)
                    good_q &= q_bp >= 0.08
            keep_q = torch.zeros_like(val)
            keep_q[:, :-1, :-1] |= good_q
            keep_q[:, 1:, :-1] |= good_q
            keep_q[:, :-1, 1:] |= good_q
            keep_q[:, 1:, 1:] |= good_q
            val &= keep_q
            if not val.any():
                return []

    lz, ly, lx = pts[..., 0], pts[..., 1], pts[..., 2]
    gz, gy, gx = oz + lz, oy + ly, ox + lx
    val &= (
        (lz >= e0[0])
        & (lz < e1[0])
        & (ly >= e0[1])
        & (ly < e1[1])
        & (lx >= e0[2])
        & (lx < e1[2])
        & (gz >= unit_box[0][0])
        & (gz < unit_box[0][1])
        & (gy >= unit_box[1][0])
        & (gy < unit_box[1][1])
        & (gx >= unit_box[2][0])
        & (gx < unit_box[2][1])
    )
    if not val.any():
        return []

    pts_xyz_all = torch.stack((gx, gy, gz), dim=-1).cpu().numpy().astype(np.float32)
    pts_loc_all = pts.cpu().numpy().astype(np.float32)
    prob_all = val_prob.cpu().numpy().astype(np.float32)
    val_all = val.cpu().numpy()
    phi_all = phi_m.float().cpu().numpy().astype(np.float32)
    emb_all = emb_m.float().cpu().numpy().astype(np.float32)

    win_2d = make_blend_window(gh, power=2.0)
    int_lo = [oz > unit_box[0][0], oy > unit_box[1][0], ox > unit_box[2][0]]
    int_hi = [oz + Tz < unit_box[0][1], oy + Ty < unit_box[1][1], ox + Tx < unit_box[2][1]]

    out = []
    for wi in range(m):
        v = val_all[wi].copy()
        if not v.any():
            continue
        pxyz = pts_xyz_all[wi]
        if mask_l4 is not None:
            mz, my, mx = mask_l4.shape
            iz = np.clip(pxyz[:, :, 2].astype(np.int64) // 16, 0, mz - 1)
            iy = np.clip(pxyz[:, :, 1].astype(np.int64) // 16, 0, my - 1)
            ix = np.clip(pxyz[:, :, 0].astype(np.int64) // 16, 0, mx - 1)
            v &= mask_l4[iz, iy, ix]
            if not v.any():
                continue
        ploc = pts_loc_all[wi]
        d_wall = np.full((gh, gw), 12.0, dtype=np.float32)
        for ax in range(3):
            if int_lo[ax]:
                d_wall = np.minimum(d_wall, ploc[:, :, ax] - float(e0[ax]))
            if int_hi[ax]:
                d_wall = np.minimum(d_wall, float(e1[ax]) - ploc[:, :, ax])
        t_wall = np.clip(d_wall / 12.0, 0.0, 1.0)
        w_cube = np.maximum(0.5 - 0.5 * np.cos(np.pi * t_wall), 0.05).astype(np.float32)
        w_base = (win_2d * np.clip(prob_all[wi], 0.05, 1.0) * w_cube).astype(np.float32)

        lab, n_cc = ndi.label(v)
        for cc_id in range(1, n_cc + 1):
            cm = lab == cc_id
            if int(cm.sum()) < min_verts:
                continue
            wt = np.where(cm, w_base, 0.0).astype(np.float32)
            p_clean = np.where(cm[:, :, None], pxyz, 0.0).astype(np.float32)
            p_ori, w_ori = orient_patch_grid(p_clean, wt, axis, curl)
            out.append(
                {
                    "pts": p_ori,
                    "weight": w_ori,
                    "phi_m": float(phi_all[wi]),
                    "emb_m": emb_all[wi],
                }
            )
    return out


def save_unit_meshes(tile_iter, unit_box, axis, mask_l4, curl, mesh_path, record_path, meta):
    t0 = time.monotonic()
    pts_list = []
    w_list = []
    phi_list = []
    emb_list = []
    tid_list = []
    n_tiles = 0
    for tid, item in enumerate(tile_iter):
        n_tiles += 1
        tile_box, pts_zyx, valid_logits, phi_m, emb_m = item[:5]
        enc_n = item[5] if len(item) > 5 else None
        enc_b = item[6] if len(item) > 6 else None
        origin = tuple(lo for lo, _ in tile_box)
        tile_shape = tuple(hi - lo for lo, hi in tile_box)
        extracted = extract_tile_meshes(
            pts_zyx,
            valid_logits,
            phi_m,
            emb_m,
            origin,
            tile_shape,
            unit_box,
            axis,
            mask_l4,
            curl,
            enc_normal_zyx=enc_n,
            enc_band_p=enc_b,
        )
        del pts_zyx, valid_logits, phi_m, emb_m, enc_n, enc_b
        for patch in extracted:
            pts_list.append(patch["pts"])
            w_list.append(patch["weight"])
            phi_list.append(patch["phi_m"])
            emb_list.append(patch["emb_m"])
            tid_list.append(tid)

    if pts_list:
        pts_arr = np.stack(pts_list, axis=0).astype(np.float32)
        w_arr = np.stack(w_list, axis=0).astype(np.float16)
        phi_arr = np.asarray(phi_list, dtype=np.float32)
        emb_arr = np.stack(emb_list, axis=0).astype(np.float16)
        tid_arr = np.asarray(tid_list, dtype=np.int32)
    else:
        pts_arr = np.empty((0, 49, 49, 3), dtype=np.float32)
        w_arr = np.empty((0, 49, 49), dtype=np.float16)
        phi_arr = np.empty((0,), dtype=np.float32)
        emb_arr = np.empty((0, 32), dtype=np.float16)
        tid_arr = np.empty((0,), dtype=np.int32)

    mesh_path = Path(mesh_path)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        mesh_path,
        pts=pts_arr,
        weight=w_arr,
        phi_m=phi_arr,
        emb_m=emb_arr,
        tile_id=tid_arr,
    )
    record = dict(meta)
    record.update(
        tiles=n_tiles,
        patches=len(pts_list),
        stride=5,
        seconds=time.monotonic() - t0,
    )
    record_path = Path(record_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wsm: {n_tiles} tiles -> {len(pts_list)} meshes ({time.monotonic() - t0:.2f}s)", flush=True)


def _pad8(arr):
    dz = (-arr.shape[1]) % 8
    dy = (-arr.shape[2]) % 8
    dx = (-arr.shape[3]) % 8
    if dz == 0 and dy == 0 and dx == 0:
        return arr
    return np.pad(arr, ((0, 0), (0, dz), (0, dy), (0, dx)), mode="edge")


def run(args):
    import torch
    from wsm_model import load_wsm
    from wsm_weights import library_root, resolve_weights

    if not torch.cuda.is_available():
        raise RuntimeError("WSM mode requires a CUDA GPU")
    cfg = json.loads((args.work / "scan.json").read_text())
    units = json.loads((args.work / "units_plan.json").read_text())
    by_name = {u["name"]: u for u in units}
    names = list(dict.fromkeys(args.names or by_name))
    if any(n not in by_name or Path(n).name != n for n in names):
        raise ValueError("unknown or invalid unit name")
    chosen = [u for u in units if u["name"] in names]

    bins = HERE.parents[1] / "runtime" / "bin"
    ctlib = bins / "libatlas-ct.so"
    weights = resolve_weights(args.weights, fetch=True)
    mask_path = args.work / "papyrus_mask_L4.npy"
    if not mask_path.exists():
        mask_path = args.work / "papyrus_mask_L4.npz"
    ct_src = cfg.get("ct_url") or ct_url(library_root() / "catalog" / "metadata.json", cfg)
    signature = digest(
        [
            ctlib,
            Path(__file__),
            HERE.parent / "wsm_model.py",
            HERE.parent / "wsm_weights.py",
            HERE.parent / "wsm_mesh.py",
            HERE.parent / "atlas_plan.py",
            mask_path,
            args.work / "axis.json",
        ],
        ["wsm-direct-mesh", ct_src, weights.name, TILE, STEP, cfg, units],
    )
    pending = []
    for unit in chosen:
        record = args.set_dir / "units" / unit["name"] / "record.json"
        mesh_file = args.set_dir / "meshes" / f"{unit['name']}.npz"
        if record.exists() and mesh_file.is_file() and mesh_file.stat().st_size > 0:
            try:
                if json.loads(record.read_text()).get("prediction_method") == signature:
                    continue
            except ValueError:
                pass
        pending.append(unit)
    if not pending:
        return

    if mask_path.suffix == ".npz":
        with np.load(mask_path) as packed:
            mask = np.unpackbits(
                packed["mask"], axis=-1, count=int(packed["shape"][-1])
            ).view(bool)
    else:
        mask = np.load(mask_path, mmap_mode="r").astype(bool, copy=False)

    axis = load_axis(args.work / "axis.json")
    batch_sz = max(1, min(3, int(os.getenv("UNROLL_WSM_BATCH", "1"))))
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cudnn.benchmark = False
    model = load_wsm(weights, device="cuda", fetch=False)

    scan = CT(ctlib, ct_src, 16)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        boxes = [tuple((u[a + "0"], u[a + "1"]) for a in "zyx") for u in pending]
        unit_tiles = []
        all_keys = []
        for box in boxes:
            starts = [positions(lo, hi, TILE, STEP) for lo, hi in box]
            keys = []
            for z0, y0, x0 in itertools.product(*starts):
                key = (
                    (z0, min(z0 + TILE, box[0][1])),
                    (y0, min(y0 + TILE, box[1][1])),
                    (x0, min(x0 + TILE, box[2][1])),
                )
                if masked(mask, key):
                    keys.append(key)
            unit_tiles.append(keys)
            all_keys.extend(keys)
        scan.plan(all_keys, mask)

        def fetch_batch(group):
            sz = max(k[0][1] - k[0][0] for k in group)
            sy = max(k[1][1] - k[1][0] for k in group)
            sx = max(k[2][1] - k[2][0] for k in group)
            buf = np.zeros((len(group), sz, sy, sx), dtype=np.uint8)
            valid = scan.prepare(group, buf)
            if not valid:
                return [], None
            arr = _pad8(buf[: len(valid)])
            return valid, torch.from_numpy(arr).pin_memory()

        with torch.inference_mode():
            for unit, box, keys in zip(pending, boxes, unit_tiles, strict=True):
                name = unit["name"]
                log = args.set_dir / "logs" / f"{name}.trace.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                start = time.monotonic()
                groups = []
                cur = []
                cur_sh = None
                for k in keys:
                    sh = (k[0][1] - k[0][0], k[1][1] - k[1][0], k[2][1] - k[2][0])
                    if cur and (sh != cur_sh or len(cur) >= batch_sz):
                        groups.append(cur)
                        cur = []
                    cur.append(k)
                    cur_sh = sh
                if cur:
                    groups.append(cur)

                def tile_stream(groups=groups):
                    ahead = 6
                    futs = deque(pool.submit(fetch_batch, g) for g in groups[:ahead])
                    for i, _ in enumerate(groups):
                        valid, host = futs.popleft().result()
                        if i + ahead < len(groups):
                            futs.append(pool.submit(fetch_batch, groups[i + ahead]))
                        if not valid:
                            continue
                        inp = host.to("cuda", non_blocking=True)
                        with torch.autocast("cuda", dtype=amp_dtype):
                            enc = model.encode_cube(inp)
                            for j, key in enumerate(valid):
                                tz = key[0][1] - key[0][0]
                                ty = key[1][1] - key[1][0]
                                tx = key[2][1] - key[2][0]
                                enc_j = {k: v[j : j + 1] for k, v in enc.items()}
                                inf = model.infer_encoded_cube(
                                    enc_j, valid_bounds=(tz, ty, tx), residual_pass=True
                                )
                                if (
                                    inf["pred"] is None
                                    and float(enc_j["band_p"][0, 0, :tz, :ty, :tx].max().item()) >= 0.30
                                ):
                                    inf = model.infer_encoded_cube(
                                        enc_j,
                                        valid_bounds=(tz, ty, tx),
                                        band_thresh=0.30,
                                        residual_pass=True,
                                    )
                                if inf["pred"] is not None:
                                    pred = inf["pred"]
                                    yield (
                                        key,
                                        pred["pts_33"],
                                        pred["valid_33"],
                                        pred["phi_m"],
                                        pred["emb_m"],
                                        enc_j["normal_zyx"][0],
                                        enc_j["band_p"][0, 0],
                                    )
                                del enc_j, inf
                        del inp, enc

                with tempfile.TemporaryDirectory(dir=args.set_dir) as tmp:
                    stage = Path(tmp)
                    meta = {
                        "sample": cfg["scroll"],
                        "volume": cfg["scan"],
                        "voxel_um": float(cfg["voxel_um"]),
                        "chirality": int(cfg["curl"]),
                        "prediction_method": signature,
                    }
                    with native_log(log):
                        save_unit_meshes(
                            tile_stream(),
                            box,
                            axis,
                            mask,
                            int(cfg["curl"]),
                            stage / "meshes.npz",
                            stage / "record.json",
                            meta,
                        )
                    dest = args.set_dir / "units" / name
                    meshes = args.set_dir / "meshes"
                    dest.mkdir(parents=True, exist_ok=True)
                    meshes.mkdir(parents=True, exist_ok=True)
                    (dest / "record.json").unlink(missing_ok=True)
                    (stage / "meshes.npz").replace(meshes / f"{name}.npz")
                    (stage / "record.json").replace(dest / "record.json")
                print(
                    f"{name} {time.monotonic() - start:.2f}s tiles {len(keys)} CT chunks {scan.fetched}",
                    flush=True,
                )
    finally:
        pool.shutdown(wait=True)
        scan.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--set-dir", required=True, type=Path)
    parser.add_argument("--weights", default=None)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    args.set_dir.mkdir(parents=True, exist_ok=True)
    with (args.set_dir / ".wsm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


if __name__ == "__main__":
    main()
