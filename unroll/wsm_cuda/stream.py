import argparse
import ctypes as ct
import fcntl
import itertools
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_plan import CT, masked, positions
from trace_stream import ct_url, digest, graph_size_ok, native_log

TILE = 192
STEP = 160
PAD = 8
STRIDE = 8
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


def load_axis(path):
    pts = np.asarray(json.loads(Path(path).read_text()), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"invalid axis file {path}")
    return pts[np.argsort(pts[:, 0])]


def axis_center(axis, z):
    zf = np.asarray(z, dtype=np.float64)
    cx = np.interp(zf, axis[:, 0], axis[:, 1])
    cy = np.interp(zf, axis[:, 0], axis[:, 2])
    return cx, cy


def seam_turns(a, b):
    return -int(round((float(b) - float(a)) / (2.0 * math.pi)))


def _wrap_diff(a, b):
    d = b - a
    return d - 2.0 * math.pi * round(d / (2.0 * math.pi))


def tile_core_box(tile_box, axis_starts, tile, unit_box):
    core = []
    for d in range(3):
        lo, hi = tile_box[d]
        starts = axis_starts[d]
        idx = starts.index(lo)
        c0 = unit_box[d][0] if idx == 0 else (starts[idx - 1] + tile + lo) // 2
        c1 = unit_box[d][1] if idx + 1 == len(starts) else (lo + tile + starts[idx + 1]) // 2
        core.append((max(unit_box[d][0], c0), min(unit_box[d][1], c1)))
    return tuple(core)


def extract_tile_mesh_surfels(
    pts_zyx, valid_logits, phi_m, emb_m, frame_zyx, origin, tile_shape, unit_box, core_box, axis, mask_l4, stride=STRIDE
):
    import torch
    from wsm_model import grid_normals_torch

    if pts_zyx is None or pts_zyx.shape[0] == 0:
        return None
    oz, oy, ox = origin
    Tz, Ty, Tx = tile_shape
    e0 = [
        max(0, unit_box[0][0] - oz) if oz == unit_box[0][0] else min(PAD, max(0, core_box[0][0] - oz)),
        max(0, unit_box[1][0] - oy) if oy == unit_box[1][0] else min(PAD, max(0, core_box[1][0] - oy)),
        max(0, unit_box[2][0] - ox) if ox == unit_box[2][0] else min(PAD, max(0, core_box[2][0] - ox)),
    ]
    e1 = [
        min(Tz, unit_box[0][1] - oz) if oz + Tz >= unit_box[0][1] else max(Tz - PAD, min(Tz, core_box[0][1] - oz)),
        min(Ty, unit_box[1][1] - oy) if oy + Ty >= unit_box[1][1] else max(Ty - PAD, min(Ty, core_box[1][1] - oy)),
        min(Tx, unit_box[2][1] - ox) if ox + Tx >= unit_box[2][1] else max(Tx - PAD, min(Tx, core_box[2][1] - ox)),
    ]
    if e0[0] >= e1[0] or e0[1] >= e1[1] or e0[2] >= e1[2]:
        return None

    pts = pts_zyx.float()
    val_prob = valid_logits.float().sigmoid()
    val = val_prob > 0.5
    if not val.any():
        return None
    n_zyx = grid_normals_torch(pts, frame_zyx[:, 2].float(), valid=val)

    if pts.shape[1] >= 2 and pts.shape[2] >= 2:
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
            n_q_len = torch.cross(e_r0, e_c0, dim=-1).norm(dim=-1)
            good_q = (
                v_quad
                & (lr0 >= 1.0)
                & (lr0 <= 14.0)
                & (lr1 >= 1.0)
                & (lr1 <= 14.0)
                & (lc0 >= 1.0)
                & (lc0 <= 14.0)
                & (lc1 >= 1.0)
                & (lc1 <= 14.0)
                & (n_q_len > 0.5)
            )
            keep_q = torch.zeros_like(val)
            keep_q[:, :-1, :-1] |= good_q
            keep_q[:, 1:, :-1] |= good_q
            keep_q[:, :-1, 1:] |= good_q
            keep_q[:, 1:, 1:] |= good_q
            val = val & keep_q
            if not val.any():
                return None

    lz, ly, lx = pts[..., 0], pts[..., 1], pts[..., 2]
    gz = oz + lz
    gy = oy + ly
    gx = ox + lx
    keep = (
        val
        & (lz >= e0[0])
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
    idx = torch.nonzero(keep, as_tuple=False)
    if idx.numel() == 0:
        return None
    wi = idx[:, 0]
    rr = idx[:, 1]
    cc = idx[:, 2]
    gz_k = gz[wi, rr, cc]
    gy_k = gy[wi, rr, cc]
    gx_k = gx[wi, rr, cc]
    n_k = n_zyx[wi, rr, cc]
    nx_k, ny_k, nz_k = n_k[:, 2], n_k[:, 1], n_k[:, 0]
    sc_k = val_prob[wi, rr, cc]

    order = torch.argsort(sc_k, descending=True)
    wi = wi[order]
    gz_k, gy_k, gx_k = gz_k[order], gy_k[order], gx_k[order]
    nx_k, ny_k, nz_k = nx_k[order], ny_k[order], nz_k[order]
    sc_k = sc_k[order]

    cz = torch.div(gz_k.long(), stride, rounding_mode="floor")
    cy = torch.div(gy_k.long(), stride, rounding_mode="floor")
    cx = torch.div(gx_k.long(), stride, rounding_mode="floor")
    cell_key = (wi.long() << 48) | ((cz & 0xFFFF) << 32) | ((cy & 0xFFFF) << 16) | (cx & 0xFFFF)
    uniq, inv = torch.unique(cell_key, return_inverse=True)
    dev = sc_k.device
    first = torch.full((uniq.shape[0],), wi.shape[0], dtype=torch.long, device=dev)
    first.scatter_reduce_(0, inv, torch.arange(wi.shape[0], device=dev), reduce="amin", include_self=True)
    sel = first[first < wi.shape[0]]
    if sel.numel() == 0:
        return None

    wi_sel = wi[sel]
    pos = torch.stack((gx_k[sel], gy_k[sel], gz_k[sel]), dim=-1).cpu().numpy().astype(np.float32)
    nrm_np = torch.stack((nx_k[sel], ny_k[sel], nz_k[sel]), dim=-1).cpu().numpy().astype(np.float32)
    sc_np = sc_k[sel].cpu().numpy().astype(np.float32)
    emb_np = emb_m.float()[wi_sel].cpu().numpy().astype(np.float32)
    ph_np = phi_m.float()[wi_sel].cpu().numpy().astype(np.float32)
    sheet_np = wi_sel.cpu().numpy().astype(np.int32)

    if mask_l4 is not None:
        mz, my, mx = mask_l4.shape
        iz = np.clip(pos[:, 2].astype(np.int64) // 16, 0, mz - 1)
        iy = np.clip(pos[:, 1].astype(np.int64) // 16, 0, my - 1)
        ix = np.clip(pos[:, 0].astype(np.int64) // 16, 0, mx - 1)
        mkeep = mask_l4[iz, iy, ix]
        if not mkeep.any():
            return None
        pos, nrm_np, sc_np, emb_np, ph_np, sheet_np = (
            pos[mkeep],
            nrm_np[mkeep],
            sc_np[mkeep],
            emb_np[mkeep],
            ph_np[mkeep],
            sheet_np[mkeep],
        )

    acx, acy = axis_center(axis, pos[:, 2])
    rx = pos[:, 0] - acx
    ry = pos[:, 1] - acy
    flip = (nrm_np[:, 0] * rx + nrm_np[:, 1] * ry) < 0.0
    nrm_np[flip] = -nrm_np[flip]
    theta = np.arctan2(ry, rx).astype(np.float32)
    core = (
        (pos[:, 2] >= core_box[0][0])
        & (pos[:, 2] < core_box[0][1])
        & (pos[:, 1] >= core_box[1][0])
        & (pos[:, 1] < core_box[1][1])
        & (pos[:, 0] >= core_box[2][0])
        & (pos[:, 0] < core_box[2][1])
    )
    return {
        "pos": pos,
        "nrm": nrm_np,
        "score": sc_np,
        "theta": theta,
        "emb": emb_np,
        "phase": ph_np,
        "sheet": sheet_np,
        "core": core,
    }


def _uf_find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def build_tile_graph(pos, nrm, theta, emb, phase, core, curl, sheet=None):
    n = len(pos)
    if n == 0:
        return None
    tree = cKDTree(pos)
    pairs = tree.query_pairs(18.0 if sheet is not None else 15.0, output_type="ndarray")
    direct_u = np.empty(0, dtype=np.int32)
    direct_v = np.empty(0, dtype=np.int32)
    direct_c = np.empty(0, dtype=np.float32)
    if len(pairs):
        u, v = pairs[:, 0], pairs[:, 1]
        ndot = (nrm[u] * nrm[v]).sum(axis=1)
        if sheet is not None:
            ok = (sheet[u] == sheet[v]) & (ndot >= 0.45)
            if ok.any():
                direct_u = u[ok].astype(np.int32)
                direct_v = v[ok].astype(np.int32)
                direct_c = np.maximum(0.5, ndot[ok]).astype(np.float32)
        else:
            cos_e = (emb[u] * emb[v]).sum(axis=1)
            dphi = np.abs(phase[v] - phase[u])
            dp = pos[v] - pos[u]
            nmid = 0.5 * (nrm[u] + nrm[v])
            dn = np.abs((dp * nmid).sum(axis=1))
            ok = (cos_e >= 0.55) & (dphi <= 0.35) & (ndot >= 0.55) & (dn <= 4.5)
            if ok.any():
                direct_u = u[ok].astype(np.int32)
                direct_v = v[ok].astype(np.int32)
                direct_c = cos_e[ok].astype(np.float32)

    parent = list(range(n))
    tref = theta.astype(np.float64).tolist()
    tmin = [0.0] * n
    tmax = [0.0] * n
    if len(direct_u):
        ord_e = np.argsort(-direct_c)
        for idx in ord_e:
            a = int(direct_u[idx])
            b = int(direct_v[idx])
            ra = _uf_find(parent, a)
            rb = _uf_find(parent, b)
            if ra == rb:
                continue
            shift = _wrap_diff(tref[ra], tref[rb])
            nlo = min(tmin[ra], shift + tmin[rb])
            nhi = max(tmax[ra], shift + tmax[rb])
            if nhi - nlo >= 1.2:
                continue
            parent[rb] = ra
            tmin[ra] = nlo
            tmax[ra] = nhi

    roots = np.array([_uf_find(parent, i) for i in range(n)], dtype=np.int32)
    uniq, pid = np.unique(roots, return_inverse=True)
    npatch = len(uniq)
    pid = pid.astype(np.int32)

    patch_theta = np.zeros(npatch, dtype=np.float32)
    patch_size = np.zeros(npatch, dtype=np.int32)
    patch_emb = np.zeros((npatch, emb.shape[1]), dtype=np.float32)
    patch_phase = np.zeros(npatch, dtype=np.float32)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    sc = np.bincount(pid, weights=cos_t, minlength=npatch)
    ss = np.bincount(pid, weights=sin_t, minlength=npatch)
    patch_theta = np.arctan2(ss, sc).astype(np.float32)
    core_cnt = np.bincount(pid, weights=core.astype(np.int32), minlength=npatch).astype(np.int32)
    patch_size = np.maximum(1, core_cnt)
    np.add.at(patch_emb, pid, emb)
    enorm = np.linalg.norm(patch_emb, axis=1, keepdims=True)
    patch_emb /= np.maximum(enorm, 1e-6)
    order_p = np.argsort(pid)
    splits = np.searchsorted(pid[order_p], np.arange(npatch + 1))
    patch_sheet = np.full(npatch, -1, dtype=np.int32)
    for p in range(npatch):
        members = order_p[splits[p] : splits[p + 1]]
        patch_phase[p] = float(np.median(phase[members]))
        if sheet is not None:
            patch_sheet[p] = int(sheet[members[0]])

    terms = []
    if len(direct_u):
        pa = pid[direct_u]
        pb = pid[direct_v]
        diff = pa != pb
        if diff.any():
            for a, b, u0, v0, c0 in zip(
                pa[diff], pb[diff], direct_u[diff], direct_v[diff], direct_c[diff], strict=True
            ):
                ta, tb = float(theta[u0]), float(theta[v0])
                off = curl * (
                    seam_turns(ta, tb)
                    + seam_turns(patch_theta[a], ta)
                    - seam_turns(patch_theta[b], tb)
                )
                w = 8.0 * float(c0)
                terms.append((int(a), int(b), int(off), w, w, 0))

    mutexes = set()
    ord_acc = defaultdict(lambda: [0, 0.0, 0.0])
    bridge_acc = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    if npatch > 1:
        su_parts = []
        sv_parts = []
        if sheet is not None:
            p_lists = [order_p[splits[p] : splits[p + 1]] for p in range(npatch)]
            p_pos = [pos[idx] for idx in p_lists]
            p_min = np.array([arr.min(axis=0) for arr in p_pos], dtype=np.float32)
            p_max = np.array([arr.max(axis=0) for arr in p_pos], dtype=np.float32)
            p_trees = [cKDTree(arr) for arr in p_pos]
            for pa in range(npatch):
                for pb in range(pa + 1, npatch):
                    if np.any(p_min[pa] - p_max[pb] > 48.0) or np.any(p_min[pb] - p_max[pa] > 48.0):
                        continue
                    k_b = min(4, len(p_lists[pb]))
                    dists, nbrs = p_trees[pb].query(p_pos[pa], k=k_b, distance_upper_bound=48.0)
                    if k_b == 1:
                        dists = dists[:, None]
                        nbrs = nbrs[:, None]
                    ok = np.isfinite(dists) & (nbrs < len(p_lists[pb])) & (dists > 0.5)
                    if ok.any():
                        ia = np.broadcast_to(p_lists[pa][:, None], nbrs.shape)[ok]
                        ib = p_lists[pb][nbrs[ok]]
                        su_parts.append(ia.astype(np.int32))
                        sv_parts.append(ib.astype(np.int32))
        else:
            k_q = min(16, n)
            if k_q > 1:
                dists, nbrs = tree.query(pos, k=k_q, distance_upper_bound=48.0)
                src = np.repeat(np.arange(n, dtype=np.int32), k_q)
                dst = nbrs.reshape(-1)
                dist = dists.reshape(-1)
                valid = (dst < n) & (dst > src) & np.isfinite(dist) & (dist > 0.5)
                if valid.any():
                    su_parts.append(src[valid])
                    sv_parts.append(dst[valid].astype(np.int32))
        if su_parts:
            su = np.concatenate(su_parts)
            sv = np.concatenate(sv_parts)
            pu = pid[su]
            pv = pid[sv]
            diff = pu != pv
            if diff.any():
                su, sv, pu, pv = su[diff], sv[diff], pu[diff], pv[diff]
                ndot = (nrm[su] * nrm[sv]).sum(axis=1)
                dp = pos[sv] - pos[su]
                dn = (dp * nrm[su]).sum(axis=1)
                lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)
                cos_p = (patch_emb[pu] * patch_emb[pv]).sum(axis=1)
                dph_p = patch_phase[pv] - patch_phase[pu]

                bmask = (
                    (cos_p >= 0.65)
                    & (np.abs(dph_p) <= 0.25)
                    & (ndot >= 0.70)
                    & (np.abs(dn) <= 3.5)
                    & (lat2 >= 4.0 * dn * dn)
                )
                if bmask.any():
                    for a, b, u0, v0, c0 in zip(
                        pu[bmask], pv[bmask], su[bmask], sv[bmask], cos_p[bmask], strict=True
                    ):
                        key = (int(a), int(b)) if a < b else (int(b), int(a))
                        acc = bridge_acc[key]
                        acc[0] += 1
                        acc[1] += float(c0)
                        acc[2] = float(theta[u0] if a < b else theta[v0])
                        acc[3] = float(theta[v0] if a < b else theta[u0])

                diff_sheet = (
                    (patch_sheet[pu] != patch_sheet[pv]) if sheet is not None else np.ones(len(pu), dtype=bool)
                )
                stacked_geom = diff_sheet & (np.abs(dn) >= 3.5) & (lat2 <= 144.0)
                omask = (
                    diff_sheet
                    & ((cos_p <= 0.30) | (np.abs(dph_p) >= 0.55) | stacked_geom)
                    & (ndot >= 0.70)
                    & (np.abs(dn) >= 2.0)
                    & (np.abs(dn) <= 45.0)
                    & (lat2 <= 256.0)
                )
                if omask.any():
                    for a, b, d_n, d_ph in zip(
                        pu[omask], pv[omask], dn[omask], dph_p[omask], strict=True
                    ):
                        lo, hi = (int(a), int(b)) if d_n > 0 else (int(b), int(a))
                        signed_dph = float(d_ph if d_n > 0 else -d_ph)
                        mutexes.add((lo, hi) if lo < hi else (hi, lo))
                        acc = ord_acc[(lo, hi)]
                        acc[0] += 1
                        acc[1] += abs(float(d_n))
                        acc[2] += signed_dph

    for (a, b), (cnt, csum, ta, tb) in bridge_acc.items():
        if cnt < 2:
            continue
        off = curl * (
            seam_turns(ta, tb)
            + seam_turns(patch_theta[a], ta)
            - seam_turns(patch_theta[b], tb)
        )
        w = 3.0 * csum
        terms.append((a, b, int(off), w, w, 1))

    pos_votes = 0
    neg_votes = 0
    for (lo, hi), (cnt, dsum, psum) in ord_acc.items():
        if cnt < 2:
            continue
        pm = psum / cnt
        if abs(pm) >= 0.55:
            if pm > 0:
                pos_votes += cnt
            else:
                neg_votes += cnt
    tot_votes = pos_votes + neg_votes
    consensus = max(pos_votes, neg_votes) / tot_votes if tot_votes else 0.0
    sign_t = 1.0 if pos_votes >= neg_votes else -1.0

    for (lo, hi), (cnt, dsum, psum) in ord_acc.items():
        if cnt < 2:
            continue
        sp = sign_t * (psum / cnt)
        if consensus >= 0.75 and sp >= 0.55 and abs(sp - round(sp)) <= 0.30:
            k_step = max(1, min(8, int(round(sp))))
            w_dn = 5.0 * cnt
            w_up = 3.0 * cnt
        else:
            k_step = 1
            w_dn = 4.5 * cnt
            w_up = 0.35 * w_dn
        off = curl * seam_turns(patch_theta[lo], patch_theta[hi]) + k_step
        terms.append((lo, hi, int(off), w_up, w_dn, 3))

    return pid, patch_theta, patch_size, terms, list(mutexes)


def match_overlap(a, b, patch_theta, curl):
    if len(a["pos"]) == 0 or len(b["pos"]) == 0:
        return []
    tree = cKDTree(b["pos"])
    k = min(4, len(b["pos"]))
    dists, idx = tree.query(a["pos"], k=k, distance_upper_bound=8.0)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    valid = np.isfinite(dists) & (idx < len(b["pos"]))
    if not valid.any():
        return []
    na = len(a["pos"])
    ia_all = np.broadcast_to(np.arange(na, dtype=np.int32)[:, None], idx.shape)[valid]
    ib_all = idx[valid].astype(np.int32)
    ndot = (a["nrm"][ia_all] * b["nrm"][ib_all]).sum(axis=1)
    dp = b["pos"][ib_all] - a["pos"][ia_all]
    dn = np.abs((dp * a["nrm"][ia_all]).sum(axis=1))
    lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)
    keep = (ndot >= 0.72) & (dn <= 2.2) & (lat2 <= 64.0)
    if not keep.any():
        return []
    ia_k, ib_k = ia_all[keep], ib_all[keep]
    cost = dn[keep] * dn[keep] + 0.05 * lat2[keep]
    ord_c = np.lexsort((cost, ia_k))
    ia_s, ib_s = ia_k[ord_c], ib_k[ord_c]
    first = np.ones(len(ia_s), dtype=bool)
    first[1:] = ia_s[1:] != ia_s[:-1]
    ia, ib = ia_s[first], ib_s[first]
    acc = defaultdict(lambda: [0, 0.0, 0.0])
    for u, v in zip(ia, ib, strict=True):
        pa = int(a["gpatch"][u])
        pb = int(b["gpatch"][v])
        if pa == pb:
            continue
        ta, tb = float(a["theta"][u]), float(b["theta"][v])
        off = curl * (
            seam_turns(ta, tb)
            + seam_turns(patch_theta[pa], ta)
            - seam_turns(patch_theta[pb], tb)
        )
        key = (pa, pb, int(off)) if pa < pb else (pb, pa, int(-off))
        acc[key][0] += 1
    out = []
    for (pa, pb, off), (cnt, _, _) in acc.items():
        w = 10.0 * cnt
        out.append((pa, pb, off, w, w, 0))
    return out


def solve_unit_graph(
    lib_path,
    surfels,
    patch_theta,
    patch_size,
    terms,
    mutexes,
    curl,
    min_nodes,
    min_votes,
    use_cuda_flow,
    save_graph_dir,
    out_dir,
    sample,
    scan,
    voxel_um,
    stride=STRIDE,
):
    lib = ct.CDLL(str(Path(lib_path).resolve()))
    lib.hx_wsm_solve.argtypes = [
        ct.c_int64,
        ct.c_void_p,
        ct.c_int32,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_int32,
        ct.c_char_p,
        ct.c_char_p,
        ct.c_char_p,
        ct.c_char_p,
        ct.c_double,
        ct.c_int32,
    ]
    lib.hx_wsm_solve.restype = ct.c_int

    s_arr = np.ascontiguousarray(surfels, dtype=SURFEL_DTYPE)
    pt = np.ascontiguousarray(patch_theta, dtype=np.float32)
    ps = np.ascontiguousarray(patch_size, dtype=np.int32)
    nt = len(terms)
    if nt:
        tp = np.ascontiguousarray([t[0] for t in terms], dtype=np.int32)
        tq = np.ascontiguousarray([t[1] for t in terms], dtype=np.int32)
        tk = np.ascontiguousarray([t[2] for t in terms], dtype=np.int32)
        tup = np.ascontiguousarray([t[3] for t in terms], dtype=np.float32)
        tdn = np.ascontiguousarray([t[4] for t in terms], dtype=np.float32)
        tkind = np.ascontiguousarray([t[5] for t in terms], dtype=np.int8)
    else:
        tp = tq = tk = np.empty(1, dtype=np.int32)
        tup = tdn = np.empty(1, dtype=np.float32)
        tkind = np.empty(1, dtype=np.int8)
    nm = len(mutexes)
    if nm:
        ma = np.ascontiguousarray([m[0] for m in mutexes], dtype=np.int32)
        mb = np.ascontiguousarray([m[1] for m in mutexes], dtype=np.int32)
    else:
        ma = mb = np.empty(1, dtype=np.int32)

    rc = lib.hx_wsm_solve(
        len(s_arr),
        s_arr.ctypes.data,
        len(pt),
        pt.ctypes.data,
        ps.ctypes.data,
        nt,
        tp.ctypes.data,
        tq.ctypes.data,
        tk.ctypes.data,
        tup.ctypes.data,
        tdn.ctypes.data,
        tkind.ctypes.data,
        nm,
        ma.ctypes.data,
        mb.ctypes.data,
        int(curl),
        int(min_nodes),
        int(min_votes),
        1 if use_cuda_flow else 0,
        os.fsencode(str(save_graph_dir)),
        os.fsencode(str(out_dir)),
        sample.encode(),
        scan.encode(),
        float(voxel_um),
        int(stride),
    )
    if rc != 0:
        raise RuntimeError(f"hx_wsm_solve returned {rc}")


def trace_unit_tiles(
    tile_iter,
    unit_box,
    axis_starts,
    axis,
    mask_l4,
    curl,
    lib_path,
    save_graph_dir,
    out_dir,
    sample,
    scan,
    voxel_um,
    min_nodes=200,
    min_votes=5,
    use_cuda_flow=True,
):
    surf_chunks = []
    all_ptheta = []
    all_psize = []
    all_terms = []
    all_mutex = []
    overlaps = {}
    patch_offset = 0
    z_order = {z: i for i, z in enumerate(axis_starts[0])}
    y_order = {y: i for i, y in enumerate(axis_starts[1])}
    x_order = {x: i for i, x in enumerate(axis_starts[2])}

    for tile_box, pts_zyx, valid_logits, phi_m, emb_m, frame_zyx in tile_iter:
        origin = tuple(lo for lo, _ in tile_box)
        tile_shape = tuple(hi - lo for lo, hi in tile_box)
        core_box = tile_core_box(tile_box, axis_starts, TILE, unit_box)
        zi, yi, xi = z_order[origin[0]], y_order[origin[1]], x_order[origin[2]]

        ext = extract_tile_mesh_surfels(
            pts_zyx,
            valid_logits,
            phi_m,
            emb_m,
            frame_zyx,
            origin,
            tile_shape,
            unit_box,
            core_box,
            axis,
            mask_l4,
            STRIDE,
        )
        del pts_zyx, valid_logits, phi_m, emb_m, frame_zyx
        if ext is None:
            continue
        g = build_tile_graph(
            ext["pos"], ext["nrm"], ext["theta"], ext["emb"], ext["phase"], ext["core"], curl, ext["sheet"]
        )
        if g is None:
            continue
        pid, ptheta, psize, terms, mutexes = g
        gpid = pid + patch_offset
        all_ptheta.extend(ptheta.tolist())
        all_psize.extend(psize.tolist())
        for p, q, k, up, dn, kind in terms:
            all_terms.append((p + patch_offset, q + patch_offset, k, up, dn, kind))
        for a, b in mutexes:
            all_mutex.append((a + patch_offset, b + patch_offset))
        patch_offset += len(ptheta)

        core_mask = ext["core"]
        if core_mask.any():
            m = int(core_mask.sum())
            arr = np.zeros(m, dtype=SURFEL_DTYPE)
            cp = ext["pos"][core_mask]
            cn = ext["nrm"][core_mask]
            cth = ext["theta"][core_mask]
            arr["x"] = cp[:, 0]
            arr["y"] = cp[:, 1]
            arr["z"] = cp[:, 2]
            arr["nx"] = cn[:, 0]
            arr["ny"] = cn[:, 1]
            arr["nz"] = cn[:, 2]
            arr["score"] = ext["score"][core_mask]
            arr["cos_w"] = np.cos(cth)
            arr["sin_w"] = np.sin(cth)
            arr["theta"] = cth
            arr["count"] = 1
            arr["patch"] = gpid[core_mask]
            surf_chunks.append(arr)

        ov_mask = (
            (ext["pos"][:, 2] < core_box[0][0] + 16)
            | (ext["pos"][:, 2] >= core_box[0][1] - 16)
            | (ext["pos"][:, 1] < core_box[1][0] + 16)
            | (ext["pos"][:, 1] >= core_box[1][1] - 16)
            | (ext["pos"][:, 0] < core_box[2][0] + 16)
            | (ext["pos"][:, 0] >= core_box[2][1] - 16)
        )
        cur_ov = {
            "pos": ext["pos"][ov_mask],
            "nrm": ext["nrm"][ov_mask],
            "theta": ext["theta"][ov_mask],
            "gpatch": gpid[ov_mask],
        }
        if overlaps:
            for dz in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nb = overlaps.get((zi + dz, yi + dy, xi + dx))
                        if nb is not None:
                            all_terms.extend(match_overlap(nb, cur_ov, all_ptheta, curl))
        overlaps[(zi, yi, xi)] = cur_ov
        overlaps = {k: v for k, v in overlaps.items() if k[0] >= zi - 1}

    surfels = np.concatenate(surf_chunks) if surf_chunks else np.empty(0, dtype=SURFEL_DTYPE)
    ptheta_all = np.asarray(all_ptheta, dtype=np.float32)
    psize_all = np.asarray(all_psize, dtype=np.int32)
    solve_unit_graph(
        lib_path,
        surfels,
        ptheta_all,
        psize_all,
        all_terms,
        all_mutex,
        curl,
        min_nodes,
        min_votes,
        use_cuda_flow,
        save_graph_dir,
        out_dir,
        sample,
        scan,
        voxel_um,
        STRIDE,
    )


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
    native = bins / "libunroll-stream.so"
    ctlib = bins / "libatlas-ct.so"
    weights = resolve_weights(args.weights, fetch=True)
    mask_path = args.work / "papyrus_mask_L4.npy"
    if not mask_path.exists():
        mask_path = args.work / "papyrus_mask_L4.npz"
    ct_src = cfg.get("ct_url") or ct_url(library_root() / "catalog" / "metadata.json", cfg)
    signature = digest(
        [
            native,
            ctlib,
            Path(__file__),
            HERE.parent / "wsm_model.py",
            HERE.parent / "wsm_weights.py",
            HERE.parent / "atlas_plan.py",
            mask_path,
            args.work / "axis.json",
        ],
        ["wsm-full-mesh", ct_src, weights.name, TILE, STEP, cfg, units],
    )
    pending = []
    for unit in chosen:
        record = args.set_dir / "units" / unit["name"] / "record.json"
        graph = args.set_dir / "graphs" / unit["name"] / "surfels.bin"
        if record.exists() and graph_size_ok(graph):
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
            unit_tiles.append((starts, keys))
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
            for unit, box, (starts, keys) in zip(pending, boxes, unit_tiles, strict=True):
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

                def tile_stream():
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
                                del enc_j
                                if inf["pred"] is not None:
                                    pred = inf["pred"]
                                    frames = torch.stack([w["frame_zyx"] for w in inf["windings"]], dim=0)
                                    yield (
                                        key,
                                        pred["pts_33"],
                                        pred["valid_33"],
                                        pred["phi_m"],
                                        pred["emb_m"],
                                        frames,
                                    )
                                del inf
                        del inp, enc

                with tempfile.TemporaryDirectory(dir=args.set_dir) as tmp:
                    stage = Path(tmp)
                    with native_log(log):
                        trace_unit_tiles(
                            tile_stream(),
                            box,
                            starts,
                            axis,
                            mask,
                            int(cfg["curl"]),
                            native,
                            stage,
                            stage,
                            cfg["scroll"],
                            cfg["scan"],
                            float(cfg["voxel_um"]),
                        )
                    if not graph_size_ok(stage / "surfels.bin"):
                        raise ValueError(f"incomplete graph for {name}")
                    record = json.loads((stage / "record.json").read_text())
                    record["prediction_method"] = signature
                    (stage / "record.json").write_text(json.dumps(record) + "\n")
                    dest = args.set_dir / "units" / name
                    graph = args.set_dir / "graphs" / name
                    dest.mkdir(parents=True, exist_ok=True)
                    graph.mkdir(parents=True, exist_ok=True)
                    (dest / "record.json").unlink(missing_ok=True)
                    (stage / "surfels.bin").replace(graph / "surfels.bin")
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
