import argparse
import ctypes as ct
import heapq
import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

STRIDE = 5


def load_axis(path):
    pts = np.asarray(json.loads(Path(path).read_text()), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError(f"invalid axis file {path}")
    return pts[np.argsort(pts[:, 0])]


def axis_center(axis, z):
    zf = np.asarray(z, dtype=np.float64)
    return np.interp(zf, axis[:, 0], axis[:, 1]), np.interp(zf, axis[:, 0], axis[:, 2])


def seam_turns(a, b):
    return -round((float(b) - float(a)) / (2.0 * math.pi))


def make_blend_window(grid_size, power=2.0):
    coords = np.linspace(-1.0, 1.0, grid_size, dtype=np.float32)
    inner = max(1.0 - 2.0 / max(grid_size - 1, 1), 0.2)
    w1d = np.maximum(np.cos(0.5 * np.pi * np.clip(coords / inner, -1.0, 1.0)) ** power, 0.0)
    return np.maximum(np.outer(w1d, w1d), 0.05).astype(np.float32)


def grid_normals_np(pts_xyz, valid):
    h, w, _ = pts_xyz.shape
    du = np.zeros_like(pts_xyz, dtype=np.float32)
    vu = np.zeros((h, w), dtype=bool)
    if h >= 3:
        mc = valid[2:, :] & valid[:-2, :]
        du[1:-1, :][mc] = 0.5 * (pts_xyz[2:, :][mc] - pts_xyz[:-2, :][mc])
        vu[1:-1, :] |= mc
    if h >= 2:
        mf = valid[1:, :] & valid[:-1, :] & (~vu[:-1, :])
        du[:-1, :][mf] = pts_xyz[1:, :][mf] - pts_xyz[:-1, :][mf]
        vu[:-1, :] |= mf
        mb = valid[1:, :] & valid[:-1, :] & (~vu[1:, :])
        du[1:, :][mb] = pts_xyz[1:, :][mb] - pts_xyz[:-1, :][mb]
        vu[1:, :] |= mb
    dv = np.zeros_like(pts_xyz, dtype=np.float32)
    vv = np.zeros((h, w), dtype=bool)
    if w >= 3:
        mc = valid[:, 2:] & valid[:, :-2]
        dv[:, 1:-1][mc] = 0.5 * (pts_xyz[:, 2:][mc] - pts_xyz[:, :-2][mc])
        vv[:, 1:-1] |= mc
    if w >= 2:
        mf = valid[:, 1:] & valid[:, :-1] & (~vv[:, :-1])
        dv[:, :-1][mf] = pts_xyz[:, 1:][mf] - pts_xyz[:, :-1][mf]
        vv[:, :-1] |= mf
        mb = valid[:, 1:] & valid[:, :-1] & (~vv[:, 1:])
        dv[:, 1:][mb] = pts_xyz[:, 1:][mb] - pts_xyz[:, :-1][mb]
        vv[:, 1:] |= mb
    n = np.cross(du, dv)
    nlen = np.linalg.norm(n, axis=-1)
    ok = valid & vu & vv & (nlen > 1e-3)
    out = np.zeros_like(pts_xyz, dtype=np.float32)
    out[ok] = n[ok] / nlen[ok, None]
    return out, ok


def outward_normals(pts_xyz, valid, axis):
    nrm, ok = grid_normals_np(pts_xyz, valid)
    if not ok.any():
        return nrm, ok
    acx, acy = axis_center(axis, pts_xyz[ok, 2])
    rx = pts_xyz[ok, 0] - acx
    ry = pts_xyz[ok, 1] - acy
    flip = (nrm[ok, 0] * rx + nrm[ok, 1] * ry) < 0.0
    if flip.any():
        sub = nrm[ok]
        sub[flip] = -sub[flip]
        nrm[ok] = sub
    return nrm, ok


def orient_patch_grid(pts_xyz, weight, axis, curl):
    valid = weight > 0.0
    if int(valid.sum()) < 4:
        return np.ascontiguousarray(pts_xyz), np.ascontiguousarray(weight)
    mr = valid[1:, :] & valid[:-1, :]
    mc = valid[:, 1:] & valid[:, :-1]
    dr_z = float(np.median(np.abs((pts_xyz[1:, :, 2] - pts_xyz[:-1, :, 2])[mr]))) if mr.any() else 0.0
    dc_z = float(np.median(np.abs((pts_xyz[:, 1:, 2] - pts_xyz[:, :-1, 2])[mc]))) if mc.any() else 0.0
    if dc_z > dr_z:
        pts_xyz = pts_xyz.transpose(1, 0, 2)
        weight = weight.T
        valid = weight > 0.0
        mr = valid[1:, :] & valid[:-1, :]
        mc = valid[:, 1:] & valid[:, :-1]
    if mr.any() and float(np.median((pts_xyz[1:, :, 2] - pts_xyz[:-1, :, 2])[mr])) < 0.0:
        pts_xyz = pts_xyz[::-1, :]
        weight = weight[::-1, :]
        valid = weight > 0.0
        mc = valid[:, 1:] & valid[:, :-1]
    if mc.any():
        mean_p = pts_xyz[valid].mean(axis=0)
        acx, acy = axis_center(axis, float(mean_p[2]))
        rx = float(mean_p[0]) - float(acx)
        ry = float(mean_p[1]) - float(acy)
        rn = max(math.hypot(rx, ry), 1e-4)
        t_phi = np.array([-curl * ry / rn, curl * rx / rn, 0.0], dtype=np.float64)
        dc_vec = np.median((pts_xyz[:, 1:, :] - pts_xyz[:, :-1, :])[mc], axis=0)
        if float(np.dot(dc_vec, t_phi)) < 0.0:
            pts_xyz = pts_xyz[:, ::-1]
            weight = weight[:, ::-1]
    return np.ascontiguousarray(pts_xyz, dtype=np.float32), np.ascontiguousarray(weight, dtype=np.float32)


def _bilinear_eval_and_jac(grid, u, v):
    h, w = grid.shape[0], grid.shape[1]
    uc = np.clip(u, 0.0, h - 1.0001)
    vc = np.clip(v, 0.0, w - 1.0001)
    u0 = np.floor(uc).astype(np.int64)
    v0 = np.floor(vc).astype(np.int64)
    fu = (uc - u0)[:, None]
    fv = (vc - v0)[:, None]
    p00 = grid[u0, v0]
    p10 = grid[u0 + 1, v0]
    p01 = grid[u0, v0 + 1]
    p11 = grid[u0 + 1, v0 + 1]
    val = (1.0 - fu) * (1.0 - fv) * p00 + fu * (1.0 - fv) * p10 + (1.0 - fu) * fv * p01 + fu * fv * p11
    du = (1.0 - fv) * (p10 - p00) + fv * (p11 - p01)
    dv = (1.0 - fu) * (p01 - p00) + fu * (p11 - p10)
    return val, du, dv


def _bilinear_sample_2d(arr, u, v):
    h, w = arr.shape[0], arr.shape[1]
    uc = np.clip(u, 0.0, h - 1.0001)
    vc = np.clip(v, 0.0, w - 1.0001)
    u0 = np.floor(uc).astype(np.int64)
    v0 = np.floor(vc).astype(np.int64)
    fu = (uc - u0).astype(np.float32)
    fv = (vc - v0).astype(np.float32)
    if arr.ndim == 3:
        fu = fu[..., None]
        fv = fv[..., None]
    p00 = arr[u0, v0]
    p10 = arr[u0 + 1, v0]
    p01 = arr[u0, v0 + 1]
    p11 = arr[u0 + 1, v0 + 1]
    return (1.0 - fu) * (1.0 - fv) * p00 + fu * (1.0 - fv) * p10 + (1.0 - fu) * fv * p01 + fu * fv * p11


def untangle_tangential_pinwheels(pts, valid, n_iters=6, alpha=0.5, project_every=3, max_step_vx=4.0):
    h, w, _ = pts.shape
    if h < 3 or w < 3 or n_iters <= 0:
        return pts
    interior = np.zeros((h, w), dtype=bool)
    interior[1:-1, 1:-1] = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
    )
    if not interior.any():
        return pts
    p0 = pts.astype(np.float64)
    p = p0.copy()
    ii, jj = np.where(interior)
    u = ii.astype(np.float64).copy()
    v = jj.astype(np.float64).copy()
    for it in range(1, n_iters + 1):
        nrm, nok = grid_normals_np(p.astype(np.float32), valid)
        n64 = nrm.astype(np.float64)
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        lap = avg - p[1:-1, 1:-1]
        n_int = n64[1:-1, 1:-1]
        lap_tan = lap - (lap * n_int).sum(axis=-1, keepdims=True) * n_int
        step = alpha * lap_tan
        sn = np.linalg.norm(step, axis=-1, keepdims=True)
        sc = np.minimum(1.0, max_step_vx / np.maximum(sn, 1e-6))
        upd = interior[1:-1, 1:-1] & nok[1:-1, 1:-1]
        p[1:-1, 1:-1][upd] += (step * sc)[upd]
        if it % project_every == 0 or it == n_iters:
            targets = p[ii, jj]
            uu, vv = u.copy(), v.copy()
            for _ in range(3):
                pf, du, dv = _bilinear_eval_and_jac(p0, uu, vv)
                res = targets - pf
                j00 = (du * du).sum(axis=-1) + 1e-4
                j01 = (du * dv).sum(axis=-1)
                j11 = (dv * dv).sum(axis=-1) + 1e-4
                r0 = (du * res).sum(axis=-1)
                r1 = (dv * res).sum(axis=-1)
                det = j00 * j11 - j01 * j01
                ok = np.abs(det) > 1e-6
                su = np.where(ok, (j11 * r0 - j01 * r1) / np.where(ok, det, 1.0), 0.0)
                sv = np.where(ok, (-j01 * r0 + j00 * r1) / np.where(ok, det, 1.0), 0.0)
                uu = np.clip(uu + np.clip(su, -1.5, 1.5), 0.0, h - 1.0001)
                vv = np.clip(vv + np.clip(sv, -1.5, 1.5), 0.0, w - 1.0001)
            u0 = np.floor(uu).astype(np.int64)
            v0 = np.floor(vv).astype(np.int64)
            cell_ok = valid[u0, v0] & valid[u0 + 1, v0] & valid[u0, v0 + 1] & valid[u0 + 1, v0 + 1]
            pf_final, _, _ = _bilinear_eval_and_jac(p0, uu, vv)
            p[ii[cell_ok], jj[cell_ok]] = pf_final[cell_ok]
            u = np.where(cell_ok, uu, u)
            v = np.where(cell_ok, vv, v)
    return p.astype(np.float32)


def _solve_level_minimize(lib, n, tp, tq, tk, tup, tdn, x):
    log = np.zeros(3, dtype=np.int64)
    rc = lib.hx_level_minimize(
        int(n),
        len(tp),
        tp.ctypes.data,
        tq.ctypes.data,
        tk.ctypes.data,
        tup.ctypes.data,
        tdn.ctypes.data,
        x.ctypes.data,
        32,
        log.ctypes.data,
    )
    if rc < 0:
        raise RuntimeError(f"hx_level_minimize failed ({rc})")


def _rng_exp(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    u = ((z >> 11) + 0.5) / float(1 << 53)
    return state, -math.log(max(u, 1e-12))


def solve_patch_windings(lib_path, npatches, terms, mutexes, min_votes=5):
    if npatches == 0:
        return np.empty(0, dtype=np.int32), []
    merged = defaultdict(lambda: [0.0, 0.0, 3])
    for p, q, k, up, dn, kind in terms:
        if p == q or p < 0 or q < 0 or p >= npatches or q >= npatches:
            continue
        if p > q:
            p, q, k, up, dn = q, p, -k, dn, up
        acc = merged[(p, q, k, kind)]
        acc[0] += float(up)
        acc[1] += float(dn)
        acc[2] = kind
    items = sorted(merged.items())
    m = len(items)
    pw = np.zeros(npatches, dtype=np.int32)
    if npatches <= 1 or m == 0:
        return pw, [[i] for i in range(npatches)]

    tp = np.array([it[0][0] for it in items], dtype=np.int32)
    tq = np.array([it[0][1] for it in items], dtype=np.int32)
    tk = np.array([it[0][2] for it in items], dtype=np.int32)
    tkind = np.array([it[0][3] for it in items], dtype=np.int8)
    tup_f = np.array([it[1][0] for it in items], dtype=np.float64)
    tdn_f = np.array([it[1][1] for it in items], dtype=np.float64)
    tup = np.clip(np.rint(8.0 * tup_f), 1.0, 1000000.0).astype(np.int32)
    tdn = np.clip(np.rint(8.0 * tdn_f), 1.0, 1000000.0).astype(np.int32)

    lib = ct.CDLL(str(Path(lib_path).resolve()))
    lib.hx_level_minimize.argtypes = [
        ct.c_int64,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int32,
        ct.c_void_p,
    ]
    lib.hx_level_minimize.restype = ct.c_int64

    _solve_level_minimize(lib, npatches, tp, tq, tk, tup, tdn, pw)
    votes = np.zeros(m, dtype=np.int32)
    rng = 0x5EED1545CAFE0001
    for _ in range(8):
        bup = np.empty(m, dtype=np.int32)
        bdn = np.empty(m, dtype=np.int32)
        for i in range(m):
            rng, ev = _rng_exp(rng)
            mul = 0.25 + 0.75 * ev
            bup[i] = int(min(1000000.0, max(1.0, round(tup[i] * mul))))
            bdn[i] = int(min(1000000.0, max(1.0, round(tdn[i] * mul))))
        dw = pw.copy()
        _solve_level_minimize(lib, npatches, tp, tq, tk, bup, bdn, dw)
        votes += (dw[tq] - dw[tp] == tk).astype(np.int32)

    mutex_adj = defaultdict(set)
    for a, b in mutexes:
        if 0 <= a < npatches and 0 <= b < npatches and a != b:
            mutex_adj[a].add(b)
            mutex_adj[b].add(a)

    cands = []
    for i in range(m):
        if tkind[i] >= 3:
            continue
        if pw[tq[i]] - pw[tp[i]] != tk[i]:
            continue
        if votes[i] < min_votes:
            continue
        cands.append((int(tkind[i]), -float(tup_f[i]), int(tp[i]), int(tq[i])))
    cands.sort()

    parent = list(range(npatches))
    members = [{i} for i in range(npatches)]
    comp_mutex = [set(mutex_adj[i]) for i in range(npatches)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, a, b in cands:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if len(members[ra]) < len(members[rb]):
            ra, rb = rb, ra
        if not members[rb].isdisjoint(comp_mutex[ra]):
            continue
        parent[rb] = ra
        members[ra].update(members[rb])
        comp_mutex[ra].update(comp_mutex[rb])
        members[rb].clear()
        comp_mutex[rb].clear()

    comps = [sorted(members[i]) for i in range(npatches) if find(i) == i and members[i]]
    return pw, comps


class _CanvasIndex:
    def __init__(self, merge_every=12):
        self.merge_every = merge_every
        self._main_pts = np.empty((0, 3), dtype=np.float32)
        self._main_rc = np.empty((0, 2), dtype=np.int32)
        self._main_n = np.empty((0, 3), dtype=np.float32)
        self._main_tree = None
        self._buf_pts = []
        self._buf_rc = []
        self._buf_n = []
        self._buf_cat_pts = np.empty((0, 3), dtype=np.float32)
        self._buf_cat_rc = np.empty((0, 2), dtype=np.int32)
        self._buf_cat_n = np.empty((0, 3), dtype=np.float32)
        self._buf_tree = None
        self._adds = 0

    def add(self, pts, rc, nrm):
        if len(pts) == 0:
            return
        self._buf_pts.append(np.ascontiguousarray(pts, dtype=np.float32))
        self._buf_rc.append(np.ascontiguousarray(rc, dtype=np.int32))
        self._buf_n.append(np.ascontiguousarray(nrm, dtype=np.float32))
        self._adds += 1
        if self._adds >= self.merge_every:
            all_p = ([self._main_pts] if len(self._main_pts) else []) + self._buf_pts
            all_rc = ([self._main_rc] if len(self._main_rc) else []) + self._buf_rc
            all_n = ([self._main_n] if len(self._main_n) else []) + self._buf_n
            self._main_pts = np.concatenate(all_p, axis=0)
            self._main_rc = np.concatenate(all_rc, axis=0)
            self._main_n = np.concatenate(all_n, axis=0)
            self._main_tree = cKDTree(self._main_pts)
            self._buf_pts.clear()
            self._buf_rc.clear()
            self._buf_n.clear()
            self._buf_cat_pts = np.empty((0, 3), dtype=np.float32)
            self._buf_cat_rc = np.empty((0, 2), dtype=np.int32)
            self._buf_cat_n = np.empty((0, 3), dtype=np.float32)
            self._buf_tree = None
            self._adds = 0
        else:
            self._buf_cat_pts = np.concatenate(self._buf_pts, axis=0)
            self._buf_cat_rc = np.concatenate(self._buf_rc, axis=0)
            self._buf_cat_n = np.concatenate(self._buf_n, axis=0)
            self._buf_tree = cKDTree(self._buf_cat_pts)

    def match_points(self, q_pts, q_nrm, radius=8.0, max_dn=2.5, max_lat2=49.0, min_ndot=0.70):
        nq = len(q_pts)
        best_cost = np.full(nq, np.inf, dtype=np.float32)
        best_rc = np.zeros((nq, 2), dtype=np.int32)
        matched = np.zeros(nq, dtype=bool)
        for tree, r_pts, r_rc, r_n in (
            (self._main_tree, self._main_pts, self._main_rc, self._main_n),
            (self._buf_tree, self._buf_cat_pts, self._buf_cat_rc, self._buf_cat_n),
        ):
            if tree is None or len(r_pts) == 0:
                continue
            kk = min(4, len(r_pts))
            dists, idx = tree.query(q_pts, k=kk, distance_upper_bound=radius)
            if kk == 1:
                dists = dists[:, None]
                idx = idx[:, None]
            ok = np.isfinite(dists) & (idx < len(r_pts))
            if not ok.any():
                continue
            qi, ki = np.where(ok)
            ri = idx[qi, ki]
            ndot = (q_nrm[qi] * r_n[ri]).sum(axis=1)
            dp = r_pts[ri] - q_pts[qi]
            dn = np.abs((dp * q_nrm[qi]).sum(axis=1))
            lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)
            keep = (ndot >= min_ndot) & (dn <= max_dn) & (lat2 <= max_lat2)
            if not keep.any():
                continue
            qk = qi[keep]
            rk = ri[keep]
            cost = dn[keep] * dn[keep] + 0.05 * lat2[keep]
            ord_c = np.lexsort((cost, qk))
            qs, rs, cs = qk[ord_c], rk[ord_c], cost[ord_c]
            first = np.ones(len(qs), dtype=bool)
            first[1:] = qs[1:] != qs[:-1]
            qf, rf, cf = qs[first], rs[first], cs[first]
            better = cf < best_cost[qf]
            if better.any():
                qb = qf[better]
                best_cost[qb] = cf[better]
                best_rc[qb] = r_rc[rf[better]]
                matched[qb] = True
        return matched, best_rc

    def check_self_overlap(self, q_pts, q_rc, dist_thresh=4.0, min_gdist=10.0):
        nq = len(q_pts)
        hit = np.zeros(nq, dtype=bool)
        if nq == 0:
            return hit
        for tree, r_pts, r_rc in (
            (self._main_tree, self._main_pts, self._main_rc),
            (self._buf_tree, self._buf_cat_pts, self._buf_cat_rc),
        ):
            if tree is None or len(r_pts) == 0:
                continue
            kk = min(6, len(r_pts))
            dists, idx = tree.query(q_pts, k=kk, distance_upper_bound=dist_thresh)
            if kk == 1:
                dists = dists[:, None]
                idx = idx[:, None]
            ok = np.isfinite(dists) & (idx < len(r_pts))
            if not ok.any():
                continue
            qi, ki = np.where(ok)
            ri = idx[qi, ki]
            gd = np.hypot(
                q_rc[qi, 0].astype(np.float32) - r_rc[ri, 0].astype(np.float32),
                q_rc[qi, 1].astype(np.float32) - r_rc[ri, 1].astype(np.float32),
            )
            hit[qi[gd >= min_gdist]] = True
        return hit


def _fit_rigid_2d(rc_src, rc_dst):
    mu_s = rc_src.mean(axis=0)
    mu_d = rc_dst.mean(axis=0)
    h = (rc_src - mu_s).T @ (rc_dst - mu_d)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1] *= -1.0
        r = vt.T @ u.T
    t = mu_d - r @ mu_s
    err = np.linalg.norm(rc_src @ r.T + t - rc_dst, axis=1)
    return r, t, float(np.median(err))


def _refine_uv_warp(pts_j, valid_j_f, u0, v0, cur_pts, cur_valid):
    g_h, g_w = pts_j.shape[0], pts_j.shape[1]
    in_p = (u0 >= 0.0) & (u0 <= g_h - 1.0001) & (v0 >= 0.0) & (v0 <= g_w - 1.0001)
    v_init = in_p & (_bilinear_sample_2d(valid_j_f, u0, v0) > 0.5)
    ov = cur_valid & v_init
    oi, oj = np.where(ov)
    if len(oi) < 12:
        return u0, v0
    pts_f64 = pts_j.astype(np.float64)
    targets = cur_pts[oi, oj].astype(np.float64)
    u = u0[oi, oj].astype(np.float64).copy()
    v = v0[oi, oj].astype(np.float64).copy()
    for _ in range(5):
        p, du, dv = _bilinear_eval_and_jac(pts_f64, u, v)
        res = targets - p
        j00 = (du * du).sum(axis=-1) + 1e-4
        j01 = (du * dv).sum(axis=-1)
        j11 = (dv * dv).sum(axis=-1) + 1e-4
        r0 = (du * res).sum(axis=-1)
        r1 = (dv * res).sum(axis=-1)
        det = j00 * j11 - j01 * j01
        ok = np.abs(det) > 1e-6
        su = np.where(ok, (j11 * r0 - j01 * r1) / np.where(ok, det, 1.0), 0.0)
        sv = np.where(ok, (-j01 * r0 + j00 * r1) / np.where(ok, det, 1.0), 0.0)
        u = np.clip(u + np.clip(su, -1.5, 1.5), 0.0, g_h - 1.0001)
        v = np.clip(v + np.clip(sv, -1.5, 1.5), 0.0, g_w - 1.0001)
    p_fin, _, _ = _bilinear_eval_and_jac(pts_f64, u, v)
    dist = np.linalg.norm(targets - p_fin, axis=-1)
    du_obs = u - u0[oi, oj]
    dv_obs = v - v0[oi, oj]
    inlier = (
        (dist < 4.0)
        & (u > 0.5)
        & (u < g_h - 1.5)
        & (v > 0.5)
        & (v < g_w - 1.5)
        & (np.hypot(du_obs, dv_obs) < 4.0)
    )
    if int(inlier.sum()) < 10:
        return u0, v0
    half_h = max(0.5 * (g_h - 1), 1.0)
    half_w = max(0.5 * (g_w - 1), 1.0)
    di = (u0[oi[inlier], oj[inlier]] - half_h) / half_h
    dj = (v0[oi[inlier], oj[inlier]] - half_w) / half_w
    xmat = np.stack([np.ones_like(di), di, dj], axis=1)
    ymat = np.stack([du_obs[inlier], dv_obs[inlier]], axis=1)
    wt = np.exp(-0.5 * (di * di + dj * dj))
    xw = xmat * wt[:, None]
    reg = np.diag([3.75, 15.0, 15.0])
    coef = np.linalg.solve(xw.T @ xmat + reg, xw.T @ ymat)
    mag = float(np.hypot(coef[0, 0], coef[0, 1]))
    if mag > 2.5:
        coef[0] *= 2.5 / mag
    coef[1:] = np.clip(coef[1:], -0.35, 0.35)
    nu = (u0 - half_h) / half_h
    nv = (v0 - half_w) / half_w
    u_map = (u0 + coef[0, 0] + coef[1, 0] * nu + coef[2, 0] * nv).astype(np.float32)
    v_map = (v0 + coef[0, 1] + coef[1, 1] * nu + coef[2, 1] * nv).astype(np.float32)
    return u_map, v_map


class _DynamicCanvas:
    def __init__(self, r0, c0, h, w):
        self.r0 = int(r0)
        self.c0 = int(c0)
        self.pts_sum = np.zeros((h, w, 3), dtype=np.float64)
        self.w_sum = np.zeros((h, w), dtype=np.float64)
        self.indexed = np.zeros((h, w), dtype=bool)

    def ensure(self, ra, rb, ca, cb):
        h, w = self.w_sum.shape
        r1 = self.r0 + h
        c1 = self.c0 + w
        if ra >= self.r0 and rb <= r1 and ca >= self.c0 and cb <= c1:
            return
        nr0 = min(self.r0, ra - 32)
        nr1 = max(r1, rb + 32)
        nc0 = min(self.c0, ca - 32)
        nc1 = max(c1, cb + 32)
        nh, nw = nr1 - nr0, nc1 - nc0
        n_pts = np.zeros((nh, nw, 3), dtype=np.float64)
        n_w = np.zeros((nh, nw), dtype=np.float64)
        n_idx = np.zeros((nh, nw), dtype=bool)
        dr = self.r0 - nr0
        dc = self.c0 - nc0
        n_pts[dr : dr + h, dc : dc + w] = self.pts_sum
        n_w[dr : dr + h, dc : dc + w] = self.w_sum
        n_idx[dr : dr + h, dc : dc + w] = self.indexed
        self.r0, self.c0 = nr0, nc0
        self.pts_sum, self.w_sum, self.indexed = n_pts, n_w, n_idx

    def slice_surface(self, ra, rb, ca, cb):
        sr0, sr1 = ra - self.r0, rb - self.r0
        sc0, sc1 = ca - self.c0, cb - self.c0
        ws = self.w_sum[sr0:sr1, sc0:sc1]
        val = ws >= 0.02
        pts = np.zeros((rb - ra, cb - ca, 3), dtype=np.float32)
        if val.any():
            pts[val] = (self.pts_sum[sr0:sr1, sc0:sc1][val] / ws[val, None]).astype(np.float32)
        return pts, val

    def add_patch(self, ra, rb, ca, cb, pts, w_add, nrm_ok, nrm, index):
        sr0, sr1 = ra - self.r0, rb - self.r0
        sc0, sc1 = ca - self.c0, cb - self.c0
        mask = w_add > 1e-6
        if not mask.any():
            return
        self.pts_sum[sr0:sr1, sc0:sc1][mask] += pts[mask].astype(np.float64) * w_add[mask, None]
        self.w_sum[sr0:sr1, sc0:sc1][mask] += w_add[mask]
        now_val = self.w_sum[sr0:sr1, sc0:sc1] >= 0.02
        newly = now_val & (~self.indexed[sr0:sr1, sc0:sc1]) & nrm_ok
        if newly.any():
            ni, nj = np.where(newly)
            add_pts = (
                self.pts_sum[sr0:sr1, sc0:sc1][ni, nj] / self.w_sum[sr0:sr1, sc0:sc1][ni, nj, None]
            ).astype(np.float32)
            add_rc = np.stack((ra + ni, ca + nj), axis=1).astype(np.int32)
            index.add(add_pts, add_rc, nrm[ni, nj])
            self.indexed[sr0:sr1, sc0:sc1][newly] = True


def blend_component_pieces(comp, patches, adj, pw, axis):
    unplaced = set(comp)
    emitted = []
    while unplaced:
        seed = max(
            unplaced,
            key=lambda i: (sum(1 for nb in adj[i] if nb in unplaced), int(patches[i]["n_valid"])),
        )
        p0 = patches[seed]
        g_h, g_w = p0["weight"].shape
        canvas = _DynamicCanvas(-32, -32, g_h + 64, g_w + 64)
        index = _CanvasIndex(merge_every=12)
        v0 = p0["weight"] > 0.0
        n0, ok0 = outward_normals(p0["pts"], v0, axis)
        canvas.add_patch(0, g_h, 0, g_w, p0["pts"], p0["weight"].astype(np.float64), ok0, n0, index)
        unplaced.remove(seed)
        placed = {seed}
        seed_units = {int(p0["unit"])}
        heap = []
        for nb, wt in adj[seed].items():
            if nb in unplaced:
                heapq.heappush(heap, (-wt, nb))

        while heap:
            _, j = heapq.heappop(heap)
            if j not in unplaced:
                continue
            pj = patches[j]
            vj = pj["weight"] > 0.0
            vi_r, vi_c = np.where(vj)
            if len(vi_r) < 12:
                continue
            nj_grid, nj_ok = outward_normals(pj["pts"], vj, axis)
            q_ok = nj_ok[vi_r, vi_c]
            if int(q_ok.sum()) < 12:
                continue
            qr, qc = vi_r[q_ok], vi_c[q_ok]
            q_pts = pj["pts"][qr, qc]
            q_nrm = nj_grid[qr, qc]
            matched, hit_rc = index.match_points(q_pts, q_nrm)
            if int(matched.sum()) < 10:
                continue
            rc_src = np.stack((qr[matched], qc[matched]), axis=1).astype(np.float64)
            rc_dst = hit_rc[matched].astype(np.float64)
            rot, trans, med_uv = _fit_rigid_2d(rc_src, rc_dst)
            if med_uv > 2.5:
                continue

            r_lo, r_hi = int(vi_r.min()), int(vi_r.max())
            c_lo, c_hi = int(vi_c.min()), int(vi_c.max())
            corners = np.array(
                [[r_lo, c_lo], [r_lo, c_hi], [r_hi, c_lo], [r_hi, c_hi]], dtype=np.float64
            )
            proj = corners @ rot.T + trans
            ra = math.floor(proj[:, 0].min()) - 2
            rb = math.ceil(proj[:, 0].max()) + 3
            ca = math.floor(proj[:, 1].min()) - 2
            cb = math.ceil(proj[:, 1].max()) + 3
            gh_j, gw_j = pj["weight"].shape
            if rb - ra > 2 * gh_j + 12 or cb - ca > 2 * gw_j + 12:
                continue
            canvas.ensure(ra, rb, ca, cb)
            cur_pts, cur_val = canvas.slice_surface(ra, rb, ca, cb)
            rr_c, cc_c = np.meshgrid(
                np.arange(ra, rb, dtype=np.float64), np.arange(ca, cb, dtype=np.float64), indexing="ij"
            )
            rel_r = rr_c - trans[0]
            rel_c = cc_c - trans[1]
            u0 = (rel_r * rot[0, 0] + rel_c * rot[1, 0]).astype(np.float32)
            v0_uv = (rel_r * rot[0, 1] + rel_c * rot[1, 1]).astype(np.float32)
            vj_f = vj.astype(np.float32)
            u_map, v_map = _refine_uv_warp(pj["pts"], vj_f, u0, v0_uv, cur_pts, cur_val)
            in_b = (u_map >= 0.0) & (u_map <= gh_j - 1.0001) & (v_map >= 0.0) & (v_map <= gw_j - 1.0001)
            p_new = _bilinear_sample_2d(pj["pts"], u_map, v_map)
            v_new = in_b & (_bilinear_sample_2d(vj_f, u_map, v_map) > 0.75)
            w_new = _bilinear_sample_2d(pj["weight"], u_map, v_map)

            both = cur_val & v_new
            if int(both.sum()) < 8:
                continue
            cur_n, cur_nok = outward_normals(cur_pts, cur_val, axis)
            new_n, new_nok = outward_normals(p_new, v_new, axis)
            diff = p_new - cur_pts
            d3_all = np.linalg.norm(diff, axis=-1)
            n_err_all = np.where(cur_nok, np.abs((diff * cur_n).sum(axis=-1)), d3_all)
            if float(np.median(n_err_all[both])) > 2.2 or float(np.median(d3_all[both])) > 5.5:
                continue
            n_both = both & cur_nok & new_nok
            if int(n_both.sum()) >= 8 and float(np.median((cur_n[n_both] * new_n[n_both]).sum(axis=-1))) < 0.55:
                continue
            bad_ov = both & (n_err_all > 3.5)
            if bad_ov.any():
                if float(bad_ov.sum()) / float(both.sum()) > 0.35:
                    continue
                v_new &= ~ndi.binary_dilation(bad_ov, iterations=1)
                if int(v_new.sum()) < 16:
                    continue

            new_only = v_new & (~cur_val)
            if new_only.any():
                ni, nj = np.where(new_only)
                n_rc = np.stack((ra + ni, ca + nj), axis=1).astype(np.int32)
                hit = index.check_self_overlap(p_new[ni, nj], n_rc)
                if hit.any():
                    if int(hit.sum()) >= 24 or float(hit.sum()) / float(len(ni)) > 0.25:
                        continue
                    hit_2d = np.zeros_like(v_new)
                    hit_2d[ni[hit], nj[hit]] = True
                    v_new &= ~ndi.binary_dilation(hit_2d, iterations=1)
                    if int(v_new.sum()) < 16:
                        continue

            new_n, new_nok = outward_normals(p_new, v_new, axis)
            w_add = np.where(v_new, w_new, 0.0).astype(np.float64)
            canvas.add_patch(ra, rb, ca, cb, p_new, w_add, new_nok, new_n, index)
            unplaced.remove(j)
            placed.add(j)
            seed_units.add(int(pj["unit"]))
            for nb, wt in adj[j].items():
                if nb in unplaced:
                    heapq.heappush(heap, (-wt, nb))

        val = canvas.w_sum >= 0.02
        if not val.any():
            continue
        rs, cs = np.where(val)
        r0_c, r1_c = int(rs.min()), int(rs.max()) + 1
        c0_c, c1_c = int(cs.min()), int(cs.max()) + 1
        sub_val = val[r0_c:r1_c, c0_c:c1_c]
        sub_pts = np.zeros((r1_c - r0_c, c1_c - c0_c, 3), dtype=np.float32)
        sub_pts[sub_val] = (
            canvas.pts_sum[r0_c:r1_c, c0_c:c1_c][sub_val] / canvas.w_sum[r0_c:r1_c, c0_c:c1_c][sub_val, None]
        ).astype(np.float32)
        anchor_r = max(0, min(sub_val.shape[0] - 1, -canvas.r0 - r0_c + g_h // 2))
        anchor_c = max(0, min(sub_val.shape[1] - 1, -canvas.c0 - c0_c + g_w // 2))
        emitted.append(
            {
                "pts": sub_pts,
                "valid": sub_val,
                "seed_w": int(pw[seed]),
                "seed_theta": float(p0["theta"]),
                "anchor_rc": (anchor_r, anchor_c),
                "units_spanned": len(seed_units),
                "patches": len(placed),
            }
        )
    return emitted


def _unwrap_piece_phi(pts_xyz, valid, axis, curl, seed_w, seed_theta, anchor_rc):
    h, w = valid.shape
    phi = np.full((h, w), np.nan, dtype=np.float64)
    acx, acy = axis_center(axis, pts_xyz[valid, 2])
    th_all = np.zeros((h, w), dtype=np.float64)
    th_all[valid] = np.arctan2(pts_xyz[valid, 1] - acy, pts_xyz[valid, 0] - acx)
    ar, ac = anchor_rc
    if not valid[ar, ac]:
        vr, vc = np.where(valid)
        idx = int(np.argmin((vr - ar) ** 2 + (vc - ac) ** 2))
        ar, ac = int(vr[idx]), int(vc[idx])
    w0 = seed_w + curl * seam_turns(seed_theta, float(th_all[ar, ac]))
    phi[ar, ac] = curl * float(th_all[ar, ac]) + 2.0 * math.pi * w0
    seen = np.zeros((h, w), dtype=bool)
    seen[ar, ac] = True
    q = deque([(ar, ac)])
    two_pi = 2.0 * math.pi
    while q:
        r, c = q.popleft()
        near = phi[r, c]
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and valid[nr, nc] and not seen[nr, nc]:
                th = curl * float(th_all[nr, nc])
                phi[nr, nc] = th + two_pi * math.floor((near - th) / two_pi + 0.5)
                seen[nr, nc] = True
                q.append((nr, nc))
    w_grid = np.full((h, w), np.nan, dtype=np.float32)
    w_grid[seen] = np.rint((phi[seen] - curl * th_all[seen]) / two_pi).astype(np.float32)
    return phi.astype(np.float32), w_grid, seen


def _piece_isometry(pts, valid, stride):
    lens = []
    if valid.shape[0] >= 2:
        mr = valid[1:, :] & valid[:-1, :]
        if mr.any():
            lens.append(np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)[mr])
    if valid.shape[1] >= 2:
        mc = valid[:, 1:] & valid[:, :-1]
        if mc.any():
            lens.append(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[mc])
    if not lens:
        return 0.0, 1.0, False
    all_l = np.concatenate(lens) / float(stride)
    within = float(np.mean(np.abs(all_l - 1.0) <= 0.10))
    jitter = float(np.std(all_l))
    return within, jitter, (within >= 0.70 and jitter <= 0.07)


def _save_tiff_f32(path, arr):
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32), mode="F").save(
        path, compression="tiff_adobe_deflate"
    )


def build_patch_graph(patches, curl):
    n = len(patches)
    if n == 0:
        return [], []
    by_tile = defaultdict(list)
    grid = defaultdict(list)
    cell = 64.0
    pad = 14.0
    for i, p in enumerate(patches):
        by_tile[int(p["tile"])].append(i)
        lo = np.floor((p["bb_min"] - pad) / cell).astype(np.int64)
        hi = np.floor((p["bb_max"] + pad) / cell).astype(np.int64)
        for gx in range(int(lo[0]), int(hi[0]) + 1):
            for gy in range(int(lo[1]), int(hi[1]) + 1):
                for gz in range(int(lo[2]), int(hi[2]) + 1):
                    grid[(gx, gy, gz)].append(i)

    terms = []
    mutexes = set()

    for t_patches in by_tile.values():
        if len(t_patches) < 2:
            continue
        ord_acc = defaultdict(lambda: [0, 0.0])
        for a_idx in range(len(t_patches)):
            ia = t_patches[a_idx]
            pa = patches[ia]
            for b_idx in range(a_idx + 1, len(t_patches)):
                ib = t_patches[b_idx]
                pb = patches[ib]
                if np.any(pa["bb_min"] - pb["bb_max"] > 45.0) or np.any(pb["bb_min"] - pa["bb_max"] > 45.0):
                    continue
                cos_p = float(np.dot(pa["emb"], pb["emb"]))
                dph_p = float(pb["phi_m"] - pa["phi_m"])
                kk = min(4, len(pb["v_pts"]))
                dists, nbrs = pb["tree"].query(pa["v_pts"], k=kk, distance_upper_bound=45.0)
                if kk == 1:
                    dists = dists[:, None]
                    nbrs = nbrs[:, None]
                ok = np.isfinite(dists) & (nbrs < len(pb["v_pts"])) & (dists > 0.5)
                if not ok.any():
                    continue
                qa, kb = np.where(ok)
                qb = nbrs[qa, kb]
                ndot = (pa["v_nrm"][qa] * pb["v_nrm"][qb]).sum(axis=1)
                dp = pb["v_pts"][qb] - pa["v_pts"][qa]
                dn = (dp * pa["v_nrm"][qa]).sum(axis=1)
                lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)

                if cos_p >= 0.65 and abs(dph_p) <= 0.25:
                    bmask = (ndot >= 0.72) & (np.abs(dn) <= 2.5) & (lat2 <= 49.0)
                    if int(bmask.sum()) >= 8:
                        ta = float(pa["v_theta"][qa[bmask][0]])
                        tb = float(pb["v_theta"][qb[bmask][0]])
                        off = curl * (
                            seam_turns(ta, tb)
                            + seam_turns(pa["theta"], ta)
                            - seam_turns(pb["theta"], tb)
                        )
                        w = 5.0 * float(bmask.sum())
                        terms.append((ia, ib, int(off), w, w, 1))
                        continue

                stacked = (np.abs(dn) >= 3.5) & (lat2 <= 144.0)
                omask = (
                    ((cos_p <= 0.30) | (abs(dph_p) >= 0.55) | stacked)
                    & (ndot >= 0.70)
                    & (np.abs(dn) >= 2.0)
                    & (np.abs(dn) <= 45.0)
                    & (lat2 <= 256.0)
                )
                if int(omask.sum()) >= 2:
                    dn_o = dn[omask]
                    pos_c = int((dn_o > 0).sum())
                    neg_c = len(dn_o) - pos_c
                    if pos_c >= neg_c:
                        lo_p, hi_p, sdph, cnt = ia, ib, dph_p, pos_c
                    else:
                        lo_p, hi_p, sdph, cnt = ib, ia, -dph_p, neg_c
                    if cnt >= 2:
                        mutexes.add((ia, ib) if ia < ib else (ib, ia))
                        acc = ord_acc[(lo_p, hi_p)]
                        acc[0] += cnt
                        acc[1] += sdph * cnt

        pos_v = sum(cnt for (_, _), (cnt, ps) in ord_acc.items() if abs(ps / cnt) >= 0.55 and ps > 0)
        neg_v = sum(cnt for (_, _), (cnt, ps) in ord_acc.items() if abs(ps / cnt) >= 0.55 and ps < 0)
        tot_v = pos_v + neg_v
        consensus = max(pos_v, neg_v) / tot_v if tot_v else 0.0
        sign_t = 1.0 if pos_v >= neg_v else -1.0
        for (lo_p, hi_p), (cnt, ps) in ord_acc.items():
            sp = sign_t * (ps / cnt)
            if consensus >= 0.75 and sp >= 0.55 and abs(sp - round(sp)) <= 0.30:
                k_step = max(1, min(8, round(sp)))
                w_dn = 5.0 * cnt
                w_up = 3.0 * cnt
            else:
                k_step = 1
                w_dn = 4.5 * cnt
                w_up = 0.35 * w_dn
            off = curl * seam_turns(patches[lo_p]["theta"], patches[hi_p]["theta"]) + k_step
            terms.append((lo_p, hi_p, int(off), w_up, w_dn, 3))

    seen_pairs = set()
    for bucket in grid.values():
        m = len(bucket)
        if m < 2:
            continue
        for a_idx in range(m):
            ia = bucket[a_idx]
            for b_idx in range(a_idx + 1, m):
                ib = bucket[b_idx]
                pair = (ia, ib) if ia < ib else (ib, ia)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                pa, pb = patches[pair[0]], patches[pair[1]]
                if pa["tile"] == pb["tile"]:
                    continue
                if np.any(pa["bb_min"] - pb["bb_max"] > 25.0) or np.any(pb["bb_min"] - pa["bb_max"] > 25.0):
                    continue
                ov_lo = np.maximum(pa["bb_min"], pb["bb_min"]) - 4.0
                ov_hi = np.minimum(pa["bb_max"], pb["bb_max"]) + 4.0
                if np.all(ov_lo <= ov_hi):
                    in_a = np.all((pa["v_pts"] >= ov_lo) & (pa["v_pts"] <= ov_hi), axis=1)
                    if int(in_a.sum()) >= 8:
                        qa_idx = np.nonzero(in_a)[0]
                        kk = min(4, len(pb["v_pts"]))
                        dists, nbrs = pb["tree"].query(pa["v_pts"][qa_idx], k=kk, distance_upper_bound=8.0)
                        if kk == 1:
                            dists = dists[:, None]
                            nbrs = nbrs[:, None]
                        ok = np.isfinite(dists) & (nbrs < len(pb["v_pts"]))
                        if ok.any():
                            qi, ki = np.where(ok)
                            ua = qa_idx[qi]
                            vb = nbrs[qi, ki]
                            ndot = (pa["v_nrm"][ua] * pb["v_nrm"][vb]).sum(axis=1)
                            dp = pb["v_pts"][vb] - pa["v_pts"][ua]
                            dn = np.abs((dp * pa["v_nrm"][ua]).sum(axis=1))
                            lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)
                            keep = (ndot >= 0.72) & (dn <= 2.2) & (lat2 <= 49.0)
                            if keep.any():
                                u_k, v_k, dn_k, lat_k = ua[keep], vb[keep], dn[keep], lat2[keep]
                                cost = dn_k * dn_k + 0.05 * lat_k
                                ord_c = np.lexsort((cost, u_k))
                                us, vs, dns = u_k[ord_c], v_k[ord_c], dn_k[ord_c]
                                first = np.ones(len(us), dtype=bool)
                                first[1:] = us[1:] != us[:-1]
                                uf, vf, dnf = us[first], vs[first], dns[first]
                                if len(uf) >= 8 and float(np.median(dnf)) <= 1.8:
                                    offs = defaultdict(int)
                                    for u0, v0 in zip(uf, vf, strict=True):
                                        ta = float(pa["v_theta"][u0])
                                        tb = float(pb["v_theta"][v0])
                                        o = curl * (
                                            seam_turns(ta, tb)
                                            + seam_turns(pa["theta"], ta)
                                            - seam_turns(pb["theta"], tb)
                                        )
                                        offs[o] += 1
                                    best_off, best_cnt = max(offs.items(), key=lambda kv: kv[1])
                                    w = 10.0 * float(best_cnt)
                                    terms.append((pair[0], pair[1], int(best_off), w, w, 0))
                                    continue

                kk = min(4, len(pb["v_pts"]))
                dists, nbrs = pb["tree"].query(pa["v_pts"], k=kk, distance_upper_bound=25.0)
                if kk == 1:
                    dists = dists[:, None]
                    nbrs = nbrs[:, None]
                ok = np.isfinite(dists) & (nbrs < len(pb["v_pts"])) & (dists > 2.0)
                if ok.any():
                    qi, ki = np.where(ok)
                    vb = nbrs[qi, ki]
                    ndot = (pa["v_nrm"][qi] * pb["v_nrm"][vb]).sum(axis=1)
                    dp = pb["v_pts"][vb] - pa["v_pts"][qi]
                    dn = (dp * pa["v_nrm"][qi]).sum(axis=1)
                    lat2 = np.maximum(0.0, (dp * dp).sum(axis=1) - dn * dn)
                    smask = (ndot >= 0.80) & (np.abs(dn) >= 3.5) & (np.abs(dn) <= 25.0) & (lat2 <= 64.0)
                    if int(smask.sum()) >= 10:
                        dn_s = dn[smask]
                        pos_c = int((dn_s > 0).sum())
                        neg_c = len(dn_s) - pos_c
                        lo_p, hi_p = (pair[0], pair[1]) if pos_c >= neg_c else (pair[1], pair[0])
                        cnt = max(pos_c, neg_c)
                        mutexes.add(pair)
                        off = curl * seam_turns(patches[lo_p]["theta"], patches[hi_p]["theta"]) + 1
                        w_dn = 3.0 * cnt
                        terms.append((lo_p, hi_p, int(off), 0.35 * w_dn, w_dn, 3))

    return terms, list(mutexes)


def stitch_mesh_archives(
    mesh_files,
    axis,
    curl,
    sample,
    scan,
    voxel_um,
    lib_path,
    out_dir,
    min_cells=100,
    min_votes=5,
):
    t0 = time.monotonic()
    patches = []
    tile_base = 0
    for unit_idx, mf in enumerate(mesh_files):
        with np.load(mf) as z:
            pts_all = z["pts"].astype(np.float32)
            w_all = z["weight"].astype(np.float32)
            phi_all = z["phi_m"].astype(np.float32)
            emb_all = z["emb_m"].astype(np.float32)
            tid_all = z["tile_id"].astype(np.int32)
        if len(pts_all) == 0:
            continue
        max_tid = int(tid_all.max()) + 1
        for k in range(len(pts_all)):
            pts = pts_all[k]
            wt = w_all[k]
            val = wt > 0.0
            n_val = int(val.sum())
            if n_val < 16:
                continue
            nrm, ok = outward_normals(pts, val, axis)
            if int(ok.sum()) < 12:
                continue
            v_pts = pts[ok]
            v_nrm = nrm[ok]
            acx, acy = axis_center(axis, v_pts[:, 2])
            v_th = np.arctan2(v_pts[:, 1] - acy, v_pts[:, 0] - acx).astype(np.float32)
            p_th = float(math.atan2(float(np.sin(v_th).mean()), float(np.cos(v_th).mean())))
            emb = emb_all[k]
            en = float(np.linalg.norm(emb))
            if en > 1e-6:
                emb = emb / en
            sub_step = max(1, len(v_pts) // 256)
            sub_pts = np.ascontiguousarray(v_pts[::sub_step], dtype=np.float32)
            patches.append(
                {
                    "pts": pts,
                    "weight": wt,
                    "n_valid": n_val,
                    "phi_m": float(phi_all[k]),
                    "emb": emb,
                    "tile": tile_base + int(tid_all[k]),
                    "unit": unit_idx,
                    "theta": p_th,
                    "bb_min": v_pts.min(axis=0),
                    "bb_max": v_pts.max(axis=0),
                    "v_pts": sub_pts,
                    "v_nrm": np.ascontiguousarray(v_nrm[::sub_step], dtype=np.float32),
                    "v_theta": np.ascontiguousarray(v_th[::sub_step], dtype=np.float32),
                    "tree": cKDTree(sub_pts),
                }
            )
        tile_base += max_tid

    terms, mutexes = build_patch_graph(patches, curl)
    pw, comps = solve_patch_windings(lib_path, len(patches), terms, mutexes, min_votes=min_votes)

    adj = defaultdict(dict)
    for p, q, k, up, _, kind in terms:
        if kind >= 3 or pw[q] - pw[p] != k:
            continue
        adj[p][q] = adj[p].get(q, 0.0) + float(up)
        adj[q][p] = adj[q].get(p, 0.0) + float(up)

    raw_pieces = []
    for comp in comps:
        raw_pieces.extend(blend_component_pieces(comp, patches, adj, pw, axis))

    final_pieces = []
    for item in raw_pieces:
        lab, n_cc = ndi.label(item["valid"])
        for cc_id in range(1, n_cc + 1):
            mask_cc = lab == cc_id
            if int(mask_cc.sum()) < min_cells:
                continue
            rs, cs = np.where(mask_cc)
            r0, r1 = int(rs.min()), int(rs.max()) + 1
            c0, c1 = int(cs.min()), int(cs.max()) + 1
            pts_p = item["pts"][r0:r1, c0:c1].copy()
            val_p = mask_cc[r0:r1, c0:c1].copy()
            pts_p = untangle_tangential_pinwheels(pts_p, val_p, n_iters=6)
            ar = max(0, min(val_p.shape[0] - 1, item["anchor_rc"][0] - r0))
            ac = max(0, min(val_p.shape[1] - 1, item["anchor_rc"][1] - c0))
            phi_p, w_p, seen = _unwrap_piece_phi(
                pts_p, val_p, axis, curl, item["seed_w"], item["seed_theta"], (ar, ac)
            )
            if int(seen.sum()) < min_cells:
                continue
            mr = seen[1:, :] & seen[:-1, :]
            if mr.any() and float(np.median((pts_p[1:, :, 2] - pts_p[:-1, :, 2])[mr])) < 0.0:
                pts_p = pts_p[::-1, :]
                phi_p = phi_p[::-1, :]
                w_p = w_p[::-1, :]
                seen = seen[::-1, :]
            mc = seen[:, 1:] & seen[:, :-1]
            if mc.any() and float(np.median((phi_p[:, 1:] - phi_p[:, :-1])[mc])) < 0.0:
                pts_p = pts_p[:, ::-1]
                phi_p = phi_p[:, ::-1]
                w_p = w_p[:, ::-1]
                seen = seen[:, ::-1]
            known_cnt = int(seen.sum())
            cell_mm = STRIDE * voxel_um * 1e-3
            area_mm2 = known_cnt * cell_mm * cell_mm
            within, jitter, is_iso = _piece_isometry(pts_p, seen, STRIDE)
            final_pieces.append(
                {
                    "pts": pts_p,
                    "phi": phi_p,
                    "w": w_p,
                    "seen": seen,
                    "cells": known_cnt,
                    "area_mm2": area_mm2,
                    "within": within,
                    "jitter": jitter,
                    "is_iso": is_iso,
                    "units_spanned": item["units_spanned"],
                }
            )

    final_pieces.sort(key=lambda d: (-d["area_mm2"], -d["cells"]))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_pieces = []
    total_cm2 = area_4 = area_20 = largest_cm2 = 0.0
    p4 = p20 = iso_pass = 0
    for pid, pc in enumerate(final_pieces):
        uuid = f"piece-{pid:04d}"
        pdir = out_dir / uuid
        pdir.mkdir(parents=True, exist_ok=True)
        gh, gw = pc["seen"].shape
        seen = pc["seen"]
        tx = np.where(seen, pc["pts"][:, :, 0], -1.0).astype(np.float32)
        ty = np.where(seen, pc["pts"][:, :, 1], -1.0).astype(np.float32)
        tz = np.where(seen, pc["pts"][:, :, 2], -1.0).astype(np.float32)
        tw = np.where(seen, pc["w"], np.nan).astype(np.float32)
        tp = np.where(seen, pc["phi"], np.nan).astype(np.float32)
        qual = seen.astype(np.uint8)
        _save_tiff_f32(pdir / "x.tif", tx)
        _save_tiff_f32(pdir / "y.tif", ty)
        _save_tiff_f32(pdir / "z.tif", tz)
        _save_tiff_f32(pdir / "w.tif", tw)
        _save_tiff_f32(pdir / "phi.tif", tp)
        np.save(pdir / "quality.npy", qual)

        phi_vals = pc["phi"][seen].astype(np.float64)
        phi_min, phi_max, phi_mean = float(phi_vals.min()), float(phi_vals.max()), float(phi_vals.mean())
        bb_pts = pc["pts"][seen]
        bb_min = [float(v) for v in bb_pts.min(axis=0)]
        bb_max = [float(v) for v in bb_pts.max(axis=0)]
        area_cm2 = pc["area_mm2"] * 0.01
        total_cm2 += area_cm2
        largest_cm2 = max(largest_cm2, area_cm2)
        if area_cm2 >= 4.0:
            area_4 += area_cm2
            p4 += 1
        if area_cm2 >= 20.0:
            area_20 += area_cm2
            p20 += 1
        if pc["is_iso"]:
            iso_pass += 1
        meta = {
            "sample": sample,
            "scan": scan,
            "voxel_um": float(voxel_um),
            "piece": pid,
            "winding": math.floor(phi_mean / (2.0 * math.pi) + 0.5),
            "phi_min": phi_min,
            "phi_max": phi_max,
            "phi_mean": phi_mean,
            "split_depth": 0,
            "units_spanned": int(pc["units_spanned"]),
            "cells": int(pc["cells"]),
            "nodes": int(pc["cells"]),
            "fold_share": 0.0,
            "area_mm2": float(pc["area_mm2"]),
            "width_mm": float(gw * STRIDE * voxel_um * 1e-3),
            "height_mm": float(gh * STRIDE * voxel_um * 1e-3),
            "written": True,
            "format": "tifxyz",
            "type": "seg",
            "uuid": uuid,
            "stride": float(STRIDE),
            "scale": [1.0 / STRIDE, 1.0 / STRIDE],
            "bbox": [bb_min, bb_max],
            "isometry": {
                "locked": {"within_10pct": float(pc["within"]), "jitter": float(pc["jitter"])},
                "isometric": bool(pc["is_iso"]),
            },
        }
        (pdir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        rec_pieces.append(meta)

    record = {
        "sample": sample,
        "volume": scan,
        "voxel_um": float(voxel_um),
        "stride": STRIDE,
        "chirality": int(curl),
        "units": len(mesh_files),
        "patches": len(patches),
        "area_cm2": total_cm2,
        "area_4cm2": area_4,
        "pieces_4cm2": p4,
        "area_20cm2": area_20,
        "pieces_20cm2": p20,
        "largest_cm2": largest_cm2,
        "isometric_pass": iso_pass,
        "fold_splits": 0,
        "fold_dropped": 0,
        "piece_count": len(rec_pieces),
        "seconds": time.monotonic() - t0,
        "pieces": rec_pieces,
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"wsm-mesh: {len(patches)} patches ({len(comps)} comps) -> {len(rec_pieces)} pieces, "
        f"{total_cm2:.2f} cm2 ({time.monotonic() - t0:.2f}s)",
        flush=True,
    )
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--set-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--min-cells", type=int, default=100)
    ap.add_argument("--min-votes", type=int, default=5)
    args = ap.parse_args()

    cfg = json.loads((args.work / "scan.json").read_text())
    units = json.loads((args.work / "units_plan.json").read_text())
    axis = load_axis(args.work / "axis.json")
    mesh_files = []
    missing = 0
    for u in units:
        name = u["name"]
        mp = args.set_dir / "meshes" / f"{name}.npz"
        rp = args.set_dir / "units" / name / "record.json"
        if not mp.is_file() or not rp.is_file():
            print(f"Unfinished WSM unit: {name}", flush=True)
            missing += 1
            continue
        mesh_files.append(mp)
    if missing and not args.partial:
        raise SystemExit(
            f"{missing} unit(s) unfinished; rerun trace, or use stitch --partial for a deliberate subset."
        )
    if not mesh_files:
        raise SystemExit("No WSM unit meshes found.")
    hx = Path(__file__).resolve().parents[1]
    lib_path = hx / "runtime" / "bin" / "libunroll-stream.so"
    stitch_mesh_archives(
        mesh_files,
        axis,
        int(cfg["curl"]),
        cfg["scroll"],
        cfg["scan"],
        float(cfg["voxel_um"]),
        lib_path,
        args.out,
        min_cells=args.min_cells,
        min_votes=args.min_votes,
    )


if __name__ == "__main__":
    main()
