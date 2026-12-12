#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct Spot {
    float x, y, z, nx, ny, nz;
};

struct Surfel {
    Spot spot;
    float score, cos_w, sin_w, spacing, theta;
    int cell, count, patch, winding;
};

struct Box {
    int lo[3], dim[3];
};

struct Seam {
    int at, hit, tie;
    float dist;
};

struct Ray {
    int at, hit, tie;
};

static inline int cell_of(float p, float size) { return (int)floor(p / size); }

static inline int cell_at(constant Box &b, int cz, int cy, int cx) {
    int z = cz - b.lo[0], y = cy - b.lo[1], x = cx - b.lo[2];
    if (z < 0 || y < 0 || x < 0 || z >= b.dim[0] || y >= b.dim[1] || x >= b.dim[2])
        return -1;
    return (int)(((long)z * b.dim[1] + y) * b.dim[2] + x);
}

static inline bool seam_near(Spot sa, Spot sb, float normal_reach, thread float &dist) {
    float ca = sa.nx * sb.nx + sa.ny * sb.ny + sa.nz * sb.nz;
    if (ca < 0.75f)
        return false;
    float vx = sb.x - sa.x, vy = sb.y - sa.y, vz = sb.z - sa.z;
    float d = sqrt(vx * vx + vy * vy + vz * vz);
    float dn = fabs(vx * sa.nx + vy * sa.ny + vz * sa.nz);
    if (dn > normal_reach)
        return false;
    dist = d;
    return true;
}

static inline bool edge_near(Spot su, Spot sv, int stride) {
    float max_dt = 2.05f * stride;
    float max_dn = fmin(3.6f, 0.45f * stride);
    float ca = su.nx * sv.nx + su.ny * sv.ny + su.nz * sv.nz;
    if (ca < 0.65f)
        return false;
    float vx = sv.x - su.x, vy = sv.y - su.y, vz = sv.z - su.z;
    float nax = su.nx + sv.nx, nay = su.ny + sv.ny, naz = su.nz + sv.nz;
    float nl = sqrt(nax * nax + nay * nay + naz * naz) + 1e-6f;
    nax /= nl;
    nay /= nl;
    naz /= nl;
    float dn = fabs(vx * nax + vy * nay + vz * naz);
    float d2 = vx * vx + vy * vy + vz * vz;
    float dt = sqrt(fmax(0.0f, d2 - dn * dn));
    if (dt > max_dt || dt < 0.12f * stride)
        return false;
    if (dn > max_dn || dn > 0.45f * dt + 1.0f)
        return false;
    return true;
}

static inline bool bridge_near(Spot su, Spot sv, int stride, int reach) {
    float ca = su.nx * sv.nx + su.ny * sv.ny + su.nz * sv.nz;
    if (ca < 0.72f)
        return false;
    float vx = sv.x - su.x, vy = sv.y - su.y, vz = sv.z - su.z;
    float nax = su.nx + sv.nx, nay = su.ny + sv.ny, naz = su.nz + sv.nz;
    float nl = sqrt(nax * nax + nay * nay + naz * naz) + 1e-6f;
    nax /= nl;
    nay /= nl;
    naz /= nl;
    float dn = fabs(vx * nax + vy * nay + vz * naz);
    float d3 = sqrt(vx * vx + vy * vy + vz * vz);
    if (d3 > ((float)reach + 0.5f) * stride || dn > 3.5f)
        return false;
    return true;
}

static inline float2 two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

static inline float2 two_prod(float a, float b) {
    float p = a * b;
    return float2(p, fma(a, b, -p));
}

struct Cut {
    float x, y, z;
    int count;
};

kernel void k_cell_box(device const Spot *spot [[buffer(0)]], device const int *tag [[buffer(1)]],
    constant float4 &frame [[buffer(2)]], device atomic_int *box [[buffer(3)]],
    constant uint &n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    float size = frame.x, zlo = frame.y, zhi = frame.z;
    bool tagged = frame.w != 0.0f;
    if (i >= n || (tagged && tag[i] < 0) || spot[i].z < zlo || spot[i].z > zhi)
        return;
    int c[3] = {cell_of(spot[i].z, size), cell_of(spot[i].y, size), cell_of(spot[i].x, size)};
    for (int k = 0; k < 3; k++) {
        atomic_fetch_min_explicit(box + k, c[k], memory_order_relaxed);
        atomic_fetch_max_explicit(box + 3 + k, c[k], memory_order_relaxed);
    }
}

kernel void k_cell_count(device const Spot *spot [[buffer(0)]], device const int *tag [[buffer(1)]],
    constant float4 &frame [[buffer(2)]], constant Box &box [[buffer(3)]],
    constant uint &n [[buffer(4)]], device int *cell [[buffer(5)]],
    device atomic_int *end [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= n)
        return;
    float size = frame.x, zlo = frame.y, zhi = frame.z;
    bool tagged = frame.w != 0.0f;
    cell[i] = -1;
    if ((tagged && tag[i] < 0) || spot[i].z < zlo || spot[i].z > zhi)
        return;
    int c =
        cell_at(box, cell_of(spot[i].z, size), cell_of(spot[i].y, size), cell_of(spot[i].x, size));
    cell[i] = c;
    if (c >= 0)
        atomic_fetch_add_explicit(end + c, 1, memory_order_relaxed);
}

kernel void k_cell_fill(device const int *cell [[buffer(0)]], device atomic_int *end [[buffer(1)]],
    device int *loose [[buffer(2)]], constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i < n && cell[i] >= 0)
        loose[atomic_fetch_add_explicit(end + cell[i], 1, memory_order_relaxed)] = (int)i;
}

kernel void k_cell_sort(device const int *cell [[buffer(0)]], device const int *end [[buffer(1)]],
    device const int *loose [[buffer(2)]], device const int *order [[buffer(3)]],
    device int *item [[buffer(4)]], constant uint2 &n [[buffer(5)]],
    uint s [[thread_position_in_grid]]) {
    if (s >= n.x)
        return;
    bool ordered = n.y != 0;
    int i = loose[s], c = cell[i], lo = c ? end[c - 1] : 0, hi = end[c], rank = 0;
    int key = ordered ? order[i] : i;
    for (int j = lo; j < hi; j++)
        rank += (ordered ? order[loose[j]] : loose[j]) < key;
    item[lo + rank] = i;
}

kernel void k_gather(device const Spot *spot [[buffer(0)]], device const int *wind [[buffer(1)]],
    device const int *piece [[buffer(2)]], device const int *item [[buffer(3)]],
    device Spot *sspot [[buffer(4)]], device int *swind [[buffer(5)]],
    device int *spiece [[buffer(6)]], constant uint &n [[buffer(7)]],
    uint s [[thread_position_in_grid]]) {
    if (s >= n)
        return;
    int i = item[s];
    sspot[s] = spot[i];
    swind[s] = wind[i];
    spiece[s] = piece[i];
}

struct SeamArgs {
    Box box;
    float size, lo, hi, reach, normal_reach;
    uint n;
};

kernel void k_seam(device const Spot *spot [[buffer(0)]], device const int *piece [[buffer(1)]],
    device const Spot *sspot [[buffer(2)]], device const int *swind [[buffer(3)]],
    device const int *spiece [[buffer(4)]], device const int *item [[buffer(5)]],
    device const int *end [[buffer(6)]], constant SeamArgs &a [[buffer(7)]],
    device int *hit [[buffer(8)]], device float *dist [[buffer(9)]], device int *tie [[buffer(10)]],
    device int *keep [[buffer(11)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n)
        return;
    Spot sb = spot[i];
    hit[i] = -1;
    keep[i] = 0;
    if (piece[i] < 0 || sb.z < a.lo || sb.z > a.hi)
        return;
    int cz = cell_of(sb.z, a.size), cy = cell_of(sb.y, a.size), cx = cell_of(sb.x, a.size);
    int best = -1, best_p = 0, best_w = 0, tied = 0, odd = 0;
    float best_d = a.reach;
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int c = cell_at(a.box, cz + dz, cy + dy, cx + dx);
                if (c < 0)
                    continue;
                for (int s = c ? end[c - 1] : 0; s < end[c]; s++) {
                    float d;
                    if (!seam_near(sspot[s], sb, a.normal_reach, d))
                        continue;
                    if (d != d)
                        odd = 1;
                    if (!(d >= best_d)) {
                        best_d = d;
                        best = item[s];
                        best_p = spiece[s];
                        best_w = swind[s];
                        tied = 0;
                    } else if (d == best_d && best >= 0 &&
                        (spiece[s] != best_p || swind[s] != best_w)) {
                        tied = 1;
                    }
                }
            }
        }
    }
    hit[i] = best;
    dist[i] = best_d;
    tie[i] = tied | odd;
    keep[i] = best >= 0;
}

kernel void k_seam_pack(device const int *hit [[buffer(0)]], device const float *dist [[buffer(1)]],
    device const int *tie [[buffer(2)]], device const int *keep [[buffer(3)]],
    device Seam *out [[buffer(4)]], constant uint &n [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n || hit[i] < 0)
        return;
    Seam h = {(int)i, hit[i], tie[i], dist[i]};
    out[keep[i]] = h;
}

static inline int side(float2 v, float tail, float b, thread bool &unsure) {
    float2 d = two_sum(v.x, -b);
    float rest = d.y + tail;
    if (d.x != 0.0f && fabs(d.x) > 4.0f * fabs(rest))
        return d.x < 0.0f ? -1 : 1;
    float total = d.x + rest;
    if (fabs(total) > 4.0f * (fabs(d.y) + fabs(tail)) * 1.2e-7f && total != 0.0f)
        return total < 0.0f ? -1 : 1;
    unsure = true;
    return 0;
}

static inline int exact_cell(float p, float n, float t, float size, thread float2 &q,
    thread float &tail, thread bool &unsure) {
    float2 m = two_prod(n, t);
    q = two_sum(p, m.x);
    tail = q.y + m.y;
    int c = (int)floor(q.x / size);
    float lo = (float)c * size, hi = (float)(c + 1) * size;
    if (side(float2(q.x, 0.0f), tail, lo, unsure) < 0)
        return c - 1;
    if (side(float2(q.x, 0.0f), tail, hi, unsure) >= 0)
        return c + 1;
    return c;
}

static inline float offset(float b, float a, float2 q, float tail) {
    float2 d = two_sum(b, -a);
    float2 e = two_sum(d.x, -(q.x - a));
    return e.x + (e.y + (d.y - tail));
}

struct RayArgs {
    Box box;
    float size;
    int every, steps;
    uint samples;
};

kernel void k_ray(device const Spot *spot [[buffer(0)]], device const int *piece [[buffer(1)]],
    device const Spot *sspot [[buffer(2)]], device const int *swind [[buffer(3)]],
    device const int *spiece [[buffer(4)]], device const int *item [[buffer(5)]],
    device const int *end [[buffer(6)]], constant RayArgs &a [[buffer(7)]],
    device int *hit [[buffer(8)]], device int *tie [[buffer(9)]], device int *keep [[buffer(10)]],
    uint k [[thread_position_in_grid]]) {
    if (k >= a.samples)
        return;
    uint i = k * (uint)a.every;
    Spot sa = spot[i];
    int pa = piece[i], best = -1, best_p = 0, best_w = 0, tied = 0;
    float best_t = 1e9f;
    bool unsure = false;
    hit[k] = -1;
    tie[k] = 0;
    keep[k] = 0;
    if (pa < 0)
        return;
    for (int step = 0; step < a.steps && best < 0 && !unsure; step++) {
        float t = 4.0f + 2.0f * step;
        float2 qx, qy, qz;
        float tx, ty, tz;
        int cz = exact_cell(sa.z, sa.nz, t, a.size, qz, tz, unsure);
        int cy = exact_cell(sa.y, sa.ny, t, a.size, qy, ty, unsure);
        int cx = exact_cell(sa.x, sa.nx, t, a.size, qx, tx, unsure);
        if (unsure)
            break;
        float2 mx = two_prod(sa.nx, t), my = two_prod(sa.ny, t), mz = two_prod(sa.nz, t);
        for (int dz = -1; dz <= 1 && !unsure; dz++) {
            for (int dy = -1; dy <= 1 && !unsure; dy++) {
                for (int dx = -1; dx <= 1 && !unsure; dx++) {
                    int c = cell_at(a.box, cz + dz, cy + dy, cx + dx);
                    if (c < 0)
                        continue;
                    for (int s = c ? end[c - 1] : 0; s < end[c]; s++) {
                        if (spiece[s] == pa)
                            continue;
                        Spot sb = sspot[s];
                        float2 ddx = two_sum(sb.x, -sa.x), ddy = two_sum(sb.y, -sa.y),
                               ddz = two_sum(sb.z, -sa.z);
                        float2 gx = two_sum(ddx.x, -mx.x), gy = two_sum(ddy.x, -my.x),
                               gz = two_sum(ddz.x, -mz.x);
                        float ex = gx.x + (gx.y + (ddx.y - mx.y));
                        float ey = gy.x + (gy.y + (ddy.y - my.y));
                        float ez = gz.x + (gz.y + (ddz.y - mz.y));
                        float along = ex * sa.nx + ey * sa.ny + ez * sa.nz;
                        float e2 = ex * ex + ey * ey + ez * ez;
                        float off2 = e2 - along * along;
                        float slack = 1e-4f * (1.0f + e2);
                        if (fabs(along) > 1.5f + slack || off2 > 9.0f + 10.0f * slack)
                            continue;
                        if (fabs(along) > 1.5f - slack || off2 > 9.0f - 10.0f * slack) {
                            unsure = true;
                            break;
                        }
                        float dn = sa.nx * sb.nx + sa.ny * sb.ny + sa.nz * sb.nz;
                        if (dn < 0.70000004768f)
                            continue;
                        float tt = t + along;
                        if (fabs(tt - best_t) < 1e-4f) {
                            unsure = true;
                            break;
                        }
                        if (tt < best_t) {
                            best_t = tt;
                            best = item[s];
                            best_p = spiece[s];
                            best_w = swind[s];
                            tied = 0;
                        }
                    }
                }
            }
        }
    }
    if (unsure) {
        hit[k] = 0;
        tie[k] = 1;
        keep[k] = 1;
        return;
    }
    hit[k] = best;
    tie[k] = tied;
    keep[k] = best >= 0;
}

kernel void k_ray_pack(device const int *hit [[buffer(0)]], device const int *tie [[buffer(1)]],
    device const int *keep [[buffer(2)]], device Ray *out [[buffer(3)]],
    constant uint2 &n [[buffer(4)]], uint k [[thread_position_in_grid]]) {
    if (k >= n.x || hit[k] < 0)
        return;
    Ray h = {(int)(k * n.y), hit[k], tie[k]};
    out[keep[k]] = h;
}

kernel void k_node_gather(device const Spot *spot [[buffer(0)]],
    device const float2 *phi [[buffer(1)]], device const int *sheet [[buffer(2)]],
    device const int *item [[buffer(3)]], device Spot *sspot [[buffer(4)]],
    device float2 *sphi [[buffer(5)]], device int *ssheet [[buffer(6)]],
    constant uint &n [[buffer(7)]], uint s [[thread_position_in_grid]]) {
    if (s >= n)
        return;
    int i = item[s];
    sspot[s] = spot[i];
    sphi[s] = phi[i];
    ssheet[s] = sheet[i];
}

static inline bool gated(float2 pu, float2 ps, float gate, device atomic_int *unsure) {
    float2 d = two_sum(pu.x, -ps.x);
    float diff = d.x + (d.y + (pu.y - ps.y));
    float off = fabs(diff) - gate;
    if (fabs(off) < 1e-6f * (1.0f + gate))
        atomic_store_explicit(unsure, 1, memory_order_relaxed);
    return off > 0.0f;
}

struct EdgeArgs {
    Box box;
    int stride, reach, fill;
    float gate;
    uint n;
};

kernel void k_edge(device const Spot *spot [[buffer(0)]], device const float2 *phi [[buffer(1)]],
    device const int *sheet [[buffer(2)]], device const Spot *sspot [[buffer(3)]],
    device const float2 *sphi [[buffer(4)]], device const int *ssheet [[buffer(5)]],
    device const int *item [[buffer(6)]], device const int *end [[buffer(7)]],
    constant EdgeArgs &a [[buffer(8)]], device int *row [[buffer(9)]],
    device int *adj [[buffer(10)]], device atomic_int *unsure [[buffer(11)]],
    uint u [[thread_position_in_grid]]) {
    if (u >= a.n)
        return;
    Spot su = spot[u];
    float fs = (float)a.stride;
    int cz = (int)floor(su.z / fs), cy = (int)floor(su.y / fs), cx = (int)floor(su.x / fs);
    bool fill = a.fill != 0;
    int first = fill ? row[u] : 0, lo = first, hi = fill ? row[u + 1] - 1 : 0, count = 0;
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int c = cell_at(a.box, cz + dz, cy + dy, cx + dx);
                if (c < 0)
                    continue;
                for (int s = c ? end[c - 1] : 0; s < end[c]; s++) {
                    int v = item[s];
                    if (ssheet[s] != sheet[u] || v == (int)u)
                        continue;
                    if (gated(phi[u], sphi[s], a.gate, unsure))
                        continue;
                    if (!(v > (int)u ? edge_near(su, sspot[s], a.stride)
                                     : edge_near(sspot[s], su, a.stride)))
                        continue;
                    count++;
                    if (!fill)
                        continue;
                    if (v < (int)u)
                        adj[lo++] = v;
                    else
                        adj[hi--] = v;
                }
            }
        }
    }
    if (!fill) {
        row[u] = count;
        return;
    }
    for (int x = first + 1; x < lo; x++) {
        int v = adj[x], b = x;
        while (b > first && adj[b - 1] > v) {
            adj[b] = adj[b - 1];
            b--;
        }
        adj[b] = v;
    }
    for (int x = lo, b = row[u + 1] - 1; x < b; x++, b--) {
        int v = adj[x];
        adj[x] = adj[b];
        adj[b] = v;
    }
}

kernel void k_label_start(device int *label [[buffer(0)]], constant uint &n [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
    if (i < n)
        label[i] = (int)i;
}

kernel void k_label_hook(device const int *row [[buffer(0)]], device const int *adj [[buffer(1)]],
    device atomic_int *label [[buffer(2)]], device atomic_int *changed [[buffer(3)]],
    constant uint &n [[buffer(4)]], uint u [[thread_position_in_grid]]) {
    if (u >= n)
        return;
    int mine = atomic_load_explicit(label + u, memory_order_relaxed), moved = 0;
    for (int e = row[u]; e < row[u + 1]; e++) {
        int other = atomic_load_explicit(label + adj[e], memory_order_relaxed);
        if (other < mine) {
            atomic_fetch_min_explicit(label + mine, other, memory_order_relaxed);
            moved = 1;
        }
    }
    if (moved)
        atomic_store_explicit(changed, 1, memory_order_relaxed);
}

kernel void k_label_jump(device atomic_int *label [[buffer(0)]], constant uint &n [[buffer(1)]],
    uint u [[thread_position_in_grid]]) {
    if (u >= n)
        return;
    int l = atomic_load_explicit(label + u, memory_order_relaxed);
    for (;;) {
        int next = atomic_load_explicit(label + l, memory_order_relaxed);
        if (next == l)
            break;
        l = next;
    }
    atomic_store_explicit(label + u, l, memory_order_relaxed);
}

kernel void k_label_gather(device const int *label [[buffer(0)]],
    device const int *item [[buffer(1)]], device int *slabel [[buffer(2)]],
    constant uint &n [[buffer(3)]], uint s [[thread_position_in_grid]]) {
    if (s < n)
        slabel[s] = label[item[s]];
}

kernel void k_bridge(device const Spot *spot [[buffer(0)]], device const float2 *phi [[buffer(1)]],
    device const int *sheet [[buffer(2)]], device const Spot *sspot [[buffer(3)]],
    device const float2 *sphi [[buffer(4)]], device const int *ssheet [[buffer(5)]],
    device const int *item [[buffer(6)]], device const int *end [[buffer(7)]],
    constant EdgeArgs &a [[buffer(8)]], device int *row [[buffer(9)]],
    device int *pairs [[buffer(10)]], device atomic_int *unsure [[buffer(11)]],
    device const int *label [[buffer(12)]], device const int *slabel [[buffer(13)]],
    uint u [[thread_position_in_grid]]) {
    if (u >= a.n)
        return;
    Spot su = spot[u];
    float fs = (float)a.stride;
    int cz = (int)floor(su.z / fs), cy = (int)floor(su.y / fs), cx = (int)floor(su.x / fs);
    bool fill = a.fill != 0;
    int count = 0, at = fill ? row[u] : 0, reach = a.reach;
    for (int dz = -reach; dz <= reach; dz++) {
        for (int dy = -reach; dy <= reach; dy++) {
            for (int dx = -reach; dx <= reach; dx++) {
                if (abs(dz) <= 1 && abs(dy) <= 1 && abs(dx) <= 1)
                    continue;
                int c = cell_at(a.box, cz + dz, cy + dy, cx + dx);
                if (c < 0)
                    continue;
                for (int s = c ? end[c - 1] : 0; s < end[c]; s++) {
                    if (ssheet[s] != sheet[u] || slabel[s] == label[u])
                        continue;
                    if (gated(phi[u], sphi[s], a.gate, unsure))
                        continue;
                    if (!bridge_near(su, sspot[s], a.stride, reach))
                        continue;
                    if (fill) {
                        pairs[2 * (at + count)] = (int)u;
                        pairs[2 * (at + count) + 1] = item[s];
                    }
                    count++;
                }
            }
        }
    }
    if (!fill)
        row[u] = count;
}

kernel void k_rows_count(device const int *nodes [[buffer(0)]], device const int *row [[buffer(1)]],
    device int *first [[buffer(2)]], constant uint &n [[buffer(3)]],
    uint k [[thread_position_in_grid]]) {
    if (k < n)
        first[k] = row[nodes[k] + 1] - row[nodes[k]];
}

kernel void k_rows_fill(device const int *nodes [[buffer(0)]], device const int *row [[buffer(1)]],
    device const int *adj [[buffer(2)]], device const int *first [[buffer(3)]],
    device int *to [[buffer(4)]], constant uint &n [[buffer(5)]],
    uint k [[thread_position_in_grid]]) {
    if (k >= n)
        return;
    for (int e = row[nodes[k]], at = first[k]; e < row[nodes[k] + 1]; e++, at++)
        to[at] = adj[e];
}
