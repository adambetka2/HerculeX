#ifndef HX_RAY_MATH_H
#define HX_RAY_MATH_H
#include "ray_backend.h"
#include <math.h>
#ifndef HX_RAY_FN
#define HX_RAY_FN static inline
#endif
HX_RAY_FN int ray_clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
HX_RAY_FN int ray_seam(double a, double b) { return -(int)lrint((b - a) / (2.0 * M_PI)); }
HX_RAY_FN int hx_gap_at(const HxRayGrid *g, int u, double bridge_reach, SEdge *out) {
    int count = 0;
    const Surfel *surfels = g->surfels;
    const int32_t *cell_first = g->cell_first;
    const int64_t *box = g->box;
    int X = g->X, Y = g->Y, Z = g->Z, GX = g->GX, GY = g->GY, GZ = g->GZ, stride = g->stride;
    const SEdge *edges = g->edges;
    const int32_t *adj_to = g->adj_to, *adj_eid = g->adj_eid;
    const int64_t *adj_off = g->adj_off;
    const Surfel *su = &surfels[u];
    if (su->score < 0.20f || bridge_reach <= 1.0)
        return 0;
    double e1x = -su->ny, e1y = su->nx, e1z = 0.0;
    double l1 = hypot(e1x, e1y);
    if (l1 < 1e-3) {
        e1x = 1.0;
        e1y = 0.0;
    } else {
        e1x /= l1;
        e1y /= l1;
    }
    double dn1 = e1x * su->nx + e1y * su->ny;
    e1x -= dn1 * su->nx;
    e1y -= dn1 * su->ny;
    e1z -= dn1 * su->nz;
    l1 = sqrt(e1x * e1x + e1y * e1y + e1z * e1z) + 1e-9;
    e1x /= l1;
    e1y /= l1;
    e1z /= l1;
    double e2x = su->ny * e1z - su->nz * e1y;
    double e2y = su->nz * e1x - su->nx * e1z;
    double e2z = su->nx * e1y - su->ny * e1x;
    int has_dir[4] = {0, 0, 0, 0};
    for (int64_t e = adj_off[u]; e < adj_off[u + 1]; e++) {
        if (edges[adj_eid[e]].cut)
            continue;
        const Surfel *sv = &surfels[adj_to[e]];
        double dx = sv->x - su->x, dy = sv->y - su->y, dz = sv->z - su->z;
        double d1 = dx * e1x + dy * e1y + dz * e1z;
        double d2 = dx * e2x + dy * e2y + dz * e2z;
        if (d1 > 0.4 * stride)
            has_dir[0] = 1;
        if (d1 < -0.4 * stride)
            has_dir[1] = 1;
        if (d2 > 0.4 * stride)
            has_dir[2] = 1;
        if (d2 < -0.4 * stride)
            has_dir[3] = 1;
    }
    double dirs[4][3] = {{e1x, e1y, e1z}, {-e1x, -e1y, -e1z}, {e2x, e2y, e2z}, {-e2x, -e2y, -e2z}};
    for (int d = 0; d < 4; d++) {
        if (has_dir[d])
            continue;
        double px = su->x - box[4], py = su->y - box[2], pz = su->z - box[0];
        double tx = dirs[d][0], ty = dirs[d][1], tz = dirs[d][2];
        int hit_v = -1;
        float hit_d = 1e9f;
        for (double dist = 2.0; dist <= bridge_reach && hit_v < 0; dist += 2.0) {
            px += 2.0 * tx;
            py += 2.0 * ty;
            pz += 2.0 * tz;
            if (px < 2 || px >= X - 2 || py < 2 || py >= Y - 2 || pz < 2 || pz >= Z - 2)
                break;
            if (dist < 0.9 * stride)
                continue;
            int cz = ray_clamp((int)(pz / stride), 0, GZ - 1);
            int cy = ray_clamp((int)(py / stride), 0, GY - 1);
            int cx = ray_clamp((int)(px / stride), 0, GX - 1);
            int32_t cell = (int32_t)(((int64_t)cz * GY + cy) * GX + cx);
            for (int32_t v = cell_first[cell]; v < cell_first[cell + 1]; v++) {
                if (surfels[v].patch == su->patch)
                    continue;
                const Surfel *sv = &surfels[v];
                float ca = su->nx * sv->nx + su->ny * sv->ny + su->nz * sv->nz;
                if (ca < 0.88f)
                    continue;
                double dx = (sv->x - box[4]) - px, dy = (sv->y - box[2]) - py,
                       dz = (sv->z - box[0]) - pz;
                double dn = fabs(dx * sv->nx + dy * sv->ny + dz * sv->nz);
                double dd = sqrt(dx * dx + dy * dy + dz * dz);
                if (dn < 2.0 && dd < 0.85 * stride && (float)dd < hit_d) {
                    hit_d = (float)dd;
                    hit_v = v;
                }
            }
        }
        if (hit_v >= 0) {
            const Surfel *sv = &surfels[hit_v];
            int32_t a = (int32_t)u < hit_v ? (int32_t)u : hit_v;
            int32_t b = (int32_t)u < hit_v ? hit_v : (int32_t)u;
            out[count++] = (SEdge){a, b, 0.35f * fminf(su->score, sv->score), 0, 1};
        }
    }
    return count;
}
HX_RAY_FN int hx_normal_at(const HxRayGrid *g, int u, RayObs *out, PairI32 *pairs, int *count) {
    *count = 0;
    const Surfel *surfels = g->surfels;
    const int32_t *cell_first = g->cell_first;
    const int64_t *box = g->box;
    int X = g->X, Y = g->Y, Z = g->Z, GX = g->GX, GY = g->GY, GZ = g->GZ, stride = g->stride;
    const Surfel *su = &surfels[u];
    double px = su->x - box[4], py = su->y - box[2], pz = su->z - box[0];
    double rx = su->nx, ry = su->ny, rz = su->nz;
    int hit_v = -1;
    float hit_t = 0.0f;
    int32_t last_mp = -1;
    for (double t = 2.5; t <= 44.0; t += 1.0) {
        double qx = px + t * rx, qy = py + t * ry, qz = pz + t * rz;
        if (qx < 1 || qx >= X - 1 || qy < 1 || qy >= Y - 1 || qz < 1 || qz >= Z - 1)
            break;
        int cz = ray_clamp((int)(qz / stride), 0, GZ - 1);
        int cy = ray_clamp((int)(qy / stride), 0, GY - 1);
        int cx = ray_clamp((int)(qx / stride), 0, GX - 1);
        int32_t cell = (int32_t)(((int64_t)cz * GY + cy) * GX + cx);
        for (int32_t v = cell_first[cell]; v < cell_first[cell + 1]; v++) {
            if (surfels[v].patch == su->patch)
                continue;
            const Surfel *sv = &surfels[v];
            if (su->nx * sv->nx + su->ny * sv->ny + su->nz * sv->nz < 0.72f)
                continue;
            double dx = sv->x - su->x, dy = sv->y - su->y, dz = sv->z - su->z;
            double proj = dx * rx + dy * ry + dz * rz;
            if (proj < 2.2 || proj > 44.0)
                continue;
            double lat2 = dx * dx + dy * dy + dz * dz - proj * proj;
            if (lat2 <= (0.75 * stride) * (0.75 * stride)) {
                if (hit_v < 0 && proj <= 44.0) {
                    hit_v = v;
                    hit_t = (float)proj;
                }
                if (proj <= 28.0 && sv->patch != last_mp) {
                    last_mp = sv->patch;
                    pairs[(*count)++] = (PairI32){su->patch, sv->patch};
                    pairs[(*count)++] = (PairI32){sv->patch, su->patch};
                }
                break;
            }
        }
    }
    if (hit_v >= 0) {
        *out = (RayObs){su->patch, surfels[hit_v].patch, hit_t, 0.0f, 1};
        return 1;
    }
    return 0;
}
HX_RAY_FN int hx_stitch_at(const HxRayGrid *g, const HxStitchSweep *s, int u, StitchLink *out) {
    int count = 0;
    const Surfel *surfels = g->surfels;
    const int32_t *cell_first = g->cell_first;
    const int64_t *box = g->box;
    int X = g->X, Y = g->Y, Z = g->Z, GX = g->GX, GY = g->GY, GZ = g->GZ, stride = g->stride;
    const int8_t *pi8 = g->pi8;
    size_t vox = g->vox;
    const SEdge *edges = g->edges;
    const int32_t *adj_to = g->adj_to, *adj_eid = g->adj_eid;
    const int64_t *adj_off = g->adj_off;
    const double cos12[12] = {
        1.0, 0.8660254, 0.5, 0.0, -0.5, -0.8660254, -1.0, -0.8660254, -0.5, 0.0, 0.5, 0.8660254};
    const double sin12[12] = {
        0.0, 0.5, 0.8660254, 1.0, 0.8660254, 0.5, 0.0, -0.5, -0.8660254, -1.0, -0.8660254, -0.5};
    const int32_t *patch_root = s->patch_root, *patch_wc = s->patch_wc, *root_sz = s->root_sz;
    const uint8_t *bu8 = g->bu8;
    int curl = g->curl, cur_min_root = s->cur_min_root;
    double cur_reach = s->cur_reach;
    float cur_min_ca = s->cur_min_ca, cur_max_dn_arc = s->cur_max_dn_arc,
          cur_max_dn_uv = s->cur_max_dn_uv;
    const Surfel *su = &surfels[u];
    int32_t ra = patch_root[su->patch];
    if (root_sz[ra] < cur_min_root)
        return 0;
    int same_deg = 0;
    for (int64_t e = adj_off[u]; e < adj_off[u + 1]; e++) {
        if (edges[adj_eid[e]].cut)
            continue;
        if (patch_root[surfels[adj_to[e]].patch] == ra)
            same_deg++;
    }
    if (same_deg >= 6)
        return 0;
    double e1x = -su->ny, e1y = su->nx, e1z = 0.0;
    double l1 = hypot(e1x, e1y);
    if (l1 < 1e-3) {
        e1x = 1.0;
        e1y = 0.0;
    } else {
        e1x /= l1;
        e1y /= l1;
    }
    double dn1 = e1x * su->nx + e1y * su->ny;
    e1x -= dn1 * su->nx;
    e1y -= dn1 * su->ny;
    e1z -= dn1 * su->nz;
    l1 = sqrt(e1x * e1x + e1y * e1y + e1z * e1z) + 1e-9;
    e1x /= l1;
    e1y /= l1;
    e1z /= l1;
    double e2x = su->ny * e1z - su->nz * e1y;
    double e2y = su->nz * e1x - su->nx * e1z;
    double e2z = su->nx * e1y - su->ny * e1x;
    int32_t wca = patch_wc[su->patch];
    for (int d = 0; d < 12; d++) {
        double tx = cos12[d] * e1x + sin12[d] * e2x;
        double ty = cos12[d] * e1y + sin12[d] * e2y;
        double tz = cos12[d] * e1z + sin12[d] * e2z;
        int32_t best_v = -1;
        float best_d = 1e9f, best_al = 0.0f;
        for (double dist = (double)stride; dist <= cur_reach && best_v < 0; dist += 0.75 * stride) {
            double qx = (su->x - box[4]) + dist * tx;
            double qy = (su->y - box[2]) + dist * ty;
            double qz = (su->z - box[0]) + dist * tz;
            if (qx < 1 || qx >= X - 1 || qy < 1 || qy >= Y - 1 || qz < 1 || qz >= Z - 1)
                break;
            for (int ns = -1; ns <= 1; ns++) {
                double sx = qx + ns * 0.55 * stride * su->nx;
                double sy = qy + ns * 0.55 * stride * su->ny;
                double sz = qz + ns * 0.55 * stride * su->nz;
                int cz = ray_clamp((int)(sz / stride), 0, (int)GZ - 1);
                int cy = ray_clamp((int)(sy / stride), 0, (int)GY - 1);
                int cx = ray_clamp((int)(sx / stride), 0, (int)GX - 1);
                int32_t cell = (int32_t)(((int64_t)cz * GY + cy) * GX + cx);
                for (int32_t v = cell_first[cell]; v < cell_first[cell + 1]; v++) {
                    const Surfel *sv = &surfels[v];
                    int32_t rb = patch_root[sv->patch];
                    if (rb == ra || root_sz[rb] < cur_min_root)
                        continue;
                    if (patch_wc[sv->patch] != wca)
                        continue;
                    int32_t st = curl * ray_seam(su->theta, sv->theta);
                    if (sv->winding - su->winding != st)
                        continue;
                    float ca = su->nx * sv->nx + su->ny * sv->ny + su->nz * sv->nz;
                    if (ca < cur_min_ca)
                        continue;
                    float vx = sv->x - su->x, vy = sv->y - su->y, vz = sv->z - su->z;
                    float d3 = sqrtf(vx * vx + vy * vy + vz * vz);
                    if (d3 < 0.7f * stride || d3 > (float)cur_reach || d3 >= best_d)
                        continue;
                    float nax = su->nx + sv->nx, nay = su->ny + sv->ny, naz = su->nz + sv->nz;
                    float nl = sqrtf(nax * nax + nay * nay + naz * naz) + 1e-6f;
                    nax /= nl;
                    nay /= nl;
                    naz /= nl;
                    float dn_arc = fabsf(vx * nax + vy * nay + vz * naz);
                    float dn_u = fabsf(vx * su->nx + vy * su->ny + vz * su->nz);
                    float dn_v = fabsf(vx * sv->nx + vy * sv->ny + vz * sv->nz);
                    if (dn_arc > cur_max_dn_arc || dn_u > cur_max_dn_uv || dn_v > cur_max_dn_uv ||
                        dn_arc > 0.08f * d3 + 0.8f)
                        continue;
                    int blocked = 0;
                    double phase_acc = 0.0;
                    double prev_phi = pi8 ? atan2(su->sin_w, su->cos_w) : 0.0;
                    int nsteps = (int)(d3 / 3.0f);
                    for (int stp = 1; stp < nsteps && !blocked; stp++) {
                        double f = (double)stp / (double)nsteps;
                        double mx = (su->x - box[4]) + f * vx;
                        double my = (su->y - box[2]) + f * vy;
                        double mz = (su->z - box[0]) + f * vz;
                        if (mx < 1 || mx >= X - 1 || my < 1 || my >= Y - 1 || mz < 1 ||
                            mz >= Z - 1) {
                            blocked = 1;
                            break;
                        }
                        size_t vi = ((size_t)(int)mz * Y + (int)my) * X + (int)mx;
                        if (bu8 && bu8[vi] > 150) {
                            blocked = 1;
                            break;
                        }
                        if (pi8) {
                            double cur_phi = atan2((double)pi8[vox + vi], (double)pi8[vi]);
                            double dphi = cur_phi - prev_phi;
                            if (dphi > M_PI)
                                dphi -= 2.0 * M_PI;
                            else if (dphi < -M_PI)
                                dphi += 2.0 * M_PI;
                            phase_acc += dphi;
                            prev_phi = cur_phi;
                        }
                        int mcz = ray_clamp((int)(mz / stride), 0, (int)GZ - 1);
                        int mcy = ray_clamp((int)(my / stride), 0, (int)GY - 1);
                        int mcx = ray_clamp((int)(mx / stride), 0, (int)GX - 1);
                        int32_t mcell = (int32_t)(((int64_t)mcz * GY + mcy) * GX + mcx);
                        for (int32_t w = cell_first[mcell]; w < cell_first[mcell + 1]; w++) {
                            int32_t rc = patch_root[surfels[w].patch];
                            if (rc == ra || rc == rb)
                                continue;
                            const Surfel *sw = &surfels[w];
                            double dxw = (sw->x - box[4]) - mx;
                            double dyw = (sw->y - box[2]) - my;
                            double dzw = (sw->z - box[0]) - mz;
                            double dnw = fabs(dxw * sw->nx + dyw * sw->ny + dzw * sw->nz);
                            double d2w = dxw * dxw + dyw * dyw + dzw * dzw;
                            double dtw2 = d2w - dnw * dnw;
                            if (dnw < 2.5 && dtw2 < (0.85 * stride) * (0.85 * stride)) {
                                blocked = 1;
                                break;
                            }
                        }
                    }
                    if (blocked)
                        continue;
                    if (pi8 && fabs(phase_acc / (2.0 * M_PI)) > 0.28)
                        continue;
                    best_v = v;
                    best_d = d3;
                    best_al = ca * (1.0f - dn_arc / 3.5f);
                }
            }
        }
        if (best_v >= 0) {
            int32_t ca0 = ra, cb0 = patch_root[surfels[best_v].patch];
            int32_t uu = (int32_t)u, vv = best_v;
            if (ca0 > cb0) {
                int32_t sw = ca0;
                ca0 = cb0;
                cb0 = sw;
                sw = uu;
                uu = vv;
                vv = sw;
            }
            out[count++] = (StitchLink){ca0, cb0, uu, vv, best_d, best_al};
        }
    }
    return count;
}
HX_RAY_FN int hx_y_at(const HxRayGrid *g, SEdge *edges, int u) {
    int y_cuts = 0, stride = g->stride;
    const Surfel *surfels = g->surfels;
    const int64_t *adj_off = g->adj_off;
    const int32_t *adj_to = g->adj_to, *adj_eid = g->adj_eid;
    const Surfel *su = &surfels[u];
    int64_t f0 = adj_off[u], f1 = adj_off[u + 1];
    for (int64_t i = f0; i < f1; i++) {
        if (edges[adj_eid[i]].cut)
            continue;
        const Surfel *s1 = &surfels[adj_to[i]];
        for (int64_t j = i + 1; j < f1; j++) {
            if (edges[adj_eid[j]].cut)
                continue;
            const Surfel *s2 = &surfels[adj_to[j]];
            float dx = s2->x - s1->x, dy = s2->y - s1->y, dz = s2->z - s1->z;
            float dn = fabsf(dx * su->nx + dy * su->ny + dz * su->nz);
            if (dn <= 2.5f)
                continue;
            float dt = sqrtf(fmaxf(0.0f, dx * dx + dy * dy + dz * dz - dn * dn));
            if (dt < 1.15f * stride) {
                int32_t drop = edges[adj_eid[i]].w < edges[adj_eid[j]].w ? adj_eid[i] : adj_eid[j];
                if (!edges[drop].cut) {
                    edges[drop].cut = 1;
                    y_cuts++;
                }
            }
        }
    }
    return y_cuts;
}
HX_RAY_FN void hx_grow_at(const HxRayGrid *g, Surfel *surfels, int seed, int pid, float max_patch_r,
    int *queue, int *cell_stamp, const int *cell_key) {
    const SEdge *edges = g->edges;
    const int64_t *adj_off = g->adj_off;
    const int32_t *adj_to = g->adj_to, *adj_eid = g->adj_eid;
    surfels[seed].patch = pid;
    cell_stamp[cell_key ? cell_key[seed] : surfels[seed].cell] = pid;
    int64_t head = 0, tail = 0;
    queue[tail++] = (int32_t)seed;
    float sx0 = surfels[seed].x, sy0 = surfels[seed].y, sz0 = surfels[seed].z;
    float snx0 = surfels[seed].nx, sny0 = surfels[seed].ny, snz0 = surfels[seed].nz;
    while (head < tail) {
        int32_t u = queue[head++];
        for (int64_t e = adj_off[u]; e < adj_off[u + 1]; e++) {
            int32_t eid = adj_eid[e];
            if (edges[eid].cut || edges[eid].w < 0.20f)
                continue;
            int32_t v = adj_to[e];
            if (surfels[v].patch >= 0)
                continue;
            if (cell_stamp[cell_key ? cell_key[v] : surfels[v].cell] == pid)
                continue;
            float dx = surfels[v].x - sx0, dy = surfels[v].y - sy0, dz = surfels[v].z - sz0;
            if (dx * dx + dy * dy + dz * dz > max_patch_r * max_patch_r)
                continue;
            float dn_seed = fabsf(dx * snx0 + dy * sny0 + dz * snz0);
            if (dn_seed > 2.8f)
                continue;
            float ca_seed = surfels[v].nx * snx0 + surfels[v].ny * sny0 + surfels[v].nz * snz0;
            if (ca_seed < 0.90f)
                continue;
            surfels[v].patch = pid;
            cell_stamp[cell_key ? cell_key[v] : surfels[v].cell] = pid;
            queue[tail++] = v;
        }
    }
}
#endif
