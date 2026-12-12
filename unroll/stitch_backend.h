#ifndef HX_STITCH_BACKEND_H
#define HX_STITCH_BACKEND_H

#include <math.h>
#include <stdint.h>

#ifndef STITCH_SHARED
#define STITCH_SHARED static inline
#endif

#define STITCH_PI 3.14159265358979323846
#define STITCH_BLOCK 32

typedef struct {
    float x, y, z;
    float nx, ny, nz;
} StitchSpot;

typedef struct {
    StitchSpot spot;
    float score, cos_w, sin_w, spacing, theta;
    int32_t cell, count, patch, winding;
} StitchSurfel;

typedef struct {
    int32_t at, hit, tie;
    float dist;
} StitchSeamHit;

typedef struct {
    int32_t at, hit, tie;
} StitchRayHit;

typedef struct HxStitchDevice HxStitchDevice;

STITCH_SHARED double stitch_phi(float theta, int32_t winding, int curl) {
    return (double)curl * (double)theta + 2.0 * STITCH_PI * (double)winding;
}

STITCH_SHARED int stitch_seam_near(
    const StitchSpot *sa, const StitchSpot *sb, float normal_reach, float *dist) {
    float ca = sa->nx * sb->nx + sa->ny * sb->ny + sa->nz * sb->nz;
    if (ca < 0.75f)
        return 0;
    float vx = sb->x - sa->x, vy = sb->y - sa->y, vz = sb->z - sa->z;
    float d = sqrtf(vx * vx + vy * vy + vz * vz);
    float dn = fabsf(vx * sa->nx + vy * sa->ny + vz * sa->nz);
    if (dn > normal_reach)
        return 0;
    *dist = d;
    return 1;
}

STITCH_SHARED int stitch_ray_near(
    const StitchSpot *sa, const StitchSpot *sb, double qx, double qy, double qz, double *reach) {
    double ex = sb->x - qx, ey = sb->y - qy, ez = sb->z - qz;
    double along = ex * sa->nx + ey * sa->ny + ez * sa->nz;
    double off2 = ex * ex + ey * ey + ez * ez - along * along;
    if (fabs(along) > 1.5 || off2 > 9.0)
        return 0;
    if (sa->nx * sb->nx + sa->ny * sb->ny + sa->nz * sb->nz < 0.7)
        return 0;
    *reach = along;
    return 1;
}

STITCH_SHARED int stitch_edge_near(const StitchSpot *su, const StitchSpot *sv, int stride) {
    float max_dt = 2.05f * stride;
    float max_dn = fminf(3.6f, 0.45f * stride);
    float ca = su->nx * sv->nx + su->ny * sv->ny + su->nz * sv->nz;
    if (ca < 0.65f)
        return 0;
    float vx = sv->x - su->x, vy = sv->y - su->y, vz = sv->z - su->z;
    float nax = su->nx + sv->nx, nay = su->ny + sv->ny, naz = su->nz + sv->nz;
    float nl = sqrtf(nax * nax + nay * nay + naz * naz) + 1e-6f;
    nax /= nl;
    nay /= nl;
    naz /= nl;
    float dn = fabsf(vx * nax + vy * nay + vz * naz);
    float d2 = vx * vx + vy * vy + vz * vz;
    float dt = sqrtf(fmaxf(0.0f, d2 - dn * dn));
    if (dt > max_dt || dt < 0.12f * stride)
        return 0;
    if (dn > max_dn || dn > 0.45f * dt + 1.0f)
        return 0;
    return 1;
}

STITCH_SHARED int stitch_bridge_near(
    const StitchSpot *su, const StitchSpot *sv, int stride, int reach) {
    float ca = su->nx * sv->nx + su->ny * sv->ny + su->nz * sv->nz;
    if (ca < 0.72f)
        return 0;
    float vx = sv->x - su->x, vy = sv->y - su->y, vz = sv->z - su->z;
    float nax = su->nx + sv->nx, nay = su->ny + sv->ny, naz = su->nz + sv->nz;
    float nl = sqrtf(nax * nax + nay * nay + naz * naz) + 1e-6f;
    nax /= nl;
    nay /= nl;
    naz /= nl;
    float dn = fabsf(vx * nax + vy * nay + vz * naz);
    float d3 = sqrtf(vx * vx + vy * vy + vz * vz);
    if (d3 > ((float)reach + 0.5f) * stride || dn > 3.5f)
        return 0;
    return 1;
}

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    HxStitchDevice *(*open)(void);
    void (*close)(HxStitchDevice *g);
    const char *(*name)(const HxStitchDevice *g);
    void (*timed)(HxStitchDevice *g);
    void (*report)(const HxStitchDevice *g);
    int (*unit)(HxStitchDevice *g, int32_t unit, const StitchSurfel *surfels, const int32_t *piece,
        int64_t count);
    void (*units_drop)(HxStitchDevice *g);
    int64_t (*seam)(HxStitchDevice *g, int32_t unit_a, int32_t unit_b, double lo, double hi,
        float reach, float normal_reach, StitchSeamHit **hits);
    int64_t (*rays)(
        HxStitchDevice *g, int32_t unit, int32_t every, double reach, StitchRayHit **hits);
    int (*emit_open)(HxStitchDevice *g, int64_t nodes, int32_t sheets, const int64_t *sheet_first,
        const StitchSurfel *const *sheet_nodes, const int32_t *order, int32_t stride, int32_t curl,
        int32_t bridge, double phi_gate, int32_t *label, int32_t **pairs, int64_t *pair_count);
    int (*emit_bridges)(HxStitchDevice *g, const int32_t *from, const int32_t *to, int64_t count);
    int (*emit_flatten)(HxStitchDevice *g, const int32_t *slot_node, int64_t slots,
        const int64_t *piece_first, int32_t pieces, int32_t steps, double tolerance, double held,
        float *u, float *v);
    int (*emit_rows)(
        HxStitchDevice *g, const int32_t *nodes, int64_t count, int64_t *first, int32_t **to);
    void (*emit_close)(HxStitchDevice *g);
    int64_t batch_surfels;
} HxStitchBackend;
const HxStitchBackend *hx_stitch_backend(void);

#ifdef __cplusplus
}
#endif

#endif
