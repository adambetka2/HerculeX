/* The rule that picks the face a piece is read on. The ink reader (readable_cells and grid_normals
 * in sampling.h) and the layout (hx_readable_surface and hx_layout_facing_away) both use it, so a
 * near tie falls on the same face in both. */
#ifndef HX_FACE_SIDE_H
#define HX_FACE_SIDE_H

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static inline int hx_face_float_order(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* The height the axis centre is taken at: the median z of the cells kept after bridging and
 * smoothing, before the margin is added. Sorts z in place; NAN when no cell is kept. */
static inline float hx_face_height(float *z, size_t count) {
    if (!count) {
        return NAN;
    }
    qsort(z, count, sizeof(*z), hx_face_float_order);
    return count % 2 ? z[count / 2] : (z[count / 2 - 1] + z[count / 2]) / 2.0f;
}

/* 1 when the normals must be turned to point, on balance, towards the axis centre (x, y). A cell
 * votes when its position is set (mesh_x > 0), with the positions the normals were taken from,
 * after the normal smoothing (points), and with the normals as computed (normal). points and
 * normal hold an x plane, then a y plane, of cells values each. */
static inline int hx_normals_turn(const float *mesh_x, const float *points, const float *normal,
    size_t cells, double x, double y) {
    double sign = 0;
    for (size_t i = 0; i < cells; i++) {
        if (mesh_x[i] > 0) {
            double ix = x - points[i], iy = y - points[cells + i];
            sign += normal[i] * ix + normal[cells + i] * iy;
        }
    }
    return sign < 0;
}

#endif
