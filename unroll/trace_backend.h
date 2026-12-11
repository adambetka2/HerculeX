#ifndef HX_TRACE_BACKEND_H
#define HX_TRACE_BACKEND_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    union {
        const uint8_t *data;
        const void *resource;
    };
    size_t plane, row;
    int32_t host;
} HxSurfaceView;

typedef struct {
    void *context;
    int (*read)(void *, const int64_t bounds[12], HxSurfaceView *);
} HxSurfaceSource;

typedef struct {
    float x, y, z, nx, ny, nz, score, cos_w, sin_w, spacing, theta;
    int32_t cell, count, patch, winding;
} Surfel;

typedef struct {
    int32_t a, b;
    float w;
    int8_t cut, kind;
} SEdge;

typedef struct {
    int first[3], shape[3], volume[3], origin[3], stride, previous;
    int64_t box[6];
} HxEdgeTile;

typedef struct {
    int32_t *base, *count;
    int grid[3];
    SEdge *edges;
    int64_t length, capacity;
} HxTileGraph;

typedef int (*HxEdgePass)(const HxEdgeTile *, const HxSurfaceView *, const Surfel *,
    const int32_t *, const int32_t *, int32_t, SEdge **, int64_t *);
int hx_trace_tile_edges(HxTileGraph *, const HxEdgeTile *, const HxSurfaceView *, const Surfel *,
    int32_t, int32_t, HxEdgePass);
int hx_trace_device_edges(const HxEdgeTile *, const HxSurfaceView *, const Surfel *,
    const int32_t *, const int32_t *, int32_t, SEdge **, int64_t *);
int hx_trace_run(int argc, char **argv, const HxSurfaceSource *);

#ifdef __cplusplus
}
#endif
#endif
