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
int hx_wsm_solve(int64_t nsurf, Surfel *surfels, int32_t npatches, const float *patch_theta,
    const int32_t *patch_size, int64_t nterms, const int32_t *tp_in, const int32_t *tq_in,
    const int32_t *tk_in, const float *tup_in, const float *tdn_in, const int8_t *tkind_in,
    int64_t nmutex, const int32_t *ma, const int32_t *mb, int32_t curl, int32_t min_nodes,
    int32_t min_votes, int32_t use_cuda_flow, const char *save_graph_dir, const char *out_dir,
    const char *sample, const char *scan, double voxel_um, int32_t stride);

#ifdef __cplusplus
}
#endif
#endif
