/* The ink reader (readable() in sampling.h) and the layout (hx_readable_surface and
 * hx_layout_facing_away) must show and read a piece from the same face. Both pick it with one
 * rule in sampling/face_side.h: the axis centre is taken at hx_face_height, and hx_normals_turn
 * votes with the smoothed positions. This test writes a curved, irregular piece, runs both paths
 * on the same files around two near ties, and checks that they agree each time:
 * - with a vertical axis, voting with the positions before the normal smoothing picks one face
 *   and voting with the smoothed positions the other;
 * - with a slanted axis, taking the centre at the median height of the extended surface picks
 *   one face and taking it at the reader's height the other.
 * The axes are placed to make these ties, not to look like a scroll's. Both paths must also build
 * the same positions and normals, up to the normals' sign. */
#include "../base.h"
#include "../storage/storage.h"
#include "../scans/scans.h"
#include "../sampling/sampling.h"
/* sampling.h and column_sampling.c both define these names; keep each file its own. */
#undef BRIDGE
#undef RELAXATIONS
#define reflected column_reflected
#define gaussian_axis column_gaussian_axis
#ifndef HX_COLUMN_NATIVE
#define HX_COLUMN_NATIVE
#endif
#ifndef HX_MESH_BRIDGE
#define HX_MESH_BRIDGE
#endif
#include "../sampling/column_sampling.c"
#undef reflected
#undef gaussian_axis

static int hx_layout_facing_away(
    const float *surface, size_t rows, size_t columns, double x, double y) {
    if (rows < 3 || columns < 3) {
        return 0;
    }
    size_t plane = rows * columns;
    const float *yy = surface + plane, *zz = yy + plane, *normal = zz + plane;
    int turned = hx_normals_turn(surface, normal + 3 * plane, normal, plane, x, y);
    double own = 0;
    for (size_t row = 1; row + 1 < rows; row++) {
        size_t end = (row + 1) * columns - 1;
        for (size_t i = row * columns + 1; i < end; i++) {
            if (!(surface[i] > 0 && surface[i - 1] > 0 && surface[i + 1] > 0 &&
                    surface[i - columns] > 0 && surface[i + columns] > 0)) {
                continue;
            }
            double cx = (surface[i + 1] - surface[i - 1]) * 0.5;
            double cy = (yy[i + 1] - yy[i - 1]) * 0.5;
            double cz = (zz[i + 1] - zz[i - 1]) * 0.5;
            double rx = (surface[i + columns] - surface[i - columns]) * 0.5;
            double ry = (yy[i + columns] - yy[i - columns]) * 0.5;
            double rz = (zz[i + columns] - zz[i - columns]) * 0.5;
            own += (cy * rz - cz * ry) * normal[i] + (cz * rx - cx * rz) * normal[plane + i] +
                (cx * ry - cy * rx) * normal[2 * plane + i];
        }
    }
    return turned ? own > 0 : own < 0;
}

enum { ROWS = 30, COLUMNS = 60, STRIDE = 4 };

static void face_require(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "face side golden failed: %s\n", message);
        exit(1);
    }
}

static void face_plane(const char *root, char axis, const float *values) {
    char path[256];
    snprintf(path, sizeof(path), "%s/%c.tif", root, axis);
    TIFF *file = TIFFOpen(path, "w");
    face_require(file && TIFFSetField(file, TIFFTAG_IMAGEWIDTH, COLUMNS) &&
            TIFFSetField(file, TIFFTAG_IMAGELENGTH, ROWS) &&
            TIFFSetField(file, TIFFTAG_BITSPERSAMPLE, 32) &&
            TIFFSetField(file, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_IEEEFP) &&
            TIFFSetField(file, TIFFTAG_SAMPLESPERPIXEL, 1) &&
            TIFFSetField(file, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
            TIFFSetField(file, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK),
        "piece TIFF tags");
    for (uint32_t r = 0; r < ROWS; r++) {
        face_require(TIFFWriteScanline(file, (void *)(values + (size_t)r * COLUMNS), r, 0) >= 0,
            "piece TIFF pixels");
    }
    TIFFClose(file);
}

/* Where the vote of `points` changes sign as the axis centre moves along x at height y. */
static double face_tie(const float *read, size_t plane, const float *points, double y) {
    const float *normal = read + 3 * plane;
    double slope = 0, rest = 0;
    for (size_t i = 0; i < plane; i++) {
        if (read[i] > 0) {
            slope += normal[i];
            rest += normal[plane + i] * (y - points[plane + i]) - normal[i] * points[i];
        }
    }
    face_require(fabs(slope) > 1, "the vote moves with the axis centre");
    return -rest / slope;
}

/* The axis through (x, y) at height level, leaning by slant in x per unit of z. */
static void face_axis(double *line, double x, double y, double level, double slant) {
    double knots[2] = {level - 1000., level + 1000.};
    for (int k = 0; k < 2; k++) {
        line[3 * k] = knots[k];
        line[3 * k + 1] = x + slant * (knots[k] - level);
        line[3 * k + 2] = y;
    }
}

static double face_axis_x(const double *line, double z) {
    return line[1] + (line[4] - line[1]) * (z - line[0]) / (line[3] - line[0]);
}

/* 1 when the grid's own normal points away from the face readable() reads. When read is not NULL,
 * also checks that readable() built the same positions and normals as hx_readable_surface. */
static int face_reader_away(const char *root, double *line, const float *read) {
    Arena a = arena((size_t)1 << 30);
    Surface s = load_surface(&a, root);
    Readable r = readable(&a, s, line, 2);
    Surface *e = &r.margined;
    i64 w = e->w, n = (i64)e->h * w;
    if (read) {
        int same = 1;
        float sign = r.normal[0] * read[3 * n] < 0 ? -1.f : 1.f;
        for (i64 i = 0; i < 3 * n; i++) {
            same &= e->xyz[i] == read[i] && r.normal[i] == sign * read[3 * n + i];
        }
        face_require(same, "the reader and the layout build the same positions and normals");
    }
    const f32 *px = e->xyz, *py = px + n, *pz = py + n;
    double own = 0;
    for (i64 row = 1; row + 1 < e->h; row++) {
        for (i64 i = row * w + 1; i < (row + 1) * w - 1; i++) {
            if (!(px[i] > 0 && px[i - 1] > 0 && px[i + 1] > 0 && px[i - w] > 0 && px[i + w] > 0))
                continue;
            double cx = (px[i + 1] - px[i - 1]) * .5, cy = (py[i + 1] - py[i - 1]) * .5,
                   cz = (pz[i + 1] - pz[i - 1]) * .5;
            double rx = (px[i + w] - px[i - w]) * .5, ry = (py[i + w] - py[i - w]) * .5,
                   rz = (pz[i + w] - pz[i - w]) * .5;
            own += (cy * rz - cz * ry) * r.normal[i] + (cz * rx - cx * rz) * r.normal[n + i] +
                (cx * ry - cy * rx) * r.normal[2 * n + i];
        }
    }
    munmap(a.base, a.size);
    return own < 0;
}

int main(void) {
    char scratch[] = "/tmp/hx-face-side-golden-XXXXXX";
    const char *root = mkdtemp(scratch);
    face_require(root != NULL, "temporary folder");
    size_t cells = (size_t)ROWS * COLUMNS;
    float *xyz = malloc(3 * cells * sizeof(*xyz));
    face_require(xyz != NULL, "out of memory");
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLUMNS; c++) {
            double theta = 4. * c / (COLUMNS - 1);
            size_t at = (size_t)r * COLUMNS + c;
            int cut = r >= ROWS / 2 && !(c < 10 || (c >= 30 && c < 40));
            xyz[at] = cut ? -1.f : (float)(500. + 60. * cos(theta));
            xyz[cells + at] = cut ? -1.f : (float)(500. + 60. * sin(theta));
            xyz[2 * cells + at] = cut ? -1.f : (float)(1000. + STRIDE * r + .5 * c);
        }
    }
    face_plane(root, 'x', xyz);
    face_plane(root, 'y', xyz + cells);
    face_plane(root, 'z', xyz + 2 * cells);
    char meta[256];
    snprintf(meta, sizeof(meta), "%s/meta.json", root);
    FILE *file = fopen(meta, "w");
    face_require(file && fprintf(file, "{\"stride\": %d, \"voxel_um\": 9.362}\n", STRIDE) > 0 &&
            !fclose(file),
        "piece meta.json");

    int rows = 0, columns = 0;
    float level = NAN;
    float *read = hx_readable_surface(root, STRIDE, 9.362, &rows, &columns, &level);
    face_require(
        read && rows == ROWS + 4 && columns == COLUMNS + 4 && isfinite(level), "readable surface");
    size_t plane = (size_t)rows * columns, inside = 0;
    float *heights = malloc(plane * sizeof(*heights));
    face_require(heights != NULL, "out of memory");
    for (size_t i = 0; i < plane; i++) {
        if (read[i] > 0) {
            heights[inside++] = read[2 * plane + i];
        }
    }
    float extended = hx_face_height(heights, inside);
    face_require(fabs(extended - level) > 1, "the margin moves the median height");
    double y = 500., line[6];
    double raw = face_tie(read, plane, read, y),
           smooth = face_tie(read, plane, read + 6 * plane, y);
    face_require(fabs(raw - smooth) > 4, "smoothing moves the tie by several voxels");

    /* Vertical axis between the two ties: only the positions decide. */
    double x = (raw + smooth) / 2;
    face_axis(line, x, y, level, 0);
    face_require(hx_normals_turn(read, read + 6 * plane, read + 3 * plane, plane, x, y) !=
            hx_normals_turn(read, read, read + 3 * plane, plane, x, y),
        "the near tie falls on opposite faces with and without the normal smoothing");
    int reader = face_reader_away(root, line, read);
    face_require(hx_layout_facing_away(read, rows, columns, x, y) == reader,
        "with a vertical axis the layout shows the face the reader reads");
    float *unsmoothed = malloc(9 * plane * sizeof(*unsmoothed));
    face_require(unsmoothed != NULL, "out of memory");
    memcpy(unsmoothed, read, 6 * plane * sizeof(*read));
    memcpy(unsmoothed + 6 * plane, read, 3 * plane * sizeof(*read));
    face_require(hx_layout_facing_away(unsmoothed, rows, columns, x, y) != reader,
        "a vote on the positions before the smoothing would show the other face");
    free(unsmoothed);

    /* Slanted axis through the smoothed tie halfway between the two heights: only the height
     * the centre is taken at decides. */
    double slant = 6. / (extended - level);
    face_axis(line, smooth, y, (level + extended) / 2, slant);
    double at_level = face_axis_x(line, level), at_extended = face_axis_x(line, extended);
    reader = face_reader_away(root, line, NULL);
    face_require(hx_layout_facing_away(read, rows, columns, at_level, y) == reader,
        "with a slanted axis the layout shows the face the reader reads");
    face_require(hx_layout_facing_away(read, rows, columns, at_extended, y) != reader,
        "a centre at the median height of the extended surface would show the other face");

    free(heights);
    free(read);
    free(xyz);
    const char *files[] = {"x.tif", "y.tif", "z.tif", "meta.json"};
    for (int k = 0; k < 4; k++) {
        char path[256];
        snprintf(path, sizeof(path), "%s/%s", root, files[k]);
        unlink(path);
    }
    rmdir(root);
    return 0;
}
