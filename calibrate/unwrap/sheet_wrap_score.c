#ifndef HX_MESH_REF
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int64_t Index;

void hx_wrap_node_area(
    Index n, float cell, const float *nx, const float *ny, const float *nz, float *out) {
    for (Index i = 0; i < n; i++) {
        float a = nx[i], b = ny[i], c = nz[i];
        float norm = sqrtf(a * a + b * b + c * c);
        float spread = (fabsf(a) + fabsf(b) + fabsf(c)) / (norm < 1e-6f ? 1e-6f : norm);
        out[i] = cell / (spread < 1 ? 1 : spread);
    }
}

typedef struct {
    uint64_t group;
    int64_t delta;
    Index index;
} Vote;

static int vote_order(const void *left, const void *right) {
    const Vote *a = left, *b = right;
    if (a->group != b->group)
        return a->group < b->group ? -1 : 1;
    return (a->delta > b->delta) - (a->delta < b->delta);
}

static void assign(Vote *v, Index n, uint8_t *out, int yes, int no) {
    if (!n)
        return;
    qsort(v, (size_t)n, sizeof(*v), vote_order);
    for (Index start = 0; start < n;) {
        Index end = start, best = 0;
        int64_t mode = 0;
        while (end < n && v[end].group == v[start].group) {
            Index first = end++;
            while (end < n && v[end].group == v[start].group && v[end].delta == v[first].delta)
                end++;
            if (end - first > best) {
                best = end - first;
                mode = v[first].delta;
            }
        }
        for (Index i = start; i < end; i++)
            out[v[i].index] = v[i].delta == mode ? yes : no;
        start = end;
    }
}

static Vote *votes(Index n) {
    return n >= 0 && (uint64_t)n <= SIZE_MAX / sizeof(Vote)
        ? malloc((size_t)(n ? n : 1) * sizeof(Vote))
        : NULL;
}

static uint64_t group_stride(const int64_t *group, Index n) {
    int64_t largest = INT64_MIN;
    for (Index i = 0; i < n; i++) {
        if (group[i] > largest)
            largest = group[i];
    }
    return (uint64_t)largest + 1;
}

int hx_wrap_modal(Index n, const int64_t *piece, const int64_t *group, const void *levels, int kind,
    uint8_t *mask) {
    Vote *v = votes(n);
    if (!v) {
        return -1;
    }
    const int64_t *offset = levels;
    const double *real = levels;
    uint64_t stride = group_stride(group, n);
    Index used = 0;
    for (Index i = 0; i < n; i++) {
        int64_t key;
        if (kind == 1) {
            if (isnan(real[i])) {
                mask[i] = 0;
                continue;
            }
            double x = real[i] == 0 ? 0 : real[i];
            memcpy(&key, &x, sizeof(key));
            if (key < 0)
                key ^= INT64_MAX;
        } else {
            key = kind == 2 ? offset[i] ^ INT64_MIN : offset[i];
        }
        v[used++] =
            (Vote){.group = (uint64_t)piece[i] * stride + group[i], .delta = key, .index = i};
    }
    assign(v, used, mask, 1, 0);
    free(v);
    return 0;
}

static int64_t integer_at(const void *p, int width, Index i) {
    return width == 4 ? ((const int32_t *)p)[i] : ((const int64_t *)p)[i];
}

int hx_wrap_classify(Index n, Index k, const void *candidates, int cb, Index nodes,
    const void *membership, int pb, const double *angle, const double *reference,
    const int64_t *groups, const uint8_t *valid, Index possible, const uint8_t *unknown, int f32,
    uint8_t *labels, int64_t *out) {
    Vote *v = votes(n);
    if (!v) {
        return -1;
    }
    Index count = 0;
    int bad = 0;
    int64_t largest = INT64_MIN;
    for (Index i = 0; i < n && !bad; i++) {
        out[i] = -1;
        labels[i] = 2;
        for (Index j = 0; j < k; j++) {
            int64_t node = integer_at(candidates, cb, i * k + j);
            if (node < 0)
                continue;
            if (node >= nodes) {
                bad = 1;
                break;
            }
            int64_t p = integer_at(membership, pb, node);
            if (p >= possible) {
                bad = 1;
                break;
            }
            if (p < 0 || !valid[p] || out[i] >= 0)
                continue;
            out[i] = p;
            labels[i] = 3;
            if (!unknown[i]) {
                double diff = reference[i] - angle[node];
                double rounded = nearbyint(f32 ? (double)(float)diff : diff);
                int64_t d = rounded >= -0x1p63 && rounded < 0x1p63 ? (int64_t)rounded : INT64_MIN;
                if (groups[i] > largest)
                    largest = groups[i];
                v[count++] = (Vote){.group = (uint64_t)groups[i], .delta = d, .index = i};
            }
        }
    }
    if (!bad) {
        uint64_t stride = (uint64_t)largest + 1;
        for (Index i = 0; i < count; i++)
            v[i].group += (uint64_t)out[v[i].index] * stride;
        assign(v, count, labels, 0, 1);
    }
    free(v);
    return bad ? -2 : 0;
}

typedef struct {
    int64_t mesh;
    Index index;
} Position;

static int position_order(const void *l, const void *r) {
    const Position *a = l, *b = r;
    if (a->mesh != b->mesh)
        return a->mesh < b->mesh ? -1 : 1;
    return (a->index > b->index) - (a->index < b->index);
}

Index hx_wrap_wrong_blobs(Index n, const int64_t *ms, const int64_t *ys, const int64_t *xs,
    const int8_t *labels, double least) {
    if (!n) {
        return 0;
    }
    Position *order =
        (size_t)n <= SIZE_MAX / sizeof(*order) ? malloc((size_t)n * sizeof(*order)) : NULL;
    int ok = order != NULL, ordered = 1;
    Index total = 0;
    for (Index i = 0; ok && i < n; i++) {
        order[i] = (Position){.mesh = ms[i], .index = i};
        if (i && ms[i] < ms[i - 1])
            ordered = 0;
    }
    if (ok && !ordered)
        qsort(order, (size_t)n, sizeof(*order), position_order);
    for (Index a = 0; ok && a < n;) {
        Index end = a;
        int64_t mx = -1, my = -1;
        int wrong = 0;
        while (end < n && order[end].mesh == order[a].mesh) {
            Index i = order[end++].index;
            wrong |= labels[i] == 1;
            if (ys[i] > my)
                my = ys[i];
            if (xs[i] > mx)
                mx = xs[i];
        }
        if (!wrong) {
            a = end;
            continue;
        }
        if (mx > INT64_MAX - 4 || my > INT64_MAX - 4 ||
            (uint64_t)(my + 4) > SIZE_MAX / (uint64_t)(mx + 4)) {
            ok = 0;
            break;
        }
        Index w = mx + 4, h = my + 4;
        if (h > INT64_MAX / w) {
            ok = 0;
            break;
        }
        uint8_t *grid = calloc((size_t)h * w, 1);
        Index *queue = malloc((size_t)(end - a) * sizeof(*queue));
        if (!grid || !queue)
            ok = 0;
        for (Index j = a; ok && j < end; j++) {
            Index i = order[j].index;
            int64_t y = ys[i] < 0 ? ys[i] + my + 2 : ys[i];
            int64_t x = xs[i] < 0 ? xs[i] + mx + 2 : xs[i];
            if (x < 0 || y < 0) {
                ok = -1;
                break;
            }
            grid[(y + 1) * w + x + 1] = labels[i] == 1;
        }
        Index direction[] = {-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1};
        for (Index start = w; ok == 1 && start < (h - 1) * w; start++) {
            if (!grid[start])
                continue;
            grid[start] = 0;
            queue[0] = start;
            Index tail = 1;
            for (Index head = 0; head < tail; head++) {
                for (int k = 0; k < 8; k++) {
                    Index next = queue[head] + direction[k];
                    if (grid[next]) {
                        grid[next] = 0;
                        queue[tail++] = next;
                    }
                }
            }
            if (tail >= least)
                total += tail;
        }
        free(queue);
        free(grid);
        if (ok < 0)
            break;
        a = end;
    }
    free(order);
    return ok == 1 ? total : ok == 0 ? -1 : -2;
}
#else
typedef struct {
    double x, y, z;
    size_t next;
} MeshCell;

typedef struct {
    int x, y, z;
    size_t first;
} MeshBucket;

typedef struct {
    MeshCell *cells;
    MeshBucket *table;
    size_t count, slots;
    double bound;
} MeshSearch;

typedef struct {
    size_t unit, size;
    int tier_a;
} MeshRank;

typedef struct {
    int64_t q, f;
} MeshPair;

typedef struct {
    int64_t a, b, step;
} MeshEdge;

static size_t mesh_bucket(const MeshSearch *s, int x, int y, int z) {
    uint64_t h = (uint64_t)x * UINT64_C(0x9e3779b97f4a7c15) ^
        (uint64_t)y * UINT64_C(0xbf58476d1ce4e5b9) ^ (uint64_t)z * UINT64_C(0x94d049bb133111eb);
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    size_t slot = (h ^ (h >> 27)) & (s->slots - 1);
    while (s->table[slot].first) {
        const MeshBucket *b = s->table + slot;
        if (b->x == x && b->y == y && b->z == z) {
            break;
        }
        slot = (slot + 1) & (s->slots - 1);
    }
    return slot;
}

static int mesh_bin(double x, double step, int *out) {
    double c = floor(x / step);
    if (!(c >= INT_MIN + 1 && c <= INT_MAX - 1)) {
        return 0;
    }
    *out = (int)c;
    return 1;
}

static int mesh_index(MeshSearch *s) {
    size_t slots = 1;
    if (s->count > SIZE_MAX / 4) {
        return 0;
    }
    while (slots < 2 * s->count + 1) {
        slots *= 2;
    }
    s->table = calloc(slots, sizeof(*s->table));
    if (!s->table) {
        return 0;
    }
    s->slots = slots;
    for (size_t i = 0; i < s->count; i++) {
        MeshCell *p = s->cells + i;
        int x, y, z;
        if (!mesh_bin(p->x, s->bound, &x) || !mesh_bin(p->y, s->bound, &y) ||
            !mesh_bin(p->z, s->bound, &z)) {
            return 0;
        }
        size_t slot = mesh_bucket(s, x, y, z);
        p->next = s->table[slot].first;
        s->table[slot] = (MeshBucket){x, y, z, i + 1};
    }
    return 1;
}

static int mesh_nearest(const MeshSearch *s, const double p[3], size_t *out, int lim, double r) {
    int ix, iy, iz;
    if (!mesh_bin(p[0], s->bound, &ix) || !mesh_bin(p[1], s->bound, &iy) ||
        !mesh_bin(p[2], s->bound, &iz)) {
        return 0;
    }
    double dist[32], worst = r * r;
    int found = 0;
    for (int dz = -1; dz <= 1; dz++) {
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                size_t bucket = mesh_bucket(s, ix + dx, iy + dy, iz + dz);
                for (size_t j = s->table[bucket].first; j; j = s->cells[j - 1].next) {
                    const MeshCell *c = s->cells + j - 1;
                    double x = c->x - p[0], y = c->y - p[1], z = c->z - p[2];
                    double d = x * x + y * y + z * z;
                    if (d > worst || (found < lim && d == worst)) {
                        continue;
                    }
                    int full = found == lim, at = full ? lim - 1 : found++;
                    if (full && d == dist[at] && j > out[at]) {
                        continue;
                    }
                    while (at && (d < dist[at - 1] || (d == dist[at - 1] && j < out[at - 1]))) {
                        dist[at] = dist[at - 1];
                        out[at] = out[at - 1];
                        at--;
                    }
                    dist[at] = d;
                    out[at] = j;
                    if (found == lim) {
                        worst = dist[lim - 1];
                    }
                }
            }
        }
    }
    return found;
}

static int mesh_rank_order(const void *a, const void *b) {
    const MeshRank *x = a, *y = b;
    if (x->tier_a != y->tier_a) {
        return y->tier_a - x->tier_a;
    }
    if (x->size != y->size) {
        return x->size > y->size ? -1 : 1;
    }
    return (x->unit > y->unit) - (x->unit < y->unit);
}

static int mesh_edge_order(const void *a, const void *b) {
    const MeshEdge *x = a, *y = b;
    if (x->a != y->a) {
        return (x->a > y->a) - (x->a < y->a);
    }
    if (x->b != y->b) {
        return (x->b > y->b) - (x->b < y->b);
    }
    return (x->step > y->step) - (x->step < y->step);
}

static int mesh_turn_order(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int mesh_windings(const char *name, long value[2]) {
    const char *at = name;
    while ((at = strstr(at, "-w"))) {
        at += 2;
        char *end;
        value[0] = strtol(at, &end, 10);
        if (end != at && *end == '-') {
            const char *after = end + 1;
            value[1] = strtol(after, &end, 10);
            if (end != after && value[0] >= 0 && value[1] >= 0) {
                return 1;
            }
        }
    }
    return 0;
}

static int mesh_tier(uint32_t code, const char *selection) {
    return code && code < 128 && strchr(selection, (int)code) != NULL;
}

static double mesh_depth(
    const MeshCell *p, const MeshCell *q, double *const normal[], size_t i, double lateral) {
    double x = q->x - p->x, y = q->y - p->y, z = q->z - p->z;
    double dep = fabs(x * normal[0][i] + y * normal[1][i] + z * normal[2][i]);
    return fmax(0., x * x + y * y + z * z - dep * dep) <= lateral * lateral ? dep : INFINITY;
}

static void mesh_audit_row(
    json_object *array, int64_t a, int64_t b, int64_t c, int64_t hits, double agreement) {
    json_object *row = json_object_new_array();
    json_object_array_add(row, json_object_new_int64(a));
    json_object_array_add(row, json_object_new_int64(b));
    json_object_array_add(row, json_object_new_int64(c));
    if (hits) {
        json_object_array_add(row, json_object_new_int64(hits));
        json_object_array_add(row, json_object_new_double(agreement));
    }
    json_object_array_add(array, row);
}

static double *mesh_f64(Arena *a, zip_t *z, const char *path, const char *key, int64_t *n) {
    Array x = npz_member(a, z, path, key, 0);
    if (!x.data) {
        return NULL;
    }
    *n = elements(x);
    double *out = push(a, (size_t)(*n ? *n : 1) * sizeof(*out));
    if (!strcmp(x.descr, "<f8")) {
        memcpy(out, x.data, (size_t)*n * sizeof(*out));
    } else if (!strcmp(x.descr, "<f4")) {
        for (int64_t i = 0; i < *n; i++) {
            out[i] = ((const float *)x.data)[i];
        }
    } else {
        return NULL;
    }
    return out;
}

static int64_t *mesh_i64(Arena *a, zip_t *z, const char *path, const char *key, int64_t *n) {
    Array x = npz_member(a, z, path, key, 0);
    if (!x.data) {
        return NULL;
    }
    *n = elements(x);
    int64_t *out = push(a, (size_t)(*n ? *n : 1) * sizeof(*out));
    if (!strcmp(x.descr, "<i8")) {
        memcpy(out, x.data, (size_t)*n * sizeof(*out));
    } else if (!strcmp(x.descr, "<i4")) {
        for (int64_t i = 0; i < *n; i++) {
            out[i] = ((const int32_t *)x.data)[i];
        }
    } else {
        return NULL;
    }
    return out;
}

static int mesh_named_shift(const double *w, const int64_t *unit, size_t n, size_t u,
    const long window[2], size_t size, int64_t *result) {
    int64_t *turns = malloc(size * sizeof(*turns));
    if (!turns) {
        return 0;
    }
    for (size_t i = 0, at = 0; i < n; i++) {
        if ((size_t)unit[i] == u) {
            turns[at++] = (int64_t)floor(w[i]);
        }
    }
    qsort(turns, size, sizeof(*turns), mesh_turn_order);
    int64_t best = 0;
    size_t score = 0, end = 0;
    for (size_t i = 0; i < size; i++) {
        while (end < size && turns[end] - turns[i] <= window[1] - window[0]) {
            end++;
        }
        int64_t shift = window[0] - turns[i];
        size_t inside = end - i;
        if (inside > score || (inside == score && shift < best)) {
            best = shift;
            score = inside;
        }
    }
    free(turns);
    *result = best;
    return 1;
}

int hx_mesh_reference_main(int argc, char **argv) {
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        puts("Usage: calibrate.unwrap.mesh_reference INPUT.npz OUT.npz TIERS [--by-name]");
        return 0;
    }
    if (argc < 4 || argc > 5 || !*argv[3] || strlen(argv[3]) > 32 ||
        strspn(argv[3], "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz") !=
            strlen(argv[3]) ||
        (argc == 5 && strcmp(argv[4], "--by-name") != 0)) {
        return 2;
    }
    zip_t *src = zip_open(argv[1], ZIP_RDONLY, NULL);
    if (!src) {
        fprintf(stderr, "cannot open reference archive %s\n", argv[1]);
        return 1;
    }
    Arena a = arena(4 * GB);
    int64_t n = 0, un = 0, mn = 0, units = 0;
    double *w = mesh_f64(&a, src, argv[1], "W", &n), *v[6] = {0};
    int64_t *unit = mesh_i64(&a, src, argv[1], "unit", &un);
    int64_t *mesh = mesh_i64(&a, src, argv[1], "mesh", &mn);
    int64_t *unit_mesh = mesh_i64(&a, src, argv[1], "unit_mesh", &units);
    Array ta = npz_member(&a, src, argv[1], "tiers", 0);
    Array na = npz_member(&a, src, argv[1], "names", 0);
    int64_t meshes = ta.data ? elements(ta) : 0;
    int64_t columns = na.data ? (int64_t)(na.size / 4) : 0;
    int ok = w && n > 0 && n <= INT32_MAX && unit && un == n && mesh && mn == n && unit_mesh &&
        units > 0 && units < INT32_MAX && ta.data && !strcmp(ta.descr, "<U1") && meshes > 0 &&
        na.data && !strncmp(na.descr, "<U", 2) && columns >= meshes && columns % meshes == 0;
    const char *keys[] = {"x", "y", "z", "nx", "ny", "nz"};
    for (int i = 0; ok && i < 6; i++) {
        int64_t len = 0;
        v[i] = mesh_f64(&a, src, argv[1], keys[i], &len);
        ok = v[i] && len == n;
    }
    const uint32_t *tiers = ta.data, *names = na.data;
    size_t m = ok ? (size_t)units + 1 : 1, vertices = ok ? (size_t)n : 1;
    size_t *position = pushz(&a, m * sizeof(*position)), *sizes = pushz(&a, m * sizeof(*sizes));
    uint8_t *inside = pushz(&a, m), *keep = pushz(&a, vertices), *duplicate = pushz(&a, vertices),
            *unknown = pushz(&a, vertices);
    MeshRank *rank = pushz(&a, m * sizeof(*rank));
    int64_t *offset = pushz(&a, m * sizeof(*offset));
    long (*ranges)[2] = pushz(&a, m * sizeof(*ranges));
    int32_t *group = pushz(&a, m * sizeof(*group)),
            *out_group = pushz(&a, vertices * sizeof(*out_group)),
            *queue = pushz(&a, m * sizeof(*queue));
    size_t *mapping = pushz(&a, vertices * sizeof(*mapping));
    const double tolerance = 40. / 7.91, lateral = 160. / 7.91;
    MeshSearch search = {.count = vertices,
        .bound = hypot(2 * tolerance, lateral),
        .cells = pushz(&a, vertices * sizeof(*search.cells))};
    long width = ok ? columns / meshes : 0;
    char *name = ok ? push(&a, (size_t)width + 1) : NULL;
    for (size_t i = 0; ok && i < vertices; i++) {
        ok = unit[i] >= 0 && unit[i] < units && mesh[i] >= 0 && mesh[i] < meshes &&
            isfinite(w[i]) && fabs(w[i]) < 0x1p52;
        if (ok) {
            sizes[unit[i]]++;
            search.cells[i] = (MeshCell){.x = v[0][i], .y = v[1][i], .z = v[2][i]};
        }
    }
    for (size_t i = 0; ok && i + 1 < m; i++) {
        int64_t s = unit_mesh[i];
        ok = s >= 0 && s < meshes;
        if (ok) {
            uint32_t tier = tiers[s];
            inside[i] = mesh_tier(tier, argv[3]);
            rank[i] = (MeshRank){i, sizes[i], tier == 'A'};
            for (long j = 0; j < width; j++) {
                uint32_t code = names[s * width + j];
                name[j] = code < 128 ? (char)code : '?';
            }
            name[width] = 0;
            if (!mesh_windings(name, ranges[i])) {
                ranges[i][0] = -1;
            }
        }
    }
    size_t count = 0, capacity = 0;
    MeshPair *pairs = NULL;
    if (ok) {
        qsort(rank, m - 1, sizeof(*rank), mesh_rank_order);
        for (size_t i = 0; i < m - 1; i++) {
            position[rank[i].unit] = i;
        }
        ok = mesh_index(&search);
    }
    for (size_t i = 0; ok && i < vertices; i++) {
        const MeshCell *p = search.cells + i;
        double xyz[] = {p->x, p->y, p->z};
        size_t near[12];
        int hits = mesh_nearest(&search, xyz, near, 12, hypot(tolerance, lateral));
        for (int j = 0; ok && j < hits; j++) {
            size_t k = near[j] - 1;
            int64_t ua = unit[i], ub = unit[k];
            if (ua == ub || mesh_depth(p, search.cells + k, v + 3, i, lateral) > tolerance) {
                continue;
            }
            if (count == capacity) {
                size_t cap = capacity ? 2 * capacity : 1024;
                MeshPair *next = realloc(pairs, cap * sizeof(*pairs));
                if (!next) {
                    ok = 0;
                    break;
                }
                pairs = next;
                capacity = cap;
            }
            pairs[count++] = (MeshPair){i, k};
            duplicate[i] |= inside[ua] && inside[ub] && position[ub] < position[ua];
        }
    }
    free(search.table);
    search.table = NULL;
    MeshEdge *edges = count ? push(&a, count * sizeof(*edges)) : NULL;
    for (size_t i = 0; ok && i < count; i++) {
        size_t q = pairs[i].q, f = pairs[i].f;
        edges[i] = (MeshEdge){unit[q], unit[f], nearbyint(w[q] - w[f])};
    }
    json_object *audit = json_object_new_object(), *edge_log = json_object_new_array();
    json_object *flagged = json_object_new_array(), *conflicts = json_object_new_array();
    json_object_object_add(audit, "edges", edge_log);
    json_object_object_add(audit, "flagged", flagged);
    json_object_object_add(audit, "conflicts", conflicts);
    if (ok && count) {
        qsort(edges, count, sizeof(*edges), mesh_edge_order);
    }
    size_t links = 0;
    for (size_t i = 0; ok && i < count;) {
        MeshEdge best = edges[i];
        size_t end = i, vcnt = 0;
        while (end < count && edges[end].a == best.a && edges[end].b == best.b) {
            size_t next = end + 1;
            while (next < count && edges[next].a == best.a && edges[next].b == best.b &&
                edges[next].step == edges[end].step) {
                next++;
            }
            if (next - end > vcnt) {
                best.step = edges[end].step;
                vcnt = next - end;
            }
            end = next;
        }
        size_t ua = best.a, ub = best.b, total = end - i;
        double agreement = vcnt / (double)total;
        mesh_audit_row(edge_log, ua, ub, best.step, total, agreement);
        if (inside[ua] && inside[ub]) {
            int conflict = ranges[ua][0] >= 0 && ranges[ub][0] >= 0 &&
                (ranges[ua][0] > ranges[ub][1] || ranges[ub][0] > ranges[ua][1]);
            if (conflict && total >= 200) {
                mesh_audit_row(flagged, ua, ub, total, 0, 0);
            }
            size_t smaller = sizes[ua] < sizes[ub] ? sizes[ua] : sizes[ub];
            if (!conflict && total >= 1000 && total >= .2 * smaller && agreement >= .95) {
                edges[links++] = best;
            }
        }
        i = end;
    }
    size_t at = 0, anchored = 0, hub = m - 1;
    for (size_t i = 0; ok && i < m; i++) {
        group[i] = -1;
        position[i] = at;
        while (at < links && (size_t)edges[at].a == i) {
            at++;
        }
        if (i < hub && argc == 5 && inside[i] && sizes[i] && ranges[i][0] >= 0) {
            anchored++;
        }
    }
    int groups = 0;
    for (size_t step = 0; ok && step < m; step++) {
        size_t a0 = step ? rank[step - 1].unit : hub;
        if ((step ? !inside[a0] : !anchored) || group[a0] >= 0) {
            continue;
        }
        size_t head = 0, tail = 0;
        group[a0] = groups++;
        queue[tail++] = (int32_t)a0;
        if (a0 == hub) {
            for (size_t i = 0; i < hub; i++) {
                if (inside[i] && sizes[i] && ranges[i][0] >= 0) {
                    group[i] = group[hub];
                    ok = mesh_named_shift(w, unit, vertices, i, ranges[i], sizes[i], offset + i);
                    if (!ok) {
                        break;
                    }
                    queue[tail++] = (int32_t)i;
                }
            }
        }
        while (ok && head < tail) {
            int32_t ua = queue[head++];
            for (size_t j = position[ua]; j < links && edges[j].a == ua; j++) {
                int32_t ub = edges[j].b;
                int64_t want = offset[ua] + edges[j].step;
                if (group[ub] < 0) {
                    group[ub] = group[ua];
                    offset[ub] = want;
                    queue[tail++] = ub;
                } else if (ua < ub && offset[ub] != want) {
                    mesh_audit_row(conflicts, ua, ub, offset[ub] - want, 0, 0);
                }
            }
        }
    }
    json_object_object_add(audit, "groups", json_object_new_int(groups));
    size_t subset = 0;
    for (size_t i = 0; ok && i < vertices; i++) {
        out_group[i] = group[unit[i]];
        w[i] += offset[unit[i]];
        keep[i] = inside[unit[i]] && !duplicate[i];
        if (mesh_tier(tiers[mesh[i]], argv[3])) {
            mapping[subset] = i;
            search.cells[subset++] = search.cells[i];
        }
    }
    search.count = subset;
    ok = ok && (!subset || mesh_index(&search));
    for (size_t i = 0; ok && i < subset; i++) {
        size_t q = mapping[i], near[16];
        const MeshCell *p = search.cells + i;
        double xyz[] = {p->x, p->y, p->z};
        int hits = mesh_nearest(&search, xyz, near, 16, search.bound);
        for (int j = 0; j < hits; j++) {
            size_t k = near[j] - 1, f = mapping[k];
            double dep = mesh_depth(p, search.cells + k, v + 3, q, lateral);
            if (dep <= 2 * tolerance &&
                (out_group[q] == out_group[f] ? fabs(w[q] - w[f]) > .5 : dep > tolerance)) {
                unknown[q] = 1;
                break;
            }
        }
    }
    free(search.table);
    if (ok) {
        mkparent(argv[2]);
        const char *part = fmt(&a, "%s.part.%ld", argv[2], (long)getpid());
        int err = 0;
        zip_t *dst = zip_open(part, ZIP_CREATE | ZIP_TRUNCATE, &err);
        ok = dst != NULL;
        zip_int64_t files = ok ? zip_get_num_entries(src, 0) : 0;
        for (zip_int64_t i = 0; ok && i < files; i++) {
            const char *en = zip_get_name(src, i, 0);
#if LIBZIP_VERSION_MAJOR > 1 || (LIBZIP_VERSION_MAJOR == 1 && LIBZIP_VERSION_MINOR >= 10)
            zip_source_t *s = en ? zip_source_zip_file(dst, src, i, 0, 0, -1, NULL) : NULL;
#else
            zip_source_t *s = en ? zip_source_zip(dst, src, i, 0, 0, -1) : NULL;
#endif
            ok = s && zip_file_add(dst, en, s, ZIP_FL_ENC_UTF_8) >= 0;
            if (!ok && s) {
                zip_source_free(s);
            }
        }
        int64_t *pq = count ? push(&a, count * sizeof(*pq)) : NULL;
        int64_t *pf = count ? push(&a, count * sizeof(*pf)) : NULL;
        for (size_t i = 0; i < count; i++) {
            pq[i] = pairs[i].q;
            pf[i] = pairs[i].f;
        }
        const char *onames[7] = {"pair_q", "pair_f", fmt(&a, "keep_%s", argv[3]),
            fmt(&a, "duplicate_%s", argv[3]), fmt(&a, "unresolved_%s", argv[3]),
            fmt(&a, "group_%s", argv[3]), fmt(&a, "Wg_%s", argv[3])};
        Array oarr[7] = {{"<i8", 1, {(i64)count}, pq, count * 8},
            {"<i8", 1, {(i64)count}, pf, count * 8}, {"|b1", 1, {n}, keep, vertices},
            {"|b1", 1, {n}, duplicate, vertices}, {"|b1", 1, {n}, unknown, vertices},
            {"<i4", 1, {n}, out_group, vertices * 4}, {"<f8", 1, {n}, w, vertices * 8}};
        for (int i = 0; ok && i < 7; i++) {
            Bytes b = npy_bytes(&a, oarr[i]);
            zip_source_t *s = zip_source_buffer(dst, b.data, b.size, 0);
            ok = s && zip_file_add(dst, fmt(&a, "%s.npy", onames[i]), s, ZIP_FL_OVERWRITE) >= 0;
            if (!ok && s) {
                zip_source_free(s);
            }
        }
        if (dst) {
            ok = ok && !zip_close(dst);
            if (!ok) {
                zip_discard(dst);
            }
        }
        if (ok) {
            ok = !rename(part, argv[2]);
        } else {
            unlink(part);
        }
        if (ok) {
            size_t stem = strlen(argv[2]);
            if (stem >= 4 && !strcmp(argv[2] + stem - 4, ".npz")) {
                stem -= 4;
            }
            json_write(fmt(&a, "%.*s.audit.json", (int)stem, argv[2]), audit);
        }
    }
    json_object_put(audit);
    free(pairs);
    zip_close(src);
    munmap(a.base, a.size);
    return !ok;
}
#endif
