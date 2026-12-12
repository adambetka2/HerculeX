#include "../base.h"
#include "parallel_blocks.h"

typedef struct {
    float x, y, z, phi;
    int row, col, edge;
} Pixel;

typedef struct {
    int other, contacts;
    double offset;
} Joint;

typedef struct {
    Pixel *pixels;
    int n, w, h, col_rev, row_rev, turn, group, nj;
    double area, ox, oy, residual, packed;
    i64 *cells;
    int ncells;
    Joint *joints;
    const char *uuid;
    json_object *meta;
} Piece;

typedef struct {
    const char *folder, *out, *axis;
    double stride, voxel, bin, radius, min_area, scale, pack_mm, tolerance, trim;
    double consensus_min, consensus_frac, jump_mm, overlap, prior;
    int rounds, contacts;
} Settings;

typedef struct {
    Settings s;
    Piece *pieces;
    int n;
    double length, zmax;
} Layout;

static void *allocate(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    need(p, "layout allocation failed (%zu x %zu)", n, size);
    return p;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int cmp_i64(const void *a, const void *b) {
    i64 x = *(const i64 *)a, y = *(const i64 *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    if (!n)
        return 0;
    qsort(v, n, sizeof(*v), cmp_double);
    return 0.5 * (v[n / 2] + v[(n - 1) / 2]);
}

static void load_piece(void *ctx, size_t i) {
    Layout *l = ctx;
    Piece *p = l->pieces + i;
    if (p->area / 100 < l->s.min_area)
        return;
    Arena mem = arena(8 * GB);
    float *grid[4];
    const char *axis[] = {"phi", "x", "y", "z"};
    for (int a = 0; a < 4; a++) {
        int w, h;
        grid[a] = tiff_read(&mem, fmt(&mem, "%s/%s/%s.tif", l->s.folder, p->uuid, axis[a]), &w, &h);
        need(w > 0 && h > 0 && (i64)h * w <= INT_MAX && (!a || (p->w == w && p->h == h)),
            "bad grid in %s", p->uuid);
        p->w = w;
        p->h = h;
    }
    int w = p->w, h = p->h;
    double *dc = push(&mem, (size_t)h * w * sizeof(double)),
           *dr = push(&mem, (size_t)h * w * sizeof(double));
    int nc = 0, nr = 0;
    for (int k = 0; k < w * h; k++) {
        if (!isfinite(grid[0][k]))
            continue;
        p->n++;
        if (k % w && isfinite(grid[0][k - 1]))
            dc[nc++] = grid[0][k] - grid[0][k - 1];
        if (k >= w && isfinite(grid[0][k - w]))
            dr[nr++] = grid[3][k] - grid[3][k - w];
    }
    if (p->n >= 4) {
        p->col_rev = median(dc, nc) < 0;
        p->row_rev = median(dr, nr) < 0;
        p->pixels = allocate(p->n, sizeof(Pixel));
        int count = 0;
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) {
                int y = p->row_rev ? h - 1 - r : r, x = p->col_rev ? w - 1 - c : c, k = y * w + x;
                if (!isfinite(grid[0][k]))
                    continue;
                int edge = x < 2 || y < 2 || x + 2 >= w || y + 2 >= h;
                for (int dy = -2; !edge && dy <= 2; dy++)
                    for (int dx = abs(dy) - 2; dx <= 2 - abs(dy); dx++)
                        edge |= !isfinite(grid[0][k + dy * w + dx]);
                p->pixels[count++] =
                    (Pixel){grid[1][k], grid[2][k], grid[3][k], grid[0][k], r, c, edge};
            }
    }
    munmap(mem.base, mem.size);
}

typedef struct {
    double z, x, y;
} Knot;
void hx_centre_at(const Knot *, int64_t, double, double *, double *);

typedef struct {
    i64 key;
    double turn, weight;
    size_t index;
} Vote;

static int vote_order(const void *a, const void *b) {
    const Vote *x = a, *y = b;
    if (x->key != y->key)
        return x->key < y->key ? -1 : 1;
    if (x->turn != y->turn)
        return x->turn < y->turn ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

static int consensus(Layout *l, const Knot *axis, int knots) {
    size_t total = 0;
    for (int i = 0; i < l->n; i++) {
        int n = l->pieces[i].n, step = n < 400 ? 1 : n / 400;
        total += 1 + (n - 1) / step;
    }
    Vote *v = allocate(total, sizeof(*v));
    double *res = allocate(total, sizeof(*res));
    size_t at = 0;
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + i;
        int step = p->n < 400 ? 1 : p->n / 400, n = 1 + (p->n - 1) / step;
        for (int j = 0; j < p->n; j += step) {
            Pixel a = p->pixels[j];
            double cx, cy;
            hx_centre_at(axis, knots, a.z, &cx, &cy);
            double x = a.x - cx, y = a.y - cy;
            int bin = (int)((atan2(y, x) + M_PI) / (2 * M_PI) * 90) % 90;
            i64 key = ((i64)floor(a.z / 200.) * 90 + bin) * 100000 + (i64)floor(hypot(x, y) / 6);
            v[at] = (Vote){key, a.phi / (2 * M_PI), p->area / n, at};
            at++;
        }
    }
    qsort(v, total, sizeof(*v), vote_order);
    double sum = 0;
    for (size_t a = 0, b; a < total; a = b) {
        double base = sum;
        for (b = a; b < total && v[b].key == v[a].key; b++)
            v[b].weight = (sum += v[b].weight);
        double target = base + (sum - base) / 2;
        size_t m = a;
        while (m + 1 < b && v[m].weight < target)
            m++;
        for (size_t j = a; j < b; j++)
            res[v[j].index] = v[j].turn - v[m].turn;
    }
    at = 0;
    int moved = 0;
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + i;
        int step = p->n < 400 ? 1 : p->n / 400, n = 1 + (p->n - 1) / step;
        double *r = res + at, m = median(r, n);
        at += n;
        if (fabs(m) < l->s.consensus_min)
            continue;
        int turn = (int)nearbyint(m), agree = 0;
        for (int j = 0; j < n; j++)
            agree += fabs(r[j] - turn) < .5;
        if ((double)agree / n < l->s.consensus_frac)
            continue;
        for (int j = 0; j < p->n; j++)
            p->pixels[j].phi -= (float)(2 * M_PI * turn);
        p->turn -= turn;
        moved++;
    }
    free(v);
    free(res);
    return moved;
}

typedef struct {
    double *edges, *center, *cum, *rate;
    int n;
} ArcTable;

static ArcTable rates(Layout *l) {
    size_t count = 0;
    for (int i = 0; i < l->n; i++)
        count += (l->pieces[i].n + 15LL) / 16;
    Vote *samples = allocate(count, sizeof(*samples));
    size_t j = 0;
    double sum = 0;
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + i;
        double weight = p->area / ((p->n + 15LL) / 16);
        for (int k = 0; k < p->n; k += 16) {
            samples[j] = (Vote){0, p->pixels[k].phi, weight, j};
            sum += weight;
            j++;
        }
    }
    qsort(samples, count, sizeof(*samples), vote_order);
    double lo = samples[0].turn, hi = samples[count - 1].turn, cw = 0;
    int lower = 0;
    for (j = 0; j < count; j++) {
        cw += samples[j].weight;
        if (!lower && cw / sum >= l->s.trim) {
            lo = samples[j].turn;
            lower = 1;
        }
        if (cw / sum >= 1 - l->s.trim) {
            hi = samples[j].turn;
            break;
        }
    }
    free(samples);
    int nb = (int)ceil((hi - lo) / l->s.bin) + 2;
    ArcTable a = {.edges = allocate(nb + 1, 8),
        .cum = allocate(nb + 1, 8),
        .center = allocate(nb, 8),
        .rate = allocate(nb, 8),
        .n = nb};
    double *ds = allocate(nb, 8), *dp = allocate(nb, 8), *nc = allocate(nb, 8);
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + i;
        for (int k = 1; k < p->n; k++) {
            Pixel x = p->pixels[k - 1], y = p->pixels[k];
            if (x.row != y.row || x.col + 1 != y.col)
                continue;
            float mid = .5f * (x.phi + y.phi), dphi = fabsf(x.phi - y.phi);
            float dx = x.x - y.x, dy = x.y - y.y, dz = x.z - y.z;
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            if (dphi > 1e-5f && d < 3 * l->s.stride && mid >= lo && mid < hi) {
                int b = (int)((mid - (float)lo) / (float)l->s.bin);
                ds[b] += d;
                dp[b] += dphi;
                nc[b]++;
            }
        }
    }
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    int full = 0;
    for (int b = 0; b <= nb; b++)
        a.edges[b] = lo + b * l->s.bin;
    for (int b = 0; b < nb; b++)
        a.center[b] = lo + (b + .5) * l->s.bin;
    for (int b = 0, e; b < nb; b = e) {
        double turn = floor(a.center[b] / (2 * M_PI)), count_t = 0, ds_t = 0, dp_t = 0;
        for (e = b; e < nb && floor(a.center[e] / (2 * M_PI)) == turn; e++)
            if (nc[e] >= 200 && dp[e] > 1e-3) {
                count_t += nc[e];
                ds_t += ds[e];
                dp_t += dp[e];
            }
        if (count_t < 200 * M_PI / l->s.bin)
            continue;
        double x = (turn + .5) * 2 * M_PI, y = ds_t / dp_t;
        full++;
        sw += count_t;
        sx += count_t * x;
        sy += count_t * y;
        sxx += count_t * x * x;
        sxy += count_t * x * y;
    }
    double slope = 0, intercept = 0;
    if (full == 1) {
        intercept = sy / (sxx + sw);
        slope = intercept * sx / sw;
    }
    if (full > 1) {
        slope = (sxy - sx * sy / sw) / (sxx - sx * sx / sw);
        intercept = (sy - slope * sx) / sw;
    }
    for (int b = 0; b < nb; b++) {
        a.rate[b] = nc[b] >= 200 && dp[b] > 1e-3 ? ds[b] / dp[b]
                                                 : fmax(20, slope * a.center[b] + intercept);
        a.cum[b + 1] = a.cum[b] + l->s.bin * a.rate[b];
    }
    free(dp);
    free(ds);
    free(nc);
    return a;
}

typedef struct {
    Layout *l;
    ArcTable *table;
} Place;

static void place(void *ctx, size_t i) {
    Place *b = ctx;
    Piece *p = b->l->pieces + i;
    ArcTable *a = b->table;
    double stride = b->l->s.stride;
    double *xs = allocate(p->n, 8), *ys = allocate(p->n, 8);
    for (int j = 0; j < p->n; j++) {
        Pixel q = p->pixels[j];
        int k = (int)floor((q.phi - a->edges[0]) / b->l->s.bin);
        double s = k < 0 ? 0
            : k >= a->n  ? a->cum[a->n]
                         : a->cum[k] +
                (q.phi - a->edges[k]) *
                    ((a->cum[k + 1] - a->cum[k]) / (a->edges[k + 1] - a->edges[k]));
        xs[j] = s - q.col * stride;
        ys[j] = q.z - q.row * stride;
    }
    p->ox = median(xs, p->n);
    p->oy = median(ys, p->n);
    double sum = 0;
    p->cells = allocate(p->n, sizeof(i64));
    for (int j = 0; j < p->n; j++) {
        sum += (xs[j] - p->ox) * (xs[j] - p->ox);
        Pixel q = p->pixels[j];
        i64 gy = (i64)floor((p->oy + q.row * stride) / (4 * stride));
        p->cells[j] = gy * 1000000 + 500000 + q.col / 4;
    }
    p->residual = sqrt(sum / p->n);
    qsort(p->cells, p->n, sizeof(i64), cmp_i64);
    for (int j = 0; j < p->n; j++)
        if (!j || p->cells[j] != p->cells[j - 1])
            p->cells[p->ncells++] = p->cells[j];
    free(xs);
    free(ys);
}

typedef struct {
    int x, y, z;
} Cell;
typedef struct {
    Cell cell;
    int piece;
    const Pixel *pixel;
} Boundary;
typedef struct {
    Cell cell;
    int head, used;
} Bucket;
typedef struct {
    size_t start, end;
    int next;
    float lo, hi;
} Run;
typedef struct {
    Layout *l;
    Boundary *points;
    Run *runs;
    size_t *begin, mask;
    Bucket *table;
} ContactIndex;

static u64 cell_hash(Cell c) {
    u64 h = (u32)c.x * UINT64_C(0x9e3779b97f4a7c15) ^ (u32)c.y * UINT64_C(0xbf58476d1ce4e5b9) ^
        (u32)c.z * UINT64_C(0x94d049bb133111eb);
    return h ^ (h >> 31);
}

static int boundary_order(const void *a, const void *b) {
    const Boundary *p = a, *q = b;
    if (p->piece != q->piece)
        return p->piece - q->piece;
    if (p->cell.z != q->cell.z)
        return p->cell.z - q->cell.z;
    if (p->cell.y != q->cell.y)
        return p->cell.y - q->cell.y;
    return p->cell.x - q->cell.x;
}

static Bucket *bucket(ContactIndex *g, Cell c) {
    size_t k = cell_hash(c) & g->mask;
    while (g->table[k].used && memcmp(&g->table[k].cell, &c, sizeof(c)))
        k = (k + 1) & g->mask;
    return g->table + k;
}

typedef struct {
    int piece, col;
} Hit;
static int hit_order(const void *a, const void *b) {
    const Hit *x = a, *y = b;
    return x->piece != y->piece ? x->piece - y->piece : x->col - y->col;
}

static int side_by_side(const Piece *a, const Piece *b, i64 off, double tolerance) {
    int limit = (int)floor(tolerance * fmin(a->ncells, b->ncells)), common = 0;
    for (int i = 0, j = 0; i < a->ncells && j < b->ncells;) {
        i64 x = a->cells[i], y = b->cells[j] + off;
        if (x == y && ++common > limit)
            return 0;
        i += x <= y;
        j += y <= x;
    }
    return 1;
}

static void contacts(void *ctx, size_t piece) {
    ContactIndex *g = ctx;
    Layout *l = g->l;
    Piece *p = l->pieces + piece;
    Hit *hits = NULL;
    size_t n = 0, cap = 0;
    double r2 = l->s.radius * l->s.radius;
    for (size_t k = g->begin[piece]; k < g->begin[piece + 1]; k++) {
        Run a = g->runs[k];
        Cell c = g->points[a.start].cell;
        for (int z = -1; z <= 1; z++)
            for (int y = -1; y <= 1; y++)
                for (int x = -1; x <= 1; x++) {
                    Bucket *bin = bucket(g, (Cell){c.x + x, c.y + y, c.z + z});
                    for (int j = bin->used ? bin->head : -1; j >= 0; j = g->runs[j].next) {
                        Run b = g->runs[j];
                        int other = g->points[b.start].piece;
                        if (other <= (int)piece)
                            break;
                        if (a.lo - b.hi >= .3f || b.lo - a.hi >= .3f)
                            continue;
                        for (size_t u = a.start; u < a.end; u++) {
                            const Pixel *s = g->points[u].pixel;
                            for (size_t v = b.start; v < b.end; v++) {
                                const Pixel *t = g->points[v].pixel;
                                if (fabsf(s->phi - t->phi) >= .3f)
                                    continue;
                                double dx = (double)s->x - t->x, dy = (double)s->y - t->y,
                                       dz = (double)s->z - t->z;
                                if (dx * dx + dy * dy + dz * dz > r2)
                                    continue;
                                if (n == cap) {
                                    cap = cap ? 2 * cap : 256;
                                    hits = realloc(hits, cap * sizeof(*hits));
                                    need(hits, "joint contacts overflow");
                                }
                                hits[n++] = (Hit){other, s->col - t->col};
                            }
                        }
                    }
                }
    }
    if (n)
        qsort(hits, n, sizeof(*hits), hit_order);
    for (size_t a = 0, b; a < n; a = b) {
        int j = hits[a].piece;
        for (b = a + 1; b < n && hits[b].piece == j; b++) {
        }
        if (b - a < (size_t)l->s.contacts)
            continue;
        double d = .5 * l->s.stride * (hits[a + (b - a) / 2].col + hits[a + (b - a - 1) / 2].col);
        if (fabs(d - (l->pieces[j].ox - p->ox)) > l->s.jump_mm / (l->s.voxel * .001))
            continue;
        if (!side_by_side(p, l->pieces + j, llrint(d / (4 * l->s.stride)), l->s.overlap))
            continue;
        p->joints = realloc(p->joints, (p->nj + 1) * sizeof(Joint));
        need(p->joints, "joint allocation failed");
        p->joints[p->nj++] = (Joint){j, (int)(b - a), d};
    }
    free(hits);
}

static void find_joints(Layout *l) {
    size_t n = 0;
    for (int i = 0; i < l->n; i++)
        for (int j = 0; j < l->pieces[i].n; j++)
            n += l->pieces[i].pixels[j].edge;
    ContactIndex g = {.l = l,
        .points = allocate(n, sizeof(Boundary)),
        .begin = allocate(l->n + 1, sizeof(size_t))};
    n = 0;
    for (int i = 0; i < l->n; i++) {
        size_t start = n;
        for (int j = 0; j < l->pieces[i].n; j++) {
            Pixel *p = l->pieces[i].pixels + j;
            if (!p->edge)
                continue;
            Cell c = {(int)floor(p->x / l->s.radius), (int)floor(p->y / l->s.radius),
                (int)floor(p->z / l->s.radius)};
            g.points[n++] = (Boundary){c, i, p};
        }
        qsort(g.points + start, n - start, sizeof(Boundary), boundary_order);
    }
    size_t nr = 0;
    for (size_t i = 0; i < n; i++)
        nr += !i || boundary_order(g.points + i - 1, g.points + i) != 0;
    need(nr < INT_MAX, "too many joint cells");
    g.runs = allocate(nr, sizeof(Run));
    size_t size = 1;
    while (size < nr * 2)
        size *= 2;
    g.table = allocate(size, sizeof(Bucket));
    g.mask = size - 1;
    nr = 0;
    for (size_t i = 0, j; i < n; i = j) {
        float lo = g.points[i].pixel->phi, hi = lo;
        for (j = i + 1; j < n && !boundary_order(g.points + i, g.points + j); j++) {
            lo = fminf(lo, g.points[j].pixel->phi);
            hi = fmaxf(hi, g.points[j].pixel->phi);
        }
        Bucket *b = bucket(&g, g.points[i].cell);
        g.runs[nr] = (Run){i, j, b->used ? b->head : -1, lo, hi};
        *b = (Bucket){g.points[i].cell, (int)nr++, 1};
        g.begin[g.points[i].piece + 1]++;
    }
    for (int i = 0; i < l->n; i++)
        g.begin[i + 1] += g.begin[i];
    each_block(l->n, &g, contacts);
    free(g.table);
    free(g.runs);
    free(g.points);
    free(g.begin);
}

static int root_of(Piece *p, int i) {
    while (p[i].group != i) {
        p[i].group = p[p[i].group].group;
        i = p[i].group;
    }
    return i;
}

typedef struct {
    int first, second;
    double weight;
} JointRow;

static double vector_norm(const double *v, size_t n) {
    double sum = 0;
    for (size_t i = 0; i < n; i++)
        sum += v[i] * v[i];
    return sqrt(sum);
}

static double normalize_vector(double *v, size_t n) {
    double norm = vector_norm(v, n);
    if (norm) {
        double scale = 1 / norm;
        for (size_t i = 0; i < n; i++)
            v[i] *= scale;
    }
    return norm;
}

static void joint_transpose(
    const JointRow *rows, size_t k, double prior, const double *u, double *v, int n) {
    memset(v, 0, n * sizeof(*v));
    for (size_t i = 0; i < k; i++) {
        JointRow j = rows[i];
        double value = j.weight * u[i];
        v[j.first] -= value;
        v[j.second] += value;
    }
    for (int i = 0; i < n; i++)
        v[i] += prior * u[k + i];
}

static double *joint_solve(Layout *l, size_t *count) {
    int n = l->n;
    Piece *p = l->pieces;
    for (int i = 0; i < n; i++) {
        p[i].group = i;
        *count += p[i].nj;
    }
    size_t k = *count, at_row = 0, m = k + n;
    JointRow *rows = allocate(k, sizeof(*rows));
    double *u = allocate(m, sizeof(*u)), *v = allocate(n, sizeof(*v)), *w = allocate(n, sizeof(*w));
    double *next = allocate(n, sizeof(*next)), *origin = allocate(n, sizeof(*origin));
    double prior = l->s.prior, rhs2 = 0;
    for (int i = 0; i < n; i++) {
        origin[i] = p[i].ox;
        for (int j = 0; j < p[i].nj; j++) {
            Joint a = p[i].joints[j];
            double weight = fmin(10, sqrt(a.contacts));
            double rhs = weight * a.offset;
            rhs2 += rhs * rhs;
            rows[at_row] = (JointRow){i, a.other, weight};
            u[at_row++] = rhs - (weight * p[a.other].ox - weight * p[i].ox);
            int ra = root_of(p, i), rb = root_of(p, a.other);
            p[rb].group = ra;
        }
        double anchor = prior * p[i].ox;
        rhs2 += anchor * anchor;
    }
    double beta = normalize_vector(u, m);
    joint_transpose(rows, k, prior, u, v, n);
    double alpha = normalize_vector(v, n), rhobar = alpha, phibar = beta, bnorm = sqrt(rhs2);
    double anorm2 = 0, direction_norm2 = 0;
    memcpy(w, v, n * sizeof(*w));
    for (int iter = 0; iter < 20000 && alpha * beta != 0; iter++) {
        for (size_t i = 0; i < k; i++) {
            JointRow j = rows[i];
            u[i] = j.weight * v[j.second] - j.weight * v[j.first] - alpha * u[i];
        }
        for (int i = 0; i < n; i++)
            u[k + i] = prior * v[i] - alpha * u[k + i];
        beta = normalize_vector(u, m);
        if (beta > 0) {
            anorm2 += alpha * alpha + beta * beta;
            joint_transpose(rows, k, prior, u, next, n);
            for (int i = 0; i < n; i++)
                v[i] = next[i] - beta * v[i];
            alpha = normalize_vector(v, n);
        }
        double rho = hypot(rhobar, beta);
        if (!rho)
            break;
        double cs = rhobar / rho, sn = beta / rho, theta = sn * alpha, phi = cs * phibar;
        rhobar = -cs * alpha;
        phibar *= sn;
        double step = phi / rho, turn = -theta / rho, dx2 = 0;
        for (int i = 0; i < n; i++) {
            double d = w[i] / rho;
            direction_norm2 += d * d;
            p[i].ox += step * w[i];
            w[i] = v[i] + turn * w[i];
            double dx = p[i].ox - origin[i];
            dx2 += dx * dx;
        }
        double anorm = sqrt(anorm2), rnorm = fabs(phibar);
        if (rnorm <= 1e-10 * (bnorm + anorm * sqrt(dx2)) ||
            alpha * fabs(sn * phi) <= 1e-10 * anorm * rnorm || anorm * sqrt(direction_norm2) >= 1e8)
            break;
    }
    free(rows);
    free(origin);
    free(u);
    free(v);
    free(w);
    free(next);
    double *res = allocate(*count, 8);
    size_t at = 0;
    for (int i = 0; i < n; i++) {
        p[i].group = root_of(p, i);
        for (int j = 0; j < p[i].nj; j++) {
            Joint a = p[i].joints[j];
            res[at++] = fabs(p[a.other].ox - p[i].ox - a.offset) * l->s.voxel * .001;
        }
    }
    qsort(res, *count, 8, cmp_double);
    return res;
}

typedef struct {
    int id, first;
    double area;
} Order;

static int area_order(const void *a, const void *b) {
    const Order *x = a, *y = b;
    return x->area == y->area ? x->first - y->first : x->area < y->area ? -1 : 1;
}
static int pack_order(const void *a, const void *b) {
    const Order *x = a, *y = b;
    return x->area == y->area ? x->first - y->first : x->area > y->area ? -1 : 1;
}

typedef struct {
    int row, x, frac;
} Bin;
static int bin_order(const void *a, const void *b) {
    const Bin *p = a, *q = b;
    if (p->row != q->row)
        return p->row - q->row;
    if (p->x != q->x)
        return p->x - q->x;
    return p->frac - q->frac;
}

static double occupied(
    const Bin *bins, size_t n, int off, int base, int w, const u8 *occ, u8 *write) {
    size_t total = 0, hit = 0;
    i64 prev = -1;
    for (size_t i = 0; i < n; i++) {
        int x = bins[i].x + off;
        x += base + (x < 0 && bins[i].frac);
        if (x < 0 || x >= w)
            continue;
        i64 at = (i64)bins[i].row * w + x;
        if (at == prev)
            continue;
        prev = at;
        total++;
        hit += occ[at];
        if (write)
            write[at] = 1;
    }
    return total ? (double)hit / total : 1;
}

static int pack(Layout *l, int grouped) {
    double max_shift = l->s.pack_mm / (l->s.voxel * .001);
    int w = (int)((l->length + 2 * max_shift) / 16) + 8, h = (int)(l->zmax / 16) + 8,
        base = (int)(max_shift / 16) + 4;
    u8 *occ = allocate((size_t)w * h, 1);
    Order *o = allocate(l->n, sizeof(Order));
    int *next = allocate(l->n, sizeof(int)), *head = allocate(l->n, sizeof(int));
    for (int i = 0; i < l->n; i++) {
        head[i] = -1;
        o[i].id = i;
        o[i].first = l->n;
    }
    for (int i = l->n - 1; i >= 0; i--) {
        int g = grouped ? l->pieces[i].group : i;
        next[i] = head[g];
        head[g] = i;
        o[g].first = i;
    }
    for (int i = 0; i < l->n; i++)
        o[grouped ? l->pieces[i].group : i].area += l->pieces[i].area;
    qsort(o, l->n, sizeof(Order), pack_order);
    int moved = 0;
    for (int k = 0; k < l->n; k++) {
        int first = head[o[k].id];
        if (first < 0)
            continue;
        size_t count = 0;
        for (int i = first; i >= 0; i = next[i])
            count += l->pieces[i].n;
        Bin *bins = allocate(count, sizeof(Bin));
        size_t used = 0;
        for (int i = first; i >= 0; i = next[i]) {
            Piece *p = l->pieces + i;
            for (int j = 0; j < p->n; j++) {
                Pixel a = p->pixels[j];
                int row = (int)((p->oy + a.row * l->s.stride) / 16);
                if (row < 0 || row >= h)
                    continue;
                double x = (p->ox + a.col * l->s.stride) / 16;
                bins[used++] = (Bin){row, (int)floor(x), x != floor(x)};
            }
        }
        qsort(bins, used, sizeof(Bin), bin_order);
        count = 0;
        for (size_t j = 0; j < used; j++)
            if (!j || bin_order(bins + j - 1, bins + j))
                bins[count++] = bins[j];
        int best = 0;
        double lowest = 2;
        for (int j = 0; j <= 2 * (int)(max_shift / 64); j++) {
            int off = ((j + 1) / 2) * (j % 2 ? 4 : -4);
            double share = occupied(bins, count, off, base, w, occ, NULL);
            if (share < lowest - 1e-9) {
                lowest = share;
                best = off;
            }
            if (share <= l->s.tolerance)
                break;
        }
        occupied(bins, count, best, base, w, occ, occ);
        for (int i = first; i >= 0; i = next[i]) {
            l->pieces[i].packed = best * 16;
            l->pieces[i].ox += best * 16;
            moved += best != 0;
        }
        free(bins);
    }
    free(head);
    free(next);
    free(o);
    free(occ);
    double lo = INFINITY, hi = -INFINITY;
    for (int i = 0; i < l->n; i++) {
        lo = fmin(lo, l->pieces[i].ox);
        hi = fmax(hi, l->pieces[i].ox + l->pieces[i].w * l->s.stride);
    }
    for (int i = 0; i < l->n; i++)
        l->pieces[i].ox -= lo;
    l->length = hi - lo + 4 * l->s.stride;
    return moved;
}

static void num(json_object *o, const char *key, double v, int digits) {
    json_object_object_add(o, key, jnum(decimal_round(v, digits)));
}
static void integer(json_object *o, const char *key, int v) {
    json_object_object_add(o, key, json_object_new_int(v));
}
static void layout_bool(json_object *o, const char *key, int v) {
    json_object_object_add(o, key, json_object_new_boolean(v));
}

static void pictures(Layout *l, Arena *mem, i64 *once, i64 *multi) {
    double s = l->s.stride, scale = l->s.scale;
    int w = (int)((l->length + 64) / s) + 4, h = (int)(l->zmax / s) + 4;
    u8 *cnt = allocate((size_t)h * w, 1);
    int rw = (int)(l->length / scale) + 4, rh = (int)(l->zmax / scale) + 4;
    u8 *rgb = allocate((size_t)rh * rw, 3);
    Order *order = allocate(l->n, sizeof(Order));
    for (int i = 0; i < l->n; i++)
        order[i] = (Order){i, i, l->pieces[i].area};
    qsort(order, l->n, sizeof(Order), area_order);
    Pcg64 rng = pcg64(7);
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + order[i].id;
        u8 color[3];
        for (int k = 0; k < 3; k++)
            color[k] = 60 + draw(&rng, 195);
        for (int pass = 0; pass < 2; pass++)
            for (int k = 0; k < p->n; k++) {
                Pixel q = p->pixels[k];
                double x = p->ox + q.col * s, y = p->oy + q.row * s;
                int gx = (int)(x / s), gy = (int)(y / s);
                if (gx >= 0 && gy >= 0 && gx < w && gy < h) {
                    u8 *at = cnt + (size_t)gy * w + gx;
                    if (pass)
                        *at &= 127;
                    else if (*at < 3)
                        *at = 128 + *at + 1;
                }
                if (!pass) {
                    gx = (int)(x / scale);
                    gy = (int)(y / scale);
                    if (gx >= 0 && gy >= 0 && gx < rw && gy < rh)
                        memcpy(rgb + 3 * ((size_t)gy * rw + gx), color, 3);
                }
            }
    }
    for (size_t j = 0; j < (size_t)w * h; j++) {
        *once += cnt[j] == 1;
        *multi += cnt[j] >= 2;
    }
    int mw = w / 8 ? w / 8 : 1, mh = h / 8 ? h / 8 : 1;
    u8 *small = allocate((size_t)mw * mh, 1);
    double dy = (double)h / mh, dx = (double)w / mw, sy = dy * .5;
    for (int y = 0; y < mh; y++, sy += dy) {
        double sx = dx * .5;
        for (int x = 0; x < mw; x++, sx += dx)
            small[(size_t)y * mw + x] = 85 * cnt[(size_t)(int)sy * w + (int)sx];
    }
    png_write(fmt(mem, "%s/multiplicity.png", l->s.out), small, mw, mh);
    png_image image = {
        .version = PNG_IMAGE_VERSION, .width = rw, .height = rh, .format = PNG_FORMAT_RGB};
    need(png_image_write_to_file(&image, fmt(mem, "%s/overview.png", l->s.out), 0, rgb, 0, NULL),
        "cannot write overview");
    free(order);
    free(cnt);
    free(rgb);
    free(small);
}

static void write_layout(
    Layout *l, ArcTable *a, json_object *relabelled, int packed, size_t joints, double *res) {
    Arena mem = arena(GB);
    i64 once = 0, multi = 0;
    pictures(l, &mem, &once, &multi);
    const char *names[] = {"edges", "cum", "centers", "rate"};
    double *columns[] = {a->edges, a->cum, a->center, a->rate};
    Array arrays[4];
    for (int j = 0; j < 4; j++)
        arrays[j] = (Array){.descr = "<f8",
            .ndim = 1,
            .shape = {a->n + (j < 2)},
            .data = columns[j],
            .size = (a->n + (j < 2)) * sizeof(double)};
    npz_write(fmt(&mem, "%s/arc_table.npz", l->s.out), 4, names, arrays);
    json_object *stats = json_object_new_object(), *rows = json_object_new_array_ext(l->n),
                *layout = json_object_new_object();
    double area = 0, rw = 0, mm = l->s.voxel * .001,
           cell = pow(l->s.stride * l->s.voxel * .0001, 2);
    double *areas = allocate(l->n, 8);
    int col = 0, row = 0;
    for (int i = 0; i < l->n; i++) {
        Piece *p = l->pieces + i;
        json_object *v = json_object_new_object();
        json_object_object_add(v, "piece", json_object_get(jget(p->meta, "piece")));
        json_object_object_add(v, "uuid", json_object_get(jget(p->meta, "uuid")));
        num(v, "x_mm", p->ox * mm, 4);
        num(v, "y_mm", p->oy * mm, 4);
        num(v, "width_mm", p->w * l->s.stride * mm, 4);
        num(v, "height_mm", p->h * l->s.stride * mm, 4);
        num(v, "area", p->area, 3);
        json_object_object_add(v, "um", jnum(mm));
        json_object_object_add(v, "stride", jnum(l->s.stride));
        json_object *shape = json_object_new_array();
        json_object_array_add(shape, json_object_new_int(p->h));
        json_object_array_add(shape, json_object_new_int(p->w));
        json_object_object_add(v, "shape", shape);
        layout_bool(v, "flip_cols", 0);
        layout_bool(v, "flip_rows", 0);
        integer(v, "group", 1);
        num(v, "moved_from_joint_mm", p->packed * mm, 3);
        json_object *phi = NULL;
        json_object_object_get_ex(p->meta, "phi_mean", &phi);
        json_object_object_add(v, "phi_mean", json_object_get(phi));
        num(v, "resid_vox", p->residual, 2);
        integer(v, "turn_shift", p->turn);
        layout_bool(v, "col_rev", p->col_rev);
        layout_bool(v, "row_rev", p->row_rev);
        integer(v, "joint_group", p->group);
        json_object_array_add(rows, v);
        area += p->area;
        rw += p->area * p->residual;
        row += p->row_rev;
        col += p->col_rev;
        if (p->group >= 0)
            areas[p->group] += p->area / 100;
    }
    integer(stats, "pieces", l->n);
    num(stats, "area_cm2", area / 100, 2);
    num(stats, "unrolled_once_cm2", once * cell, 2);
    num(stats, "unrolled_multi_cm2", multi * cell, 2);
    num(stats, "overlap_share", multi / fmax(1, once + multi), 4);
    num(stats, "strip_length_mm", l->length * mm, 1);
    num(stats, "resid_vox_weighted", rw / area, 1);
    num(stats, "rate_median", median(a->rate, a->n), 1);
    integer(stats, "packed", packed);
    json_object_object_add(stats, "relabelled", relabelled);
    json_object_object_add(stats, "joints", json_object_new_int64(joints));
    json_object *quant = json_object_new_array();
    for (int j = 0; j < 2 && joints; j++) {
        double at = (joints - 1) * (j ? .9 : .5);
        size_t k = (size_t)at;
        json_object_array_add(
            quant, jnum(decimal_round(res[k] + (at - k) * (res[(size_t)ceil(at)] - res[k]), 3)));
    }
    json_object_object_add(stats, "joint_resid_mm", quant);
    if (l->s.radius > 0) {
        int groups = 0, n4 = 0, n10 = 0;
        double big = 0, s4 = 0, s10 = 0;
        for (int i = 0; i < l->n; i++) {
            groups += l->pieces[i].group == i;
            big = fmax(big, areas[i]);
            if (areas[i] >= 4) {
                n4++;
                s4 += areas[i];
            }
            if (areas[i] >= 10) {
                n10++;
                s10 += areas[i];
            }
        }
        integer(stats, "groups", groups);
        num(stats, "largest_group_cm2", big, 2);
        integer(stats, "groups_4cm2", n4);
        integer(stats, "groups_10cm2", n10);
        num(stats, "area_groups_4cm2", s4, 1);
        num(stats, "area_groups_10cm2", s10, 1);
    }
    integer(stats, "col_rev", col);
    integer(stats, "row_rev", row);
    json_write(fmt(&mem, "%s/layout_stats.json", l->s.out), stats);
    json_object_object_add(layout, "record", stats);
    json_object_object_add(layout, "pieces", rows);
    json_write(fmt(&mem, "%s/scroll_layout.json", l->s.out), layout);
    puts(json_object_to_json_string(stats));
    json_object_put(layout);
    free(areas);
    munmap(mem.base, mem.size);
}

static int knot_order(const void *a, const void *b) {
    const Knot *x = a, *y = b;
    return (x->z > y->z) - (x->z < y->z);
}
static double number(const char *v) {
    char *end;
    double x = strtod(v, &end);
    need(end != v && !*end && isfinite(x), "invalid layout number: %s", v);
    return x;
}
int main(int argc, char **argv) {
    Layout l = {.s = {.stride = 0,
                    .bin = .05,
                    .scale = 64,
                    .tolerance = .2,
                    .consensus_min = 1.5,
                    .consensus_frac = .6,
                    .trim = .0005,
                    .contacts = 20,
                    .jump_mm = 12,
                    .overlap = .15,
                    .prior = .05}};
    Settings *s = &l.s;
    for (int j = 1; j < argc; j++) {
        const char *key = argv[j];
        need(j + 1 < argc, "missing layout option value for %s", key);
        const char *v = argv[++j];
        if (!strcmp(key, "--pieces"))
            s->folder = v;
        else if (!strcmp(key, "--out"))
            s->out = v;
        else if (!strcmp(key, "--axis"))
            s->axis = v;
        else if (!strcmp(key, "--stride"))
            s->stride = number(v);
        else if (!strcmp(key, "--bin-rad"))
            s->bin = number(v);
        else if (!strcmp(key, "--render-scale"))
            s->scale = number(v);
        else if (!strcmp(key, "--pack-mm"))
            s->pack_mm = number(v);
        else if (!strcmp(key, "--pack-tolerance"))
            s->tolerance = number(v);
        else if (!strcmp(key, "--voxel-um"))
            s->voxel = number(v);
        else if (!strcmp(key, "--min-cm2"))
            s->min_area = number(v);
        else if (!strcmp(key, "--consensus-rounds"))
            s->rounds = number(v);
        else if (!strcmp(key, "--consensus-min"))
            s->consensus_min = number(v);
        else if (!strcmp(key, "--consensus-frac"))
            s->consensus_frac = number(v);
        else if (!strcmp(key, "--trim"))
            s->trim = number(v);
        else if (!strcmp(key, "--joint-radius"))
            s->radius = number(v);
        else if (!strcmp(key, "--joint-contacts"))
            s->contacts = number(v);
        else if (!strcmp(key, "--joint-jump-mm"))
            s->jump_mm = number(v);
        else if (!strcmp(key, "--joint-overlap"))
            s->overlap = number(v);
        else if (!strcmp(key, "--joint-prior"))
            s->prior = number(v);
        else
            die("unknown layout option: %s", key);
    }
    need(s->folder && s->out && s->stride >= 0 && s->scale > 0 && s->bin > 0 && s->contacts >= 1 &&
            s->trim >= 0 && s->trim < .5,
        "invalid layout settings (use --pieces DIR --out DIR)");
    Arena mem = arena(GB);
    json_object *rec = json_read(fmt(&mem, "%s/record.json", s->folder)),
                *list = jget(rec, "pieces");
    if (!s->stride) {
        json_object *st = NULL;
        s->stride = json_object_object_get_ex(rec, "stride", &st) ? json_object_get_double(st) : 8;
    }
    need(s->stride > 0, "invalid stride");
    if (!s->voxel)
        s->voxel = jf64(rec, "voxel_um");
    need(s->voxel > 0, "invalid voxel size");
    l.n = json_object_array_length(list);
    l.pieces = allocate(l.n, sizeof(Piece));
    for (int i = 0; i < l.n; i++) {
        json_object *m = json_object_array_get_idx(list, i);
        l.pieces[i] =
            (Piece){.uuid = jstr(m, "uuid"), .meta = m, .area = jf64(m, "area_mm2"), .group = -1};
    }
    each_block(l.n, &l, load_piece);
    int valid = 0;
    for (int i = 0; i < l.n; i++)
        if (l.pieces[i].n >= 4)
            l.pieces[valid++] = l.pieces[i];
    l.n = valid;
    need(valid, "no valid pieces");
    json_object *rel = json_object_new_array();
    if (s->rounds > 0) {
        need(s->axis, "consensus requires --axis");
        json_object *axis = json_read(s->axis);
        int n = json_object_array_length(axis);
        need(n, "empty axis");
        Knot *knots = allocate(n, sizeof(Knot));
        for (int i = 0; i < n; i++) {
            json_object *v = json_object_array_get_idx(axis, i);
            need(json_object_array_length(v) >= 3, "bad axis");
            knots[i] = (Knot){json_object_get_double(json_object_array_get_idx(v, 0)),
                json_object_get_double(json_object_array_get_idx(v, 1)),
                json_object_get_double(json_object_array_get_idx(v, 2))};
        }
        qsort(knots, n, sizeof(Knot), knot_order);
        for (int i = 0; i < s->rounds; i++)
            json_object_array_add(rel, json_object_new_int(consensus(&l, knots, n)));
        free(knots);
        json_object_put(axis);
    }
    ArcTable table = rates(&l);
    each_block(l.n, &(Place){&l, &table}, place);
    double shift = INFINITY;
    for (int i = 0; i < l.n; i++) {
        Piece *p = l.pieces + i;
        shift = fmin(shift, p->ox);
        for (int j = 0; j < p->n; j++)
            l.zmax = fmax(l.zmax, p->pixels[j].z);
    }
    l.zmax += 2 * s->stride;
    for (int i = 0; i < l.n; i++)
        l.pieces[i].ox -= shift;
    l.length = table.cum[table.n] + 4 * s->stride - shift;
    size_t joints = 0;
    double *res = NULL;
    if (s->radius > 0) {
        find_joints(&l);
        res = joint_solve(&l, &joints);
    }
    int packed = s->pack_mm > 0 ? pack(&l, joints != 0) : 0;
    write_layout(&l, &table, rel, packed, joints, res);
    free(res);
    free(table.edges);
    free(table.cum);
    free(table.center);
    free(table.rate);
    for (int i = 0; i < l.n; i++) {
        free(l.pieces[i].pixels);
        free(l.pieces[i].cells);
        free(l.pieces[i].joints);
    }
    free(l.pieces);
    json_object_put(rec);
    munmap(mem.base, mem.size);
    return 0;
}
