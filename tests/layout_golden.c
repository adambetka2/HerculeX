#include <stdio.h>
#include "../unroll/level_layout/packing.c"

static void unit_normals(const double *xyz, size_t rows, size_t cols, float *out) {
    size_t n = rows * cols;
    for (size_t i = 0; i < 3 * n; i++) {
        out[i] = (float)xyz[i];
        out[6 * n + i] = (float)xyz[i];
    }
    for (size_t y = 0; y < rows; y++) {
        for (size_t x = 0; x < cols; x++) {
            size_t i = y * cols + x, up = y ? i - cols : i, down = y + 1 < rows ? i + cols : i;
            size_t left = x ? i - 1 : i, right = x + 1 < cols ? i + 1 : i;
            double a[3], b[3], m[3], length = 0;
            for (int k = 0; k < 3; k++) {
                a[k] = xyz[k * n + down] - xyz[k * n + up];
                b[k] = xyz[k * n + right] - xyz[k * n + left];
            }
            for (int k = 0; k < 3; k++) {
                int u = (k + 1) % 3, v = (k + 2) % 3;
                m[k] = a[u] * b[v] - a[v] * b[u];
                length += m[k] * m[k];
            }
            length = sqrt(length) > 1e-9 ? sqrt(length) : 1e-9;
            for (int k = 0; k < 3; k++) {
                out[(3 + k) * n + i] = (float)(m[k] / length);
            }
        }
    }
}

static void require(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "layout golden: %s\n", message);
        exit(1);
    }
}

int main(void) {
    uint8_t mask[400];
    memset(mask, 1, sizeof(mask));
    HxLayoutPiece pieces[4] = {0};
    size_t rank[] = {0, 1, 2, 3}, order[4];
    for (int i = 0; i < 4; i++) {
        pieces[i] = (HxLayoutPiece){.mask = mask,
            .rows = 20,
            .columns = 20,
            .row_stride = 20,
            .column_stride = 1,
            .area = 400. - i};
    }
    const double step = 99. * .2;
    HxLayoutJoin joints[] = {
        {0, 1, 20, 1, step, 0}, {1, 2, 20, 1, step, 0}, {2, 3, 20, 1, -step, 0}};
    int groups = hx_layout_mosaics(pieces, 4, rank, joints, 3, order);
    require(groups == 2 && pieces[1].x == step && pieces[2].x == 2 * step &&
            pieces[0].group == pieces[1].group && pieces[0].group == pieces[2].group &&
            pieces[0].group != pieces[3].group,
        "a joint cannot fold the mosaic onto itself");

    const double x[] = {-7, -3, -7}, area[] = {12, 8, 5};
    for (int i = 0; i < 3; i++) {
        pieces[i] = (HxLayoutPiece){.mask = mask,
            .rows = 2,
            .columns = 4,
            .row_stride = 4,
            .column_stride = 1,
            .group = i == 2,
            .area = area[i],
            .group_area = i == 2 ? 5 : 20,
            .x = x[i],
            .y = 3};
    }
    size_t kept;
    require(hx_pack_layout(pieces, 3, 60, &kept) >= 0 && pieces[0].x == 5 && pieces[1].x == 9 &&
            pieces[2].x == 0 && pieces[0].y == 3 && pieces[1].y == 3 && pieces[2].y == 3 &&
            pieces[0].from_joint == 5 && pieces[1].from_joint == 5 && pieces[2].from_joint == 0,
        "packing keeps offsets relative to the shifted sheet origin");

    int turns[4];
    joints[0].weight = 50;
    joints[1].weight = 30;
    joints[1].sign = -1;
    require(hx_layout_turns((double[]){100, 90, 5, 7}, 4, rank, joints, 3, turns) &&
            turns[0] == 1 && turns[1] == 1 && turns[2] == -1 && turns[3] == -1,
        "pieces connected to the same sheet take consistent faces");
    joints[0].sign = -1;
    require(hx_layout_turns((double[]){3, 9}, 2, rank, joints, 1, turns) && turns[0] == -1 &&
            turns[1] == 1,
        "the larger piece keeps its face");

    const size_t rows = 20, cols = 30, cells = rows * cols;
    double xyz[3 * 20 * 30];
    for (int flip = 0; flip < 4; flip++) {
        int rev_r = flip & 1, rev_c = (flip >> 1) & 1;
        for (size_t r = 0; r < rows; r++) {
            size_t sr = rev_r ? rows - 1 - r : r;
            double z = 500. + 16. * sr;
            for (size_t c = 0; c < cols; c++) {
                size_t sc = rev_c ? cols - 1 - c : c;
                double theta = 0.3 + 0.6 * sc / (cols - 1);
                size_t at = r * cols + c;
                xyz[at] = 5000. + 2000. * cos(theta);
                xyz[cells + at] = 5000. + 2000. * sin(theta);
                xyz[2 * cells + at] = z;
            }
        }
        int rows_up = xyz[2 * cells + cols] > xyz[2 * cells];
        int outward = hx_layout_outward(xyz, rows, cols, 5000., 5000.);
        for (int curl = -1; curl <= 1; curl += 2) {
            int fr = 0, fc = 0;
            hx_layout_flips(rows_up, outward, curl, &fr, &fc);
            size_t r0 = fr ? rows - 1 - 10 : 10, r1 = fr ? r0 - 1 : r0 + 1;
            size_t c0 = fc ? cols - 1 - 15 : 15, c1 = fc ? c0 - 1 : c0 + 1;
            size_t p0 = r0 * cols + c0, pr = r1 * cols + c0, pc = r0 * cols + c1;
            double fx = xyz[p0] - 5000., fy = xyz[cells + p0] - 5000.;
            double rx = fy * curl, ry = -fx * curl;
            double col_right = (xyz[pc] - xyz[p0]) * rx + (xyz[cells + pc] - xyz[cells + p0]) * ry;
            double row_up = (xyz[2 * cells + pr] - xyz[2 * cells + p0]) * curl;
            require(col_right > 0 && row_up < 0,
                "a piece seen from the middle is never mirrored and curl only sets its top");
        }
        float *read = malloc(9 * cells * sizeof(*read));
        require(read != NULL, "out of memory");
        unit_normals(xyz, rows, cols, read);
        require(hx_layout_facing_away(read, rows, cols, 5000., 5000.) == outward,
            "on a plain arc the layout and the reader agree on the side");
        free(read);
    }

    enum { FAR = 56, CORE = 70, FOLD = 178, LONG = FAR + FOLD + CORE, HIGH = 40 };
    size_t plane = (size_t)HIGH * LONG;
    double *sheet = malloc(3 * plane * sizeof(*sheet));
    float *read = malloc(9 * plane * sizeof(*read));
    require(sheet && read, "out of memory");
    for (size_t r = 0; r < HIGH; r++) {
        for (size_t c = 0; c < LONG; c++) {
            double radius = c < FAR ? 3000. : c < FAR + FOLD ? 3000. - 16. * (c - FAR + 1) : 150.;
            double theta = c < FAR ? 0.3 * c / (FAR - 1)
                : c < FAR + FOLD   ? 0.3
                                   : 0.3 - 2 * M_PI * (c - FAR - FOLD) / (CORE - 1);
            size_t at = r * LONG + c;
            sheet[at] = 5000. + radius * cos(theta);
            sheet[plane + at] = 5000. + radius * sin(theta);
            sheet[2 * plane + at] = 500. + 16. * r;
        }
    }
    unit_normals(sheet, HIGH, LONG, read);
    double vote = 0;
    for (size_t i = 0; i < plane; i++) {
        vote += (5000. - sheet[i]) * read[3 * plane + i] +
            (5000. - sheet[plane + i]) * read[4 * plane + i];
    }
    size_t far = 20 * LONG + 28;
    double towards = (5000. - sheet[far]) * read[3 * plane + far] +
        (5000. - sheet[plane + far]) * read[4 * plane + far];
    require(vote * towards > 0, "the reader reads the far arc's centre-facing side");
    require(!hx_layout_outward(sheet, HIGH, LONG, 5000., 5000.),
        "the equal-weight vote is won by the cells around the axis");
    int read_away = hx_layout_facing_away(read, HIGH, LONG, 5000., 5000.);
    require(read_away, "the layout turns a piece to the face its ink is read on");
    for (size_t i = 3 * plane; i < 6 * plane; i++) {
        read[i] = -read[i];
    }
    require(hx_layout_facing_away(read, HIGH, LONG, 5000., 5000.) == read_away,
        "the side does not depend on the sign the normals come with");
    free(sheet);
    free(read);
    return 0;
}
