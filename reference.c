#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int dim[3];
    const uint8_t *grid;
    const int *first;
    const double *box;
} World;

typedef struct {
    uint64_t s;
} Rng;

static uint64_t next64(Rng *r) {
    uint64_t z = (r->s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double uniform(Rng *r) { return (next64(r) >> 11) * 0x1p-53; }
static double gauss(Rng *r) { return sqrt(-2 * log(1 - uniform(r))) * cos(6.283185307179586 * uniform(r)); }

static inline long cell_index(const World *w, const int c[3]) {
    return c[0] + (long)w->dim[0] * (c[2] + (long)w->dim[2] * c[1]);
}

static int line_meets_shape(const World *w, int shape, const int c[3], const double p[3], const double d[3],
                            double from, double to) {
    for (int b = w->first[shape]; b < w->first[shape + 1]; b++) {
        const double *box = w->box + 6 * b;
        double lo = from, hi = to;
        for (int i = 0; i < 3 && lo <= hi; i++) {
            double near = c[i] + box[i], far = c[i] + box[i + 3];
            if (d[i] == 0) {
                if (p[i] < near || p[i] > far) hi = -INFINITY;
                continue;
            }
            double t0 = (near - p[i]) / d[i], t1 = (far - p[i]) / d[i];
            if (t0 > t1) {
                double t = t0;
                t0 = t1;
                t1 = t;
            }
            if (t0 > lo) lo = t0;
            if (t1 < hi) hi = t1;
        }
        if (lo <= hi) return 1;
    }
    return 0;
}

static double plane_time(const int c[3], const double p[3], const double d[3], int i) {
    if (d[i] == 0) return INFINITY;
    return ((d[i] > 0 ? c[i] + 1 : c[i]) - p[i]) / d[i];
}

/* Walks p + t d from cell c at time t until it is blocked or leaves the box. Returns the time it stopped. */
static double walk(const World *w, const double p[3], const double d[3], int c[3], double t, int skip_first,
                   void (*visit)(void *, long), void *ctx, int *left) {
    double next[3];
    for (int i = 0; i < 3; i++) next[i] = plane_time(c, p, d, i);
    for (;;) {
        int axis = next[0] <= next[1] ? (next[0] <= next[2] ? 0 : 2) : (next[1] <= next[2] ? 1 : 2);
        long idx = cell_index(w, c);
        if (visit) visit(ctx, idx);
        int shape = w->grid[idx];
        if (!skip_first && shape && (shape == 1 || line_meets_shape(w, shape, c, p, d, t, next[axis]))) {
            *left = 0;
            return t;
        }
        skip_first = 0;
        t = next[axis];
        c[axis] += d[axis] > 0 ? 1 : -1;
        if (c[axis] < 0 || c[axis] >= w->dim[axis]) {
            *left = 1;
            return t;
        }
        next[axis] = plane_time(c, p, d, axis);
    }
}

typedef struct {
    int32_t *stamp;
    int32_t now;
    uint32_t *hits;
} Tally;
static void tally(void *ctx, long idx) {
    Tally *t = ctx;
    if (t->stamp[idx] != t->now) {
        t->stamp[idx] = t->now;
        t->hits[idx]++;
    }
}

/* Clips the infinite line to the box and casts it from its entry point. */
static int cast_line(const World *w, const double p[3], const double d[3], void (*visit)(void *, long), void *ctx) {
    double in = -INFINITY, out = INFINITY;
    int entry = -1;
    for (int i = 0; i < 3; i++) {
        if (d[i] == 0) {
            if (p[i] <= 0 || p[i] >= w->dim[i]) return 0;
            continue;
        }
        double t0 = -p[i] / d[i], t1 = (w->dim[i] - p[i]) / d[i];
        if (t0 > t1) {
            double t = t0;
            t0 = t1;
            t1 = t;
        }
        if (t0 > in) {
            in = t0;
            entry = i;
        }
        if (t1 < out) out = t1;
    }
    if (!(in < out)) return 0;
    int c[3], left;
    for (int i = 0; i < 3; i++) {
        if (i == entry) {
            c[i] = d[i] > 0 ? 0 : w->dim[i] - 1;
            continue;
        }
        c[i] = (int)floor(p[i] + in * d[i]);
        if (c[i] < 0) c[i] = 0;
        if (c[i] >= w->dim[i]) c[i] = w->dim[i] - 1;
    }
    walk(w, p, d, c, in, 0, visit, ctx, &left);
    return 1;
}

static long cast_family(const World *w, int axis, int sign, double su, double sv, double ou, double ov, Tally *t) {
    int u = (axis + 1) % 3, v = (axis + 2) % 3, depth = w->dim[axis];
    int u0 = (int)floor(fmin(0, -su * depth)) - 1, u1 = (int)ceil(w->dim[u] + fmax(0, -su * depth)) + 1;
    int v0 = (int)floor(fmin(0, -sv * depth)) - 1, v1 = (int)ceil(w->dim[v] + fmax(0, -sv * depth)) + 1;
    double p[3], d[3];
    long lines = 0;
    p[axis] = sign > 0 ? 0 : depth;
    d[axis] = sign;
    d[u] = su;
    d[v] = sv;
    for (int i = u0; i <= u1; i++)
        for (int j = v0; j <= v1; j++) {
            p[u] = i + ou;
            p[v] = j + ov;
            lines += cast_line(w, p, d, tally, t);
        }
    return lines;
}

static World world(const int *dim, const uint8_t *grid, const int *first, const double *box) {
    World w = {{dim[0], dim[1], dim[2]}, grid, first, box};
    return w;
}

long expose(const int *dim, const uint8_t *grid, const int *first, const double *box, uint64_t seed, long from,
            long count, uint32_t *hits) {
    World w = world(dim, grid, first, box);
    Tally t = {calloc((long)dim[0] * dim[1] * dim[2], 4), 0, hits};
    long lines = 0;
    for (long f = from; f < from + count; f++) {
        Rng r = {seed * 0xD1342543DE82EF95ull + (uint64_t)f * 0x2545F4914F6CDD1Dull};
        next64(&r);
        int o = (int)(next64(&r) % 6);
        double su = 2 * uniform(&r) - 1, sv = 2 * uniform(&r) - 1, ou = uniform(&r), ov = uniform(&r);
        t.now++;
        lines += cast_family(&w, o / 2, o & 1 ? 1 : -1, su, sv, ou, ov, &t);
    }
    free(t.stamp);
    return lines;
}

void one_family(const int *dim, const uint8_t *grid, const int *first, const double *box, int axis, int sign, double su,
                double sv, double ou, double ov, uint32_t *hits) {
    World w = world(dim, grid, first, box);
    Tally t = {calloc((long)dim[0] * dim[1] * dim[2], 4), 1, hits};
    cast_family(&w, axis, sign, su, sv, ou, ov, &t);
    free(t.stamp);
}

typedef struct {
    long target;
    int seen;
} Watch;
static void watch(void *ctx, long idx) {
    Watch *w = ctx;
    if (idx == w->target) w->seen = 1;
}

/* A witness leaves the cell; the same line cast inwards must arrive. */
int line_reaches(const int *dim, const uint8_t *grid, const int *first, const double *box, long cell,
                 const double *witness) {
    World w = world(dim, grid, first, box);
    double d[3] = {-witness[3], -witness[4], -witness[5]};
    Watch seen = {cell, 0};
    cast_line(&w, witness, d, watch, &seen);
    return seen.seen;
}

typedef struct {
    double q[3], s[3];
    double score;
} Shot;

static double shoot(const World *w, const int home[3], Shot *shot, int by_length) {
    double p[3];
    int c[3], left;
    for (int i = 0; i < 3; i++) {
        c[i] = home[i];
        p[i] = home[i] + shot->q[i];
    }
    double t = walk(w, p, shot->s, c, 0, 1, NULL, NULL, &left);
    if (left) return INFINITY;
    if (by_length) return t;
    double exit = INFINITY;
    for (int i = 0; i < 3; i++)
        if (shot->s[i] != 0) {
            double e = ((shot->s[i] > 0 ? w->dim[i] : 0) - p[i]) / shot->s[i];
            if (e < exit) exit = e;
        }
    return t - exit;
}

static double inside(double x) { return x < 1e-6 ? 1e-6 : x > 1 - 1e-6 ? 1 - 1e-6 : x; }

static void random_shot(Rng *r, Shot *s) {
    int axis = next64(r) % 3, steep = next64(r) % 3 == 0;
    for (int i = 0; i < 3; i++) {
        s->q[i] = inside(uniform(r));
        double x = 2 * uniform(r) - 1;
        s->s[i] = steep ? copysign(pow(10, -3 * fabs(x)), next64(r) & 1 ? 1 : -1) : x;
    }
    s->s[axis] = next64(r) & 1 ? 1 : -1;
}

/* Outward rays from the cell: random restarts, then hill climbing on how far the ray gets. Returns rays used, negative
 * if found. */
long search(const int *dim, const uint8_t *grid, const int *first, const double *box, long cell, uint64_t seed,
            long budget, double *witness) {
    enum { RANDOM = 256, CLIMB = 256 };
    World w = world(dim, grid, first, box);
    int home[3] = {(int)(cell % dim[0]), (int)(cell / ((long)dim[0] * dim[2])), (int)(cell / dim[0] % dim[2])};
    Rng r = {seed ^ (uint64_t)cell * 0x9E3779B97F4A7C15ull};
    long used = 0;
    for (int round = 0; used < budget; round++) {
        Shot best = {.score = -INFINITY};
        for (int i = 0; i < RANDOM + CLIMB && used < budget; i++) {
            Shot s;
            if (i < RANDOM)
                random_shot(&r, &s);
            else {
                double scale = pow(10, -0.5 - 3 * uniform(&r));
                s = best;
                for (int k = 0; k < 3; k++) {
                    s.q[k] = inside(s.q[k] + scale * gauss(&r));
                    s.s[k] += scale * gauss(&r);
                }
            }
            s.score = shoot(&w, home, &s, round & 1);
            used++;
            if (s.score == INFINITY) {
                for (int k = 0; k < 3; k++) {
                    witness[k] = home[k] + s.q[k];
                    witness[k + 3] = s.s[k];
                }
                return -used;
            }
            if (s.score >= best.score) best = s;
        }
    }
    return used;
}
