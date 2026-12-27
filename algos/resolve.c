/* Reference point: no state between ticks, sweeps fresh random families through the whole box every time. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int K, U, V, u, v;
    uint64_t full, *open, *seen, **mask;
    int *count, *ids;
} Axis;

typedef struct {
    int dim[3], shapes;
    long cells;
    uint8_t *grid, *shown;
    int *first;
    double *box;
    Axis ax[3];
    uint64_t rng;
    int64_t *out;
    long fresh, families, layers;
} State;

static double uniform(State *s) {
    s->rng ^= s->rng << 13;
    s->rng ^= s->rng >> 7;
    s->rng ^= s->rng << 17;
    return (s->rng >> 11) * 0x1p-53;
}

static void place(State *s, long i, int old, int shape) {
    int c[3] = {(int)(i % s->dim[0]), (int)(i / ((long)s->dim[0] * s->dim[2])), (int)(i / s->dim[0] % s->dim[2])};
    s->grid[i] = shape;
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        int k = c[a], row = k * x->V + c[x->v];
        uint64_t bit = 1ull << c[x->u];
        x->seen[row] &= ~bit;
        if (shape == 1)
            x->open[row] &= ~bit;
        else
            x->open[row] |= bit;
        if (old > 1) x->mask[k * s->shapes + old][c[x->v]] &= ~bit;
        if (shape > 1) {
            uint64_t **m = &x->mask[k * s->shapes + shape];
            if (!*m) {
                *m = calloc(x->V, 8);
                x->ids[k * s->shapes + x->count[k]++] = shape;
            }
            (*m)[c[x->v]] |= bit;
        }
    }
}

State *resolve_create(const int *dim, int shapes, const int *first, const double *box, const uint8_t *grid,
                      uint64_t seed) {
    State *s = calloc(1, sizeof *s);
    memcpy(s->dim, dim, 12);
    s->shapes = shapes;
    s->cells = (long)dim[0] * dim[1] * dim[2];
    s->rng = seed * 2654435769u + 88172645463325252ull;
    s->first = malloc(4 * (shapes + 1));
    memcpy(s->first, first, 4 * (shapes + 1));
    s->box = malloc(48 * first[shapes] + 1);
    memcpy(s->box, box, 48 * first[shapes]);
    s->grid = calloc(s->cells, 1);
    s->shown = calloc(s->cells, 1);
    s->out = malloc(8 * s->cells);
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        x->u = (a + 1) % 3;
        x->v = (a + 2) % 3;
        if (dim[x->u] > dim[x->v]) {
            int t = x->u;
            x->u = x->v;
            x->v = t;
        }
        x->K = dim[a];
        x->U = dim[x->u];
        x->V = dim[x->v];
        if (x->U > 64) return NULL;
        x->full = ~0ull >> (64 - x->U);
        x->open = calloc(x->K * x->V, 8);
        x->seen = calloc(x->K * x->V, 8);
        x->mask = calloc(x->K * shapes, sizeof(void *));
        x->count = calloc(x->K, 4);
        x->ids = calloc(x->K * shapes, 4);
    }
    for (long i = 0; i < s->cells; i++) place(s, i, 0, grid[i]);
    return s;
}

void resolve_destroy(State *s) {
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        for (int i = 0; i < x->K * s->shapes; i++) free(x->mask[i]);
        free(x->open);
        free(x->seen);
        free(x->mask);
        free(x->count);
        free(x->ids);
    }
    free(s->first);
    free(s->box);
    free(s->grid);
    free(s->shown);
    free(s->out);
    free(s);
}

static void mark(State *s, int a, int k, const uint64_t *lit) {
    Axis *x = &s->ax[a];
    uint64_t *seen = x->seen + k * x->V, any = 0;
    for (int j = 0; j < x->V; j++) any |= lit[j] & ~seen[j];
    if (!any) return;
    for (int j = 0; j < x->V; j++) {
        uint64_t m = lit[j] & ~seen[j];
        seen[j] |= m;
        for (; m; m &= m - 1) {
            int c[3];
            c[a] = k;
            c[x->u] = __builtin_ctzll(m);
            c[x->v] = j;
            long i = c[0] + (long)s->dim[0] * (c[2] + (long)s->dim[2] * c[1]);
            if (!s->shown[i]) {
                s->shown[i] = 1;
                s->out[s->fresh++] = i;
            }
        }
    }
}

static int blocks(const State *s, int shape, const double p[3], const double inv[3]) {
    for (int b = s->first[shape]; b < s->first[shape + 1]; b++) {
        const double *q = s->box + 6 * b;
        double lo = -1e18, hi = 1e18;
        for (int i = 0; i < 3; i++) {
            double t0 = (q[i] - p[i]) * inv[i], t1 = (q[i + 3] - p[i]) * inv[i];
            lo = fmax(lo, fmin(t0, t1));
            hi = fmin(hi, fmax(t0, t1));
        }
        if (lo <= hi) return 1;
    }
    return 0;
}

static uint64_t obstruct(State *s, int a, int k, uint64_t *lit, const double p[3], const double inv[3]) {
    Axis *x = &s->ax[a];
    const uint64_t *open = x->open + k * x->V;
    uint64_t any = 0;
    for (int j = 0; j < x->V; j++) lit[j] &= open[j];
    for (int n = 0; n < x->count[k]; n++) {
        int shape = x->ids[k * s->shapes + n];
        const uint64_t *m = x->mask[k * s->shapes + shape];
        uint64_t touched = 0;
        for (int j = 0; j < x->V; j++) touched |= lit[j] & m[j];
        if (touched && blocks(s, shape, p, inv))
            for (int j = 0; j < x->V; j++) lit[j] &= ~m[j];
    }
    for (int j = 0; j < x->V; j++) any |= lit[j];
    return any;
}

static void sweep(State *s) {
    int o = (int)(uniform(s) * 6), a = o / 2, sign = o & 1 ? 1 : -1;
    double su = 2 * uniform(s) - 1, sv = 2 * uniform(s) - 1, ou = uniform(s), ov = uniform(s);
    Axis *x = &s->ax[a];
    int V = x->V, cu = 0, cv = 0, du = su > 0 ? 1 : -1, dv = sv > 0 ? 1 : -1;
    uint64_t lit[V], full = x->full, top = full ^ (full >> 1);
    double p[3], inv[3];
    inv[a] = sign;
    inv[x->u] = 1 / su;
    inv[x->v] = 1 / sv;
    for (int j = 0; j < V; j++) lit[j] = full;
    s->families++;
    for (int step = 0; step < x->K; step++) {
        int k = sign > 0 ? step : x->K - 1 - step;
        double leave = step + 1;
        s->layers++;
        mark(s, a, k, lit);
        for (;;) {
            p[a] = sign > 0 ? -step : step + 1;
            p[x->u] = ou - cu;
            p[x->v] = ov - cv;
            obstruct(s, a, k, lit, p, inv);
            double tu = (cu + (du > 0) - ou) / su, tv = (cv + (dv > 0) - ov) / sv;
            if (tu > leave && tv > leave) break;
            if (tu <= tv) {
                cu += du;
                if (du > 0)
                    for (int j = 0; j < V; j++) lit[j] = ((lit[j] << 1) | 1) & full;
                else
                    for (int j = 0; j < V; j++) lit[j] = (lit[j] >> 1) | top;
            } else {
                cv += dv;
                if (dv > 0) {
                    memmove(lit + 1, lit, 8 * (V - 1));
                    lit[0] = full;
                } else {
                    memmove(lit, lit + 1, 8 * (V - 1));
                    lit[V - 1] = full;
                }
            }
            mark(s, a, k, lit);
        }
    }
}

long resolve_solve(State *s, long families, int64_t **out) {
    s->fresh = 0;
    for (long i = 0; i < families; i++) sweep(s);
    *out = s->out;
    return s->fresh;
}

void resolve_change(State *s, long n, const int64_t *cells, const uint8_t *shapes) {
    for (long i = 0; i < n; i++) {
        place(s, cells[i], s->grid[cells[i]], shapes[i]);
        s->shown[cells[i]] = 0;
    }
}

void resolve_counters(const State *s, int64_t *out) {
    long bytes = sizeof *s + 10 * s->cells + 48 * s->first[s->shapes];
    for (int a = 0; a < 3; a++) {
        const Axis *x = &s->ax[a];
        bytes += 16 * x->K * x->V + 12 * x->K * s->shapes;
        for (int i = 0; i < x->K * s->shapes; i++)
            if (x->mask[i]) bytes += 8 * x->V;
    }
    out[0] = s->families;
    out[1] = s->layers;
    out[2] = bytes;
}
