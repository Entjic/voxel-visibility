/* Windowed sweep: the integer translates of a line move through the grid in lockstep, so one bitmap carries a whole
   family. After a change only the translates that can touch the changed cells are swept. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t W;
#ifndef VW
#define VW 2
#endif
typedef W Vec __attribute__((vector_size(8 * VW), aligned(8)));
#define PAD 64
#define LD(p) (*(const Vec *)(p))
#define ST(p) (*(Vec *)(p))

typedef struct {
    double b[6];
} Box;
typedef struct {
    int K, V, U, stride, sk, sv, su, ax, av, au;
    W full, *T[6], *P, *N;
    uint8_t *ids;
    int (*solid)[4];
    int dk0, dk1, dv0, dv1, du0, du1;
} Axis;
typedef struct {
    double a, b, f, g;
    uint32_t ops;
    int8_t axis, sign;
} Fam;
typedef struct {
    int n, shapes, dim[3];
    uint8_t *id, (*covers)[6];
    int *boxFrom;
    Box *box;
    Axis ax[3];
    Fam *fam;
    long fams, famCap;
    uint8_t *ops;
    uint32_t *blk;
    size_t opsLen, opsCap;
    W (*dict)[2];
    int dictLen, slots;
    int32_t *hash;
    int32_t *out;
    long outLen;
    W lit[1024], fresh[512];
    long sweeps, entries;
} S;

static inline int ifloor(double v) { return (int)floor(v); }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline int min(int a, int b) { return a < b ? a : b; }

static inline W hrow(Vec v) {
    W r = 0;
    for (int i = 0; i < VW; i++) r |= v[i];
    return r;
}
static inline W range(int lo, int hi, int U) {
    if (lo < 0) lo = 0;
    if (hi > U - 1) hi = U - 1;
    return lo > hi ? 0 : (~0ull >> (63 - (hi - lo))) << lo;
}
static inline void put(W *m, const Axis *x, const int c[3], int bit) {
    W *p = m + c[x->ax] * x->stride + c[x->av], b = 1ull << c[x->au];
    if (bit)
        *p |= b;
    else
        *p &= ~b;
}
static void coords(const S *s, int i, int c[3]) {
    c[0] = i % s->dim[0];
    int r = i / s->dim[0];
    c[2] = r % s->dim[2];
    c[1] = r / s->dim[2];
}

/* Does the shape fill the whole face it is entered through? face = 2 * axis + (1 for the high side). */
static int covers(const Box *b, int n, int face) {
    int a = face >> 1, u = (a + 1) % 3, v = (a + 2) % 3, high = face & 1;
    double cu[2 * n + 2], cv[2 * n + 2];
    int m = 0;
    for (int i = 0; i < n; i++)
        for (int h = 0; h < 6; h += 3) {
            cu[m] = b[i].b[u + h];
            cv[m++] = b[i].b[v + h];
        }
    cu[m] = cv[m] = 0;
    m++;
    cu[m] = cv[m] = 1;
    m++;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) {
            double nu = 2, nv = 2;
            for (int h = 0; h < m; h++) {
                if (cu[h] > cu[i] && cu[h] < nu) nu = cu[h];
                if (cv[h] > cv[j] && cv[h] < nv) nv = cv[h];
            }
            if (nu > 1 || nv > 1) continue;
            double pu = (cu[i] + nu) / 2, pv = (cv[j] + nv) / 2;
            int in = 0;
            for (int h = 0; h < n; h++)
                in |= (high ? b[h].b[a + 3] >= 1 : b[h].b[a] <= 0) && b[h].b[u] <= pu && pu <= b[h].b[u + 3] &&
                      b[h].b[v] <= pv && pv <= b[h].b[v + 3];
            if (!in) return 0;
        }
    return 1;
}

static void setShape(S *s, int cell, int id) {
    int c[3];
    coords(s, cell, c);
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        int k = c[a];
        int face[3] = {x->ax, x->au, x->av};
        for (int f = 0; f < 6; f++) put(x->T[f], x, c, !s->covers[id][2 * face[f >> 1] + (f & 1)]);
        put(x->P, x, c, id > 1);
        x->ids[(k * x->V + c[x->av]) * x->U + c[x->au]] = id;
        if (id) {
            int *r = x->solid[k], v = c[x->av], u = c[x->au];
            r[0] = min(r[0], v);
            r[1] = max(r[1], v);
            r[2] = min(r[2], u);
            r[3] = max(r[3], u);
        }
    }
    s->id[cell] = id;
}

S *sweep_new(const int *dim, int shapes, const int *boxFrom, const double *boxes, const uint8_t *id) {
    S *s = calloc(1, sizeof(S));
    memcpy(s->dim, dim, 12);
    s->n = dim[0] * dim[1] * dim[2];
    s->shapes = shapes;
    s->boxFrom = malloc(4 * (shapes + 1));
    memcpy(s->boxFrom, boxFrom, 4 * (shapes + 1));
    s->box = malloc(sizeof(Box) * (boxFrom[shapes] + 1));
    memcpy(s->box, boxes, sizeof(Box) * boxFrom[shapes]);
    s->covers = malloc(6 * shapes);
    for (int i = 0; i < shapes; i++)
        for (int f = 0; f < 6; f++) s->covers[i][f] = covers(s->box + boxFrom[i], boxFrom[i + 1] - boxFrom[i], f);
    s->id = calloc(s->n, 1);
    s->out = malloc(4l * s->n * 2);
    int step[3] = {1, dim[0] * dim[2], dim[0]};
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        int u = (a + 1) % 3, v = (a + 2) % 3;
        if (dim[u] > dim[v]) {
            int t = u;
            u = v;
            v = t;
        }
        if (dim[u] > 64) return 0;
        x->ax = a;
        x->au = u;
        x->av = v;
        x->K = dim[a];
        x->V = dim[v];
        x->U = dim[u];
        x->sk = step[a];
        x->sv = step[v];
        x->su = step[u];
        x->stride = x->V + 8;
        x->full = ~0ull >> (64 - x->U);
        size_t m = (size_t)x->K * x->stride + PAD;
        x->P = calloc(m, 8);
        x->ids = calloc(x->K * x->V, x->U);
        x->solid = malloc(16 * x->K);
        for (int k = 0; k < x->K; k++) {
            x->solid[k][0] = x->solid[k][2] = 1 << 20;
            x->solid[k][1] = x->solid[k][3] = -(1 << 20);
        }
        x->N = calloc(m, 8);
        for (int f = 0; f < 6; f++) {
            x->T[f] = malloc(8 * m);
            memset(x->T[f], 255, 8 * m);
        }
        for (int k = 0; k < x->K; k++)
            for (int j = 0; j < x->V; j++) x->N[k * x->stride + j] = x->full;
    }
    for (int i = 0; i < s->n; i++)
        if (id[i]) setShape(s, i, id[i]);
    s->slots = 1 << 18;
    s->hash = malloc(4l * s->slots);
    memset(s->hash, 255, 4l * s->slots);
    s->dict = malloc(8l * s->slots);
    return s;
}

static int blocks(const S *s, int shape, const double *p, const double *d) {
    for (int i = s->boxFrom[shape]; i < s->boxFrom[shape + 1]; i++) {
        double lo = 0, hi = 1e9;
        for (int c = 0; c < 3; c++) {
            double t0 = (s->box[i].b[c] - p[c]) / d[c], t1 = (s->box[i].b[c + 3] - p[c]) / d[c];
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

static uint32_t slotOf(const S *s, const W m[2]) {
    W h = (m[0] * 0x9E3779B97F4A7C15ull) ^ (m[1] * 0xC2B2AE3D27D4EB4Full);
    uint32_t i = (h ^ h >> 29) & (s->slots - 1);
    while (s->hash[i] >= 0 && memcmp(s->dict[s->hash[i]], m, 16)) i = (i + 1) & (s->slots - 1);
    return i;
}

/* Index of the mask m; the table doubles once it is half full. */
static int dictionary(S *s, const W m[2]) {
    uint32_t i = slotOf(s, m);
    if (s->hash[i] >= 0) return s->hash[i];
    if (s->dictLen == s->slots / 2) {
        s->slots *= 2;
        s->hash = realloc(s->hash, 4l * s->slots);
        memset(s->hash, 255, 4l * s->slots);
        s->dict = realloc(s->dict, 8l * s->slots);
        for (int e = 0; e < s->dictLen; e++) s->hash[slotOf(s, s->dict[e])] = e;
        i = slotOf(s, m);
    }
    memcpy(s->dict[s->dictLen], m, 16);
    return s->hash[i] = s->dictLen++;
}

static int entry(S *s, const Axis *x, int code, const double *d, double pk, double pu, double pv) {
    double p[3];
    W m[2] = {0, 0};
    p[x->ax] = pk;
    p[x->au] = pu;
    p[x->av] = pv;
    int face = code == 0   ? 2 * x->ax + (d[x->ax] < 0)
               : code == 1 ? 2 * x->au + (d[x->au] < 0)
                           : 2 * x->av + (d[x->av] < 0);
    for (int i = 2; i < s->shapes; i++)
        if (!s->covers[i][face] && blocks(s, i, p, d)) m[(i - 2) >> 6] |= 1ull << ((i - 2) & 63);
    int e = dictionary(s, m);
    if (e < 0) return -1;
    s->ops[s->opsLen] = code;
    s->blk[s->opsLen++] = e;
    return 0;
}

int sweep_add_family(S *s, int axis, int sign, double a, double b, double f, double g) {
    Axis *x = &s->ax[axis];
    if (s->fams == s->famCap) {
        s->famCap = s->famCap * 2 + 1024;
        s->fam = realloc(s->fam, sizeof(Fam) * s->famCap);
    }
    if (s->opsLen + 3 * x->K > s->opsCap) {
        s->opsCap = s->opsCap * 3 / 2 + 65536;
        s->ops = realloc(s->ops, s->opsCap);
        s->blk = realloc(s->blk, 4 * s->opsCap);
    }
    Fam *q = &s->fam[s->fams];
    *q = (Fam){a, b, f, g, s->opsLen, axis, sign};
    double d[3];
    d[axis] = sign;
    d[x->au] = a;
    d[x->av] = b;
    for (int t = 0; t < x->K; t++) {
        double u0 = f + a * t, v0 = g + b * t, u1 = f + a * (t + 1), v1 = g + b * (t + 1);
        double cu = floor(u0), cv = floor(v0), nu = floor(u1), nv = floor(v1);
        double tu = cu != nu ? ((a > 0 ? nu : cu) - u0) / a : 9, tv = cv != nv ? ((b > 0 ? nv : cv) - v0) / b : 9;
        int op = tu < 9 ? tv < 9 ? tu <= tv ? 3 : 4 : 1 : tv < 9 ? 2 : 0;
        double k0 = sign > 0 ? 0 : 1;
        if (entry(s, x, 0, d, k0, u0 - cu, v0 - cv)) return -1;
        double eu = a > 0 ? 0 : 1, ev = b > 0 ? 0 : 1;
        int first = op == 1 || op == 3 ? 0 : 1, count = op == 0 ? 0 : op < 3 ? 1 : 2;
        for (int c = 0; c < count; c++, first ^= 1) {
            double at = first ? tv : tu;
            if (first)
                cv = nv;
            else
                cu = nu;
            if (entry(s, x, 1 + first, d, k0 + sign * at, first ? u0 + a * at - cu : eu, first ? ev : v0 + b * at - cv))
                return -1;
        }
    }
    s->fams++;
    return 0;
}

static void __attribute__((noinline)) reveal(S *s, const Axis *x, int k, int row, W *fresh, int n) {
    for (int i = 0; i < n; i++)
        for (W m = fresh[i]; m; m &= m - 1) {
            int r = row + i, u = __builtin_ctzll(m);
            if (r >= x->V) break;
            int cell = k * x->sk + r * x->sv + u * x->su, c[3];
            s->out[s->outLen++] = cell;
            c[x->ax] = k;
            c[x->av] = r;
            c[x->au] = u;
            for (int a = 0; a < 3; a++) put(s->ax[a].N, &s->ax[a], c, 0);
        }
}

typedef W Vec8 __attribute__((vector_size(64), aligned(8)));
typedef int8_t Bytes __attribute__((vector_size(8)));
/* Partial cells: one bit of the precomputed mask says whether this family is blocked by that shape at this entry point.
 */
static void __attribute__((noinline)) resolve(const S *s, const Axis *x, int k, int row, int n, const W *mask,
                                              const W *P, W *L) {
    const uint8_t *id = x->ids + (k * x->V + row) * x->U;
    const long sv = x->U;
    for (int base = 0; base < n; base += 64, id += 64 * sv, P += 64, L += 64) {
        W rows = 0;
        int m = min(n - base, 64);
        for (int i = 0; i < m; i += 8) {
            Vec8 z = *(const Vec8 *)(L + i) & *(const Vec8 *)(P + i);
            Bytes nonzero = __builtin_convertvector(z != 0, Bytes);
            rows |= ((W)nonzero & 0x8040201008040201ull) * 0x0101010101010101ull >> 56 << i;
        }
        if (m < 64) rows &= (1ull << m) - 1;
        if (!rows) continue;
        for (; rows; rows &= rows - 1) {
            int r = __builtin_ctzll(rows);
            W w = L[r] & P[r], hit = 0;
            const uint8_t *line = id + r * sv;
            do {
                int u = __builtin_ctzll(w), c = line[u] - 2;
                hit |= (mask[c >> 6] >> (c & 63) & 1) << u;
                w &= w - 1;
            } while (w);
            L[r] &= ~hit;
        }
    }
}

/* One family, restricted to the translates that can touch the dirty box. Row j of L is one row of translates and
   sits on box row j + ov. A row or column that has not entered the box yet is all ones. */
static inline __attribute__((always_inline)) void sweepT(S *s, const Fam *q, const int su, const int sv) {
    const Axis *x = &s->ax[q->axis];
    const int K = x->K, V = x->V, U = x->U, sg = q->sign, stride = x->stride, du = su ? 1 : -1, dv = sv ? 1 : -1;
    const uint8_t *code = s->ops + q->ops;
    const uint32_t *blk = s->blk + q->ops;
    const int s0 = sg > 0 ? x->dk0 : K - 1 - x->dk1, s1 = sg > 0 ? x->dk1 : K - 1 - x->dk0;
    const int a0 = ifloor(q->f + q->a * s0), a1 = ifloor(q->f + q->a * (s1 + 1)), b0 = ifloor(q->g + q->b * s0),
              b1 = ifloor(q->g + q->b * (s1 + 1));
    const int ulo = x->du0 - max(a0, a1), uhi = x->du1 - min(a0, a1);
    int jl = x->dv0 - max(b0, b1), jh = x->dv1 - min(b0, b1), ou = 0, ov = 0, t = 0;
    s->sweeps++;
    for (; t < s0; t++) {
        const int *r = x->solid[sg > 0 ? t : K - 1 - t];
        int nu = ifloor(q->f + q->a * (t + 1)), nv = ifloor(q->g + q->b * (t + 1));
        if (jl + min(ov, nv) <= r[1] && jh + max(ov, nv) >= r[0] && ulo + min(ou, nu) <= r[3] &&
            uhi + max(ou, nu) >= r[2])
            break;
        ou = nu;
        ov = nv;
    }
    W *Lb = s->lit, *fresh = s->fresh;
    W *L = Lb - jl;
    memset(Lb, 255, 8 * (jh - jl + 1));
    memset(Lb + jh - jl + 1, 0, 16 * PAD);
    int e = t + abs(ou) + abs(ov);
    const int dirtyFrom = s0 + abs(a0) + abs(b0), end = K + abs(ifloor(q->f + q->a * K)) + abs(ifloor(q->g + q->b * K));
    int k = sg > 0 ? t : K - 1 - t, c = 0;
    goto first;
    for (; e < end; e++) {
        c = code[e];
        k += c == 0 ? sg : 0;
        ou += c == 1 ? du : 0;
        ov += c == 2 ? dv : 0;
    first:;
        const W wm = range(ulo + ou, uhi + ou, U), fill = c == 1 ? su ? 1 : 1ull << (U - 1) : 0;
        const int sh = c == 1;
        const int from = max(jl, -ov), to = min(jh, V - 1 - ov), n = to - from + 1;
        const W *T = x->T[2 * c + (c == 0   ? sg < 0
                                   : c == 1 ? !su
                                            : !sv)] +
                     k * stride + from + ov,
                *P = x->P + k * stride + from + ov, *N = x->N + k * stride + from + ov;
        W *l = L + from;
        Vec any = {0}, touch = {0}, nw = {0};
        s->entries++;
        if (e < dirtyFrom)
            for (int i = 0; i < n; i += VW) {
                Vec z = LD(l + i);
                z = ((su ? z << sh : z >> sh) | fill) & wm;
                z &= LD(T + i);
                touch |= z & LD(P + i);
                any |= z;
                ST(l + i) = z;
            }
        else
            for (int i = 0; i < n; i += VW) {
                Vec z = LD(l + i);
                z = ((su ? z << sh : z >> sh) | fill) & wm;
                Vec r = z & LD(N + i);
                nw |= r;
                ST(fresh + i) = r;
                z &= LD(T + i);
                touch |= z & LD(P + i);
                any |= z;
                ST(l + i) = z;
            }
        if (hrow(nw)) reveal(s, x, k, from + ov, fresh, n);
        if (hrow(touch)) resolve(s, x, k, from + ov, n, s->dict[blk[e]], P, l);
        if (su ? ulo + ou < 0 : uhi + ou > U - 1) continue;
        if (sv ? jl + ov < 0 : jh + ov > V - 1) {
            if (sv)
                while (jh > -ov && !L[jh]) jh--;
            else
                while (jl < V - 1 - ov && !L[jl]) jl++;
            continue;
        }
        while (jl <= jh && !L[jl]) jl++;
        while (jl <= jh && !L[jh]) jh--;
        if (jl > jh) return;
    }
}
static void sweep(S *s, const Fam *q) {
    if (q->a > 0) {
        if (q->b > 0)
            sweepT(s, q, 1, 1);
        else
            sweepT(s, q, 1, 0);
    } else {
        if (q->b > 0)
            sweepT(s, q, 0, 1);
        else
            sweepT(s, q, 0, 0);
    }
}

void sweep_change(S *s, const int64_t *cells, const uint8_t *ids, long m) {
    for (long i = 0; i < m; i++) {
        int c[3];
        coords(s, cells[i], c);
        if (s->id[cells[i]] != ids[i]) setShape(s, cells[i], ids[i]);
        for (int a = 0; a < 3; a++) put(s->ax[a].N, &s->ax[a], c, 1);
    }
}

/* Sweeps families [from, to) for the lines that touch the given cells. m < 0: every cell is dirty. */
long sweep_run(S *s, const int64_t *cells, long m, long from, long to) {
    s->outLen = 0;
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        if (m < 0) {
            x->dk0 = x->dv0 = x->du0 = 0;
            x->dk1 = x->K - 1;
            x->dv1 = x->V - 1;
            x->du1 = x->U - 1;
        } else {
            x->dk0 = x->dv0 = x->du0 = 1 << 20;
            x->dk1 = x->dv1 = x->du1 = -1;
        }
    }
    if (!m) return 0;
    for (long i = 0; i < m; i++) {
        int c[3];
        coords(s, cells[i], c);
        for (int a = 0; a < 3; a++) {
            Axis *x = &s->ax[a];
            int k = c[a], v = c[x->av], u = c[x->au];
            if (k < x->dk0) x->dk0 = k;
            if (k > x->dk1) x->dk1 = k;
            if (v < x->dv0) x->dv0 = v;
            if (v > x->dv1) x->dv1 = v;
            if (u < x->du0) x->du0 = u;
            if (u > x->du1) x->du1 = u;
        }
    }
    for (long i = from; i < to; i++) sweep(s, &s->fam[i]);
    return s->outLen;
}
void sweep_truncate(S *s, long fams) {
    if (fams < s->fams) {
        s->opsLen = s->opsCap = s->fam[fams].ops;
        s->fams = s->famCap = fams;
        s->ops = realloc(s->ops, s->opsLen);
        s->blk = realloc(s->blk, 4 * s->opsLen);
        s->fam = realloc(s->fam, sizeof(Fam) * fams);
    }
}
int32_t *sweep_out(S *s) { return s->out; }
void sweep_stats(S *s, long *o) {
    o[0] = s->entries;
    o[3] = s->sweeps;
    o[4] = s->dictLen;
    long mem = s->n + s->opsLen + 4 * s->opsLen + 8l * s->slots + sizeof(Fam) * s->fams + 4l * s->slots + 8l * s->n;
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        mem += 8l * x->K * x->stride * 8 + x->K * x->V * x->U;
    }
    o[5] = mem;
}
void sweep_free(S *s) {
    for (int a = 0; a < 3; a++) {
        Axis *x = &s->ax[a];
        for (int f = 0; f < 6; f++) free(x->T[f]);
        free(x->P);
        free(x->solid);
        free(x->ids);
        free(x->N);
    }
    free(s->id);
    free(s->covers);
    free(s->boxFrom);
    free(s->box);
    free(s->fam);
    free(s->ops);
    free(s->blk);
    free(s->dict);
    free(s->hash);
    free(s->out);
    free(s);
}
