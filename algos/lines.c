/* Persistent lines. A line = (family, stage) stored in the bucket of the cell that stops it: 4 bytes.
 * All geometry is exact fixed point (1/65536 cell); family offsets are odd and slopes even, so no line ever
 * runs through a lattice plane at an integer slab, and families with u/v crossing ties are nudged away. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t W;
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef int32_t i32;
typedef int64_t i64;
#define ONE 65536
#define OUT 255
#define EPS 1e-5f
#define UNI 5
#define NOLVL 0x7fffffff
typedef struct {
    i32 a, b;
    float ia, ib;
    u16 f, g;
    u8 o, pad[3];
} Fam; /* o = axis*2 + (sg>0) */
typedef struct {
    float s0, s1;
    i32 u0, u1, v0, v1;
} Box;
typedef struct {
    i32 fu, fv, n, uf, du, dv;
} Slab; /* n crossings, uf: u first */
typedef struct {
    int N[3], P[3], st[3], np, m, R, imm, k1, nfam, capFam;
    u32 rng;
    int K[6], ds[6], su[6], sv[6], au[3], av[3];
    u8 *occ, *shown;
    Fam *fam;
    Box *box[6];
    int *b0;
    int nsh;
    u32 *off;
    u16 *cnt;
    int *lvl;
    u8 *cls;
    u32 *pool;
    size_t poolN, poolCap;
    u32 freeL[24];
    W *ne[3], *full[3], *part[3], *want[3], *vis[3], *cand[3];
    i32 *coordK[3];
    int added;
    int *placed;
    int nplaced, placedPtr;
    u8 *plain, *nd;
    int everPlaced;
    u32 *sky;
    int *lit, nlit;
    u8 *isLit;
    int *rep;
    int nrep;
    Fam *wq;
    int wqCap;
    int *pend, npend;
    u8 *isPend;
    u32 *tmp;
    int tmpCap;
    i64 moved, steps, verifies, vsteps, emitted, probes, psteps, phits;
} S;

static inline void slab(const Fam *q, int s, Slab *r) {
    i32 fu = (q->f + q->a * s) & 65535, fv = (q->g + q->b * s) & 65535, a = q->a, b = q->b;
    int cu = (u32)(fu + a) >= ONE, cv = (u32)(fv + b) >= ONE;
    r->fu = fu;
    r->fv = fv;
    r->n = cu + cv;
    r->du = a > 0 ? 1 : -1;
    r->dv = b > 0 ? 1 : -1;
    r->uf = cu;
    if (cu && cv) {
        i64 x = a > 0 ? ONE - fu : fu, y = b > 0 ? ONE - fv : fv;
        r->uf = x * (b > 0 ? b : -b) < y * (a > 0 ? a : -a);
    }
}
static int tie(const Fam *q, int K) {
    for (int s = 0; s < K; s++) {
        i32 fu = (q->f + q->a * s) & 65535, fv = (q->g + q->b * s) & 65535;
        if ((u32)(fu + q->a) >= ONE && (u32)(fv + q->b) >= ONE) {
            i64 x = q->a > 0 ? ONE - fu : fu, y = q->b > 0 ? ONE - fv : fv;
            if (x * llabs(q->b) == y * llabs(q->a)) return 1;
        }
    }
    return 0;
}
/* does the line meet the closed shape sh of the cell it is in at stage st of slab r */
static inline int hit(const S *S_, const Fam *q, const Slab *r, int st, int sh) {
    i32 fu = r->fu, fv = r->fv;
    if (st == 2) {
        fu -= r->du * ONE;
        fv -= r->dv * ONE;
    } else if (st == 1) {
        if (r->uf)
            fu -= r->du * ONE;
        else
            fv -= r->dv * ONE;
    }
    const Box *B = S_->box[q->o];
    for (int i = S_->b0[sh]; i < S_->b0[sh + 1]; i++) {
        const Box *b = B + i;
        float t0 = (b->u0 - fu) * q->ia, t1 = (b->u1 - fu) * q->ia, w0 = (b->v0 - fv) * q->ib,
              w1 = (b->v1 - fv) * q->ib, t;
        if (t0 > t1) {
            t = t0;
            t0 = t1;
            t1 = t;
        }
        if (w0 > w1) {
            t = w0;
            w0 = w1;
            w1 = t;
        }
        float lo = b->s0, hi = b->s1;
        if (t0 > lo) lo = t0;
        if (w0 > lo) lo = w0;
        if (t1 < hi) hi = t1;
        if (w1 < hi) hi = w1;
        if (lo <= hi + EPS) return 1;
    }
    return 0;
}
static inline int slabOf(const S *s, int o, int c) {
    int k = s->coordK[o >> 1][c];
    return o & 1 ? k : s->K[o] - 1 - k;
}

/* ---- buckets ---- */
static inline int capOf(int cls) { return 4 << cls; }
static u32 grab(S *s, int cls) {
    u32 f = s->freeL[cls];
    if (f != ~0u) {
        memcpy(&s->freeL[cls], s->pool + f, 4);
        return f;
    }
    size_t n = capOf(cls);
    if (s->poolN + n > s->poolCap) {
        s->poolCap = s->poolCap * 3 / 2 + n;
        s->pool = realloc(s->pool, 4 * s->poolCap);
    }
    f = s->poolN;
    s->poolN += n;
    return f;
}
static void drop(S *s, u32 off, int cls) {
    memcpy(s->pool + off, &s->freeL[cls], 4);
    s->freeL[cls] = off;
}
static int cmp16(const void *a, const void *b) { return (int)(*(const u32 *)a >> 2) - (int)(*(const u32 *)b >> 2); }
static void insert(S *s, int c, int fam, int st) {
    if (fam >= s->lvl[c]) return;
    int n = s->cnt[c];
    if (n == 0) {
        s->cls[c] = 0;
        s->off[c] = grab(s, 0);
    } else if (n == capOf(s->cls[c]) || n == 2 * s->R) {
        if (n >= 2 * s->R) { /* bottom-k: keep the lowest families */
            u32 *p = s->pool + s->off[c];
            qsort(p, n, 4, cmp16);
            int T = p[s->R] >> 2, k = s->R;
            while (k > 0 && (int)(p[k - 1] >> 2) == T) k--;
            if (k == 0) {
                T++;
                k = s->R;
            }
            s->lvl[c] = T;
            s->cnt[c] = n = k;
            if (fam >= T) return;
        } else {
            u32 o = grab(s, s->cls[c] + 1);
            memcpy(s->pool + o, s->pool + s->off[c], 4 * n);
            drop(s, s->off[c], s->cls[c]);
            s->off[c] = o;
            s->cls[c]++;
        }
    }
    s->pool[s->off[c] + n] = (u32)fam << 2 | st;
    s->cnt[c] = n + 1;
}
/* a line outside the shared table is stored (with its own table entry) only where lines are scarce */
static void keep(S *s, int c, const Fam *q, int st) {
    int id = q - s->fam;
    if (id >= 0 && id < s->nfam) {
        insert(s, c, id, st);
        return;
    }
    if (s->cnt[c] >= 32 || s->lvl[c] != NOLVL || s->nfam >= 1 << 24) return;
    if (s->nfam == s->capFam) {
        s->capFam *= 2;
        s->fam = realloc(s->fam, sizeof(Fam) * s->capFam);
    }
    s->fam[s->nfam] = *q;
    insert(s, c, s->nfam++, st);
}

/* ---- construction ---- */
S *lines_new(const int *N, int nsh, const int *b0, const double *boxes, const u8 *shape, int m, const double *u,
             int R) {
    S *s = calloc(1, sizeof(S));
    s->m = m;
    s->R = R;
    s->nsh = nsh;
    for (int i = 0; i < 3; i++) {
        s->N[i] = N[i];
        s->P[i] = N[i] + 2;
    }
    s->st[0] = 1;
    s->st[2] = s->P[0];
    s->st[1] = s->P[0] * s->P[2];
    int np = s->np = s->P[0] * s->P[1] * s->P[2];
    s->occ = malloc(np);
    memset(s->occ, OUT, np);
    s->shown = calloc(np, 1);
    s->rep = malloc(4 * np);
    s->placed = malloc(4 * np);
    s->plain = calloc(np, 1);
    s->nd = calloc(np, 1);
    s->sky = calloc(np, 16);
    s->lit = malloc(4 * np);
    s->isLit = calloc(np, 1);
    s->pend = malloc(4 * np);
    s->isPend = calloc(np, 1);
    s->imm = 1 << 30;
    s->rng = 2463534242u;
    s->wqCap = 1024;
    s->wq = malloc(sizeof(Fam) * s->wqCap);
    for (int i = 0; i < 3; i++) {
        s->coordK[i] = malloc(4 * np);
    }
    s->off = calloc(np, 4);
    s->cnt = calloc(np, 2);
    s->lvl = malloc(4 * np);
    s->cls = calloc(np, 1);
    for (int i = 0; i < np; i++) s->lvl[i] = NOLVL;
    memset(s->freeL, 255, sizeof s->freeL);
    s->poolCap = 1 << 16;
    s->pool = malloc(4 * s->poolCap);
    for (int y = 0; y < N[1]; y++)
        for (int z = 0; z < N[2]; z++)
            for (int x = 0; x < N[0]; x++) {
                int i = x + 1 + (z + 1) * s->st[2] + (y + 1) * s->st[1];
                s->occ[i] = shape[x + N[0] * (z + N[2] * y)];
                s->coordK[0][i] = x;
                s->coordK[1][i] = y;
                s->coordK[2][i] = z;
            }
    s->b0 = malloc(4 * (nsh + 1));
    memcpy(s->b0, b0, 4 * (nsh + 1));
    int nb = b0[nsh];
    for (int a = 0; a < 3; a++) {
        int p = (a + 1) % 3, q = (a + 2) % 3;
        if (N[p] > N[q]) {
            int t = p;
            p = q;
            q = t;
        }
        s->au[a] = p;
        s->av[a] = q;
        for (int d = 0; d < 2; d++) {
            int o = a * 2 + d;
            s->K[o] = N[a];
            s->ds[o] = d ? s->st[a] : -s->st[a];
            s->su[o] = s->st[p];
            s->sv[o] = s->st[q];
            s->box[o] = malloc(sizeof(Box) * (nb + 1));
            for (int i = 0; i < nb; i++) {
                const double *b = boxes + 6 * i;
                Box *B = s->box[o] + i;
                double l = b[a], h = b[a + 3];
                if (!d) {
                    double t = 1 - h;
                    h = 1 - l;
                    l = t;
                }
                B->s0 = l;
                B->s1 = h;
                B->u0 = b[p] * ONE;
                B->u1 = b[p + 3] * ONE;
                B->v0 = b[q] * ONE;
                B->v1 = b[q + 3] * ONE;
            }
        }
        size_t w = N[a] * N[q];
        s->ne[a] = calloc(w, 8);
        s->full[a] = calloc(w, 8);
        s->part[a] = calloc(w, 8);
        s->want[a] = malloc(w * 8);
        memset(s->want[a], 255, w * 8);
        s->vis[a] = calloc(w, 8);
    }
    s->nfam = m;
    s->capFam = m + 4096;
    s->fam = malloc(sizeof(Fam) * s->capFam);
    for (int i = 0; i < m; i++) {
        Fam *q = s->fam + i;
        const double *x = u + 5 * i;
        q->o = (int)(x[4] * 6);
        if (q->o > 5) q->o = 5;
        q->a = ((i32)(x[0] * ONE)) * 2 - ONE;
        q->b = ((i32)(x[1] * ONE)) * 2 - ONE;
        if (!q->a) q->a = 2;
        if (!q->b) q->b = 2;
        q->f = (u16)(x[2] * ONE) | 1;
        q->g = (u16)(x[3] * ONE) | 1;
        while (tie(q, s->K[q->o])) q->a += q->a > 0 ? -2 : 2;
        q->ia = 1.f / q->a;
        q->ib = 1.f / q->b;
    }
    return s;
}
void lines_free(S *s) {
    free(s->occ);
    free(s->shown);
    free(s->pend);
    free(s->sky);
    free(s->plain);
    free(s->nd);
    free(s->lit);
    free(s->isLit);
    free(s->isPend);
    free(s->wq);
    free(s->rep);
    free(s->placed);
    free(s->off);
    free(s->cnt);
    free(s->lvl);
    free(s->cls);
    free(s->pool);
    free(s->b0);
    free(s->fam);
    free(s->tmp);
    for (int a = 0; a < 3; a++) {
        free(s->ne[a]);
        free(s->full[a]);
        free(s->part[a]);
        free(s->want[a]);
        free(s->vis[a]);
        free(s->coordK[a]);
    }
    for (int o = 0; o < 6; o++) free(s->box[o]);
    free(s);
}
static inline int cellAt(const S *s, int a, int k, int v, int u) {
    return (k + 1) * s->st[a] + (v + 1) * s->st[s->av[a]] + (u + 1) * s->st[s->au[a]];
}

/* ---- initial solve: whole family per pass with bitmaps, emitting the stopped lines ---- */
static void maps(S *s) {
    for (int a = 0; a < 3; a++) {
        int V = s->N[s->av[a]], U = s->N[s->au[a]];
        for (int k = 0; k < s->N[a]; k++)
            for (int v = 0; v < V; v++) {
                W n = 0, f = 0, p = 0;
                for (int u = 0; u < U; u++) {
                    int o = s->occ[cellAt(s, a, k, v, u)];
                    W b = 1ull << u;
                    if (o) n |= b;
                    if (o == 1) f |= b;
                    if (o > 1) p |= b;
                }
                s->ne[a][k * V + v] = n;
                s->full[a][k * V + v] = f;
                s->part[a][k * V + v] = p;
            }
    }
}
static void unwant(S *s, int c) {
    int x[3] = {s->coordK[0][c], s->coordK[1][c], s->coordK[2][c]};
    for (int a = 0; a < 3; a++) s->want[a][x[a] * s->N[s->av[a]] + x[s->av[a]]] &= ~(1ull << x[s->au[a]]);
}
static inline void emit(S *s, int c, int fam, int st) {
    s->emitted++;
    insert(s, c, fam, st);
    if (s->cnt[c] >= s->R) {
        if (s->lvl[c] > fam) s->lvl[c] = fam;
        unwant(s, c);
    }
}
static void sample(S *s, int c, const Fam *q);
static inline u32 packDir(const Fam *q) {
    return 1u << 31 | (u32)q->o << 28 | (u32)((q->a >> 4) + 4096) << 14 | (u32)((q->b >> 4) + 4096);
}
static void sweep(S *s, int fi, W **vis, int doEmit) {
    const Fam *q = s->fam + fi;
    int o = q->o, a = o >> 1, K = s->K[o], V = s->N[s->av[a]], U = s->N[s->au[a]];
    W m = U == 64 ? ~0ull : (1ull << U) - 1, top = m ^ (m >> 1), lit[64 + 192];
    for (int v = 0; v < V; v++) lit[v] = m;
    signed char memo[256];
    for (int sl = 0; sl < K; sl++) {
        int k = o & 1 ? sl : K - 1 - sl;
        W *fu = s->full[a] + k * V, *pa = s->part[a] + k * V, *wa = s->want[a] + k * V, *vi = vis[a] + k * V;
        Slab r;
        slab(q, sl, &r);
        for (int st = 0;; st++) {
            W P = 0, E = 0;
            for (int v = 0; v < V; v++) {
                W l = lit[v];
                vi[v] |= l;
                P |= l & pa[v];
                E |= l & fu[v] & wa[v];
            }
            if (E && doEmit)
                for (int v = 0; v < V; v++) {
                    W e = lit[v] & fu[v] & wa[v];
                    while (e) {
                        int u = __builtin_ctzll(e);
                        e &= e - 1;
                        emit(s, cellAt(s, a, k, v, u), fi, st);
                    }
                }
            for (int v = 0; v < V; v++) lit[v] &= ~fu[v];
            if (!doEmit && s->cand[a]) {
                W *cd = s->cand[a] + k * V;
                for (int v = 0; v < V; v++) {
                    W e = lit[v] & cd[v];
                    while (e) {
                        int u = __builtin_ctzll(e);
                        e &= e - 1;
                        sample(s, cellAt(s, a, k, v, u), q);
                    }
                }
            }
            if (P) {
                memset(memo, -1, s->nsh);
                for (int v = 0; v < V; v++) {
                    W e = lit[v] & pa[v];
                    while (e) {
                        int u = __builtin_ctzll(e);
                        e &= e - 1;
                        int c = cellAt(s, a, k, v, u), sh = s->occ[c];
                        if (memo[sh] < 0) memo[sh] = hit(s, q, &r, st, sh);
                        if (memo[sh]) {
                            lit[v] &= ~(1ull << u);
                            if (doEmit && (wa[v] >> u & 1)) emit(s, c, fi, st);
                        }
                    }
                }
            }
            if (st == r.n) break;
            int u = st == 0 ? r.uf : !r.uf;
            if (u) {
                if (r.du > 0)
                    for (int v = 0; v < V; v++) lit[v] = (lit[v] << 1 | 1) & m;
                else
                    for (int v = 0; v < V; v++) lit[v] = lit[v] >> 1 | top;
            } else if (r.dv > 0) {
                memmove(lit + 1, lit, 8 * (V - 1));
                lit[0] = m;
            } else {
                memmove(lit, lit + 1, 8 * (V - 1));
                lit[V - 1] = m;
            }
        }
    }
}
static void each(S *s, W **vis, void (*f)(S *, int, void *), void *x) {
    for (int a = 0; a < 3; a++) {
        int V = s->N[s->av[a]];
        for (int k = 0; k < s->N[a]; k++)
            for (int v = 0; v < V; v++) {
                W l = vis[a][k * V + v];
                while (l) {
                    int u = __builtin_ctzll(l);
                    l &= l - 1;
                    f(s, cellAt(s, a, k, v, u), x);
                }
            }
    }
}
static void setShown(S *s, int c, void *x) { s->shown[c] = 1; }
static int raw(const S *s, int c) { return s->coordK[0][c] + s->N[0] * (s->coordK[2][c] + s->N[2] * s->coordK[1][c]); }
static void flood(S *s);
void lines_init(S *s, u8 *out) {
    maps(s);
    for (int i = 0; i < s->m; i++) sweep(s, i, s->vis, 1);
    each(s, s->vis, setShown, 0);
    flood(s);
    for (int i = 0; i < s->np; i++)
        if (s->shown[i]) out[raw(s, i)] = 1;
}
static void clearCand(S *s, int c) {
    int x[3] = {s->coordK[0][c], s->coordK[1][c], s->coordK[2][c]};
    for (int a = 0; a < 3; a++) s->cand[a][x[a] * s->N[s->av[a]] + x[s->av[a]]] &= ~(1ull << x[s->au[a]]);
}
static void sample(S *s, int c, const Fam *q) {
    u32 *k = s->sky + 4 * c;
    for (int i = 0; i < 4; i++)
        if (!k[i]) {
            k[i] = packDir(q);
            if (i == 3) clearCand(s, c);
            return;
        }
}
/* ---- the update ---- */
static inline u32 rnd(S *s) {
    u32 x = s->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return s->rng = x;
}
/* walks from c back to the outside; -1 if free, else the blocking cell, its stage in *pst */
static int back(S *s, const Fam *q, int c, int st, int *pst, i64 *steps) {
    int o = q->o, sl = slabOf(s, o, c);
    Slab r;
    slab(q, sl, &r);
    int ds = s->ds[o], su = s->su[o], sv = s->sv[o];
    for (;;) {
        if (st > 0) {
            int u = st == 1 ? r.uf : !r.uf;
            c -= u ? r.du * su : r.dv * sv;
            st--;
        } else {
            c -= ds;
            if (--sl < 0) return -1;
            slab(q, sl, &r);
            st = r.n;
        }
        int sh = s->occ[c];
        (*steps)++;
        if (sh == 0) continue;
        if (sh == OUT) return -1;
        if (sh == 1 || hit(s, q, &r, st, sh)) {
            *pst = st;
            return c;
        }
    }
}
/* plain: empty, shown and without a dark neighbour, so a passing line has nothing to do there; nd counts dark
 * neighbours */
static inline void replain(S *s, int c) { s->plain[c] = !s->occ[c] && s->shown[c] && !s->nd[c]; }
static inline int dark(const S *s, int e) { return s->occ[e] != OUT && !s->shown[e]; }
static void relight(S *s, int c, int d) {
    for (int f = 0; f < 6; f++) {
        int e = c + (f & 1 ? s->st[f >> 1] : -s->st[f >> 1]);
        s->nd[e] += d;
        replain(s, e);
    }
    replain(s, c);
}
static void reveal(S *s, int c, const Fam *q, int st) {
    s->shown[c] = 1;
    relight(s, c, -1);
    if (s->nrep == s->wqCap) {
        s->wqCap *= 2;
        s->wq = realloc(s->wq, sizeof(Fam) * s->wqCap);
    }
    s->wq[s->nrep] = *q;
    s->wq[s->nrep].pad[0] = st;
    s->rep[s->nrep++] = c;
}
/* Moves a line on from the non-blocking cell c until it is stopped again. A cell is revealed only after the line has
 * been walked back to the outside in the current state (ok = already done). Exact branch-free DDA: crossing times are
 * integers in units of 1/|ab| slab; ties were excluded at construction. */
static void move(S *s, int c, const Fam *q0, int st, int ok) {
    Fam Q = *q0;
    const Fam *q = &Q;
    int o = q->o, sl = slabOf(s, o, c);
    Slab r;
    slab(q, sl, &r);
    int id = q0 - s->fam;
    s->moved++;
    if (id < 0 || id >= s->nfam) id = -1;
    const i64 A = q->a > 0 ? q->a : -(i64)q->a, B = q->b > 0 ? q->b : -(i64)q->b, Du = B * ONE, Dv = A * ONE,
              Ds = A * B;
    i64 Tu = (q->a > 0 ? ONE - r.fu : r.fu) * B, Tv = (q->b > 0 ? ONE - r.fv : r.fv) * A, Ts = Ds;
    if (st == 2 || (st == 1 && r.uf)) Tu += Du;
    if (st == 2 || (st == 1 && !r.uf)) Tv += Dv;
    const int cs = s->ds[o], cu = r.du * s->su[o], cv = r.dv * s->sv[o];
    const u8 *plain = s->plain;
    i64 steps = 0;
    u32 dir = packDir(q);
    int nth = dir * 2654435761u >> 30;
    for (;;) {
        steps++;
        if (!plain[c]) {
            int sh = s->occ[c], pst, p;
            if (sh == OUT) break;
            if (!s->shown[c]) {
                if (!ok) {
                    s->verifies++;
                    p = back(s, q, c, st, &pst, &s->vsteps);
                    if (p >= 0) {
                        if (id >= 0)
                            insert(s, p, id, pst);
                        else
                            keep(s, p, q, pst);
                        break;
                    }
                    ok = 1;
                }
                reveal(s, c, q, st);
            }
            if (sh) {
                if (sh > 1) slab(q, sl, &r);
                if (sh == 1 || hit(s, q, &r, st, sh)) {
                    if (id >= 0)
                        insert(s, c, id, st);
                    else
                        keep(s, c, q, st);
                    break;
                }
            }
            s->sky[4 * c + nth] = dir;
            if (!s->sky[4 * c]) s->sky[4 * c] = dir;
            if (!s->isLit[c]) {
                s->isLit[c] = 1;
                s->lit[s->nlit++] = c;
            }
        }
        int u = Tu < Tv & Tu < Ts, v = Tv < Tu & Tv < Ts, w = !(u | v);
        c += (cu & -u) + (cv & -v) + (cs & -w);
        Tu += Du & -(i64)u;
        Tv += Dv & -(i64)v;
        Ts += Ds & -(i64)w;
        sl += w;
        st = (st + 1) & -(u | v);
    }
    s->steps += steps;
}
/* one random line that enters the hidden cell e through its face f (axis*2 + (e on the + side)), direction near that of
 * base */
static int probe(S *s, int e, const Fam *base, int f) {
    static const int SC[4] = {600, 2500, 8000, 24000};
    int w = SC[rnd(s) & 3];
    Fam q;
    q.o = base->o;
    s->probes++;
    i32 a = base->a + (((i32)(rnd(s) >> 15) - ONE) * (i64)w >> 16) * 2,
        b = base->b + (((i32)(rnd(s) >> 15) - ONE) * (i64)w >> 16) * 2;
    int ax = f >> 1, up = f & 1, om = q.o >> 1;
    if (ax == om && up != (q.o & 1)) return 0;
    if (ax == s->au[om] && (a > 0) != up)
        a = up ? (base->a > 0 ? base->a : 2 + 2 * (rnd(s) % (w / 2)))
               : (base->a < 0 ? base->a : -2 - 2 * (i32)(rnd(s) % (w / 2)));
    if (ax == s->av[om] && (b > 0) != up)
        b = up ? (base->b > 0 ? base->b : 2 + 2 * (rnd(s) % (w / 2)))
               : (base->b < 0 ? base->b : -2 - 2 * (i32)(rnd(s) % (w / 2)));
    if (a > ONE || a < -ONE) a = base->a;
    if (b > ONE || b < -ONE) b = base->b;
    if (!a) a = 2;
    if (!b) b = 2;
    q.a = a;
    q.b = b;
    u32 z = rnd(s);
    i32 tau = ax == om ? 0 : rnd(s) >> 16, pu = z & 65535, pv = z >> 16;
    if (ax == s->au[om]) pu = a > 0 ? 0 : ONE - 1;
    if (ax == s->av[om]) pv = b > 0 ? 0 : ONE - 1;
    i32 u0 = (pu - (i32)((i64)a * tau >> 16)) | 1, v0 = (pv - (i32)((i64)b * tau >> 16)) | 1;
    int sl = slabOf(s, q.o, e);
    int cu = u0 < 0 || u0 >= ONE, cv = v0 < 0 || v0 >= ONE, st = cu + cv;
    q.f = u0 - a * sl;
    q.g = v0 - b * sl;
    q.ia = 1.f / a;
    q.ib = 1.f / b;
    Slab r;
    slab(&q, sl, &r);
    if (st > r.n || (st == 1 && r.uf != cu)) return 0;
    int pst;
    if (back(s, &q, e, st, &pst, &s->psteps) >= 0 || tie(&q, s->K[q.o])) return 0;
    s->phits++;
    move(s, e, &q, st, 1);
    return 1;
}
/* A dark cell can only have become visible through a see-through neighbour g that got new light. Each such pair gets k
 * probes through the shared face, with directions near those of lines that passed g. */
static void spread(S *s, int k) {
    for (int i = 0; i < s->nlit; i++) {
        int g = s->lit[i];
        s->isLit[g] = 0;
        if (!k || s->occ[g] == 1) continue;
        for (int f = 0; f < 6; f++) {
            int e = g + (f & 1 ? s->st[f >> 1] : -s->st[f >> 1]);
            if (!dark(s, e)) continue;
            for (int j = 0; j < k && dark(s, e); j++) {
                u32 z = rnd(s), d = 0;
                Fam b;
                int pick = z >> 5 & 15;
                if (pick < UNI) {
                    b.o = (z >> 9) % 6;
                    b.a = ((i32)(rnd(s) >> 15) - ONE) & ~1;
                    b.b = ((i32)(rnd(s) >> 15) - ONE) & ~1;
                } else {
                    if (pick < UNI + 2) {
                        int nb = (z >> 9) % 6, h = g + (nb & 1 ? s->st[nb >> 1] : -s->st[nb >> 1]);
                        d = s->sky[4 * h + (z >> 20 & 3)];
                    }
                    if (!d) d = s->sky[4 * g + (z >> 20 & 3)];
                    if (!d) d = s->sky[4 * g];
                    if (!d) d = 1u << 31 | (z % 6) << 28 | (z >> 3 & 8191) << 14 | (z >> 16 & 8191);
                    b.o = d >> 28 & 7;
                    b.a = ((i32)(d >> 14 & 16383) - 4096) * 16;
                    b.b = ((i32)(d & 16383) - 4096) * 16;
                }
                probe(s, e, &b, f);
            }
        }
    }
    s->nlit = 0;
}
static inline void light(S *s, int c) {
    if (!s->isLit[c]) {
        s->isLit[c] = 1;
        s->lit[s->nlit++] = c;
    }
}
static u32 *copyLines(S *s, int c) {
    int k = s->cnt[c];
    if (k > s->tmpCap) {
        s->tmpCap = 2 * k;
        s->tmp = realloc(s->tmp, 4 * s->tmpCap);
    }
    memcpy(s->tmp, s->pool + s->off[c], 4 * k);
    return s->tmp;
}
static void flood(S *s) {
    s->nrep = 0;
    for (int c = 0; c < s->np; c++)
        if (dark(s, c))
            for (int f = 0; f < 6; f++) s->nd[c + (f & 1 ? s->st[f >> 1] : -s->st[f >> 1])]++;
    for (int c = 0; c < s->np; c++) replain(s, c);
    if (!s->k1) return;
    for (int a = 0; a < 3; a++) s->cand[a] = calloc(s->N[a] * s->N[s->av[a]], 8);
    for (int c = 0; c < s->np; c++)
        if (s->occ[c] != 1 && s->occ[c] != OUT) {
            int h = 0;
            for (int f = 0; f < 6; f++) h |= dark(s, c + (f & 1 ? s->st[f >> 1] : -s->st[f >> 1]));
            if (!h || !s->shown[c]) continue;
            light(s, c);
            int x[3] = {s->coordK[0][c], s->coordK[1][c], s->coordK[2][c]};
            for (int a = 0; a < 3; a++) s->cand[a][x[a] * s->N[s->av[a]] + x[s->av[a]]] |= 1ull << x[s->au[a]];
        }
    for (int i = 0; i < s->m && i < 4096; i++) sweep(s, i, s->vis, 0);
    for (int a = 0; a < 3; a++) {
        free(s->cand[a]);
        s->cand[a] = 0;
    }
    spread(s, s->k1);
    s->nrep = 0;
}
/* releases the lines watching c; if there are more than imm, an evenly spread subset goes now and the rest waits for
 * lines_flush */
static void wake(S *s, int c, int imm) {
    int k = s->cnt[c];
    if (!k) return;
    copyLines(s, c);
    u32 *p = s->pool + s->off[c];
    int g = 0, rest = 0;
    if (k <= imm)
        g = k;
    else {
        int e = 0;
        for (int j = 0; j < k; j++) {
            u32 l = p[j];
            e += imm;
            if (e >= k) {
                e -= k;
                s->tmp[g++] = l;
            } else
                p[rest++] = l;
        }
    }
    s->cnt[c] = rest;
    s->lvl[c] = NOLVL;
    if (!rest)
        drop(s, s->off[c], s->cls[c]);
    else if (!s->isPend[c]) {
        s->isPend[c] = 1;
        s->pend[s->npend++] = c;
    }
    for (int j = 0; j < g; j++) move(s, c, s->fam + (s->tmp[j] >> 2), s->tmp[j] & 3, 0);
}
void lines_cfg(S *s, int imm, int k1) {
    s->imm = imm;
    s->k1 = k1;
}
static int report(S *s, i64 *out) {
    int k = 0;
    for (int i = 0; i < s->nrep; i++)
        if (s->shown[s->rep[i]]) {
            s->wq[k] = s->wq[i];
            out[k++] = raw(s, s->rep[i]);
        }
    return k;
}
int lines_flush(S *s, i64 *out) {
    s->nrep = 0;
    int n = s->npend;
    s->npend = 0;
    for (int i = 0; i < n; i++) s->isPend[s->pend[i]] = 0;
    for (int i = 0; i < n; i++) wake(s, s->pend[i], 1 << 30);
    spread(s, s->k1);
    return report(s, out);
}
static void reopen(S *s, int c) { /* a placed cell that is still hidden: try every shared family through it */
    for (int i = 0; i < s->m && !s->shown[c]; i++) {
        Slab r;
        const Fam *q = s->fam + i;
        slab(q, slabOf(s, q->o, c), &r);
        for (int st = 0; st <= r.n && !s->shown[c]; st++) {
            int pst;
            if (back(s, q, c, st, &pst, &s->psteps) < 0) move(s, c, q, st, 1);
        }
    }
}
int lines_step(S *s, int n, const i64 *cells, const u8 *shape, i64 *out) {
    s->nrep = 0;
    int *cs = malloc(4 * (n + 1));
    for (int i = 0; i < n; i++)
        if (shape[i]) s->everPlaced = 1;
    for (int i = 0; i < n; i++) {
        i64 w = cells[i];
        int x = w % s->N[0], z = w / s->N[0] % s->N[2], y = w / s->N[0] / s->N[2];
        int c = cs[i] = x + 1 + (z + 1) * s->st[2] + (y + 1) * s->st[1];
        int was = s->shown[c];
        s->occ[c] = shape[i];
        memset(s->sky + 4 * c, 0, 16);
        if (was && !s->everPlaced) {
            Fam z = {0};
            z.o = 255;
            s->shown[c] = 0;
            relight(s, c, 1);
            reveal(s, c, &z, 0);
            light(s, c);
            continue;
        } /* removals never take visibility away */
        if (was) {
            s->shown[c] = 0;
            relight(s, c, 1);
        }
        if (shape[i]) {
            int k = 0;
            while (k < s->nplaced && s->placed[k] != c) k++;
            if (k == s->nplaced) s->placed[s->nplaced++] = c;
        }
    }
    for (int i = 0; i < n; i++) wake(s, cs[i], s->imm);
    for (int i = 0; i < n; i++) {
        int c = cs[i];
        if (dark(s, c))
            for (int d = 0; d < 6; d++) {
                int g = c + (d & 1 ? s->st[d >> 1] : -s->st[d >> 1]);
                if (s->occ[g] != 1 && s->occ[g] != OUT && s->shown[g]) light(s, g);
            }
    }
    free(cs);
    int w = 0;
    for (int i = 0; i < s->nplaced; i++) {
        int c = s->placed[i];
        if (!s->occ[c] || s->shown[c]) continue;
        if (n) reopen(s, c);
        if (!s->shown[c]) s->placed[w++] = c;
    }
    s->nplaced = w;
    spread(s, s->k1);
    return report(s, out);
}
void lines_stats(S *s, i64 *o) {
    o[0] = s->moved;
    o[1] = s->steps;
    o[2] = s->verifies;
    o[3] = s->vsteps;
    o[4] = s->emitted;
    o[5] = s->probes;
    o[6] = s->psteps;
    o[7] = s->phits;
    i64 live = 0;
    for (int i = 0; i < s->np; i++) live += s->cnt[i];
    o[8] = live;
    o[9] = s->nfam - s->m;
    i64 mp = 0;
    for (int a = 0; a < 3; a++) mp += 40 * s->N[a] * s->N[s->av[a]];
    o[10] = 4 * (i64)s->poolN + (i64)s->np * (1 + 1 + 12 + 4 + 2 + 4 + 1 + 4 + 4 + 1 + 4 + 23) +
            (i64)sizeof(Fam) * (s->capFam + s->wqCap) + mp + (i64)sizeof(Box) * 6 * s->b0[s->nsh] + 4 * (i64)s->tmpCap;
}
