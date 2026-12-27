/* Beams: a conservative flood per sign quadrant discards what no line can reach; the rest is decided by branch and
   bound over 4D boxes of lines (position x slope), each either proved blocked, split, or closed by a free line. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#define WMASK 0xffaa
#define RMASK 0xffa8
#define AREA_CAP 9
#define EDGE_CAP 4
typedef uint64_t W;
typedef float F4 __attribute__((vector_size(16)));
typedef int32_t I4 __attribute__((vector_size(16)));
static inline I4 floor4(F4 f) {
#ifdef __ARM_NEON
    return (I4)vcvtmq_s32_f32((float32x4_t)f);
#else
    I4 q = __builtin_convertvector(f, I4);
    return q + (I4)(__builtin_convertvector(q, F4) > f);
#endif
}
typedef struct {
    float u0, u1, v0, v1, su0, su1, sv0, sv1;
} Node;
typedef struct {
    int a, sg;
    float pu, pv, su, sv;
} Line;
typedef struct {
    int N[3], n, st[3];
    int au[3], av[3], K[3], U[3], V[3];
    int nshapes;
    int *boff;
    float *box;
    uint8_t *cov;
    uint8_t *shape, *shown, *inR, *isCand;
    W *lo[3], *hi[3], *P[3], *R[3], *S[3], *H[3];
    uint32_t *quad;
    W *LP[24], *TP[24], *RQ[24], *LI[24];
    int16_t *span[24];
    int qlo[24][3], qhi[24][3];
    int *cl;
    int ncl;
    int rlo[3], rhi[3], restrictR;
    Node *q[2];
    int qcap;
    uint64_t rng;
    Line hints[8];
    int nh, hp;
    int *acc, nacc;
    uint8_t *inAcc;
    double *wit;
    int *order;
    int32_t *out;
    int nout;
    uint64_t cNodes, cRays, cPlanes, cCand, cPos, cHint, cRaySteps, cLeaf, cTouchCull, cBlocked;
} Ctx;
static int covers(const float *b, int nb, int a, int side) {
    int u = (a + 1) % 3, v = (a + 2) % 3;
    float g[4 * 64][4];
    int m = 1;
    g[0][0] = 0;
    g[0][1] = 1;
    g[0][2] = 0;
    g[0][3] = 1;
    for (int i = 0; i < nb; i++) {
        const float *q = b + 6 * i;
        if (side ? q[a + 3] < 1 : q[a] > 0) continue;
        int k = 0;
        float h[4 * 64][4];
        for (int j = 0; j < m; j++) {
            float *r = g[j];
            float x0 = fmaxf(r[0], q[u]), x1 = fminf(r[1], q[u + 3]), y0 = fmaxf(r[2], q[v]),
                  y1 = fminf(r[3], q[v + 3]);
            if (x0 >= x1 || y0 >= y1) {
                memcpy(h[k++], r, 16);
                continue;
            }
            float t[4][4] = {{r[0], x0, r[2], r[3]}, {x1, r[1], r[2], r[3]}, {x0, x1, r[2], y0}, {x0, x1, y1, r[3]}};
            for (int e = 0; e < 4; e++)
                if (t[e][0] < t[e][1] && t[e][2] < t[e][3]) memcpy(h[k++], t[e], 16);
        }
        m = k;
        memcpy(g, h, sizeof(float) * 4 * m);
        if (!m) return 1;
        if (m > 60) return 0;
    }
    return m == 0;
}
static void setbit(W *w, int i, int on, int b) {
    if (on)
        w[i] |= 1ull << b;
    else
        w[i] &= ~(1ull << b);
}
static void place(Ctx *C, int c, int s, int target) {
    C->shape[c] = s;
    int p[3];
    p[1] = c / C->st[1];
    int r = c % C->st[1];
    p[2] = r / C->N[0];
    p[0] = r % C->N[0];
    for (int a = 0; a < 3; a++) {
        int k = p[a], u = p[C->au[a]], v = p[C->av[a]], V = C->V[a];
        int l = C->cov[s] >> (2 * a) & 1, h = C->cov[s] >> (2 * a + 1) & 1;
        setbit(C->S[a], k * V + v, s != 1, u);
        setbit(C->H[a], k * V + v, target, u);
        setbit(C->lo[a], k * V + v, l, u);
        setbit(C->hi[a], k * V + v, h, u);
        C->P[a][k * V + v] = C->lo[a][k * V + v] | (k ? C->hi[a][(k - 1) * V + v] : 0);
        C->P[a][(k + 1) * V + v] = C->hi[a][k * V + v] | (k + 1 < C->K[a] ? C->lo[a][(k + 1) * V + v] : 0);
    }
}
void *beams_new(int X, int Y, int Z, int nshapes, const int *boff, const float *box, const uint8_t *shape,
                uint64_t seed) {
    Ctx *C = calloc(1, sizeof *C);
    C->N[0] = X;
    C->N[1] = Y;
    C->N[2] = Z;
    C->n = X * Y * Z;
    C->st[0] = 1;
    C->st[2] = X;
    C->st[1] = X * Z;
    C->rng = seed * 2654435761u + 88172645463325252ull;
    C->nshapes = nshapes;
    C->boff = malloc(4 * (nshapes + 1));
    memcpy(C->boff, boff, 4 * (nshapes + 1));
    C->box = malloc(24 * boff[nshapes] + 4);
    memcpy(C->box, box, 24 * boff[nshapes]);
    C->cov = calloc(nshapes, 1);
    for (int s = 1; s < nshapes; s++)
        for (int a = 0; a < 3; a++)
            for (int e = 0; e < 2; e++)
                if (covers(box + 6 * boff[s], boff[s + 1] - boff[s], a, e)) C->cov[s] |= 1 << (2 * a + e);
    C->shape = calloc(C->n, 1);
    C->shown = calloc(C->n, 1);
    C->inR = calloc(C->n, 1);
    C->isCand = calloc(C->n, 1);
    C->order = malloc(4 * C->n);
    C->out = malloc(4 * C->n);
    for (int a = 0; a < 3; a++) {
        int u = (a + 1) % 3, v = (a + 2) % 3;
        if (C->N[u] > C->N[v]) {
            int t = u;
            u = v;
            v = t;
        }
        C->au[a] = u;
        C->av[a] = v;
        C->K[a] = C->N[a];
        C->U[a] = C->N[u];
        C->V[a] = C->N[v];
        int m = (C->K[a] + 1) * C->V[a];
        C->lo[a] = calloc(m, 8);
        C->hi[a] = calloc(m, 8);
        C->P[a] = calloc(m, 8);
        C->R[a] = calloc(m, 8);
        C->S[a] = calloc(m, 8);
        C->H[a] = calloc(m, 8);
    }
    for (int q = 0; q < 24; q++) {
        int a = q >> 3, m = (C->K[a] + 1) * C->V[a];
        C->LP[q] = calloc(m, 8);
        C->TP[q] = calloc(m, 8);
        C->RQ[q] = calloc(m, 8);
        C->LI[q] = calloc(m, 8);
        C->span[q] = calloc(C->K[a], 4);
        for (int k = 0; k < C->K[a]; k++) C->span[q][2 * k] = 1;
    }
    C->acc = malloc(4 * C->n);
    C->inAcc = calloc(C->n, 1);
    C->quad = calloc(C->n, 4);
    C->cl = malloc(4 * C->n);
    for (int c = 0; c < C->n; c++) place(C, c, shape[c], 1);
    C->qcap = 1 << 15;
    C->q[0] = malloc(sizeof(Node) * C->qcap);
    C->q[1] = malloc(sizeof(Node) * C->qcap);
    return C;
}
static void show(Ctx *C, int i) {
    int r = i % C->st[1], p[3] = {r % C->N[0], i / C->st[1], r / C->N[0]};
    C->shown[i] = 1;
    C->out[C->nout++] = i;
    for (int a = 0; a < 3; a++) C->H[a][p[a] * C->V[a] + p[C->av[a]]] &= ~(1ull << p[C->au[a]]);
}
/* Conservative flood of one sign quadrant q=(axis a, outward sign sg, slope signs x,y), light moving inwards slab by
   slab. lit = cells some line of the quadrant may enter, T = same having crossed a changed cell. A line crosses at most
   one u and one v border per slab, so {stay, u, v, uv, vu} covers it. Only supersets are ever stored, so a clear bit is
   a proof. Incremental: rows outside T's reach keep their stored lit bits. bit q of quad[c] is set when T enters hidden
   c. */
#define SU(w, in) (x ? ((w) >> 1) | ((in) ? top : 0) : (((w) << 1) | ((in) ? 1 : 0)) & full)
static void flood(Ctx *C, int q, int all) {
    int a = q >> 3, sg = q >> 2 & 1 ? 1 : -1, x = q & 1, y = q >> 1 & 1, aU = C->au[a], aV = C->av[a], V = C->V[a],
        K = C->K[a], U = C->U[a], o = y ? 1 : -1;
    W full = U == 64 ? ~0ull : (1ull << U) - 1, top = 1ull << (U - 1);
    uint32_t qb = 1u << q;
    int su = C->st[aU], sv = C->st[aV];
    int *ql = C->qlo[q], *qh = C->qhi[q];
    for (int i = 0; i < 3; i++) {
        ql[i] = 1 << 20;
        qh[i] = -1;
    }
    int16_t *span = C->span[q];
    for (int k = 0; k < K; k++) {
        int l = span[2 * k], h = span[2 * k + 1];
        if (l <= h) {
            memset(C->TP[q] + (sg > 0 ? k + 1 : k) * V + l, 0, 8 * (h - l + 1));
            memset(C->RQ[q] + k * V + l, 0, 8 * (h - l + 1));
        }
        span[2 * k] = 1;
        span[2 * k + 1] = 0;
    }
    W Tb[V + 4], Lb[V + 4], Ab[V + 4], Cb[V + 4];
    W *T = Tb + 2, *L = Lb + 2, *A = Ab + 2, *TA = Cb + 2;
    memset(Tb, 0, sizeof Tb);
    int ta = V, tb = -1;
    int k = all ? (sg > 0 ? K - 1 : 0) : (sg > 0 ? C->rhi[a] : C->rlo[a]);
    if (all)
        for (int v = 0; v < V; v++) C->LI[q][(sg > 0 ? K : 0) * V + v] = full;
    for (; k >= 0 && k < K; k -= sg) {
        int in = all || (k >= C->rlo[a] && k <= C->rhi[a]), pin = sg > 0 ? k + 1 : k, pout = sg > 0 ? k : k + 1;
        int r0 = ta, r1 = tb;
        if (all) {
            r0 = 0;
            r1 = V - 1;
        } else if (in) {
            if (C->rlo[aV] < r0) r0 = C->rlo[aV];
            if (C->rhi[aV] > r1) r1 = C->rhi[aV];
        }
        if (r0 > r1) {
            if (sg > 0 ? k < C->rlo[a] : k > C->rhi[a]) break;
            continue;
        }
        int o0 = r0 ? r0 - 1 : 0, o1 = r1 < V - 1 ? r1 + 1 : r1, i0 = o0 ? o0 - 1 : 0, i1 = o1 < V - 1 ? o1 + 1 : o1;
        W ra = all ? ~0ull : 0;
        const W *S = C->S[a] + k * V, *R = C->R[a] + k * V, *H = C->H[a] + k * V,
                *E = (sg > 0 ? C->hi[a] : C->lo[a]) + k * V, *X = (sg > 0 ? C->lo[a] : C->hi[a]) + k * V;
        W *LI = C->LI[q] + pin * V, *LO = C->LI[q] + pout * V, *LP = C->LP[q] + pin * V, *TP = C->TP[q] + pin * V,
          *RQ = C->RQ[q] + k * V, orR = 0, TI[V];
        span[2 * k] = o0;
        span[2 * k + 1] = o1;
        for (int v = i0; v <= i1; v++) {
            W r = R[v] | ra, li = LI[v], t = (v >= ta && v <= tb ? T[v] : 0) | (li & r);
            TI[v] = t;
            W l = li & ~E[v];
            t &= ~E[v];
            LP[v] = l;
            TP[v] = t;
            l &= S[v];
            t &= S[v];
            L[v] = l;
            T[v] = t;
            W z = SU(l, 1);
            A[v] = z & S[v];
            TA[v] = (SU(t, 0) | (z & r)) & S[v];
            if (v < o0 || v > o1) TP[v] = 0;
            if (v >= o0 && v <= o1) {
                W h = (SU(t, 0) | (z & r) | TI[v]) & H[v];
                TI[v] = h;
            }
        }
        int na = V, nb = -1;
        W nT[V];
        for (int v = o0; v <= o1; v++) {
            int w = v + o;
            W r = R[v] | ra;
            int inb = (unsigned)w < (unsigned)V;
            W b = inb ? L[w] : full, t1 = (inb ? T[w] : 0) | (b & r), ia = inb ? A[w] : full, ita = inb ? TA[w] : 0;
            W c = SU(b & S[v], 1) | ia, tc = SU(t1 & S[v], 0) | ita | (c & r);
            W l = L[v] | A[v] | ((b | c) & S[v]), t = T[v] | TA[v] | ((t1 | tc) & S[v]);
            if (!all) {
                W z = l & R[v];
                RQ[v] = z;
                if (z) {
                    orR |= z;
                    if (v < ql[aV]) ql[aV] = v;
                    if (v > qh[aV]) qh[aV] = v;
                }
            }
            W m = TI[v] | ((t1 | tc) & H[v]);
            while (m) {
                int u = __builtin_ctzll(m);
                m &= m - 1;
                int i = k * C->st[a] + u * su + v * sv;
                if (!C->quad[i]) C->cl[C->ncl++] = i;
                C->quad[i] |= qb;
            }
            LO[v] = l & ~X[v];
            t &= ~X[v];
            nT[v] = t;
            if (t) {
                if (v < na) na = v;
                nb = v;
            }
        }
        ta = na;
        tb = nb;
        for (int v = ta; v <= tb; v++) T[v] = nT[v];
        if (orR) {
            int lo = __builtin_ctzll(orR), hi = 63 - __builtin_clzll(orR);
            if (lo < ql[aU]) ql[aU] = lo;
            if (hi > qh[aU]) qh[aU] = hi;
            if (k < ql[a]) ql[a] = k;
            if (k > qh[a]) qh[a] = k;
        }
    }
}
static void floodAll(Ctx *C, int all) {
    C->ncl = 0;
    for (int q = 0; q < 24; q++) flood(C, q, all);
}
static inline int hitShape(const Ctx *C, int s, int a, int u, int v, int sg, float cu, float cv, float dk,
                           const Line *l, float iu, float iv) {
    for (int i = C->boff[s]; i < C->boff[s + 1]; i++) {
        const float *b = C->box + 6 * i;
        float t0 = sg > 0 ? b[a] : 1 - b[a + 3], t1 = sg > 0 ? b[a + 3] : 1 - b[a];
        t0 += dk;
        t1 += dk;
        float a0 = (cu + b[u] - l->pu) * iu, a1 = (cu + b[u + 3] - l->pu) * iu;
        if (a0 > a1) {
            float t = a0;
            a0 = a1;
            a1 = t;
        }
        float b0 = (cv + b[v] - l->pv) * iv, b1 = (cv + b[v + 3] - l->pv) * iv;
        if (b0 > b1) {
            float t = b0;
            b0 = b1;
            b1 = t;
        }
        float lo = fmaxf(t0, fmaxf(a0, b0)), hi = fminf(t1, fminf(a1, b1));
        if (lo <= hi + 1e-5f) return 1;
    }
    return 0;
}
/* line: u(d)=pu+su*d, v(d)=pv+sv*d, d=0 at the exit face of c's slab. slab j spans d in [j-1,j]. */
static int castRay(Ctx *C, int c, const int *p, const Line *l) {
    int a = l->a, sg = l->sg, u = C->au[a], v = C->av[a], U = C->U[a], V = C->V[a];
    C->cRays++;
    float su = l->su, sv = l->sv, iu = 1 / su, iv = 1 / sv;
    int k = p[a], steps = sg > 0 ? C->K[a] - k : k + 1;
    int started = 0;
    int cu = (int)floorf(l->pu - su), cv = (int)floorf(l->pv - sv);
    int du = su > 0 ? 1 : -1, dv = sv > 0 ? 1 : -1;
    int stA = C->st[a] * sg, stU = C->st[u], stV = C->st[v];
    int base = k * C->st[a];
    for (int j = 0; j < steps; j++, base += stA) {
        int nu = (int)floorf(l->pu + su * j), nv = (int)floorf(l->pv + sv * j);
        int x = nu != cu, y = nv != cv;
        int firstU = 1;
        if (x && y) {
            float tu = ((du > 0 ? nu : cu) - l->pu) * iu, tv = ((dv > 0 ? nv : cv) - l->pv) * iv;
            firstU = tu <= tv;
        }
        for (int e = x + y;; e--) {
            if (started) {
                if ((unsigned)cu >= (unsigned)U || (unsigned)cv >= (unsigned)V) {
                    if ((cu < 0 && du < 0) || (cu >= U && du > 0) || (cv < 0 && dv < 0) || (cv >= V && dv > 0))
                        return 1;
                    return 0;
                }
                int i = base + cu * stU + cv * stV;
                C->cRaySteps++;
                int s = C->shape[i];
                if (s) {
                    if (s == 1) return 0;
                    if (hitShape(C, s, a, u, v, sg, cu, cv, j - 1, l, iu, iv)) return 0;
                }
            } else if (j == 0 && cu == p[u] && cv == p[v])
                started = 1;
            if (!e) break;
            if (x && (firstU || !y)) {
                cu += du;
                x = 0;
            } else {
                cv += dv;
                y = 0;
                firstU = 1;
            }
        }
        if (!started) return 0;
    }
    return started;
}
/* double precision re-cast with every tie and near miss rejected; on success marks all cells the line leaves unblocked
 */
#define TOL 1e-5
typedef struct {
    int cell;
    double t0, t1;
} Seg;
static int certify(Ctx *C, int c, const int *p, const Line *l) {
    int a = l->a, sg = l->sg, u = C->au[a], v = C->av[a], U = C->U[a], V = C->V[a], k = p[a],
        steps = sg > 0 ? C->K[a] - k : k + 1, started = 0, ns = 0;
    double pu = l->pu, pv = l->pv, su = l->su, sv = l->sv;
    int du = su > 0 ? 1 : -1, dv = sv > 0 ? 1 : -1;
    Seg seg[1024];
    if (fabs(su) < 1e-7 || fabs(sv) < 1e-7) return 0;
    for (int j = 0; j < steps; j++) {
        double a0 = pu + su * (j - 1), a1 = pu + su * j, b0 = pv + sv * (j - 1), b1 = pv + sv * j;
        if (fabs(a1 - rint(a1)) < TOL || fabs(b1 - rint(b1)) < TOL) return 0;
        int cu = (int)floor(a0), cv = (int)floor(b0), nu = (int)floor(a1), nv = (int)floor(b1), x = nu != cu,
            y = nv != cv;
        if (j == 0 && (fabs(a0 - rint(a0)) < TOL || fabs(b0 - rint(b0)) < TOL)) return 0;
        double tu = x ? ((du > 0 ? nu : cu) - pu) / su : 9e9, tv = y ? ((dv > 0 ? nv : cv) - pv) / sv : 9e9, t = j - 1;
        if (x && y && fabs(tu - tv) < TOL) return 0;
        for (int e = x + y;; e--) {
            double te = e ? fmin(tu, tv) : j;
            if (!started && j == 0 && cu == p[u] && cv == p[v]) {
                started = 1;
                seg[ns++] = (Seg){c, t, te};
            } else if (started) {
                if ((unsigned)cu >= (unsigned)U || (unsigned)cv >= (unsigned)V) goto free_line;
                int i = (k + sg * j) * C->st[a] + cu * C->st[u] + cv * C->st[v], s = C->shape[i];
                for (int q = C->boff[s]; q < C->boff[s + 1]; q++) {
                    const float *b = C->box + 6 * q;
                    double lo = (sg > 0 ? b[a] : 1 - b[a + 3]) + (j - 1), hi = (sg > 0 ? b[a + 3] : 1 - b[a]) + (j - 1),
                           x0 = (cu + b[u] - TOL - pu) / su, x1 = (cu + b[u + 3] + TOL - pu) / su,
                           y0 = (cv + b[v] - TOL - pv) / sv, y1 = (cv + b[v + 3] + TOL - pv) / sv;
                    lo = fmax(lo, fmax(fmin(x0, x1), fmin(y0, y1)));
                    hi = fmin(hi, fmin(fmax(x0, x1), fmax(y0, y1)));
                    if (lo <= hi + TOL) return 0;
                }
                if (ns == 1024) return 0;
                seg[ns++] = (Seg){i, t, te};
            }
            if (!e) break;
            t = te;
            if (tu < tv) {
                cu += du;
                tu = 9e9;
            } else {
                cv += dv;
                tv = 9e9;
            }
        }
        if (!started) return 0;
    }
free_line:
    for (int i = 0; i < ns; i++) {
        int q = seg[i].cell;
        if (C->shown[q]) continue;
        show(C, q);
        if (C->wit) {
            double t = .5 * (seg[i].t0 + seg[i].t1), *w = C->wit + 6 * (size_t)q;
            w[u] = pu + su * t;
            w[v] = pv + sv * t;
            w[a] = sg > 0 ? k + 1 + t : k - t;
            w[3 + u] = su;
            w[3 + v] = sv;
            w[3 + a] = sg;
        }
    }
    return 1;
}
static inline W maskOf(int a, int b) { return (~0ull >> (63 - (b - a))) << a; }
/* dead when the footprint misses every lit cell of some plane, or cannot touch a lit R cell. Lit masks are supersets,
 * so dead is a proof. */
static inline int walk(Ctx *C, const Node *n, int a, int sg, const int *p, int qi) {
    int U = C->U[a], V = C->V[a], K = C->K[a], k = p[a], steps = sg > 0 ? K - k : k + 1, cu = p[C->au[a]],
        cv = p[C->av[a]];
    const W *LP = C->LP[qi], *TP = C->TP[qi], *R = C->RQ[qi];
    const int *ql = C->qlo[qi], *qh = C->qhi[qi];
    int touched = !C->restrictR;
    int rl = sg > 0 ? ql[a] - k : k - qh[a], rh = sg > 0 ? qh[a] - k : k - ql[a];
    if (!touched && rh < 0) return 0;
    F4 f = {n->u0 + 1e-5f, n->u1 - 1e-5f, n->v0 + 1e-5f, n->v1 - 1e-5f};
    const F4 st = {n->su0, n->su1, n->sv0, n->sv1};
    if (!touched && rl > 1) { /* nothing to touch before slab rl: reject on R's bounding box first */
        F4 g = f + st * (float)(rl - 1), h = f + st * (float)rh;
        float ulo = fminf(g[0], h[0]), uhi = fmaxf(g[1], h[1]), vlo = fminf(g[2], h[2]), vhi = fmaxf(g[3], h[3]);
        int u = C->au[a], v = C->av[a];
        if (uhi < ql[u] || ulo > qh[u] + 1 || vhi < ql[v] || vlo > qh[v] + 1) return 0;
    }
    int pu0 = cu, pu1 = cu, pv0 = cv, pv1 = cv, open = 0;
    for (int j = 0; j < steps; j++, f += st) {
        I4 q = floor4(f);
        int a0 = q[0], a1 = q[1], b0 = q[2], b1 = q[3];
        C->cPlanes++;
        if (!touched) {
            if (j >= rl) {
                int h0 = a0 < pu0 ? a0 : pu0, h1 = a1 > pu1 ? a1 : pu1, g0 = b0 < pv0 ? b0 : pv0,
                    g1 = b1 > pv1 ? b1 : pv1;
                if (h0 < 0) h0 = 0;
                if (h1 >= U) h1 = U - 1;
                if (g0 < 0) g0 = 0;
                if (g1 >= V) g1 = V - 1;
                if (h0 <= h1 && g0 <= g1) {
                    W m = maskOf(h0, h1), t = 0;
                    const W *r = R + (sg > 0 ? k + j : k - j) * V;
                    for (int y = g0; y <= g1; y++) t |= r[y];
                    touched = (t & m) != 0;
                }
                if (!touched && j >= rh) return 0;
            }
            pu0 = a0;
            pu1 = a1;
            pv0 = b0;
            pv1 = b1;
        }
        int plane = sg > 0 ? k + j + 1 : k - j;
        if (plane == 0 || plane == K) break;
        if (a0 >= 0 && a1 < U && b0 >= 0 && b1 < V) {
            if (touched && j && (a1 - a0) * (b1 - b0) >= AREA_CAP) break;
            W m = maskOf(a0, a1), any = 0;
            const W *A = (touched ? LP : TP) + plane * V;
            for (int y = b0; y <= b1; y++) {
                W z = A[y];
                if (j == 0 && y == cv) z |= 1ull << cu;
                any |= z;
            }
            if (!(any & m)) return 0;
        } else if (a1 < 0 || a0 >= U || b1 < 0 || b0 >= V) {
            if (!touched) return 0;
            break;
        } else if (touched && ++open > EDGE_CAP)
            break;
    }
    return touched;
}
/* cheap filter: a free line has to cross every plane inside a lit cell, and inside a T cell until the first slab
 * holding changed cells */
static inline int passesLit(const Ctx *C, const Line *l, int q, const int *p) {
    int a = l->a, sg = l->sg, U = C->U[a], V = C->V[a], K = C->K[a], k = p[a], cu = p[C->au[a]], cv = p[C->av[a]];
    int n = sg > 0 ? K - 1 - k : k, rl = C->restrictR ? (sg > 0 ? C->qlo[q][a] - k : k - C->qhi[q][a]) : 0;
    const W *A = C->LP[q] + (sg > 0 ? k + 1 : k) * V, *B = C->TP[q] + (sg > 0 ? k + 1 : k) * V;
    float u = l->pu, v = l->pv;
    for (int j = 0; j < n; j++, A += sg * V, B += sg * V, u += l->su, v += l->sv) {
        int x = (int)floorf(u), y = (int)floorf(v);
        if ((unsigned)x >= (unsigned)U || (unsigned)y >= (unsigned)V) return j >= rl;
        if (!((j < rl ? B[y] : A[y]) >> x & 1) && (j || x != cu || y != cv)) return 0;
    }
    return 1;
}
static inline int splitDim(const Node *n) {
    float w0 = n->u1 - n->u0, w1 = n->v1 - n->v0, w2 = (n->su1 - n->su0) * 2, w3 = (n->sv1 - n->sv0) * 2;
    int b = 0;
    float w = w0;
    if (w1 > w) {
        w = w1;
        b = 1;
    }
    if (w2 > w) {
        w = w2;
        b = 2;
    }
    if (w3 > w) b = 3;
    return b;
}
static int inDomain(const Node *n, int cu, int cv) {
    if (n->su0 >= 0) {
        if (n->u0 >= cu + 1 + n->su1 || n->u1 <= cu) return 0;
    } else if (n->u1 <= cu + n->su0 || n->u0 >= cu + 1)
        return 0;
    if (n->sv0 >= 0) {
        if (n->v0 >= cv + 1 + n->sv1 || n->v1 <= cv) return 0;
    } else if (n->v1 <= cv + n->sv0 || n->v0 >= cv + 1)
        return 0;
    return 1;
}
static inline int sample(Ctx *C, const Node *n, int cu, int cv, Line *l) {
    uint64_t r = C->rng;
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    C->rng = r;
    const float k = 0x1p-16f;
    float r0 = ((r & 0xffff) + .5f) * k, r1 = ((r >> 16 & 0xffff) + .5f) * k, r2 = ((r >> 32 & 0xffff) + .5f) * k,
          r3 = ((r >> 48) + .5f) * k;
    l->su = n->su0 + (n->su1 - n->su0) * r0;
    l->sv = n->sv0 + (n->sv1 - n->sv0) * r1;
    float a = fmaxf(n->u0, cu + fminf(0, l->su)), b = fminf(n->u1, cu + 1 + fmaxf(0, l->su)),
          c = fmaxf(n->v0, cv + fminf(0, l->sv)), d = fminf(n->v1, cv + 1 + fmaxf(0, l->sv));
    l->pu = a + (b - a) * r2;
    l->pv = c + (d - c) * r3;
    return a < b && c < d;
}
static void coords(const Ctx *C, int c, int *p) {
    p[1] = c / C->st[1];
    int r = c % C->st[1];
    p[2] = r / C->N[0];
    p[0] = r % C->N[0];
}
static int decide(Ctx *C, int c, int depth, uint32_t quad) {
    int p[3];
    coords(C, c, p);
    C->cCand++;
    for (int h = 0; h < C->nh; h++) {
        Line l = C->hints[h];
        l.pu += p[C->au[l.a]];
        l.pv += p[C->av[l.a]];
        if (castRay(C, c, p, &l) && certify(C, c, p, &l)) {
            C->cHint++;
            C->cPos++;
            if (h) {
                Line t = C->hints[h];
                C->hints[h] = C->hints[h - 1];
                C->hints[h - 1] = t;
            }
            return 1;
        }
    }
    int off[7];
    Node *cur = C->q[0], *nxt = C->q[1];
    int m = 0;
    for (int f = 0; f < 6; f++) {
        off[f] = m;
        int a = f >> 1, cu = p[C->au[a]], cv = p[C->av[a]];
        for (int qd = 0; qd < 4; qd++) {
            if (!(quad >> (4 * f + qd) & 1)) continue;
            int x = qd & 1, y = qd >> 1;
            Node n = {cu - 1 + x, cu + 1 + x, cv - 1 + y, cv + 1 + y, x ? 0 : -1, x ? 1 : 0, y ? 0 : -1, y ? 1 : 0};
            cur[m++] = n;
        }
    }
    off[6] = m;
    for (int d = 0; d <= depth; d++) {
        int k = 0;
        int noff[7];
        for (int f = 0; f < 6; f++) {
            noff[f] = k;
            int a = f >> 1, sg = f & 1 ? 1 : -1, cu = p[C->au[a]], cv = p[C->av[a]];
            for (int i = off[f]; i < off[f + 1]; i++) {
                Node *n = cur + i;
                int sp = 0, qi = 4 * f + (n->su1 > 0) + 2 * (n->sv1 > 0);
                C->cNodes++;
                if ((WMASK >> d & 1) && d < depth && !walk(C, n, a, sg, p, qi)) continue;
                sp = splitDim(n);
                Line l;
                l.a = a;
                l.sg = sg;
                if (((RMASK >> d & 1) || d == depth) && sample(C, n, cu, cv, &l) && passesLit(C, &l, qi, p) &&
                    castRay(C, c, p, &l) && certify(C, c, p, &l)) {
                    C->cPos++;
                    l.pu -= cu;
                    l.pv -= cv;
                    if (C->nh < 4)
                        C->hints[C->nh++] = l;
                    else {
                        memmove(C->hints + 1, C->hints, 3 * sizeof(Line));
                        C->hints[0] = l;
                    }
                    return 1;
                }
                if (d == depth) {
                    C->cLeaf++;
                    continue;
                }
                if (k + 2 > C->qcap) continue;
                Node x = *n, y = *n;
                float h;
                switch (sp) {
                case 0:
                    h = .5f * (n->u0 + n->u1);
                    x.u1 = h;
                    y.u0 = h;
                    break;
                case 1:
                    h = .5f * (n->v0 + n->v1);
                    x.v1 = h;
                    y.v0 = h;
                    break;
                case 2:
                    h = .5f * (n->su0 + n->su1);
                    x.su1 = h;
                    y.su0 = h;
                    break;
                default:
                    h = .5f * (n->sv0 + n->sv1);
                    x.sv1 = h;
                    y.sv0 = h;
                }
                if (inDomain(&x, cu, cv)) nxt[k++] = x;
                if (inDomain(&y, cu, cv)) nxt[k++] = y;
            }
        }
        noff[6] = k;
        memcpy(off, noff, sizeof off);
        Node *t = cur;
        cur = nxt;
        nxt = t;
        if (!k) break;
    }
    return 0;
}
static void run(Ctx *C, int depth) {
    for (int i = 0; i < C->ncl; i++) {
        int c = C->cl[i];
        uint32_t q = C->quad[c];
        C->quad[c] = 0;
        if (!C->shown[c]) decide(C, c, depth, q);
    }
}
int beams_init(Ctx *C, int depth) {
    C->nout = 0;
    C->restrictR = 0;
    C->nh = 0;
    floodAll(C, 1);
    run(C, depth);
    return C->nout;
}
static void markR(Ctx *C, int c, int on) {
    int p[3];
    coords(C, c, p);
    C->inR[c] = on;
    for (int a = 0; a < 3; a++) {
        W *w = C->R[a] + p[a] * C->V[a] + p[C->av[a]];
        if (on) {
            *w |= 1ull << p[C->au[a]];
            if (p[a] < C->rlo[a]) C->rlo[a] = p[a];
            if (p[a] > C->rhi[a]) C->rhi[a] = p[a];
        } else
            *w &= ~(1ull << p[C->au[a]]);
    }
}
int beams_step(Ctx *C, const int64_t *cells, const uint8_t *ns, int m, int depth, int report) {
    C->nout = 0;
    C->nh = 0;
    if (!m) return 0;
    for (int a = 0; a < 3; a++) {
        C->rlo[a] = 1 << 20;
        C->rhi[a] = -1;
    }
    for (int i = 0; i < m; i++) {
        int c = cells[i];
        if (!C->inAcc[c]) {
            C->inAcc[c] = 1;
            C->acc[C->nacc++] = c;
        }
        C->shown[c] = 0;
        place(C, c, ns[i], report || ns[i]);
        if (ns[i] != 1) markR(C, c, 1);
    }
    C->restrictR = 1;
    floodAll(C, 0);
    C->restrictR = 0;
    for (int i = 0; i < m; i++) {
        int c = cells[i];
        if ((report || C->shape[c]) && !C->shown[c]) decide(C, c, depth, 0xffffff);
    }
    C->restrictR = 1;
    run(C, depth);
    for (int i = 0; i < m; i++) markR(C, cells[i], 0);
    return C->nout;
}
void beams_record(Ctx *C) { C->wit = calloc(C->n * 6, 8); }
double *beams_wit(Ctx *C) { return C->wit; }
void beams_free(Ctx *C) {
    free(C->wit);
    for (int a = 0; a < 3; a++) {
        free(C->lo[a]);
        free(C->hi[a]);
        free(C->P[a]);
        free(C->R[a]);
        free(C->S[a]);
        free(C->H[a]);
    }
    for (int q = 0; q < 24; q++) {
        free(C->LP[q]);
        free(C->TP[q]);
        free(C->RQ[q]);
        free(C->LI[q]);
        free(C->span[q]);
    }
    free(C->quad);
    free(C->acc);
    free(C->inAcc);
    free(C->cl);
    free(C->boff);
    free(C->box);
    free(C->cov);
    free(C->shape);
    free(C->shown);
    free(C->inR);
    free(C->isCand);
    free(C->order);
    free(C->out);
    free(C->q[0]);
    free(C->q[1]);
    free(C);
}
uint64_t beams_memory(Ctx *C) {
    uint64_t m = sizeof *C + (uint64_t)C->n * (5 * 4 + 5) + 2 * sizeof(Node) * (uint64_t)C->qcap + C->nshapes * 5 +
                 24 * C->boff[C->nshapes] + (C->wit ? 48 * (uint64_t)C->n : 0);
    for (int a = 0; a < 3; a++) m += (6 + 32) * 8 * (C->K[a] + 1) * C->V[a];
    return m;
}
/* re-examines everything the ticks since the last flush opened, at a finer resolution */
int beams_flush(Ctx *C, int depth) {
    C->nout = 0;
    C->nh = 0;
    if (!C->nacc) return 0;
    for (int a = 0; a < 3; a++) {
        C->rlo[a] = 1 << 20;
        C->rhi[a] = -1;
    }
    for (int i = 0; i < C->nacc; i++)
        if (C->shape[C->acc[i]] != 1) markR(C, C->acc[i], 1);
    C->restrictR = 1;
    floodAll(C, 0);
    run(C, depth);
    for (int i = 0; i < C->nacc; i++) {
        markR(C, C->acc[i], 0);
        C->inAcc[C->acc[i]] = 0;
    }
    C->nacc = 0;
    return C->nout;
}
int32_t *beams_out(Ctx *C) { return C->out; }
void beams_counters(Ctx *C, uint64_t *o) {
    uint64_t x[8] = {C->cNodes, C->cRays, C->cPlanes, C->cCand, C->cPos, C->cHint, C->cRaySteps, C->cLeaf};
    memcpy(o, x, 64);
    memset(&C->cNodes, 0, 80);
}
