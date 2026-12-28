// Frontier search: only unseen cells next to a seen, see-through cell are tested, and all of them test the same sampled
// lines. The lines are merged into a prefix tree by the cells they cross, so one blocked cell rules out a whole
// subtree.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define OUT 255
#define MAXL 4
typedef struct {
    float o[3], d[3], inv[3];
    int32_t fam;
    int32_t code;
    int32_t len;
    int32_t sec;
} Line;
typedef struct {
    int32_t delta, skip, line, count, info, bit;
    uint64_t next;
} Node; // bit + line index = position in the hit table; line: first line of the node's range
typedef struct {
    int nl, nn, nf;
    long ncode;
    Line *l;
    Node *n;
    uint8_t *codes;
    int32_t *famFirst;
    uint64_t *none, *all; // per multi-line node: 2 words each, by shape id
    int ninfo;
    int nbit;
    long hitRow;
    uint8_t *hit; // hit[shape * hitRow + (pos >> 3)]: line is stopped by that shape at that node
    int32_t *top;
    uint64_t *topSec;
    int32_t *topCut;
    int ntop, ncut; // preorder prefix nodes above the cut into <=64 sectors
    uint64_t *sec;  // cell offset -> sectors with a line through it
} Trie;
typedef struct {
    int32_t p;
    uint64_t pend[MAXL], bm[MAXL][4];
} Entry; // pend: sectors to (re)test, bm: regions holding what stopped the lines

typedef struct {
    int32_t *a;
    long h, t, cap;
    uint8_t bit;
} Queue;
typedef struct {
    int X, Y, Z, PX, PZ;
    long N, PN;
    int D[6];
    uint8_t *g, *flag, *reg;
    int32_t *wit, *certBase,
        *certLine; // wit: family * 4 + level to try nearby; cert: the exact line, given at cell certBase
    uint64_t *lit; // sectors of level 0 with a certified line: search order only
    Queue fresh, work;
    Entry *ent;
    int32_t *entPos;
    long nent;
    int32_t *ev;
    long nev, capev;
    int32_t *rhead, *rnext, *rwide;
    int32_t *out;
    long nout;
    int nshape;
    float (*box)[6];
    int32_t *boxFirst;
    Trie t[4];
    uint64_t rng;
    int nt, climb;
    Trie extra;
    long capLine, capCode; // extra: lines found by local search, one per family
    long cNodes, cSteps, cBox, cTests, cHit, cWit, cRetest, cRounds, cClimb, cClimbHit, cClimbSteps;
} S;
enum { SEEN = 1, FRESH = 2, WORK = 4 };

static double rnd(S *s) {
    s->rng ^= s->rng << 13;
    s->rng ^= s->rng >> 7;
    s->rng ^= s->rng << 17;
    return (s->rng >> 11) * 0x1p-53;
}

static const uint8_t *cmpCodes;
static int cmp(const void *a, const void *b) {
    const Line *x = a, *y = b;
    int n = x->len < y->len ? x->len : y->len;
    int c = memcmp(cmpCodes + x->code, cmpCodes + y->code, n);
    return c ? c : (x->len > y->len) - (x->len < y->len);
}
static inline int hits(S *s, const Line *l, int shape, float cx, float cy, float cz) {
    const float E = 1e-5f;
    const float ox = l->o[0] - cx, oy = l->o[1] - cy, oz = l->o[2] - cz, ix = l->inv[0], iy = l->inv[1], iz = l->inv[2];
    for (int b = s->boxFirst[shape]; b < s->boxFirst[shape + 1]; b++) {
        const float *q = s->box[b];
        float a0 = (q[0] - E - ox) * ix, b0 = (q[3] + E - ox) * ix, a1 = (q[1] - E - oy) * iy,
              b1 = (q[4] + E - oy) * iy, a2 = (q[2] - E - oz) * iz, b2 = (q[5] + E - oz) * iz;
        float lo = fmaxf(fmaxf(fminf(a0, b0), fminf(a1, b1)), fminf(a2, b2)),
              hi = fminf(fminf(fmaxf(a0, b0), fmaxf(a1, b1)), fmaxf(a2, b2));
        if (lo <= hi) return 1;
    }
    return 0;
}
static const int CD[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

typedef struct {
    S *s;
    Trie *t;
    int cap;
} B;
static int addNode(B *b) {
    Trie *t = b->t;
    if (t->nn == b->cap) {
        b->cap *= 2;
        t->n = realloc(t->n, sizeof(Node) * b->cap);
    }
    return t->nn++;
}
static void build(B *b, int lo, int hi, int depth, int x, int y, int z) {
    Trie *t = b->t;
    S *s = b->s;
    while (lo < hi) {
        if (t->l[lo].len <= depth) {
            lo++;
            continue;
        }
        int c = t->codes[t->l[lo].code + depth], e = lo + 1;
        while (e < hi && t->codes[t->l[e].code + depth] == c) e++;
        int nx = x + CD[c][0], ny = y + CD[c][1], nz = z + CD[c][2];
        int i = addNode(b);
        Node *n = &t->n[i];
        n->delta = nx + s->PX * (nz + s->PZ * ny);
        n->line = lo;
        n->count = e - lo;
        n->info = -1;
        if (e - lo > 1) {
            n->info = t->ninfo++;
            if ((t->ninfo & 4095) == 1) {
                t->none = realloc(t->none, 32L * (t->ninfo + 4096));
                t->all = 0;
            }
            uint64_t *w = t->none + 4L * n->info;
            w[0] = w[1] = w[2] = w[3] = 0;
            for (int k = 2; k < s->nshape && k < 128; k++) {
                int h = 0;
                for (int j = lo; j < e; j++) h += hits(s, &t->l[j], k, nx, ny, nz);
                if (h == e - lo) w[k >> 6] |= 1ull << (k & 63);
                if (h == 0) w[2 + (k >> 6)] |= 1ull << (k & 63);
            }
            build(b, lo, e, depth + 1, nx, ny, nz);
        } else {
            n->info = depth + 1;
            uint64_t w = 0;
            const Line *l = &t->l[lo];
            for (int k = 0; k < 16; k++) {
                int j = depth + 1 + k;
                w |= (uint64_t)(j < l->len ? t->codes[l->code + j] : 0) << (4 * k);
            }
            n->next = w;
        }
        t->n[i].skip = t->nn;
        lo = e;
    }
}
static void sectors(S *s, Trie *t) {
    int cap = 4096, n = 0;
    int32_t *cut = malloc(4 * cap);
    uint8_t *isTop = calloc(t->nn + 1, 1);
    for (int i = 0; i < t->nn; i = t->n[i].skip) cut[n++] = i;
    for (;;) {
        int b = -1;
        for (int i = 0; i < n; i++)
            if (t->n[cut[i]].count > 1 && (b < 0 || t->n[cut[i]].count > t->n[cut[b]].count)) b = i;
        if (b < 0) break;
        int k = 0;
        for (int i = cut[b] + 1; i < t->n[cut[b]].skip; i = t->n[i].skip) k++;
        if (n + k - 1 > 64 || !k) break;
        int c = cut[b];
        isTop[c] = 1;
        cut[b] = cut[--n];
        for (int i = c + 1; i < t->n[c].skip; i = t->n[i].skip) cut[n++] = i;
    }
    for (int i = 0; i < n; i++) isTop[cut[i]] = 2;
    t->top = malloc(4 * 256);
    t->topSec = malloc(8 * 256);
    t->topCut = malloc(4 * 256);
    t->ntop = 0;
    t->ncut = 0;
    for (int i = 0; i < t->nn;) {
        if (isTop[i]) {
            t->top[t->ntop] = i;
            t->topCut[t->ntop++] = isTop[i] == 2;
        }
        i = isTop[i] == 2 ? t->n[i].skip : i + 1;
    }
    long W = 2L * s->X, H = 2L * s->Z, total = W * H * 2 * s->Y;
    t->sec = calloc(total, 8);
    long mid = (s->X - 1) + W * ((s->Z - 1) + H * (s->Y - 1));
    for (int i = 0; i < t->ntop; i++) {
        t->topSec[i] = 0;
        if (!t->topCut[i]) continue;
        t->topSec[i] = 1ull << t->ncut++;
        const Node *a = &t->n[t->top[i]];
        for (int j = a->line; j < a->line + a->count; j++) {
            t->l[j].sec = t->ncut - 1;
            const uint8_t *c = t->codes + t->l[j].code;
            int x = 0, y = 0, z = 0;
            for (int k = 0; k < t->l[j].len; k++) {
                x += CD[c[k]][0];
                y += CD[c[k]][1];
                z += CD[c[k]][2];
                if (abs(x) < s->X && abs(y) < s->Y && abs(z) < s->Z) t->sec[mid + x + W * (z + H * y)] |= t->topSec[i];
            }
        }
    }
    for (int i = 0; i < t->ntop; i++)
        if (!t->topCut[i])
            for (int j = i + 1; j < t->ntop && t->top[j] < t->n[t->top[i]].skip; j++)
                if (t->topCut[j]) t->topSec[i] |= t->topSec[j];
    free(cut);
    free(isTop);
}
static void makeTrie(S *s, Trie *t, int m, uint64_t seed) {
    int dim[3] = {s->X, s->Y, s->Z};
    memset(t, 0, sizeof *t);
    s->rng = seed * 0x9E3779B97F4A7C15ull + 88172645463325252ull;
    for (int i = 0; i < 20; i++) rnd(s);
    long cc = 1 << 20;
    t->codes = malloc(cc);
    t->l = malloc(sizeof(Line) * 3 * m);
    t->nf = m;
    for (int i = 0; i < m; i++) {
        double q[4];
        for (int j = 0; j < 4; j++) q[j] = rnd(s);
        int o = (int)(rnd(s) * 6), a = o / 2, u = (a + 1) % 3, v = (a + 2) % 3;
        double sg = o & 1 ? 1 : -1, su = 2 * q[0] - 1, sv = 2 * q[1] - 1;
        double tcut[4] = {0, 1, 1, 1};
        int nc = 1;
        double u1 = q[2] + su, v1 = q[3] + sv;
        if (floor(u1) != 0) tcut[nc++] = ((su > 0 ? 1 : 0) - q[2]) / su;
        if (floor(v1) != 0) tcut[nc++] = ((sv > 0 ? 1 : 0) - q[3]) / sv;
        if (nc == 3 && tcut[1] > tcut[2]) {
            double w = tcut[1];
            tcut[1] = tcut[2];
            tcut[2] = w;
        }
        tcut[nc] = 1;
        for (int k = 0; k < nc; k++) {
            double tm = (tcut[k] + tcut[k + 1]) / 2;
            if (tcut[k + 1] - tcut[k] < 1e-9) continue;
            double p[3], d[3];
            d[a] = sg;
            d[u] = su;
            d[v] = sv;
            p[a] = sg > 0 ? tm : 1 - tm;
            p[u] = q[2] + su * tm;
            p[v] = q[3] + sv * tm;
            p[u] -= floor(p[u]);
            p[v] -= floor(p[v]);
            Line *l = &t->l[t->nl++];
            for (int j = 0; j < 3; j++) {
                l->o[j] = p[j];
                l->d[j] = d[j];
                l->inv[j] = fabs(d[j]) < 1e-9 ? 1e9f : 1 / d[j];
            }
            l->fam = i;
            l->code = t->ncode;
            int c[3] = {0, 0, 0};
            if (t->ncode + 4096 > cc) t->codes = realloc(t->codes, cc *= 2);
            for (;;) {
                double best = 1e18;
                int bi = 0;
                for (int j = 0; j < 3; j++) {
                    if (d[j] == 0) continue;
                    double nt = ((d[j] > 0 ? c[j] + 1 : c[j]) - p[j]) / d[j];
                    if (nt < best) {
                        best = nt;
                        bi = j;
                    }
                }
                c[bi] += d[bi] > 0 ? 1 : -1;
                t->codes[t->ncode++] = bi * 2 + (d[bi] < 0);
                if (abs(c[bi]) >= dim[bi]) break;
            }
            l->len = t->ncode - l->code;
        }
    }
    cmpCodes = t->codes;
    qsort(t->l, t->nl, sizeof(Line), cmp);
    B b = {s, t, 1 << 16};
    t->n = malloc(sizeof(Node) * b.cap);
    build(&b, 0, t->nl, 0, 0, 0, 0);
    t->n = realloc(t->n, sizeof(Node) * t->nn);
    t->famFirst = malloc(4L * 4 * m);
    memset(t->famFirst, -1, 16L * m);
    for (int i = 0; i < t->nl; i++) {
        int32_t *f = t->famFirst + 4 * t->l[i].fam;
        while (*f >= 0) f++;
        *f = i;
    }
    for (int i = 0; i < t->nn; i++) {
        t->n[i].bit = t->nbit - t->n[i].line;
        t->nbit += t->n[i].count;
    }
    t->hitRow = t->nbit / 8 + 1;
    t->hit = calloc(t->hitRow, s->nshape);
    int32_t stack[512][4];
    int sp = 0; // node cell offsets by walking the preorder
    for (int i = 0; i < t->nn; i++) {
        while (sp && i >= stack[sp - 1][0]) sp--;
        Node *a = &t->n[i];
        int x = 0, y = 0, z = 0, dep = sp;
        if (sp) {
            x = stack[sp - 1][1];
            y = stack[sp - 1][2];
            z = stack[sp - 1][3];
        }
        int c = t->codes[t->l[a->line].code + dep];
        x += CD[c][0];
        y += CD[c][1];
        z += CD[c][2];
        for (int k = 2; k < s->nshape; k++)
            for (int j = a->line; j < a->line + a->count; j++)
                if (hits(s, &t->l[j], k, x, y, z)) {
                    int b = a->bit + j;
                    t->hit[k * t->hitRow + (b >> 3)] |= 1 << (b & 7);
                }
        stack[sp][0] = a->skip;
        stack[sp][1] = x;
        stack[sp][2] = y;
        stack[sp][3] = z;
        sp++;
    }
    sectors(s, t);
}
static inline int regionOf(int x, int y, int z) { return ((x >> 3) + 9 * ((z >> 3) + 6 * (y >> 3))) & 255; }

S *frontier_create(int X, int Y, int Z, const uint8_t *shape, int nshape, const int32_t *boxFirst, const float *boxes,
                   int nt, const int32_t *ms, uint64_t seed, int climb) {
    S *s = calloc(1, sizeof *s);
    s->X = X;
    s->Y = Y;
    s->Z = Z;
    s->PX = X + 2;
    s->PZ = Z + 2;
    s->N = (long)X * Y * Z;
    s->PN = (long)s->PX * s->PZ * (Y + 2);
    s->D[0] = 1;
    s->D[1] = -1;
    s->D[2] = s->PX * s->PZ;
    s->D[3] = -s->D[2];
    s->D[4] = s->PX;
    s->D[5] = -s->PX;
    s->nshape = nshape;
    s->boxFirst = malloc(4 * (nshape + 1));
    memcpy(s->boxFirst, boxFirst, 4 * (nshape + 1));
    int nb = boxFirst[nshape];
    s->box = malloc(24 * (nb + 1));
    memcpy(s->box, boxes, 24 * nb);
    s->g = malloc(s->PN);
    memset(s->g, OUT, s->PN);
    s->flag = calloc(s->PN, 1);
    s->reg = calloc(s->PN, 1);
    s->wit = malloc(4 * s->PN);
    s->certBase = malloc(4 * s->PN);
    s->certLine = malloc(4 * s->PN);
    memset(s->wit, -1, 4 * s->PN);
    for (int y = 0; y < Y; y++)
        for (int z = 0; z < Z; z++)
            for (int x = 0; x < X; x++) {
                long p = (x + 1) + s->PX * ((z + 1) + (long)s->PZ * (y + 1));
                s->g[p] = shape[x + X * (z + (long)Z * y)];
                s->reg[p] = regionOf(x, y, z);
            }
    for (long p = 0; p < s->PN; p++) s->flag[p] = s->g[p] == OUT ? SEEN : 0;
    s->fresh = (Queue){malloc(4 * s->PN), 0, 0, s->PN, FRESH};
    s->work = (Queue){malloc(4 * s->PN), 0, 0, s->PN, WORK};
    s->ent = malloc(sizeof(Entry) * s->PN);
    s->entPos = malloc(4 * s->PN);
    memset(s->entPos, -1, 4 * s->PN);
    s->out = malloc(4 * s->PN);
    s->capev = 1024;
    s->ev = malloc(4 * s->capev);
    s->rnext = malloc(4 * s->capev);
    s->rwide = malloc(4 * s->capev);
    s->rhead = malloc(1024);
    s->nt = nt;
    for (int i = 0; i < nt; i++) {
        makeTrie(s, &s->t[i], ms[i], seed + 101 * i);
    }
    s->lit = calloc(s->PN, 8);
    s->climb = climb;
    s->capLine = 1024;
    s->capCode = 1 << 17;
    s->extra.l = malloc(sizeof(Line) * s->capLine);
    s->extra.famFirst = malloc(16 * s->capLine);
    s->extra.codes = malloc(s->capCode);
    return s;
}
static inline void put(S *s, Queue *q, int p) {
    if (s->flag[p] & q->bit) return;
    s->flag[p] |= q->bit;
    q->a[q->t] = p;
    if (++q->t == q->cap) q->t = 0;
}
static inline int take(S *s, Queue *q) {
    if (q->h == q->t) return -1;
    int p = q->a[q->h];
    if (++q->h == q->cap) q->h = 0;
    s->flag[p] &= ~q->bit;
    return p;
}
static inline int seeThrough(const S *s, int p) {
    int v = s->g[p];
    return v != 1 && v != OUT;
}
static void raise(S *s, int p) {
    if (s->nev == s->capev) {
        s->capev *= 2;
        s->ev = realloc(s->ev, 4 * s->capev);
        s->rnext = realloc(s->rnext, 4 * s->capev);
        s->rwide = realloc(s->rwide, 4 * s->capev);
    }
    s->ev[s->nev++] = p;
}
static Entry *entry(S *s, int p) {
    int i = s->entPos[p];
    if (i >= 0) return &s->ent[i];
    s->entPos[p] = s->nent;
    Entry *e = &s->ent[s->nent++];
    memset(e, 0, sizeof *e);
    e->p = p;
    for (int lv = 0; lv < s->nt; lv++) e->pend[lv] = ~0ull;
    return e;
}
static int pending(S *s, int p, int levels) {
    int i = s->entPos[p];
    if (i < 0) return 1;
    for (int lv = 0; lv < levels; lv++)
        if (s->ent[i].pend[lv]) return 1;
    return 0;
}
static void see(S *s, int p) {
    if (s->flag[p] & SEEN) return;
    s->flag[p] |= SEEN;
    s->out[s->nout++] = p;
    int i = s->entPos[p];
    if (i >= 0) {
        s->ent[i] = s->ent[--s->nent];
        s->entPos[s->ent[i].p] = i;
        s->entPos[p] = -1;
    }
    if (s->g[p] == 1) return;
    for (int k = 0; k < 6; k++) {
        int q = p + s->D[k];
        if (!(s->flag[q] & SEEN)) put(s, &s->fresh, q);
    }
}
static int walk(S *s, const Trie *t, const Line *l, int p, int q, int k) { // free from cell q (path step k) on?
    const uint8_t *c = t->codes + l->code + k, *c0 = c;
    const uint8_t *g = s->g;
    const int *D = s->D;
    int r = 1;
    for (;;) {
        q += D[*c++];
        int v = g[q];
        if (__builtin_expect(!v, 1)) continue;
        if (v == OUT) break;
        if (v == 1) {
            r = -q;
            break;
        }
        s->cBox++;
        if (hits(s, l, v, q % s->PX - p % s->PX, q / s->PX / s->PZ - p / s->PX / s->PZ,
                 q / s->PX % s->PZ - p / s->PX % s->PZ)) {
            r = -q;
            break;
        }
    }
    s->cSteps += c - c0;
    return r;
}
static int walkNode(S *s, const Trie *t, const Node *a, int p) {
    const uint8_t *g = s->g;
    const int *D = s->D;
    int q = p + a->delta;
    uint64_t w = a->next;
    for (int k = 0; k < 16; k++, w >>= 4) {
        q += D[w & 15];
        int v = g[q];
        if (__builtin_expect(!v, 1)) continue;
        s->cSteps += k + 1;
        if (v == OUT) return 1;
        if (v == 1) return -q;
        s->cBox++;
        s->cSteps -= k + 1;
        if (hits(s, &t->l[a->line], v, q % s->PX - p % s->PX, q / s->PX / s->PZ - p / s->PX / s->PZ,
                 q / s->PX % s->PZ - p / s->PX % s->PZ)) {
            s->cSteps += k + 1;
            return -q;
        }
    }
    s->cSteps += 16;
    return walk(s, t, &t->l[a->line], p, q, a->info + 16);
}
static void certify(S *s, Trie *t, int lv, int j, int p) {
    const Line *l = &t->l[j];
    const uint8_t *c = t->codes + l->code;
    const uint64_t h = 1ull << l->sec;
    int w = l->fam * 4 + lv, q = p;
    for (int k = 0; s->g[q] != OUT; q += s->D[c[k++]]) {
        if (!lv) s->lit[q] |= h;
        if (q == p || !(s->flag[q] & SEEN)) {
            s->wit[q] = w;
            s->certBase[q] = p;
            s->certLine[q] = j;
        }
        see(s, q);
    }
}
static int tryWitness(S *s, int p, int w) {
    if (w < 0) return 0;
    Trie *t = (w & 3) == 3 ? &s->extra : &s->t[w & 3];
    const int32_t *f = t->famFirst + 4 * (w >> 2);
    for (int i = 0; i < 3 && f[i] >= 0; i++)
        if (walk(s, t, &t->l[f[i]], p, p, 0) > 0) {
            certify(s, t, w & 3, f[i], p);
            s->cWit++;
            return 1;
        }
    return 0;
}
#define MARK(R)                                                                                                        \
    do {                                                                                                               \
        int r_ = (R);                                                                                                  \
        bm[r_ >> 6] |= 1ull << (r_ & 63);                                                                              \
    } while (0)
// Tests the lines of the sectors in need, stops at the first free one and marks everything it passes.
static int search(S *s, int lv, int p, uint64_t need, uint64_t *mask) {
    Trie *t = &s->t[lv];
    const Node *n = t->n;
    const uint8_t *g = s->g + p, *reg = s->reg + p;
    int ti = 0;
    long cn = 0;
    uint64_t bm[4];
    memcpy(bm, mask, 32);
    struct {
        int end, reg;
        const uint8_t *row;
        int bit;
    } dirty[400];
    int nd = 0;
    while (ti < t->ntop) {
        const uint64_t sec = t->topSec[ti] & need;
        const int start = t->top[ti], cut = t->topCut[ti];
        int i = start, e = cut ? n[i].skip : i + 1, line = -1;
        if (!sec) {
            while (ti < t->ntop && t->top[ti] < n[start].skip) ti++;
            continue;
        }
        while (i < e) {
            const Node *a = &n[i];
            int v = g[a->delta];
            cn++;
            while (nd && i >= dirty[nd - 1].end) nd--;
            if (v == 1) {
                MARK(reg[a->delta]);
                i = a->skip;
                continue;
            }
            if (a->count == 1) {
                int bad = 0;
                if (v && v != OUT) {
                    int b = a->bit + a->line;
                    if (t->hit[v * t->hitRow + (b >> 3)] >> (b & 7) & 1) {
                        MARK(reg[a->delta]);
                        bad = 1;
                    }
                }
                for (int k = nd - 1; k >= 0 && !bad; k--) {
                    int b = dirty[k].bit + a->line;
                    if (dirty[k].row[b >> 3] >> (b & 7) & 1) {
                        bad = 1;
                        MARK(dirty[k].reg);
                    }
                }
                if (!bad) {
                    int r = v == OUT ? 1 : walkNode(s, t, a, p);
                    if (r > 0) {
                        line = a->line;
                        break;
                    }
                    MARK(s->reg[-r]);
                }
                i = a->skip;
                continue;
            }
            if (v == 0) {
                i++;
                continue;
            }
            if (v == OUT) {
                for (int j = a->line; j < a->line + a->count && line < 0; j++) {
                    int bad = 0;
                    for (int k = nd - 1; k >= 0 && !bad; k--) {
                        int b = dirty[k].bit + j;
                        if ((bad = dirty[k].row[b >> 3] >> (b & 7) & 1)) MARK(dirty[k].reg);
                    }
                    if (!bad) line = j;
                }
                if (line >= 0) break;
                i = a->skip;
                continue;
            }
            const uint64_t *w = t->none + 4L * a->info;
            if (w[v >> 6] >> (v & 63) & 1) {
                MARK(reg[a->delta]);
                i = a->skip;
                continue;
            }
            if (!(w[2 + (v >> 6)] >> (v & 63) & 1)) {
                dirty[nd].end = a->skip;
                dirty[nd].row = t->hit + v * t->hitRow;
                dirty[nd].bit = a->bit;
                dirty[nd].reg = reg[a->delta];
                nd++;
            }
            i++;
        }
        if (line >= 0) {
            s->cNodes += cn;
            certify(s, t, lv, line, p);
            return 1;
        }
        ti++;
        if (!cut && i > start + 1)
            while (ti < t->ntop && t->top[ti] < i) ti++;
    }
    s->cNodes += cn;
    memcpy(mask, bm, 32);
    return 0;
}
// Distance a line from p gets before it is stopped, or -1 when it leaves the box. Writes its path codes.
static float reach(S *s, int p, const Line *l, uint8_t *codes, int *len) {
    float tm[3], dt[3];
    int st[3], cd[3], q = p, n = 0, c[3] = {0, 0, 0};
    for (int i = 0; i < 3; i++) {
        int up = l->d[i] > 0;
        st[i] = up ? 1 : -1;
        cd[i] = 2 * i + !up;
        dt[i] = fabsf(l->inv[i]);
        tm[i] = ((up ? 1 : 0) - l->o[i]) * l->inv[i];
    }
    for (;;) {
        int i = tm[0] < tm[1] ? (tm[0] < tm[2] ? 0 : 2) : (tm[1] < tm[2] ? 1 : 2);
        float at = tm[i];
        tm[i] += dt[i];
        c[i] += st[i];
        q += s->D[cd[i]];
        codes[n++] = cd[i];
        int v = s->g[q];
        if (!v) continue;
        if (v == OUT) {
            const int dim[3] = {s->X, s->Y, s->Z};
            s->cClimbSteps += n; // continued far enough to be replayed from any other cell
            while (abs(c[i]) < dim[i]) {
                i = tm[0] < tm[1] ? (tm[0] < tm[2] ? 0 : 2) : (tm[1] < tm[2] ? 1 : 2);
                tm[i] += dt[i];
                c[i] += st[i];
                codes[n++] = cd[i];
            }
            *len = n;
            return -1;
        }
        if (v == 1 || hits(s, l, v, c[0], c[1], c[2])) {
            s->cClimbSteps += n;
            return at;
        }
    }
}
static int climb(S *s, int p) {
    uint8_t codes[1024];
    int len;
    s->cClimb++;
    for (int k = 0; k < 6; k++) {
        int q = p + s->D[k];
        if (!(s->flag[q] & SEEN) || !seeThrough(s, q) || s->wit[q] < 0) continue;
        int w = s->wit[q];
        Trie *t = (w & 3) == 3 ? &s->extra : &s->t[w & 3];
        Line b = t->l[t->famFirst[4 * (w >> 2)]];
        float best = -1, scale = 0.3f;
        for (int n = 0; n < s->climb; n++) {
            Line l = b;
            if (n)
                for (int i = 0; i < 3; i++) {
                    l.d[i] += scale * (2 * rnd(s) - 1);
                    l.o[i] += scale * (2 * rnd(s) - 1);
                }
            float m = fmaxf(fabsf(l.d[0]), fmaxf(fabsf(l.d[1]), fabsf(l.d[2])));
            for (int i = 0; i < 3; i++) {
                l.d[i] /= m;
                if (fabsf(l.d[i]) < 1e-6f) l.d[i] = 1e-6f;
                l.inv[i] = 1 / l.d[i];
                l.o[i] = fminf(fmaxf(l.o[i], 1e-3f), 1 - 1e-3f);
            }
            float r = reach(s, p, &l, codes, &len);
            if (r < 0) {
                Trie *x = &s->extra;
                if (x->nl == s->capLine) {
                    s->capLine *= 2;
                    x->l = realloc(x->l, sizeof(Line) * s->capLine);
                    x->famFirst = realloc(x->famFirst, 16 * s->capLine);
                }
                if (x->ncode + 1024 > s->capCode) x->codes = realloc(x->codes, s->capCode *= 2);
                l.fam = x->nl;
                l.code = x->ncode;
                l.len = len;
                l.sec = 0;
                memcpy(x->codes + x->ncode, codes, len);
                x->ncode += len;
                int32_t *f = x->famFirst + 4 * x->nl;
                f[0] = x->nl;
                f[1] = f[2] = f[3] = -1;
                x->l[x->nl++] = l;
                s->cClimbHit++;
                certify(s, x, 3, l.fam, p);
                return 1;
            }
            if (r >= best) {
                best = r;
                b = l;
            } else
                scale = fmaxf(scale * 0.93f, 0.01f);
        }
    }
    return 0;
}
static int frontier(S *s, int p) {
    for (int k = 0; k < 6; k++) {
        int q = p + s->D[k];
        if ((s->flag[q] & SEEN) && s->g[q] != 1) return 1;
    }
    return 0;
}
static void test(S *s, int p, int levels) {
    for (int lv = 0; lv < levels; lv++) {
        Entry *e = entry(s, p);
        const uint64_t need = e->pend[lv];
        uint64_t near = 0;
        if (!need) continue;
        if (!lv)
            for (int k = 0; k < 6; k++) near |= s->lit[p + s->D[k]];
        near &= need;
        s->cTests++;
        if ((near && search(s, lv, p, near, e->bm[lv])) ||
            ((need & ~near) && search(s, lv, p, need & ~near, e->bm[lv]))) {
            s->cHit++;
            return;
        }
        e->pend[lv] = 0;
    }
    if (s->climb && levels == s->nt) climb(s, p);
}
static void applyEvents(S *s, int levels) {
    const long W = 2L * s->X, H = 2L * s->Z, mid = (s->X - 1) + W * ((s->Z - 1) + H * (s->Y - 1));
    uint64_t rm[4] = {0};
    memset(s->rhead, -1, 1024);
    s->cRounds++;
#define WIDE(p) ((p) % s->PX - 1 + W * ((p) / s->PX % s->PZ - 1 + H * ((p) / s->PX / s->PZ - 1)))
    for (long i = 0; i < s->nev; i++) {
        int p = s->ev[i], q = s->reg[p];
        rm[q >> 6] |= 1ull << (q & 63);
        s->rnext[i] = s->rhead[q];
        s->rhead[q] = i;
        s->rwide[i] = WIDE(p);
    }
    for (long i = 0; i < s->nent; i++) {
        Entry *f = &s->ent[i];
        int p = f->p;
        long base = mid - WIDE(p);
        uint64_t any = 0;
        for (int lv = 0; lv < s->nt; lv++) {
            uint64_t sec = f->pend[lv];
            const uint64_t *tab = s->t[lv].sec + base;
            for (int w = 0; w < 4 && ~sec; w++) {
                uint64_t b = f->bm[lv][w] & rm[w];
                while (b) {
                    int q = w * 64 + __builtin_ctzll(b);
                    b &= b - 1;
                    for (int r = s->rhead[q]; r >= 0; r = s->rnext[r]) sec |= tab[s->rwide[r]];
                }
            }
            f->pend[lv] = sec;
            if (lv < levels) any |= f->pend[lv];
        }
        if (any) {
            put(s, &s->work, p);
            s->cRetest++;
        }
    }
    s->nev = 0;
}
static void drain(S *s, int levels) {
    for (;;) {
        int p = take(s, &s->fresh);
        if (p >= 0) {
            if ((s->flag[p] & SEEN) || !frontier(s, p)) continue;
            if (!pending(s, p, levels)) continue;
            int done = tryWitness(s, p, s->wit[p]);
            for (int k = 0; k < 6 && !done; k++) {
                int q = p + s->D[k];
                if (seeThrough(s, q) && (s->flag[q] & SEEN) && s->wit[q] != s->wit[p])
                    done = tryWitness(s, p, s->wit[q]);
            }
            if (!done) put(s, &s->work, p);
            continue;
        }
        p = take(s, &s->work);
        if (p >= 0) {
            if (!(s->flag[p] & SEEN) && frontier(s, p)) test(s, p, levels);
            continue;
        }
        if (!s->nev) return;
        applyEvents(s, levels);
    }
}
static long emit(S *s, int32_t *out) {
    long n = 0;
    for (long i = 0; i < s->nout; i++) {
        int p = s->out[i], x = p % s->PX - 1, z = p / s->PX % s->PZ - 1, y = p / s->PX / s->PZ - 1;
        out[n++] = x + s->X * (z + s->Z * y);
    }
    s->nout = 0;
    return n;
}
long frontier_init(S *s, int levels, int32_t *out) {
    for (long p = 0; p < s->PN; p++)
        if (s->g[p] != OUT)
            for (int k = 0; k < 6; k++)
                if (s->g[p + s->D[k]] == OUT) {
                    put(s, &s->fresh, p);
                    break;
                }
    drain(s, levels);
    return emit(s, out);
}
long frontier_step(S *s, long n, const int64_t *cells, const uint8_t *shapes, int levels, int32_t *out) {
    for (long i = 0; i < n; i++) {
        int c = cells[i], x = c % s->X, z = c / s->X % s->Z, y = c / s->X / s->Z,
            p = x + 1 + s->PX * (z + 1 + s->PZ * (y + 1));
        s->g[p] = shapes[i];
        s->flag[p] &= ~SEEN;
        raise(s, p);
        put(s, &s->fresh, p);
    }
    if (n) applyEvents(s, levels);
    drain(s, levels);
    return emit(s, out);
}
long frontier_flush(S *s, int levels, int32_t *out) {
    for (long i = 0; i < s->nent; i++)
        for (int lv = 0; lv < levels; lv++)
            if (s->ent[i].pend[lv]) {
                put(s, &s->work, s->ent[i].p);
                break;
            }
    drain(s, levels);
    return emit(s, out);
}
// line that certified a shown cell, pointing outwards: x, y, z, dx, dy, dz
int frontier_witness(S *s, long c, double *o) {
    int x = c % s->X, z = c / s->X % s->Z, y = c / s->X / s->Z, p = x + 1 + s->PX * (z + 1 + s->PZ * (y + 1)),
        w = s->wit[p];
    if (w < 0) return 0;
    const Trie *t = (w & 3) == 3 ? &s->extra : &s->t[w & 3];
    const Line *l = &t->l[s->certLine[p]];
    int b = s->certBase[p];
    o[0] = b % s->PX - 1 + l->o[0];
    o[1] = b / s->PX / s->PZ - 1 + l->o[1];
    o[2] = b / s->PX % s->PZ - 1 + l->o[2];
    for (int k = 0; k < 3; k++) o[3 + k] = l->d[k];
    return 1;
}
void frontier_counters(S *s, int64_t *o) {
    long mem = s->PN * (3 + 4 * 7 + 8) + s->nent * sizeof(Entry) + s->capev * (4 + 8), nn = 0, nl = 0;
    for (int i = 0; i < s->nt; i++) {
        Trie *t = &s->t[i];
        mem += t->nl * sizeof(Line) + t->nn * sizeof(Node) + t->ncode + 32L * t->ninfo + t->hitRow * s->nshape +
               16L * t->nf + 64L * s->X * s->Y * s->Z;
        nn += t->nn;
        nl += t->nl;
    }
    mem += s->capLine * (sizeof(Line) + 16) + s->capCode;
    int64_t v[] = {s->cNodes, s->cSteps,    s->cBox,        s->cTests, s->cHit, s->cWit, s->cRetest, s->cRounds,
                   s->cClimb, s->cClimbHit, s->cClimbSteps, s->nent,   mem,     nn,      nl};
    memcpy(o, v, sizeof v);
}
void frontier_destroy(S *s) {
    for (int i = 0; i < s->nt; i++) {
        Trie *t = &s->t[i];
        free(t->l);
        free(t->n);
        free(t->codes);
        free(t->none);
        free(t->hit);
        free(t->famFirst);
        free(t->top);
        free(t->topSec);
        free(t->topCut);
        free(t->sec);
    }
    free(s->lit);
    free(s->extra.l);
    free(s->extra.famFirst);
    free(s->extra.codes);
    free(s->g);
    free(s->flag);
    free(s->reg);
    free(s->wit);
    free(s->certBase);
    free(s->certLine);
    free(s->fresh.a);
    free(s->work.a);
    free(s->ent);
    free(s->entPos);
    free(s->ev);
    free(s->rhead);
    free(s->rnext);
    free(s->rwide);
    free(s->out);
    free(s->box);
    free(s->boxFirst);
    free(s);
}
