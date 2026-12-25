// 8-wide BVH over triangles or hair segments, built top-down with binned SAH.
#pragma once
#include "vec.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif
typedef struct { float lo[3][8], hi[3][8]; int c[8]; } __attribute__((aligned(32))) Node;   // c<0: ~packet index; box inverted if unused
typedef struct { float a[3][4], e1[3][4], e2[3][4]; int id[4]; } __attribute__((aligned(16))) Pack;  // tri: v0,e1,e2.  seg: p0,(r0,r1),p1-p0
typedef struct { Node *n; int nn; Pack *p; int np; int *ord; int nprim, curves; float (*bb)[6]; } Bvh;
typedef struct { float t, u, v; int id; } Hit;

typedef void (*PrimFn)(int id, float bb[6]);
typedef void (*PackFn)(int id, Pack *p, int slot);

static float sa(const float b[6]) { float x = b[3] - b[0], y = b[4] - b[1], z = b[5] - b[2]; return x < 0 ? 0 : x * y + y * z + z * x; }
static void bb_empty(float b[6]) { b[0] = b[1] = b[2] = BIG; b[3] = b[4] = b[5] = -BIG; }
static void bb_grow(float b[6], const float o[6]) { for (int i = 0; i < 3; i++) { b[i] = fminf(b[i], o[i]); b[i + 3] = fmaxf(b[i + 3], o[i + 3]); } }

typedef struct { int b, e; float bb[6]; } Range;
static int bvh_split(Bvh *h, Range r, Range *A, Range *B) {
    enum { NB = 16 };
    float cb[6]; bb_empty(cb); int *o = h->ord;
    for (int i = r.b; i < r.e; i++) { float *q = h->bb[o[i]], c[6]; for (int a = 0; a < 3; a++) c[a] = c[a + 3] = q[a] + q[a + 3]; bb_grow(cb, c); }
    float best = BIG; int ba = -1, bs = 0;
    for (int a = 0; a < 3; a++) {
        float w = cb[a + 3] - cb[a]; if (w < 1e-12f) continue;
        float bb[NB][6], k = NB * .9999f / w; int cnt[NB] = {0}; for (int i = 0; i < NB; i++) bb_empty(bb[i]);
        for (int i = r.b; i < r.e; i++) { float *q = h->bb[o[i]]; int s = (int)((q[a] + q[a + 3] - cb[a]) * k); cnt[s]++; bb_grow(bb[s], q); }
        float R[NB], acc[6]; bb_empty(acc); int n = 0;
        for (int i = NB - 1; i > 0; i--) { bb_grow(acc, bb[i]); n += cnt[i]; R[i] = sa(acc) * n; }
        bb_empty(acc); n = 0;
        for (int i = 0; i < NB - 1; i++) { bb_grow(acc, bb[i]); n += cnt[i]; if (!n || n == r.e - r.b) continue; float c = sa(acc) * n + R[i + 1]; if (c < best) best = c, ba = a, bs = i; }
    }
    int m = r.b;
    if (ba < 0) m = (r.b + r.e) / 2;
    else {
        float k = NB * .9999f / (cb[ba + 3] - cb[ba]);
        for (int i = r.b; i < r.e; i++) { float *q = h->bb[o[i]]; if ((int)((q[ba] + q[ba + 3] - cb[ba]) * k) <= bs) { int t = o[i]; o[i] = o[m]; o[m++] = t; } }
    }
    *A = (Range){r.b, m}; *B = (Range){m, r.e}; bb_empty(A->bb); bb_empty(B->bb);
    for (int i = r.b; i < m; i++) bb_grow(A->bb, h->bb[o[i]]);
    for (int i = m; i < r.e; i++) bb_grow(B->bb, h->bb[o[i]]);
    return 1;
}
static void bvh_node(Bvh *h, int me, Range r, PackFn pf) {
    Range q[8]; int n = 1; q[0] = r;
    while (n < 8) {
        int b = -1; float bs = -1;
        for (int i = 0; i < n; i++) if (q[i].e - q[i].b > 4 && sa(q[i].bb) > bs) bs = sa(q[i].bb), b = i;
        if (b < 0) break;
        Range A, B; bvh_split(h, q[b], &A, &B); q[b] = A; q[n++] = B;
    }
    Node *N = &h->n[me];
    for (int i = 0; i < 8; i++) {
        for (int a = 0; a < 3; a++) { N->lo[a][i] = i < n ? q[i].bb[a] : BIG; N->hi[a][i] = i < n ? q[i].bb[a + 3] : -BIG; }
        N->c[i] = 0; if (i >= n) continue;
        if (q[i].e - q[i].b <= 4) {
            int p; 
            #pragma omp atomic capture
            p = h->np++;
            Pack *P = &h->p[p]; memset(P, 0, sizeof *P);
            for (int k = 0; k < 4; k++) { P->id[k] = -1; if (q[i].b + k < q[i].e) pf(h->ord[q[i].b + k], P, k); }
            N->c[i] = ~p;
        } else {
            int c;
            #pragma omp atomic capture
            c = h->nn++;
            h->n[me].c[i] = c; Range s = q[i];
            #pragma omp task if (s.e - s.b > 4000)
            bvh_node(h, c, s, pf);
        }
    }
}
static void bvh_build(Bvh *h, int n, int curves, PrimFn bf, PackFn pf) {
    memset(h, 0, sizeof *h); h->nprim = n; h->curves = curves; if (!n) return;
    h->bb = xmalloc(n * sizeof *h->bb); h->ord = xmalloc(n * 4);
    Range r = {0, n}; bb_empty(r.bb);
    #pragma omp parallel for
    for (int i = 0; i < n; i++) { bf(i, h->bb[i]); h->ord[i] = i; }
    for (int i = 0; i < n; i++) bb_grow(r.bb, h->bb[i]);
    h->n = aligned_alloc(64, ((size_t)(n / 2 + 16) * sizeof(Node) + 63) & ~63ull); h->p = aligned_alloc(64, ((size_t)(n + 16) * sizeof(Pack) + 63) & ~63ull);
    if (!h->n || !h->p) { fprintf(stderr, "out of memory in bvh\n"); exit(3); }
    h->nn = 1;
    #pragma omp parallel
    #pragma omp single
    bvh_node(h, 0, r, pf);
    free(h->bb); free(h->ord); h->bb = 0; h->ord = 0;
}
static void bvh_free(Bvh *h) { free(h->n); free(h->p); memset(h, 0, sizeof *h); }

// Closest hit (any=0) or any hit (any=1). `skip` filters primitives (returns 1 to ignore); may be null.
typedef int (*Skip)(int id, float u, float v, void *ctx);
static int bvh_hit(const Bvh *h, V o, V d, float tmin, Hit *H, int any, Skip skip, void *ctx) {
    if (!h->nn) return 0;
    float O[3] = {o.x, o.y, o.z}, I[3]; float D[3] = {d.x, d.y, d.z};
    for (int a = 0; a < 3; a++) I[a] = 1 / (fabsf(D[a]) < 1e-9f ? copysignf(1e-9f, D[a]) : D[a]);
    struct { int c; float t; } st[128]; int sp = 0, found = 0; st[sp].c = 0; st[sp++].t = tmin;
    while (sp) {
        --sp; if (st[sp].t > H->t) continue;
        int c = st[sp].c;
        if (c >= 0) {
            const Node *N = &h->n[c]; float tn[8];
            const float *nx = I[0] > 0 ? N->lo[0] : N->hi[0], *fx = I[0] > 0 ? N->hi[0] : N->lo[0];
            const float *ny = I[1] > 0 ? N->lo[1] : N->hi[1], *fy = I[1] > 0 ? N->hi[1] : N->lo[1];
            const float *nz = I[2] > 0 ? N->lo[2] : N->hi[2], *fz = I[2] > 0 ? N->hi[2] : N->lo[2];
            unsigned m = 0;
#ifdef __AVX2__
            __m256 ix = _mm256_set1_ps(I[0]), iy = _mm256_set1_ps(I[1]), iz = _mm256_set1_ps(I[2]);
            __m256 ox = _mm256_set1_ps(-O[0] * I[0]), oy = _mm256_set1_ps(-O[1] * I[1]), oz = _mm256_set1_ps(-O[2] * I[2]);
            __m256 a = _mm256_fmadd_ps(_mm256_load_ps(nx), ix, ox), b = _mm256_fmadd_ps(_mm256_load_ps(ny), iy, oy), e = _mm256_fmadd_ps(_mm256_load_ps(nz), iz, oz);
            __m256 p = _mm256_fmadd_ps(_mm256_load_ps(fx), ix, ox), q = _mm256_fmadd_ps(_mm256_load_ps(fy), iy, oy), s = _mm256_fmadd_ps(_mm256_load_ps(fz), iz, oz);
            __m256 lo = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(e, _mm256_set1_ps(tmin)));
            __m256 hi = _mm256_min_ps(_mm256_min_ps(p, q), _mm256_min_ps(s, _mm256_set1_ps(H->t)));
            m = _mm256_movemask_ps(_mm256_cmp_ps(lo, _mm256_mul_ps(hi, _mm256_set1_ps(1.0000004f)), _CMP_LE_OQ)); _mm256_storeu_ps(tn, lo);
#else
            for (int i = 0; i < 8; i++) {
                float a = (nx[i] - O[0]) * I[0], b = (ny[i] - O[1]) * I[1], e = (nz[i] - O[2]) * I[2];
                float p = (fx[i] - O[0]) * I[0], q = (fy[i] - O[1]) * I[1], s = (fz[i] - O[2]) * I[2];
                tn[i] = fmaxf(fmaxf(a, b), fmaxf(e, tmin)); if (tn[i] <= fminf(fminf(p, q), fminf(s, H->t)) * 1.0000004f) m |= 1u << i;
            }
#endif
            int b0 = sp;
            while (m) {
                int i = __builtin_ctz(m), j = sp++; m &= m - 1;
                while (j > b0 && st[j - 1].t < tn[i]) { st[j] = st[j - 1]; j--; }   // nearest ends on top
                st[j].c = N->c[i]; st[j].t = tn[i];
            }
            continue;
        }
        const Pack *P = &h->p[~c]; float T[4], U[4], W[4];
        if (!h->curves) {
            #pragma omp simd
            for (int i = 0; i < 4; i++) {
                float px = D[1] * P->e2[2][i] - D[2] * P->e2[1][i], py = D[2] * P->e2[0][i] - D[0] * P->e2[2][i], pz = D[0] * P->e2[1][i] - D[1] * P->e2[0][i];
                float det = P->e1[0][i] * px + P->e1[1][i] * py + P->e1[2][i] * pz, inv = 1 / (fabsf(det) < 1e-20f ? 1e-20f : det);
                float tx = O[0] - P->a[0][i], ty = O[1] - P->a[1][i], tz = O[2] - P->a[2][i];
                float u = (tx * px + ty * py + tz * pz) * inv;
                float qx = ty * P->e1[2][i] - tz * P->e1[1][i], qy = tz * P->e1[0][i] - tx * P->e1[2][i], qz = tx * P->e1[1][i] - ty * P->e1[0][i];
                float v = (D[0] * qx + D[1] * qy + D[2] * qz) * inv, t = (P->e2[0][i] * qx + P->e2[1][i] * qy + P->e2[2][i] * qz) * inv;
                U[i] = u; W[i] = v; T[i] = (u >= -1e-6f && v >= -1e-6f && u + v <= 1.000002f && fabsf(det) > 1e-20f) ? t : BIG;
            }
        } else {
            #pragma omp simd
            for (int i = 0; i < 4; i++) {   // ray-facing ribbon: closest approach of ray and segment axis
                float ux = P->e2[0][i], uy = P->e2[1][i], uz = P->e2[2][i];
                float nx = D[1] * uz - D[2] * uy, ny = D[2] * ux - D[0] * uz, nz = D[0] * uy - D[1] * ux, nn = nx * nx + ny * ny + nz * nz + 1e-24f;
                float wx = P->a[0][i] - O[0], wy = P->a[1][i] - O[1], wz = P->a[2][i] - O[2];
                float mx = wy * D[2] - wz * D[1], my = wz * D[0] - wx * D[2], mz = wx * D[1] - wy * D[0];
                float s = (mx * nx + my * ny + mz * nz) / nn; s = s < 0 ? 0 : s > 1 ? 1 : s;
                float qx = wx + ux * s, qy = wy + uy * s, qz = wz + uz * s, t = qx * D[0] + qy * D[1] + qz * D[2];
                float ex = qx - D[0] * t, ey = qy - D[1] * t, ez = qz - D[2] * t, r = P->e1[0][i] + (P->e1[1][i] - P->e1[0][i]) * s;
                float d2 = ex * ex + ey * ey + ez * ez; float side = (nx * ex + ny * ey + nz * ez);
                U[i] = s; W[i] = copysignf(sqrtf(d2) / (r + 1e-12f), side); T[i] = d2 < r * r ? t : BIG;
            }
        }
        for (int i = 0; i < 4; i++) if (P->id[i] >= 0 && T[i] > tmin && T[i] < H->t) {
            if (skip && skip(P->id[i], U[i], W[i], ctx)) continue;
            H->t = T[i]; H->u = U[i]; H->v = W[i]; H->id = P->id[i]; found = 1; if (any) return 1;
        }
    }
    return found;
}
static V tri_closest(V p, V a, V ab, V ac, float *u, float *v) {   // Ericson, Real-Time Collision Detection, 5.1.5
    V ap = sub(p, a); float d1 = dot(ab, ap), d2 = dot(ac, ap); *u = *v = 0;
    if (d1 <= 0 && d2 <= 0) return a;
    V bp = sub(ap, ab); float d3 = dot(ab, bp), d4 = dot(ac, bp); if (d3 >= 0 && d4 <= d3) { *u = 1; return add(a, ab); }
    float vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) { *u = d1 / (d1 - d3); return mad(a, ab, *u); }
    V cp = sub(ap, ac); float d5 = dot(ab, cp), d6 = dot(ac, cp); if (d6 >= 0 && d5 <= d6) { *v = 1; return add(a, ac); }
    float vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) { *v = d2 / (d2 - d6); return mad(a, ac, *v); }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { float w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); *u = 1 - w; *v = w; return mad(add(a, ab), sub(ac, ab), w); }
    float s = 1 / (va + vb + vc); *u = vb * s; *v = vc * s; return add(a, add(mul(ab, *u), mul(ac, *v)));
}
static int bvh_closest(const Bvh *h, V p, float maxd, Hit *H, V *q, Skip skip, void *ctx) {
    float best = maxd * maxd, O[3] = {p.x, p.y, p.z}; int st[256], sp = 0, found = 0; float sd[256]; st[0] = 0; sd[sp++] = 0;
    while (sp) {
        --sp; if (sd[sp] >= best) continue; int c = st[sp];
        if (c >= 0) {
            const Node *N = &h->n[c]; int b0 = sp;
            for (int i = 0; i < 8; i++) {
                if (N->lo[0][i] > N->hi[0][i]) continue; float d = 0;
                for (int a = 0; a < 3; a++) { float e = fmaxf(0, fmaxf(N->lo[a][i] - O[a], O[a] - N->hi[a][i])); d += e * e; }
                if (d < best) { int j = sp++; while (j > b0 && sd[j - 1] < d) { sd[j] = sd[j - 1]; st[j] = st[j - 1]; j--; } sd[j] = d; st[j] = N->c[i]; }
            }
            continue;
        }
        const Pack *P = &h->p[~c];
        for (int i = 0; i < 4; i++) if (P->id[i] >= 0) {
            float u, v; V x = tri_closest(p, v3(P->a[0][i], P->a[1][i], P->a[2][i]), v3(P->e1[0][i], P->e1[1][i], P->e1[2][i]), v3(P->e2[0][i], P->e2[1][i], P->e2[2][i]), &u, &v);
            float d = dot(sub(x, p), sub(x, p)); if (d >= best || (skip && skip(P->id[i], u, v, ctx))) continue;
            best = d; H->u = u; H->v = v; H->id = P->id[i]; H->t = sqrtf(d); *q = x; found = 1;
        }
    }
    return found;
}
