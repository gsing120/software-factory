// Clip mode: one scene, loaded and groomed once, then posed and traced picture after picture. MIT, clean-room.
//   rattle_pt --basis  job.bin   basis.bin   subdivide expression offsets onto a render mesh (a linear map, so blending them is exact)
//   rattle_pt --clip   scene.cfg clip.txt    pose and trace every frame listed; writes <prefix>.hdr and <prefix>.rgb
//   rattle_pt --develop scene.cfg list.txt   average each picture with its neighbours where they agree, then develop to .dev.rgb
// Hair keeps its identity because it is grown once: every strand is tied to the skin triangle it grew on and rides on it.
#pragma once
#include "groom2.h"
static void *slurp(const char *path, size_t *n) { FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); } fseek(f, 0, SEEK_END); *n = ftell(f); rewind(f); char *p = xmalloc(*n + 1); rd(p, *n, f, path); p[*n] = 0; fclose(f); return p; }

// ---------------------------------------------------------------- 1. offsets through Catmull-Clark, same rules and same vertex order as human_opus56.catmull_clark
typedef struct { int nv, nq, (*q)[4]; V *f; int nf; } Quads;   // f: nf fields of nv vectors, one after the other
static void cc_level(Quads *m) {
    int nv = m->nv, nq = m->nq, cap = 1; while (cap < nq * 8) cap *= 2; int *key = xmalloc(cap * 4), (*qe)[4] = xmalloc(nq * 16), (*ends)[2] = xmalloc((size_t)nq * 32), *ecount = xmalloc((size_t)nq * 16), ne = 0; memset(key, -1, cap * 4);
    for (int i = 0; i < nq; i++) for (int k = 0; k < 4; k++) {
        int a = m->q[i][k], b = m->q[i][(k + 1) & 3], lo = a < b ? a : b, hi = a < b ? b : a; uint32_t h = hash32((uint32_t)lo * 73856093u ^ (uint32_t)hi * 19349663u) & (cap - 1);
        while (key[h] >= 0) { int *e = ends[key[h]]; int x = e[0] < e[1] ? e[0] : e[1], y = e[0] < e[1] ? e[1] : e[0]; if (x == lo && y == hi) break; h = (h + 1) & (cap - 1); }
        if (key[h] < 0) { key[h] = ne; ends[ne][0] = a; ends[ne][1] = b; ecount[ne++] = 0; } qe[i][k] = key[h]; ecount[key[h]]++;
    }
    int nn = nv + ne + nq, (*Q)[4] = xmalloc((size_t)nq * 64); V *F = xmalloc((size_t)nn * m->nf * sizeof(V)); float *cf_ = calloc(nv, 4), *cm = calloc(nv, 4), *cr = calloc(nv, 4);
    for (int i = 0; i < nq; i++) for (int k = 0; k < 4; k++) cf_[m->q[i][k]]++;
    for (int e = 0; e < ne; e++) for (int k = 0; k < 2; k++) { cm[ends[e][k]]++; if (ecount[e] != 2) cr[ends[e][k]]++; }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < m->nf; c++) {
        const V *p = m->f + (size_t)c * nv; V *o = F + (size_t)c * nn, *fp = o + nv + ne, *es = calloc(ne, sizeof(V)), *sf = calloc(nv, sizeof(V)), *sm = calloc(nv, sizeof(V)), *sr = calloc(nv, sizeof(V));
        for (int i = 0; i < nq; i++) { int *q = m->q[i]; fp[i] = mul(add(add(p[q[0]], p[q[1]]), add(p[q[2]], p[q[3]])), .25f); for (int k = 0; k < 4; k++) { sf[q[k]] = add(sf[q[k]], fp[i]); es[qe[i][k]] = add(es[qe[i][k]], fp[i]); } }
        for (int e = 0; e < ne; e++) { int a = ends[e][0], b = ends[e][1]; V mid = mul(add(p[a], p[b]), .5f); o[nv + e] = ecount[e] == 2 ? mul(add(mul(mid, 2), es[e]), .25f) : mid; sm[a] = add(sm[a], mid); sm[b] = add(sm[b], mid); if (ecount[e] != 2) sr[a] = add(sr[a], mid), sr[b] = add(sr[b], mid); }
        for (int i = 0; i < nv; i++) o[i] = !cf_[i] ? p[i] : cr[i] ? add(mul(p[i], .5f), mul(sr[i], .5f / cr[i])) : mul(add(add(mul(sf[i], 1 / cf_[i]), mul(sm[i], 2 / cm[i])), mul(p[i], cf_[i] - 3)), 1 / cf_[i]);
        free(es); free(sf); free(sm); free(sr);
    }
    for (int i = 0; i < nq; i++) { int *q = m->q[i], *e = qe[i], c = nv + ne + i, e0 = nv + e[0], e1 = nv + e[1], e2 = nv + e[2], e3 = nv + e[3], r[4][4] = {{q[0], e0, c, e3}, {e0, q[1], e1, c}, {c, e1, q[2], e2}, {e3, c, e2, q[3]}}; memcpy(Q[i * 4], r, 64); }
    free(m->q); free(m->f); free(key); free(qe); free(ends); free(ecount); free(cf_); free(cm); free(cr); m->nv = nn; m->nq = nq * 4; m->q = Q; m->f = F;
}
// job: int nv nq levels nfields, char mesh[256], quads, fields (field 0 is the resting shape). basis: int nfields-1 nv, weld[nv], then per field int n, idx[n], V d[n]
static int basis_make(const char *job, const char *out) {
    size_t len_; char *raw = slurp(job, &len_); int *h = (int *)raw; Quads m = {h[0], h[1], 0, 0, h[3]}; const char *mesh = raw + 16; char *at = raw + 272; m.q = xmalloc((size_t)m.nq * 16); memcpy(m.q, at, (size_t)m.nq * 16); at += (size_t)m.nq * 16; size_t fb = (size_t)m.nv * m.nf * sizeof(V); m.f = xmalloc(fb); memcpy(m.f, at, fb);
    for (int i = 0; i < h[2]; i++) cc_level(&m); mesh_load(mesh, 0);
    int *weld = xmalloc(nV * 4), j = 0; memset(weld, -1, nV * 4); float worst = 0;   // the render mesh keeps an ordered subset of the quads: walk both lists together
    for (int i = 0; i < m.nq && j < nT / 2; i++) { int c[4] = {TI[j * 2][0], TI[j * 2][1], TI[j * 2][2], TI[j * 2 + 1][2]}; float e = 0; for (int k = 0; k < 4; k++) { V d = sub(VP[c[k]], m.f[m.q[i][k]]); e = fmaxf(e, dot(d, d)); } if (e > 4e-12f) continue; for (int k = 0; k < 4; k++) weld[c[k]] = m.q[i][k]; worst = fmaxf(worst, e); j++; }
    if (j != nT / 2) { fprintf(stderr, "only %d of %d quads of %s were found again\n", j, nT / 2, mesh); return 2; }
    FILE *f = fopen(out, "wb"); if (!f) return 2; int nc = m.nf - 1; fwrite(&nc, 4, 1, f); fwrite(&nV, 4, 1, f); fwrite(weld, 4, nV, f); int *id = xmalloc(nV * 4); V *d = xmalloc(nV * sizeof(V)); long long kept = 0;
    for (int c = 1; c <= nc; c++) { int n = 0; const V *q = m.f + (size_t)c * m.nv; for (int i = 0; i < nV; i++) { V x = q[weld[i]]; if (dot(x, x) > 1e-14f) { id[n] = i; d[n++] = x; } } fwrite(&n, 4, 1, f); fwrite(id, 4, n, f); fwrite(d, sizeof(V), n, f); kept += n; }   // a tenth of a micrometre is nothing
    fclose(f); printf("{\"vertices\":%d,\"fields\":%d,\"offsets\":%lld,\"rest_error_um\":%.4f}\n", nV, nc, kept, sqrtf(worst) * 1e6f); return 0;
}

// ---------------------------------------------------------------- 2. posing
enum { G_BODY, G_SKIN, G_HEAD, G_EYEL, G_EYER, NGRP };
typedef struct { float m[12]; } Mat;
static inline V mat_p(const Mat *a, V p) { const float *m = a->m; return v3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3], m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7], m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]); }
static inline V mat_v(const Mat *a, V p) { const float *m = a->m; return v3(m[0] * p.x + m[1] * p.y + m[2] * p.z, m[4] * p.x + m[5] * p.y + m[6] * p.z, m[8] * p.x + m[9] * p.y + m[10] * p.z); }
typedef struct { int rec, grp, nc, nv, nw, *weld, *n, **id; V **d, *rest, *restn; float *blood_ema; int blood_ready; } Part;
typedef struct { int v, e; float gap; } Lid;
typedef struct { Mat eye[2]; V axis[2], turn, shift, pivot, cam, target, focus; float breath, w[96]; } Pose;
static Part PT[24]; static int nPT, NCH; static Lid *LID; static int nLID; static V AXIS0[2];
typedef struct { int tri, set; float u, v; V o, t, b, n; } Bind;
static Bind *BD; static Seg *SG0;

static float ball_at(int e, V dir, V axis) {   // distance from the eye centre to the wet surface: sclera, or the steeper cornea around the gaze axis
    float k = EYER / .01565f, R = .0083f * k, seat = .008722f * k, c = dot(dir, axis), q = R * R - seat * seat * (1 - c * c); (void)e; return c > 0 && q > 0 ? fmaxf(EYER, seat * c + sqrtf(q)) : EYER;
}
static float head_part(V p) { return smooth(1.492f, 1.556f, p.z - p.y / 3); }   // 0 at the collar, 1 from the jaw line up: the neck takes the bend, the face stays rigid
static V breathe(V p, float a) {   // chest rises and comes forward; fades out up the neck, and is one field for skin and cloth, so the collar cannot be crossed
    float s = 1 - head_part(p), low = smooth(1.52f, 1.40f, p.z); return add(p, mul(v3(p.x * 1.2f, -.45f * low - .15f, 1), a * s));
}
static V head_move(V p, const Pose *q, float w) { float a = len(q->turn) * w; V r = sub(p, q->pivot); if (a > 1e-9f) r = rot(r, norm(q->turn), a); return add(add(r, q->pivot), mul(q->shift, w)); }
static void part_normals(const Part *P) {
    int v0 = MREC[P->rec].v0, t0 = MREC[P->rec].t0, nq = MREC[P->rec].nt / 2; V *acc = calloc(P->nw, sizeof(V)); if (!acc) exit(3);
    for (int i = 0; i < nq; i++) { int *a = TI[t0 + i * 2], *b = TI[t0 + i * 2 + 1], c[4] = {a[0], a[1], a[2], b[2]}; V n = cross(sub(VP[c[2]], VP[c[0]]), sub(VP[c[3]], VP[c[1]])); for (int k = 0; k < 4; k++) { V *s = &acc[P->weld[c[k] - v0]]; *s = add(*s, n); } }
    #pragma omp parallel for
    for (int i = 0; i < P->nv; i++) { V n = acc[P->weld[i]]; float l = len(n); VN[v0 + i] = l > 0 ? mul(n, 1 / l) : P->restn[i]; } free(acc);
}
static void quad_strain(V p0, V p1, V p2, V p3, V P0, V P1, V P2, V P3, float *area_log, float *shear_log) {   // Helium 2x2 right Cauchy-Green Hencky shear
    V U = mul(add(sub(P1, P0), sub(P2, P3)), .5f), W = mul(add(sub(P3, P0), sub(P2, P1)), .5f); float a = len(U);
    if (a < 1e-7f) { *area_log = 0; *shear_log = 0; return; }
    V T0 = mul(U, 1.f / a), N = cross(U, W); float nlen = len(N); if (nlen < 1e-12f) { *area_log = 0; *shear_log = 0; return; }
    V T1 = cross(mul(N, 1.f / nlen), T0); float b = dot(W, T0), c = dot(W, T1); if (fabsf(c) < 1e-7f) { *area_log = 0; *shear_log = 0; return; }
    V u = mul(add(sub(p1, p0), sub(p2, p3)), .5f), w = mul(add(sub(p3, p0), sub(p2, p1)), .5f);
    V f0 = mul(u, 1.f / a), f1 = mul(sub(w, mul(f0, b)), 1.f / c);
    float c00 = dot(f0, f0), c11 = dot(f1, f1), c01 = dot(f0, f1), det = c00 * c11 - c01 * c01;
    if (det < 1e-12f) { *area_log = 0; *shear_log = 0; return; }
    float J = sqrtf(det); *area_log = logf(clampf(J, .35f, 2.8f));
    float x = fmaxf(1.f, (c00 + c11) / (2.f * J)); *shear_log = clampf(logf(x + sqrtf(fmaxf(0.f, x * x - 1.f))), 0.f, .80f);
}
static void part_pose(Part *P, const Pose *q, int reset_ema) {
    int v0 = MREC[P->rec].v0; V *p = VP + v0; memcpy(p, P->rest, P->nv * sizeof(V));
    for (int c = 0; c < P->nc; c++) { float w = q->w[c]; if (fabsf(w) < 1e-6f) continue; const int *id = P->id[c]; const V *d = P->d[c]; int n = P->n[c];
        for (int i = 0; i < n; i++) p[id[i]] = mad(p[id[i]], d[i], w); }   // on purpose not parallel: ten milliseconds of work, and on a busy box every barrier can cost as much
    if (P->grp == G_EYEL || P->grp == G_EYER) { const Mat *m = &q->eye[P->grp == G_EYER];
        #pragma omp parallel for
        for (int i = 0; i < P->nv; i++) { p[i] = head_move(mat_p(m, p[i]), q, 1); V n = mat_v(m, P->restn[i]); float a = len(q->turn); VN[v0 + i] = a > 1e-9f ? rot(n, norm(q->turn), a) : n; } return; }
    if (P->grp == G_SKIN) for (int i = 0; i < nLID; i++) { Lid *l = &LID[i]; if (l->v < v0 || l->v >= v0 + P->nv) continue; V c = EYEC[l->e], r = sub(VP[l->v], c); float d = len(r), need = ball_at(l->e, mul(r, 1 / d), q->axis[l->e]) + l->gap; if (d < need) VP[l->v] = mad(c, r, need / d); }   // a closing lid slides over the ball, it does not cut through it
    #pragma omp parallel for
    for (int i = 0; i < P->nv; i++) p[i] = P->grp == G_BODY ? breathe(p[i], q->breath) : P->grp == G_HEAD ? head_move(p[i], q, 1) : head_move(breathe(p[i], q->breath), q, head_part(P->rest[i]));
    if (P->grp == G_BODY) memcpy(VN + v0, P->restn, P->nv * sizeof(V)); else part_normals(P);   // a breath bends cloth by less than a thousandth: keep its own normals
    if (P->grp == G_SKIN) {   // deformation field: log(area posed / area rest) per welded vertex, shading via tri_stretch. Round7 shear+blood EMA only when deform_shear/blood_lag set; both 0 = exact old path, clip unchanged.
        int t0 = MREC[P->rec].t0, nq = MREC[P->rec].nt / 2; float *acc = calloc(P->nw, 4), *sh_acc = calloc(P->nw, 4), *wsum = calloc(P->nw, 4); if (!acc || !sh_acc || !wsum) exit(3);
        int ext = DEFORM_SHEAR > 0 || BLOOD_LAG > 0; if (ext) { vext_ensure(nV); if (!P->blood_ema) { P->blood_ema = calloc(P->nw, 4); if (!P->blood_ema) exit(3); P->blood_ready = 0; } }
        for (int i = 0; i < nq; i++) { int *a = TI[t0 + i * 2], *b = TI[t0 + i * 2 + 1], c[4] = {a[0], a[1], a[2], b[2]};
            float rest = len(cross(sub(P->rest[c[2] - v0], P->rest[c[0] - v0]), sub(P->rest[c[3] - v0], P->rest[c[1] - v0])));
            if (rest < 1e-12f) continue; float lg, sh = 0;
            if (ext) quad_strain(VP[c[0]], VP[c[1]], VP[c[2]], VP[c[3]], P->rest[c[0] - v0], P->rest[c[1] - v0], P->rest[c[2] - v0], P->rest[c[3] - v0], &lg, &sh);
            else { float posed = len(cross(sub(VP[c[2]], VP[c[0]]), sub(VP[c[3]], VP[c[1]]))); lg = logf(fmaxf(.35f, fminf(2.8f, posed / rest))); }
            for (int k = 0; k < 4; k++) { int w = P->weld[c[k] - v0]; acc[w] += lg * rest; sh_acc[w] += sh * rest; wsum[w] += rest; } }
        if (ext) { int init_now = reset_ema || !P->blood_ready || BLOOD_LAG <= 0 || CLIP_DT <= 0;
            for (int w = 0; w < P->nw; w++) { float al = wsum[w] > 0 ? clampf(acc[w] / wsum[w], -.55f, .55f) : 0, sh = wsum[w] > 0 ? clampf(sh_acc[w] / wsum[w], 0.f, .80f) : 0;
                float target = clampf(-.85f * al + .35f * sh, -.60f, .70f);   // signed flush: compression/shear flush, stretch blanch
                if (init_now) P->blood_ema[w] = target;
                else { float prev = P->blood_ema[w], tau = target < prev ? TAU_BLANCH : TAU_FLUSH, kk = 1.f - expf(-CLIP_DT / fmaxf(tau, 1e-3f)); P->blood_ema[w] = prev + kk * (target - prev); } }
            P->blood_ready = 1; }
        for (int i = 0; i < P->nv; i++) { int w = P->weld[i]; VST[v0 + i] = wsum[w] > 0 ? clampf(acc[w] / wsum[w], -.55f, .55f) : 0;
            if (ext) { VSH[v0 + i] = wsum[w] > 0 ? clampf(sh_acc[w] / wsum[w], 0.f, .80f) : 0; VBL[v0 + i] = P->blood_ema[w]; } }
        free(acc); free(sh_acc); free(wsum); }
}
static void frame_of(int t, float u, float v, V *o, V *a, V *b, V *n) { *o = tri_mix(VP, (Hit){0, u, v, t}); *n = tri_ng(t); *a = norm(ortho(sub(VP[TI[t][1]], VP[TI[t][0]]), *n)); *b = cross(*n, *a); }
static void strands_bind(void) {   // once, in the resting pose the groom was grown in
    SG0 = xmalloc(nSG * sizeof *SG0); memcpy(SG0, SG, nSG * sizeof *SG0); BD = xmalloc(nST * sizeof *BD); int *first = xmalloc(nST * 4); for (int i = nSG - 1; i >= 0; i--) first[SG[i].s] = i;
    #pragma omp parallel for schedule(dynamic, 512)
    for (int i = 0; i < nST; i++) { Bind *b = &BD[i]; b->set = ST[i].kind == K_FUZZ ? S_CLOTH : S_SKIN; Hit h = {BIG, 0, 0, -1}; V q; if (!bvh_closest(&B[b->set], SG[first[i]].a, .02f, &h, &q, 0, 0)) { b->tri = -1; continue; } b->tri = h.id; b->u = h.u; b->v = h.v; frame_of(h.id, h.u, h.v, &b->o, &b->t, &b->b, &b->n); }
    free(first);
}
static void strands_carry(void) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nSG; i++) { const Bind *b = &BD[SG[i].s]; if (b->tri < 0) continue; V o, t, s, n; frame_of(b->tri, b->u, b->v, &o, &t, &s, &n); const Seg *g = &SG0[i]; for (int k = 0; k < 2; k++) { V r = sub(k ? g->b : g->a, b->o); V p = add(o, add(add(mul(t, dot(r, b->t)), mul(s, dot(r, b->b))), mul(n, dot(r, b->n)))); if (k) SG[i].b = p; else SG[i].a = p; } }
}
static void refit(Bvh *h, int me, PrimFn bf, PackFn pf, float out[6], int depth) {   // same tree, new boxes: poses differ by millimetres
    Node *N = &h->n[me]; float bb[8][6]; bb_empty(out);
    for (int i = 0; i < 8; i++) { bb_empty(bb[i]); if (N->lo[0][i] >= BIG) continue; int c = N->c[i];
        if (c < 0) { Pack *P = &h->p[~c]; for (int k = 0; k < 4; k++) if (P->id[k] >= 0) { float q[6]; int id = P->id[k]; pf(id, P, k); bf(id, q); bb_grow(bb[i], q); } }
        else {
            #pragma omp task shared(bb) firstprivate(i, c) if (depth < 4)
            refit(h, c, bf, pf, bb[i], depth + 1);
        } }
    #pragma omp taskwait
    for (int i = 0; i < 8; i++) { if (N->lo[0][i] >= BIG) continue; for (int a = 0; a < 3; a++) { N->lo[a][i] = bb[i][a]; N->hi[a][i] = bb[i][a + 3]; } bb_grow(out, bb[i]); }
}
static void refit_all(Bvh *h, PrimFn bf, PackFn pf) {
    if (!h->nn) return; float o[6]; build_off = 0;
    #pragma omp parallel
    #pragma omp single
    refit(h, 0, bf, pf, o, 0);
}
static void part_load(const char *line) {   // part <group> <mesh path> <basis path or ->
    char g[16], mesh[256], bas[256]; if (sscanf(line, "%15s %255s %255s", g, mesh, bas) != 3 || nPT == 24) { fprintf(stderr, "bad part: %s\n", line); exit(2); }
    static const char *NAME[NGRP] = {"body", "skin", "head", "eye_l", "eye_r"}; Part *P = &PT[nPT++]; memset(P, 0, sizeof *P); P->grp = -1; for (int i = 0; i < NGRP; i++) if (!strcmp(g, NAME[i])) P->grp = i; P->rec = -1; for (int i = 0; i < nMREC; i++) if (!strcmp(MREC[i].path, mesh)) P->rec = i; if (P->grp < 0 || P->rec < 0) { fprintf(stderr, "unknown group or mesh: %s\n", line); exit(2); }
    int v0 = MREC[P->rec].v0; P->nv = P->nw = MREC[P->rec].nv; P->rest = xmalloc(P->nv * sizeof(V)); P->restn = xmalloc(P->nv * sizeof(V)); memcpy(P->rest, VP + v0, P->nv * sizeof(V)); memcpy(P->restn, VN + v0, P->nv * sizeof(V)); P->weld = xmalloc(P->nv * 4); for (int i = 0; i < P->nv; i++) P->weld[i] = i;
    if (!strcmp(bas, "-")) return; size_t n; char *raw = slurp(bas, &n), *at = raw + 8; int *h = (int *)raw; if (h[1] != P->nv) { fprintf(stderr, "%s is for another mesh\n", bas); exit(2); } P->nc = h[0]; memcpy(P->weld, at, P->nv * 4); at += P->nv * 4; P->nw = 0; for (int i = 0; i < P->nv; i++) if (P->weld[i] >= P->nw) P->nw = P->weld[i] + 1;
    P->n = xmalloc(P->nc * 4); P->id = xmalloc(P->nc * sizeof(int *)); P->d = xmalloc(P->nc * sizeof(V *)); for (int c = 0; c < P->nc; c++) { P->n[c] = *(int *)at; at += 4; P->id[c] = (int *)at; at += P->n[c] * 4; P->d[c] = (V *)at; at += P->n[c] * sizeof(V); } if (P->nc > NCH) NCH = P->nc;
}
static void lids_find(void) {
    int cap = 0; for (int i = 0; i < nPT; i++) if (PT[i].grp == G_SKIN) { int v0 = MREC[PT[i].rec].v0; for (int v = v0; v < v0 + PT[i].nv; v++) for (int e = 0; e < 2; e++) { V r = sub(VP[v], EYEC[e]); float d = len(r); if (EYER <= 0 || d > EYER + .012f || r.y > 0) continue; if (nLID == cap) LID = xrealloc(LID, (cap = cap * 2 + 1024) * sizeof *LID); float gap = d - ball_at(e, mul(r, 1 / d), AXIS0[e]); LID[nLID++] = (Lid){v, e, fminf(gap, .00012f)}; } }
}
static int pose_read(char *s, Pose *q, char *name) {   // frame <prefix> seed eyes(24) axes(6) turn(3) shift(3) pivot(3) cam(3) target(3) focus(3) breath weights...
    int used = 0, seed = 0; if (sscanf(s, "%255s %d%n", name, &seed, &used) != 2) return -1; s += used; float f[49 + 96 + 8]; int n = 0; char *e; for (; n < 153; n++) { f[n] = strtof(s, &e); if (e == s) break; s = e; } if (n < 49 + NCH) { fprintf(stderr, "frame %s has %d numbers, needs %d\n", name, n, 49 + NCH); exit(2); }
    memset(q, 0, sizeof *q); memcpy(q->eye, f, 96); memcpy(q->axis, f + 24, 24); V *v[6] = {&q->turn, &q->shift, &q->pivot, &q->cam, &q->target, &q->focus}; for (int i = 0; i < 6; i++) memcpy(v[i], f + 30 + 3 * i, 12); q->breath = f[48]; for (int i = 0; i < NCH; i++) q->w[i] = f[49 + i]; if (n >= 49 + NCH + 8) for (int i = 0; i < 8; i++) WR[i] = f[49 + NCH + i]; return seed;   // round 4: how hard the folds are pulled
}
static void mesh_dump(const char *path, int r) { FILE *f = fopen(path, "wb"); if (!f) exit(2); int v0 = MREC[r].v0, h[2] = {MREC[r].nv, MREC[r].nt}; fwrite(h, 4, 2, f); fwrite(VP + v0, sizeof(V), h[0], f); fwrite(VN + v0, sizeof(V), h[0], f); fwrite(VT + v0, 8, h[0], f); fwrite(VA + v0, 16, h[0], f); for (int i = 0; i < h[1]; i++) { int t[3]; for (int k = 0; k < 3; k++) t[k] = TI[MREC[r].t0 + i][k] - v0; fwrite(t, 4, 3, f); } fclose(f); }
static int clip_run(const char *cfg, const char *list) {
    double t0 = omp_get_wtime(); int bad = setup(cfg); if (bad) return bad; CLIP_ON = 1; size_t n; char *text = slurp(list, &n), *save = 0; int grown = 0, lids = 0, still = 0; float last = 0; double t1 = omp_get_wtime(); AXIS0[0] = AXIS0[1] = v3(0, -1, 0);
    for (char *l = strtok_r(text, "\n", &save); l; l = strtok_r(0, "\n", &save)) {
        if (!strncmp(l, "part ", 5)) { part_load(l + 5); continue; }
        if (!strncmp(l, "axes ", 5)) { sscanf(l + 5, "%f %f %f %f %f %f", &AXIS0[0].x, &AXIS0[0].y, &AXIS0[0].z, &AXIS0[1].x, &AXIS0[1].y, &AXIS0[1].z); continue; }
        int only = !strncmp(l, "mesh ", 5); if (!only && strncmp(l, "frame ", 6)) continue;   // mesh: write the posed parts instead of a picture
        if (!lids++) { for (int e = 0; e < 2; e++) { Cfg *g = cfg_at("eye", e); if (g && g->n > 3) EYEC[e] = v3(g->v[0], g->v[1], g->v[2]), EYER = g->v[3]; } lids_find(); }
        char out[256]; Pose q; int seed = pose_read(l + (only ? 5 : 6), &q, out); if (seed < 0) return 2; if (!only && !grown) { grow(); strands_bind(); grown = 1; printf("{\"load_s\":%.2f,\"groom_once_s\":%.2f}\n", t1 - t0, omp_get_wtime() - t1); fflush(stdout); }
        double a = omp_get_wtime(); for (int i = 0; i < nPT; i++) if (PT[i].grp != G_BODY || !still || q.breath != last) part_pose(&PT[i], &q, !still); double b = omp_get_wtime(); 
        if (only) { char p[300]; for (int i = 0; i < nPT; i++) { snprintf(p, sizeof p, "%s.%d.mesh", out, i); mesh_dump(p, PT[i].rec); } printf("{\"pose_ms\":%.2f,\"write_ms\":%.2f}\n", (b - a) * 1e3, (omp_get_wtime() - b) * 1e3); fflush(stdout); still = 0; continue; }
        strands_carry(); double c = omp_get_wtime(); for (int s = 0; s < NSET; s++) if (s != S_CLOTH || !still || q.breath != last) refit_all(&B[s], tri_bb, tri_pack); refit_all(&BH, seg_bb, seg_pack); still = 1; last = q.breath; camera_set(q.cam, q.target, q.focus); SEED_ADD = seed; double d = omp_get_wtime();
        printf("{\"pose_ms\":%.2f,\"strands_ms\":%.2f,\"refit_ms\":%.2f}\n", (b - a) * 1e3, (c - b) * 1e3, (d - c) * 1e3); bad = shoot(out, d, d, d); if (bad) return bad;
    }
    for (int i = 0; i < nPT; i++) { free(PT[i].blood_ema); PT[i].blood_ema = 0; } vext_free();
    return 0;
}

// ---------------------------------------------------------------- 3. averaging over time
static float *log_guide(const V *im, int N) { float *g = xmalloc((size_t)N * 12); for (int i = 0; i < N; i++) { g[i * 3] = logf(fmaxf(0, im[i].x) + .02f); g[i * 3 + 1] = logf(fmaxf(0, im[i].y) + .02f); g[i * 3 + 2] = logf(fmaxf(0, im[i].z) + .02f); } return g; }
static float noise_between(const float *a, const float *b, int N) {   // robust: what most pixels, which did not move, differ by
    int bin[2000] = {0}, m = 0, i = 0; for (int k = 0; k < N * 3; k += 3) { float d = fabsf(a[k + 1] - b[k + 1]); bin[d >= 1 ? 1999 : (int)(d * 2000)]++; m++; } for (int s = 0; i < 2000; i++) if ((s += bin[i]) * 2 >= m) break; return fmaxf(.004f, (i + 1) / 2000.f / .6745f);
}
static float *local_noise(const float *g, float floor2) {   // squared noise of the difference of two such pictures around each pixel: how much a pixel departs from its four neighbours, averaged over 7x7
    int N = W_ * H_; float *e = calloc(N, 4), *o = xmalloc(N * 4); if (!e) exit(3);
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int y = 1; y < H_ - 1; y++) for (int x = 1; x < W_ - 1; x++) { const float *c = g + ((size_t)y * W_ + x) * 3, *u = c - W_ * 3, *d = c + W_ * 3; float s = 0; for (int j = 0; j < 3; j++) s += sq(c[j] - .25f * (c[j - 3] + c[j + 3] + u[j] + d[j])); e[y * W_ + x] = s / 3; }
        #pragma omp for schedule(static)
        for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) { float s = 0; int m = 0; for (int Y = y < 3 ? 0 : y - 3; Y <= y + 3 && Y < H_; Y++) for (int X = x < 3 ? 0 : x - 3; X <= x + 3 && X < W_; X++) s += e[Y * W_ + X], m++; o[y * W_ + x] = fmaxf(floor2, 1.6f * s / m); }
    }
    free(e); return o;
}
static void gather(const float *g, const float *h, const V *im, V *got, float *wt, const float *noise, float k, int R) {   // add the neighbour picture, shifted by up to R pixels, wherever its 5x5 patch says it shows the same thing
    const int D = 2 * R + 1;
    #pragma omp parallel
    {   // one region for the whole picture; each thread keeps its own few rows
        float *d2 = xmalloc((size_t)W_ * 5 * D * D * 4); int have[5] = {-1, -1, -1, -1, -1};
        #pragma omp for schedule(static)
        for (int y = 0; y < H_; y++) {
            for (int Y = y - 2; Y <= y + 2; Y++) { int slot = ((Y % 5) + 5) % 5; if (Y < 0 || Y >= H_ || have[slot] == Y) continue; have[slot] = Y; float *row = d2 + (size_t)slot * W_ * D * D;
                for (int x = 0; x < W_; x++) { const float *a = g + ((size_t)Y * W_ + x) * 3; for (int q = 0; q < D * D; q++) { int X = x + q % D - R, Z = Y + q / D - R; float d = 9; if (X >= 0 && Z >= 0 && X < W_ && Z < H_) { const float *b = h + ((size_t)Z * W_ + X) * 3; d = (sq(a[0] - b[0]) + sq(a[1] - b[1]) + sq(a[2] - b[2])) / 3; } row[(size_t)x * D * D + q] = d; } } }
            for (int x = 0; x < W_; x++) {
                float best = BIG, s2 = noise[y * W_ + x]; int arg = 0;
                for (int q = 0; q < D * D; q++) { float s = 0; int m = 0; for (int Y = y < 2 ? 0 : y - 2; Y <= y + 2 && Y < H_; Y++) { const float *row = d2 + (size_t)(Y % 5) * W_ * D * D; for (int X = x < 2 ? 0 : x - 2; X <= x + 2 && X < W_; X++) s += row[(size_t)X * D * D + q], m++; } s = s / m + .06f * s2 * (sq(q % D - R) + sq(q / D - R)); if (s < best) best = s, arg = q; }
                float w = expf(-fmaxf(0, best - s2) / (k * k * s2)); int i = y * W_ + x; wt[i] = w < .01f ? 0 : w; if (wt[i] > 0) got[i] = im[(y + arg / D - R) * W_ + x + arg % D - R];
            }
        }
        free(d2);
    }
}
static int clip_develop(const char *cfg, const char *list) {
    int bad = 0; cfg_load(cfg); W_ = FW = cf("width", 720); H_ = FH = cf("height", 900); int R = (int)cf("time_r", 3), S = (int)cf("time_shift", 2), N = W_ * H_, nf = 0; float k = cf("time_k", 1.0f); size_t len_; char *text = slurp(list, &len_), *save = 0, *name[4096]; for (char *l = strtok_r(text, "\n", &save); l && nf < 4096; l = strtok_r(0, "\n", &save)) name[nf++] = l;
    V **im = calloc(nf, sizeof(V *)); float **g = calloc(nf, sizeof(float *)); double used = 0, ts = omp_get_wtime();
    for (int f = 0; f < nf; f++) {
        for (int j = f - R; j <= f + R; j++) if (j >= 0 && j < nf && !im[j]) { char p[300]; size_t n; snprintf(p, sizeof p, "%s.hdr", name[j]); im[j] = slurp(p, &n); if (n != (size_t)N * sizeof(V)) { fprintf(stderr, "%s is not %d x %d\n", p, W_, H_); return 2; } g[j] = log_guide(im[j], N); }
        if (f - R - 1 >= 0) { free(im[f - R - 1]); free(g[f - R - 1]); im[f - R - 1] = 0; g[f - R - 1] = 0; }
        V *sum = xmalloc(N * sizeof(V)), *got[33]; float *wt[33]; int nb = 0;
        for (int j = f - R; j <= f + R && nb < 32; j++) if (j != f && j >= 0 && j < nf) { float base = noise_between(g[f], g[j], N), *ln = local_noise(g[f], base * base); got[nb] = xmalloc(N * sizeof(V)); wt[nb] = xmalloc(N * 4); gather(g[f], g[j], im[j], got[nb], wt[nb], ln, k, S); free(ln); nb++; }
        got[nb] = im[f];
        #pragma omp parallel for reduction(+ : used)
        for (int i = 0; i < N; i++) {   // weighted mean of what matched. with four or more, the brightest and the darkest sit out: that is where fireflies live
            int n = 0, id[33]; for (int j = 0; j <= nb; j++) if (j == nb || wt[j][i] > 0) id[n++] = j; int hi = -1, lo = -1;
            if (n >= 4) { float a = -1, b = BIG; for (int q = 0; q < n; q++) { float l = lum(got[id[q]][i]); if (l > a) a = l, hi = id[q]; if (l < b) b = l, lo = id[q]; } }
            V c = {0}; float t = 0; for (int q = 0; q < n; q++) { int j = id[q]; if (j == hi || j == lo) continue; float w = j == nb ? 1 : wt[j][i]; c = mad(c, got[j][i], w); t += w; } sum[i] = t > 1e-3f ? mul(c, 1 / t) : im[f][i]; used += t;
        }
        for (int j = 0; j < nb; j++) { free(got[j]); free(wt[j]); }
        uint8_t *rgb = finish(sum, f + 1, 0, 0, W_, H_); if (!rgb) return 3; dump(name[f], "dev.rgb", rgb, (size_t)N * 3); free(rgb); free(sum);
    }
    printf("{\"frames\":%d,\"mean_pictures_averaged\":%.2f,\"seconds\":%.2f}\n", nf, used / ((double)N * nf), omp_get_wtime() - ts); return bad;
}
