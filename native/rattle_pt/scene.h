// Scene storage: triangle sets, hair strands, CC0 textures, softboxes. MIT, clean-room.
#pragma once
#include "bvh.h"
enum { M_SKIN, M_EYE, M_IRIS, M_CLOTH, M_WATER, M_TOOTH, M_GUM };
enum { S_SKIN, S_EYE, S_CLOTH, S_MOUTH, S_WATER, NSET, S_HAIR = NSET, S_NONE = -1 };
enum { K_SCALP, K_BROW, K_LASH, K_VELLUS, K_STUBBLE, K_FUZZ, NKIND };
static V *VP, *VN, *VC; static float (*VT)[2], (*VA)[4], *VST;   // VST: log area stretch of the posed skin vs rest, per vertex (clip.h fills it; 0 at rest)
static int (*TI)[3]; static uint8_t *TM; static int nV, nT;
static Bvh B[NSET], BH;

static int build_off;
static void tri_bb(int i, float b[6]) { bb_empty(b); for (int k = 0; k < 3; k++) { V p = VP[TI[build_off + i][k]]; float q[6] = {p.x, p.y, p.z, p.x, p.y, p.z}; bb_grow(b, q); } }
static void pack3(float d[3][4], int s, V a) { d[0][s] = a.x; d[1][s] = a.y; d[2][s] = a.z; }
static void tri_pack(int i, Pack *P, int s) {
    int t = build_off + i; V a = VP[TI[t][0]];
    pack3(P->a, s, a); pack3(P->e1, s, sub(VP[TI[t][1]], a)); pack3(P->e2, s, sub(VP[TI[t][2]], a)); P->id[s] = t;
}
static void rd(void *p, size_t n, FILE *f, const char *what) { if (fread(p, 1, n, f) != n) { fprintf(stderr, "short read: %s\n", what); exit(2); } }
// mesh <set> <material> <file>, listed in set order; file: nv nt P N UV ATTR IDX
static struct { char path[256]; int v0, nv, t0, nt, set; } MREC[32]; static int nMREC;   // where each file landed, so a clip can move it
static void mesh_load(const char *path, int mat) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no mesh %s\n", path); exit(2); }
    int h[2]; rd(h, 8, f, path); int v0 = nV, t0 = nT; nV += h[0]; nT += h[1];
    VP = xrealloc(VP, nV * sizeof(V)); VN = xrealloc(VN, nV * sizeof(V)); VT = xrealloc(VT, nV * 8); VA = xrealloc(VA, nV * 16); VST = xrealloc(VST, nV * 4); memset(VST + v0, 0, h[0] * 4);
    TI = xrealloc(TI, nT * 12); TM = xrealloc(TM, nT);
    rd(VP + v0, h[0] * sizeof(V), f, path); rd(VN + v0, h[0] * sizeof(V), f, path); rd(VT + v0, h[0] * 8, f, path); rd(VA + v0, h[0] * 16, f, path); rd(TI + t0, h[1] * 12, f, path);
    for (int i = t0; i < nT; i++) { TM[i] = mat; for (int k = 0; k < 3; k++) TI[i][k] += v0; }
    if (nMREC < 32) { snprintf(MREC[nMREC].path, 256, "%s", path); MREC[nMREC].v0 = v0; MREC[nMREC].nv = h[0]; MREC[nMREC].t0 = t0; MREC[nMREC++].nt = h[1]; }
    fclose(f);
}
static void scene_meshes(void) {
    for (int s = 0; s < NSET; s++) {
        int t0 = nT; Cfg *c;
        for (int k = 0; (c = cfg_at("mesh", k)); k++) if ((int)c->v[0] == s) { char p[256]; if (sscanf(c->s, "%*d %*d %255s", p) == 1) { mesh_load(p, (int)c->v[1]); MREC[nMREC - 1].set = s; } }
        build_off = t0; bvh_build(&B[s], nT - t0, 0, tri_bb, tri_pack);
    }
}
static void canon_load(const char *path) {   // reference-head position of every skin vertex: shading and grooming zones are defined there
    VC = VP; if (!*path) return; int n = 0; for (int i = 0; i < B[S_SKIN].nprim; i++) for (int k = 0; k < 3; k++) if (TI[i][k] >= n) n = TI[i][k] + 1;
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no canonical positions %s\n", path); exit(2); } VC = xmalloc(n * sizeof(V)); rd(VC, n * sizeof(V), f, path); fclose(f);
}
static inline V tri_mix(const V *a, Hit h) { int *t = TI[h.id]; return add(mul(a[t[0]], 1 - h.u - h.v), add(mul(a[t[1]], h.u), mul(a[t[2]], h.v))); }
static inline V tri_ng(int id) { int *t = TI[id]; return norm(cross(sub(VP[t[1]], VP[t[0]]), sub(VP[t[2]], VP[t[0]]))); }
static inline void tri_uv(Hit h, float *u, float *v) { int *t = TI[h.id]; float w = 1 - h.u - h.v; *u = VT[t[0]][0] * w + VT[t[1]][0] * h.u + VT[t[2]][0] * h.v; *v = VT[t[0]][1] * w + VT[t[1]][1] * h.u + VT[t[2]][1] * h.v; }
static inline float tri_stretch(Hit h) { int *t = TI[h.id]; return VST[t[0]] * (1 - h.u - h.v) + VST[t[1]] * h.u + VST[t[2]] * h.v; }
static inline float tri_mix_f(const float *a, Hit h) { if (!a) return 0; int *t = TI[h.id]; return a[t[0]] * (1 - h.u - h.v) + a[t[1]] * h.u + a[t[2]] * h.v; }
static inline float tri_attr(Hit h, int k) { int *t = TI[h.id]; return VA[t[0]][k] * (1 - h.u - h.v) + VA[t[1]][k] * h.u + VA[t[2]][k] * h.v; }
static void tri_tangent(int id, V n, V *tx, V *ty) {   // d(position)/d(uv), orthogonalised
    int *t = TI[id]; V e1 = sub(VP[t[1]], VP[t[0]]), e2 = sub(VP[t[2]], VP[t[0]]);
    float a = VT[t[1]][0] - VT[t[0]][0], b = VT[t[1]][1] - VT[t[0]][1], c = VT[t[2]][0] - VT[t[0]][0], d = VT[t[2]][1] - VT[t[0]][1], k = a * d - b * c;
    if (fabsf(k) < 1e-14f) { onb(n, tx, ty); return; }
    *tx = norm(ortho(mul(sub(mul(e1, d), mul(e2, b)), 1 / k), n)); *ty = norm(ortho(mul(sub(mul(e2, a), mul(e1, c)), 1 / k), n));
}
// --- strands
typedef struct { V a, b; float r0, r1; int s; float u0, u1; } Seg;
typedef struct { uint8_t kind, alpha; float mel, red, gloss; } Strand;   // alpha/255 = chance that a widened sub-pixel fibre is really there
static Seg *SG; static Strand *ST; static int nSG, cSG, nST, cST;
static int strand_new(Strand s) { if (nST == cST) ST = xrealloc(ST, (cST = cST * 3 / 2 + 1024) * sizeof *ST); ST[nST] = s; return nST++; }
static void seg_add(Seg s) { if (nSG == cSG) SG = xrealloc(SG, (cSG = cSG * 3 / 2 + 8192) * sizeof *SG); SG[nSG++] = s; }
static void seg_bb(int i, float b[6]) { Seg *s = &SG[i]; float r = fmaxf(s->r0, s->r1); for (int k = 0; k < 3; k++) { float x = comp(s->a, k), y = comp(s->b, k); b[k] = fminf(x, y) - r; b[k + 3] = fmaxf(x, y) + r; } }
static void seg_pack(int i, Pack *P, int k) { Seg *s = &SG[i]; pack3(P->a, k, s->a); P->e1[0][k] = s->r0; P->e1[1][k] = s->r1; pack3(P->e2, k, sub(s->b, s->a)); P->id[k] = i; }
// --- textures: Python inflates the PNG, this undoes the scanline filters
typedef struct { int w, h, c; uint8_t *d; } Tex; static float LIN[256];
static Tex tex_load(const char *key) {
    Tex t = {0}; Cfg *g = cfg_at(key, 0); if (!g) return t; char p[256]; if (sscanf(g->s, "%d %d %d %255s", &t.w, &t.h, &t.c, p) != 4) return t;
    size_t row = (size_t)t.w * t.c; FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no texture %s\n", p); exit(2); } t.d = xmalloc(row * t.h);
    for (int y = 0; y < t.h; y++) {
        uint8_t ft, *o = t.d + row * y, *up = y ? o - row : 0; rd(&ft, 1, f, p); rd(o, row, f, p);
        for (size_t x = 0; x < row; x++) {
            int a = x >= (size_t)t.c ? o[x - t.c] : 0, b = up ? up[x] : 0, c = up && x >= (size_t)t.c ? up[x - t.c] : 0, q = 0;
            if (ft == 1) q = a; else if (ft == 2) q = b; else if (ft == 3) q = (a + b) / 2;
            else if (ft == 4) { int e = a + b - c, pa = abs(e - a), pb = abs(e - b), pc = abs(e - c); q = pa <= pb && pa <= pc ? a : pb <= pc ? b : c; }
            o[x] += q;
        }
    }
    fclose(f); return t;
}
static V tex_get(const Tex *t, float u, float v, int linear) {   // bilinear; linear=1 decodes sRGB
    if (!t->d) return v3(.5f, .5f, .5f);
    float x = sat(u) * t->w - .5f, y = (1 - sat(v)) * t->h - .5f; int x0 = floorf(x), y0 = floorf(y); float fx = x - x0, fy = y - y0, o[3] = {0};
    for (int k = 0; k < 4; k++) {
        int xx = x0 + (k & 1), yy = y0 + (k >> 1); xx = xx < 0 ? 0 : xx >= t->w ? t->w - 1 : xx; yy = yy < 0 ? 0 : yy >= t->h ? t->h - 1 : yy;
        float w = (k & 1 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy); uint8_t *p = t->d + ((size_t)yy * t->w + xx) * t->c;
        for (int c = 0; c < 3; c++) { int b = p[t->c >= 3 ? c : 0]; o[c] += w * (linear ? LIN[b] : b / 255.f); }
    }
    return v3(o[0], o[1], o[2]);
}
static Tex TA, TN_, TR;   // skin albedo, pore normal, roughness
// --- softboxes. light: centre(3) target(3) width height rgb irradiance-at-target
typedef struct { V c, u, v, n, Le; float hu, hv, area; } Light;
static Light LT[8]; static int nL; static float EV_Q;   // EV_Q: chance of sampling the photographic environment, see env.h
 static V AMB, FLOORC; static float BOXSOFT = .03f, BOXHOT = 2.6f, BOXPANE = 0;   // bare diffuser: bright core, dimmer rim, same total light (mean of the bump over the box is .0962)
static void lights_load(void) {
    Cfg *g; for (nL = 0; nL < 8 && (g = cfg_at("light", nL)); nL++) {
        Light *l = &LT[nL]; float *f = g->v; l->c = v3(f[0], f[1], f[2]); V ax = sub(l->c, v3(f[3], f[4], f[5])); float d = len(ax);
        l->u = norm(cross(v3(0, 0, 1), ax)); V n = norm(ax); l->v = cross(n, l->u); l->n = mul(n, -1); l->hu = f[6] / 2; l->hv = f[7] / 2; l->area = f[6] * f[7];
        l->Le = mul(v3(f[8], f[9], f[10]), f[11] * d * d / l->area);
    }
    AMB = cv("ambient", v3(.1f, .1f, .1f)); FLOORC = cv("bounce", v3(.05f, .045f, .04f)); BOXSOFT = cf("boxsoft", .03f); BOXHOT = cf("boxhot", 2.6f); BOXPANE = cf("boxpane", 0);
}
static inline float box_edge(const Light *l, float a, float b) { float x = a / l->hu, y = b / l->hv; if (BOXPANE > 0 && l == LT) { if (fminf(fabsf(x), fabsf(y)) < .5f * BOXPANE) return 0; return (1 / sq(1 - .5f * BOXPANE)) * fminf(1, (l->hu - fabsf(a)) / BOXSOFT) * fminf(1, (l->hv - fabsf(b)) / BOXSOFT); }   // the first box is a window: two bars across four even panes, the same light in total
    return fminf(1, (l->hu - fabsf(a)) / BOXSOFT) * fminf(1, (l->hv - fabsf(b)) / BOXSOFT) * (1 - .0962f * BOXHOT + BOXHOT * expf(-(x * x + y * y) / .1225f)); }
static float light_hit(const Light *l, V o, V d, V *Le) {   // distance along the ray to the lit side, or BIG
    float k = -dot(d, l->n); if (k <= 1e-4f) return BIG;
    V r = sub(l->c, o); float t = -dot(r, l->n) / k; if (t <= 0) return BIG;
    V q = sub(mul(d, t), r); float a = dot(q, l->u), b = dot(q, l->v); if (fabsf(a) >= l->hu || fabsf(b) >= l->hv) return BIG;
    *Le = mul(l->Le, box_edge(l, a, b)); return t;
}
static void light_probs(V p, V n, float *w) {   // selection chance per box; n = 0 means "no surface"
    float s = 0; int flat = dot(n, n) < .5f;
    for (int i = 0; i < nL; i++) { V d = sub(LT[i].c, p); float l2 = dot(d, d), l = sqrtf(l2); w[i] = lum(LT[i].Le) * LT[i].area * fmaxf(0, -dot(d, LT[i].n) / l) / l2 * (flat ? 1 : fmaxf(.02f, dot(n, d) / l + .22f)); s += w[i]; }
    for (int i = 0; i < nL; i++) w[i] *= (1 - EV_Q) / (s + 1e-20f);
}
static V env(V d) {   // dim room: cool above, warm bounce below
    float k = .5f + .5f * d.z; return lerp3(FLOORC, AMB, k * k * (3 - 2 * k));
}
