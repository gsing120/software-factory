// Small vector, random-number and config helpers for rattle_pt. MIT, clean-room.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define PI 3.14159265358979f
#define BIG 1e30f
typedef struct { float x, y, z; } V;
static inline V v3(float x, float y, float z) { return (V){x, y, z}; }
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V sub(V a, V b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline V had(V a, V b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline V mad(V a, V d, float t) { return v3(a.x + d.x * t, a.y + d.y * t, a.z + d.z * t); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline float len(V a) { return sqrtf(dot(a, a)); }
static inline V norm(V a) { float l = len(a); return l > 1e-20f ? mul(a, 1 / l) : v3(0, 1, 0); }
static inline V lerp3(V a, V b, float t) { return add(mul(a, 1 - t), mul(b, t)); }
static inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
static inline float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline float sat(float x) { return clampf(x, 0, 1); }
static inline float smooth(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }
static inline float sq(float x) { return x * x; }
static inline float maxc(V a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
static inline float lum(V a) { return .2126f * a.x + .7152f * a.y + .0722f * a.z; }
static inline float gauss3(V p, V c, float r) { V d = sub(p, c); return expf(-dot(d, d) / (r * r)); }
static inline float comp(V a, int i) { return i == 0 ? a.x : i == 1 ? a.y : a.z; }
static inline V ortho(V a, V n) { return sub(a, mul(n, dot(a, n))); }
static inline void onb(V n, V *t, V *b) {
    float s = copysignf(1, n.z), a = -1 / (s + n.z), c = n.x * n.y * a;
    *t = v3(1 + s * n.x * n.x * a, s * c, -s * n.x); *b = v3(c, s + n.y * n.y * a, -n.y);
}
static inline V rot(V p, V axis, float a) {   // Rodrigues, unit axis
    float c = cosf(a), s = sinf(a);
    return add(add(mul(p, c), mul(cross(axis, p), s)), mul(axis, dot(axis, p) * (1 - c)));
}
// --- random numbers: PCG32 plus scrambled (0,2)-sequence for the first dimensions
typedef struct { uint64_t s; uint32_t idx, seed, dim; } Rng;
static inline uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
static inline uint32_t pcg(Rng *r) {
    uint64_t o = r->s; r->s = o * 6364136223846793005ull + 1442695040888963407ull;
    uint32_t x = (uint32_t)(((o >> 18) ^ o) >> 27), k = o >> 59; return (x >> k) | (x << ((-k) & 31));
}
static inline float rnd(Rng *r) { return (pcg(r) >> 8) * 0x1p-24f; }
static inline Rng rng_make(uint32_t a, uint32_t b) { Rng r = {((uint64_t)hash32(a * 2654435761u + b) << 32) | hash32(b ^ 0x9e3779b9u), b, hash32(a), 0}; pcg(&r); return r; }
static inline uint32_t revbits(uint32_t x) {
    x = (x << 16) | (x >> 16); x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8);
    x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4); x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2);
    return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
}
static inline void rnd2(Rng *r, float *a, float *b) {   // stratified for the first 10 pairs of a sample
    if (r->dim >= 10) { *a = rnd(r); *b = rnd(r); return; }
    uint32_t k = hash32(r->seed + 0x9e3779b9u * ++r->dim), i = r->idx;
    // shuffle the index inside its block of 256 so padded pairs decorrelate
    i = (i & ~255u) | (((i & 255u) * ((k & 254u) | 1u) + (k >> 8)) & 255u);
    uint32_t x = revbits(i), y = 0; for (uint32_t c = 1u << 31, n = i; n; n >>= 1, c ^= c >> 1) if (n & 1) y ^= c;
    *a = ((x ^ hash32(k)) >> 8) * 0x1p-24f; *b = ((y ^ hash32(k + 7)) >> 8) * 0x1p-24f;
}
static inline float rgauss(Rng *r) { return sqrtf(-2 * logf(1 - rnd(r) + 1e-12f)) * cosf(2 * PI * rnd(r)); }
static inline V sph_unit(Rng *r) { float z = 1 - 2 * rnd(r), p = 2 * PI * rnd(r), q = sqrtf(fmaxf(0, 1 - z * z)); return v3(q * cosf(p), q * sinf(p), z); }
static inline float runi(Rng *r, float a, float b) { return a + (b - a) * rnd(r); }
// --- value / cellular noise
static inline float h3(int x, int y, int z) { return hash32(x * 73856093u ^ y * 19349663u ^ z * 83492791u) * 0x1p-32f; }
static float vnoise(V p) {
    int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z); float fx = p.x - x, fy = p.y - y, fz = p.z - z;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz); float r = 0;
    for (int i = 0; i < 8; i++) r += h3(x + (i & 1), y + (i >> 1 & 1), z + (i >> 2)) * (i & 1 ? fx : 1 - fx) * (i & 2 ? fy : 1 - fy) * (i & 4 ? fz : 1 - fz);
    return r * 2 - 1;
}
static float fbm(V p, int o) { float a = .5f, r = 0; while (o--) { r += a * vnoise(p); p = add(mul(p, 2.03f), v3(17.1f, 9.2f, 3.7f)); a *= .5f; } return r; }
static float worley(V p, float *f2) {   // distance to nearest and second nearest feature point
    int x = floorf(p.x), y = floorf(p.y), z = floorf(p.z); float a = 9, b = 9;
    for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) for (int k = -1; k < 2; k++) {
        int X = x + i, Y = y + j, Z = z + k;
        V q = v3(X + h3(X, Y, Z), Y + h3(Y + 57, Z, X), Z + h3(Z, X + 113, Y)); float d = dot(sub(p, q), sub(p, q));
        if (d < a) { b = a; a = d; } else if (d < b) b = d;
    }
    if (f2) *f2 = sqrtf(b);
    return sqrtf(a);
}
// --- config: "key v1 v2 ..." per line; repeated keys allowed
#define MAXCFG 512
typedef struct { char k[40]; float v[12]; int n; char s[256]; } Cfg;
static Cfg cfgs[MAXCFG]; static int ncfg;
static void cfg_load(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) { fprintf(stderr, "no config %s\n", path); exit(2); }
    char l[512];
    while (fgets(l, sizeof l, f)) {
        if (l[0] == '#' || l[0] == '\n') continue;
        if (ncfg == MAXCFG) { fprintf(stderr, "config has more than %d lines\n", MAXCFG); exit(2); }
        Cfg *c = &cfgs[ncfg]; int o = 0; if (sscanf(l, "%39s%n", c->k, &o) != 1) continue;
        char *p = l + o; while (*p == ' ') p++;
        snprintf(c->s, sizeof c->s, "%s", p); c->s[strcspn(c->s, "\r\n")] = 0;
        for (c->n = 0; c->n < 12; c->n++) { char *e; float x = strtof(p, &e); if (e == p) break; c->v[c->n] = x; p = e; }
        ncfg++;
    }
    fclose(f);
}
static Cfg *cfg_at(const char *k, int nth) { for (int i = 0; i < ncfg; i++) if (!strcmp(cfgs[i].k, k) && !nth--) return &cfgs[i]; return 0; }
static float cf(const char *k, float d) { Cfg *c = cfg_at(k, 0); return c && c->n ? c->v[0] : d; }
static V cv(const char *k, V d) { Cfg *c = cfg_at(k, 0); return c && c->n > 2 ? v3(c->v[0], c->v[1], c->v[2]) : d; }
static const char *cs(const char *k, const char *d) { Cfg *c = cfg_at(k, 0); return c ? c->s : d; }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(3); } return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", n); exit(3); } return p; }
