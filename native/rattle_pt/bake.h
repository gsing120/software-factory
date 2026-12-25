// Move a painted skin from one head to another through canonical space. MIT, clean-room.
//   rattle_pt --bake bake.cfg out.raw      bake.cfg: from <mesh>, onto <mesh>, canon <xyz>, tex_albedo w h c <raw>, size w h
// Every texel of the new atlas asks: where on the reference head am I, and what colour is the nearest skin there?
#pragma once
#include "shade.h"
static int faces_away(int id, float u, float v, void *c) { (void)u; (void)v; return dot(tri_ng(id), *(V *)c) < .25f; }   // socket and mouth linings lie a hair's breadth behind the skin: never take their colour
static int bake(const char *cfg, const char *out) {
    cfg_load(cfg); mesh_load(cs("from", ""), M_SKIN); int t0 = nT, v0 = nV; Bvh src; build_off = 0; bvh_build(&src, t0, 0, tri_bb, tri_pack); mesh_load(cs("onto", ""), M_SKIN); int n = nV - v0;
    V *c = xmalloc(n * sizeof(V)); FILE *f = fopen(cs("canon", ""), "rb"); if (!f) { fprintf(stderr, "bake needs canonical positions\n"); return 2; } rd(c, n * sizeof(V), f, "canon"); fclose(f); TA = tex_load("tex_albedo"); if (!TA.d) { fprintf(stderr, "bake needs tex_albedo\n"); return 2; }
    Cfg *g = cfg_at("size", 0); int W = g ? g->v[0] : 2048, H = g ? g->v[1] : 1024; uint8_t *px = calloc((size_t)W * H, 3), *on = calloc((size_t)W * H, 1); if (!px || !on) return 3; long long filled = 0; double far = 0;
    #pragma omp parallel for schedule(dynamic, 512) reduction(+ : filled, far)
    for (int t = t0; t < nT; t++) {
        int *q = TI[t]; float x[3], y[3]; for (int k = 0; k < 3; k++) { x[k] = VT[q[k]][0] * W - .5f; y[k] = (1 - VT[q[k]][1]) * H - .5f; } float a = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]); if (fabsf(a) < 1e-9f) continue; V fn = norm(cross(sub(c[q[1] - v0], c[q[0] - v0]), sub(c[q[2] - v0], c[q[0] - v0])));
        int x0 = fmaxf(0, floorf(fminf(x[0], fminf(x[1], x[2])))), x1 = fminf(W - 1, ceilf(fmaxf(x[0], fmaxf(x[1], x[2])))), y0 = fmaxf(0, floorf(fminf(y[0], fminf(y[1], y[2])))), y1 = fminf(H - 1, ceilf(fmaxf(y[0], fmaxf(y[1], y[2]))));
        for (int j = y0; j <= y1; j++) for (int i = x0; i <= x1; i++) {
            float u = ((i - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (j - y[0])) / a, v = ((x[1] - x[0]) * (j - y[0]) - (i - x[0]) * (y[1] - y[0])) / a; if (u < -.02f || v < -.02f || u + v > 1.02f) continue;
            V p = add(mul(c[q[0] - v0], 1 - u - v), add(mul(c[q[1] - v0], u), mul(c[q[2] - v0], v))), z; Hit h = {BIG, 0, 0, -1}; if (!bvh_closest(&src, p, .05f, &h, &z, faces_away, &fn)) continue; float su, sv; tri_uv(h, &su, &sv); V s = tex_get(&TA, su, sv, 0); size_t o = (size_t)j * W + i;
            px[o * 3] = s.x * 255 + .5f; px[o * 3 + 1] = s.y * 255 + .5f; px[o * 3 + 2] = s.z * 255 + .5f; on[o] = 1; filled++; far += h.t;
        }
    }
    for (int pass = 0; pass < 8; pass++) { uint8_t *was = xmalloc((size_t)W * H); memcpy(was, on, (size_t)W * H); for (int j = 0; j < H; j++) for (int i = 0; i < W; i++) { size_t o = (size_t)j * W + i; if (was[o]) continue; int r[3] = {0}, m = 0; for (int k = 0; k < 4; k++) { int xx = i + (k == 0) - (k == 1), yy = j + (k == 2) - (k == 3); if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue; size_t e = (size_t)yy * W + xx; if (was[e]) { m++; for (int z = 0; z < 3; z++) r[z] += px[e * 3 + z]; } } if (m) { on[o] = 1; for (int z = 0; z < 3; z++) px[o * 3 + z] = r[z] / m; } } free(was); }   // bleed past the seams
    f = fopen(out, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", out); return 2; } uint8_t zero = 0; for (int j = 0; j < H; j++) { fwrite(&zero, 1, 1, f); fwrite(px + (size_t)j * W * 3, 1, (size_t)W * 3, f); } fclose(f); printf("{\"texels\":%lld,\"mean_reach_mm\":%.3f}\n", filled, 1000 * far / (filled ? filled : 1)); return 0;
}
