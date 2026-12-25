// Shine without sampling noise: what an oily, rough surface reflects of a softbox and of the room, in closed or
//   pre-summed form. Pores then show in the highlight at a few samples per pixel, with nothing for a filter to blur.
//   Room: split sum over ever duller mirrors (Karis 2013; Lagarde, de Rousiers 2014). MIT, clean-room.
#pragma once
#include "env.h"
enum { SH_L = 8, SH_W = 192, SH_H = 96, SH_N = 512 };
static const float SH_A[SH_L] = {.02f, .035f, .06f, .10f, .17f, .28f, .45f, .70f};   // GGX alpha of each mirror; close levels, so a lobe is never read from a much duller mirror
static V *SHEEN[SH_L];
enum { ALB_NV = 33, ALB_A = 33 };
static float ALB_B[ALB_NV][ALB_A], ALB_A_[ALB_NV][ALB_A];   // directional albedo = B + f0 * A, summed exactly below
static void albedo_load(void) {
    // The Karis fit this replaces over-read wet skin by 7-12% at portrait angles (measured against the
    // integral). The albedo is a smooth function of (nv, alpha) and linear in f0, so tabulate it once
    // with a fixed Hammersley set of visible-normal directions; a pixel then only interpolates.
    #pragma omp parallel for
    for (int j = 0; j < ALB_NV; j++) for (int i = 0; i < ALB_A; i++) {
        float nv = fmaxf(j / (ALB_NV - 1.f), 1e-3f), a = expf(logf(.01f) + (logf(.8f) - logf(.01f)) * i / (ALB_A - 1.f));
        V n = v3(0, 0, 1), wo = v3(sqrtf(fmaxf(0, 1 - nv * nv)), 0, nv);
        V v = norm(v3(a * wo.x, 0, nv)); float l2 = v.x * v.x; V T1 = l2 > 0 ? v3(0, -1, 0) : v3(1, 0, 0), T2 = cross(v, T1);
        double s0 = 0, s1 = 0; enum { M = 512 };
        for (int k = 0; k < M; k++) {
            float u1 = (k + .5f) / M, u2 = revbits(k + 1) * 2.3283064365386963e-10f, q = sqrtf(u1), ph = 2 * PI * u2, x = q * cosf(ph), y = q * sinf(ph), z = .5f * (1 + v.z);
            y = (1 - z) * sqrtf(fmaxf(0, 1 - x * x)) + z * y;
            V h = add(add(mul(T1, x), mul(T2, y)), mul(v, sqrtf(fmaxf(0, 1 - x * x - y * y)))); h = norm(v3(a * h.x, a * h.y, fmaxf(1e-6f, h.z)));
            V wi = reflect_(mul(wo, -1), h); float pb; Spec s0_ = {a, a, 0, 0, 1}, s1_ = {a, a, 0, 1, 1};
            float f0v = spec_f(n, wo, wi, &s0_, &pb); if (pb > 0) { s0 += f0v / pb; s1 += spec_f(n, wo, wi, &s1_, &pb) / pb; }
        }
        ALB_B[j][i] = s0 / M; ALB_A_[j][i] = s1 / M - s0 / M;
    }
}
static float lobe_albedo(float nv, float a, float f0) {
    float x = clampf((logf(fmaxf(a, .01f)) - logf(.01f)) / (logf(.8f) - logf(.01f)), 0, 1) * (ALB_A - 1), y = sat(nv) * (ALB_NV - 1);
    int i = fminf(x, ALB_A - 2), j = fminf(y, ALB_NV - 2); float fx = x - i, fy = y - j, B = 0, A = 0;
    for (int k = 0; k < 4; k++) { float w = (k & 1 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy); B += w * ALB_B[j + (k >> 1)][i + (k & 1)]; A += w * ALB_A_[j + (k >> 1)][i + (k & 1)]; }
    return B + f0 * A;
}
static void sheen_load(void) {
    albedo_load();
    enum { W = 384, H = 192 }; V *in = xmalloc(W * H * sizeof(V));   // the room, small: single texels of the photograph would sparkle
    #pragma omp parallel for
    for (int j = 0; j < H; j++) for (int i = 0; i < W; i++) { V s = {0}; for (int k = 0; k < 16; k++) s = add(s, sky(env_dir((i + (k % 4 + .5f) / 4) / W, (j + (k / 4 + .5f) / 4) / H))); in[j * W + i] = mul(s, 1 / 16.f); }
    for (int l = 0; l < SH_L; l++) {
        SHEEN[l] = xmalloc(SH_W * SH_H * sizeof(V)); float a = SH_A[l];
        #pragma omp parallel for
        for (int q = 0; q < SH_W * SH_H; q++) {
            V r = env_dir((q % SH_W + .5f) / SH_W, (q / SH_W + .5f) / SH_H), t, b, s = {0}; onb(r, &t, &b); float w = 0;
            for (int k = 0; k < SH_N; k++) {
                float u = (k + .5f) / SH_N, f = 2 * PI * (k * .61803399f - floorf(k * .61803399f)), c2 = (1 - u) / (1 + (a * a - 1) * u), c = sqrtf(c2), x = sqrtf(1 - c2); V h = add(add(mul(t, x * cosf(f)), mul(b, x * sinf(f))), mul(r, c)), d = sub(mul(h, 2 * c), r); float n = dot(d, r); if (n <= 0) continue;
                float e, g; env_uv(d, &e, &g); int i = fminf(e * W, W - 1), j = fminf(g * H, H - 1); s = mad(s, in[j * W + i], n); w += n;
            }
            SHEEN[l][q] = mul(s, 1 / fmaxf(w, 1e-6f));
        }
    }
    free(in);
}
static V sheen_room(V d, float a) {   // the room in a mirror of roughness a, seen along d
    int l = 0; while (l < SH_L - 2 && a > SH_A[l + 1]) l++; float k = sat(logf(fmaxf(a, 1e-3f) / SH_A[l]) / logf(SH_A[l + 1] / SH_A[l])), u, v; env_uv(d, &u, &v); u = u * SH_W - .5f; v = v * SH_H - .5f; int x = floorf(u), y = floorf(v); float fx = u - x, fy = v - y; V o = {0};
    for (int i = 0; i < 4; i++) { int X = (x + (i & 1) + SH_W) % SH_W, Y = y + (i >> 1); Y = Y < 0 ? 0 : Y >= SH_H ? SH_H - 1 : Y; int q = Y * SH_W + X; o = mad(o, lerp3(SHEEN[l][q], SHEEN[l + 1][q], k), (i & 1 ? fx : 1 - fx) * (i & 2 ? fy : 1 - fy)); }
    return o;
}
static int SHEEN_G;   // 0: the fixed 11 x 11 grid. n: n x n for the first box and 5 x 5 for the others, which are lit too softly to need more
static int box_below(V p, V a, V b, const Light *l) {   // the whole box lies under the horizon of both normals: no light can come from it, so ask no ray
    for (int k = 0; k < 4; k++) { V d = sub(add(l->c, add(mul(l->u, k & 1 ? l->hu : -l->hu), mul(l->v, k & 2 ? l->hv : -l->hv))), p); if (dot(d, a) > 0 || dot(d, b) > 0) return 0; } return 1;
}
static V sheen_box(V p, V n, V wo, const Spec *s, int i, float jx, float jy) {   // one softbox, summed over a fixed grid: no sampling, so no noise
    // Shifting a coarse grid by a random offset (the old jx, jy) turned its quadrature error into per-pixel
    // noise: neighbouring pixels disagreed by ~4% where the lobe is narrow against the box. A finer fixed
    // grid has a small smooth bias instead, checked against brute force in the sheen selftest.
    (void)jx; (void)jy; const int G = !SHEEN_G ? 11 : i ? 5 : SHEEN_G; const Light *l = &LT[i]; V L = {0}; for (int k = 0; k < G * G; k++) {
        float x = (2 * (k % G + .5f) / G - 1) * l->hu, y = (2 * (k / G + .5f) / G - 1) * l->hv, pb; V q = sub(add(l->c, add(mul(l->u, x), mul(l->v, y))), p); float d2 = dot(q, q); V wi = mul(q, 1 / sqrtf(d2)); float c = -dot(wi, l->n); if (c <= 0) continue; L = mad(L, l->Le, box_edge(l, x, y) * spec_f(n, wo, wi, s, &pb) * c / d2); }
    return mul(L, l->area / (G * G));
}
static V sheen_env(V n, V wo, const Spec *s, const float seen[2]) {   // the room in both lobes; seen: how much of each lobe nothing stands in front of
    float nv = fmaxf(dot(n, wo), 1e-3f), a[2] = {s->a1, s->a2}, w[2] = {1 - s->mix, s->mix}; V r = sub(mul(n, 2 * dot(n, wo)), wo), L = {0};
    // Read the mirror along the reflection direction itself. Leaning the lookup towards the normal (the
    // usual dominant-direction shortcut) crossed the bright window's edge in this room and mis-read the
    // shine by +15% from the front and -12% from the side, at every roughness; along r it is within 5%.
    for (int i = 0; i < 2; i++) if (seen[i] > 0) L = mad(L, sheen_room(r, a[i]), seen[i] * w[i] * s->k * fmaxf(0, lobe_albedo(nv, a[i], s->f0)));
    return L;
}
