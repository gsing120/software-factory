// Photographic environment light: Radiance .hdr (lat-long) loader, white balance, importance sampling. MIT, clean-room.
//   The same photograph lights the skin, shows in the eyes and blurs behind the head, so the three always agree.
#pragma once
#include "scene.h"
enum { EW = 512, EH = 256 };
static struct { int w, h; V *px; float (*cu)[EW + 1], cv[EH + 1]; V wb; float gain, rot, bg, top; } EV;   // EV_Q (scene.h) is the chance of sampling it
static V env_px(float u, float v) {
    float x = u * EV.w - .5f, y = v * EV.h - .5f; int x0 = floorf(x), y0 = floorf(y); float fx = x - x0, fy = y - y0; V o = {0};
    for (int k = 0; k < 4; k++) { int xx = (x0 + (k & 1)) % EV.w, yy = y0 + (k >> 1); if (xx < 0) xx += EV.w; yy = yy < 0 ? 0 : yy >= EV.h ? EV.h - 1 : yy; o = mad(o, EV.px[(size_t)yy * EV.w + xx], (k & 1 ? fx : 1 - fx) * (k & 2 ? fy : 1 - fy)); }
    return o;
}
static void env_uv(V d, float *u, float *v) { float a = atan2f(d.x, d.y) / (2 * PI) + .5f + EV.rot; *u = a - floorf(a); *v = acosf(clampf(d.z, -1, 1)) / PI; }   // picture centre lies behind the subject (+y)
static V env_dir(float u, float v) { float a = (u - .5f - EV.rot) * 2 * PI, t = v * PI, s = sinf(t); return v3(s * sinf(a), s * cosf(a), cosf(t)); }
static V env_photo(V d) { float u, v; env_uv(d, &u, &v); return mul(had(env_px(u, v), EV.wb), EV.gain); }
static inline V sky(V d) { return EV.px ? env_photo(d) : env(d); }
static float env_pdf(V d) {
    float u, v; env_uv(d, &u, &v); int i = fminf(u * EW, EW - 1), j = fminf(v * EH, EH - 1);
    return (EV.cu[j][i + 1] - EV.cu[j][i]) * (EV.cv[j + 1] - EV.cv[j]) * EW * EH / (2 * PI * PI * fmaxf(1e-4f, sinf(PI * v)));
}
static inline float env_w(V d, float pb) { return !EV.px || pb < 0 ? 1 : pb / (pb + EV_Q * env_pdf(d)); }   // balance heuristic for a scattered ray that escapes
static V env_draw(Rng *r, float *pdf) {
    float a, b; rnd2(r, &a, &b); int lo = 0, hi = EH - 1; while (lo < hi) { int m = (lo + hi) / 2; if (EV.cv[m + 1] <= b) lo = m + 1; else hi = m; } int j = lo; b = (b - EV.cv[j]) / fmaxf(1e-12f, EV.cv[j + 1] - EV.cv[j]);
    lo = 0; hi = EW - 1; while (lo < hi) { int m = (lo + hi) / 2; if (EV.cu[j][m + 1] <= a) lo = m + 1; else hi = m; } a = (a - EV.cu[j][lo]) / fmaxf(1e-12f, EV.cu[j][lo + 1] - EV.cu[j][lo]);
    V d = env_dir((lo + sat(a)) / EW, (j + sat(b)) / EH); *pdf = env_pdf(d); return d;
}
static void env_fail(const char *p, const char *why) { fprintf(stderr, "environment %s: %s\n", p, why); exit(2); }
static void env_load(void) {
    const char *p = cs("env", ""); if (!*p) return; FILE *f = fopen(p, "rb"); if (!f) env_fail(p, "cannot open"); char l[512]; int w = 0, h = 0;
    while (fgets(l, sizeof l, f) && l[0] != '\n') {} if (!fgets(l, sizeof l, f) || sscanf(l, "-Y %d +X %d", &h, &w) != 2 || w < 8 || h < 4 || w > 16384 || h > 8192) env_fail(p, "not a lat-long Radiance picture");
    EV.w = w; EV.h = h; EV.px = xmalloc((size_t)w * h * sizeof(V)); uint8_t *row = xmalloc((size_t)w * 4);
    for (int y = 0; y < h; y++) {
        uint8_t b[4]; rd(b, 4, f, p); if (b[0] != 2 || b[1] != 2 || (b[2] << 8 | b[3]) != w) env_fail(p, "only run-length scanlines are supported");
        for (int c = 0; c < 4; c++) for (int x = 0; x < w;) { int n = fgetc(f), run = n > 128; if (run) n -= 128; if (n <= 0 || x + n > w) env_fail(p, "damaged scanline"); if (run) { int v = fgetc(f); if (v < 0) env_fail(p, "truncated"); while (n--) row[x++ * 4 + c] = v; } else while (n--) { int v = fgetc(f); if (v < 0) env_fail(p, "truncated"); row[x++ * 4 + c] = v; } }
        for (int x = 0; x < w; x++) { uint8_t *q = row + x * 4; float k = q[3] ? ldexpf(1, q[3] - 136) : 0; EV.px[(size_t)y * w + x] = v3(q[0] * k, q[1] * k, q[2] * k); }
    }
    free(row); fclose(f); EV.rot = cf("env_rot", 0) / 360; EV.gain = 1; EV.wb = v3(1, 1, 1); EV.bg = cf("env_backdrop", 1);
    float cap = cf("env_cap", 0); if (cap > 0) {   // curtains: no window brighter than this many times the room's average
        double sum = 0, area = 0; for (int y = 0; y < h; y++) { float s = sinf(PI * (y + .5f) / h); for (int x = 0; x < w; x++) sum += lum(EV.px[(size_t)y * w + x]) * s; area += (double)s * w; } float top = cap * sum / area;
        for (size_t i = 0; i < (size_t)w * h; i++) { float m = lum(EV.px[i]); if (m > top) EV.px[i] = mul(EV.px[i], top / m); }
    }
    // white-balance and expose for the face: a plane facing the lens side (-y), half of what a grey card there would read
    V E = {0}, n = norm(cv("env_meter", v3(-.35f, -1, .15f))); for (int j = 0; j < EH; j++) for (int i = 0; i < EW; i++) { V d = env_dir((i + .5f) / EW, (j + .5f) / EH); float c = dot(d, n); if (c > 0) E = mad(E, env_px((i + .5f) / EW, (j + .5f) / EH), c * sinf(PI * (j + .5f) / EH) * 2 * PI * PI / (EW * EH)); }
    float m = lum(E), k = cf("env_wb", .8f); if (m <= 0) env_fail(p, "black"); EV.wb = v3(lerp(1, m / E.x, k), lerp(1, m / E.y, k), lerp(1, m / E.z, k)); EV.wb = had(EV.wb, cv("env_tint", v3(1, 1, 1))); EV.gain = cf("env_irradiance", 3) / m;
    EV.cu = xmalloc(EH * sizeof *EV.cu); float rowsum[EH], tot = 0; int bx = w / EW > 0 ? w / EW : 1, by = h / EH > 0 ? h / EH : 1; float mean = 0;
    for (int pass = 0; pass < 2; pass++) { tot = 0; for (int j = 0; j < EH; j++) { float s = 0, st = sinf(PI * (j + .5f) / EH); EV.cu[j][0] = 0; for (int i = 0; i < EW; i++) { float a = 0; for (int y = 0; y < by; y++) for (int x = 0; x < bx; x++) a += lum(EV.px[(size_t)((j * h) / EH + y) * w + (i * w) / EW + x]); s += (a / (bx * by) + .03f * mean) * st; EV.cu[j][i + 1] = s; } rowsum[j] = s; tot += s; } if (!pass) mean = tot / (EW * EH) * PI / 2; }
    EV.cv[0] = 0; for (int j = 0; j < EH; j++) { for (int i = 1; i <= EW; i++) EV.cu[j][i] /= rowsum[j]; EV.cu[j][EW] = 1; EV.cv[j + 1] = EV.cv[j] + rowsum[j] / tot; } EV.cv[EH] = 1; EV_Q = nL ? cf("env_share", .5f) : 1;
}
