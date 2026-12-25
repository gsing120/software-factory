// Surface and fibre scattering. Published equations, own code. MIT.
//   GGX + VNDF sampling: Heitz 2014/2018.  Fibres: Marschner 2003, d'Eon 2011, Chiang 2016.
//   Random-walk subsurface with albedo inversion: Chiang, Kutz, Burley 2016.
#pragma once
#include "scene.h"
static inline float pow5(float x) { float y = x * x; return y * y * x; }
static inline float schlick(float f0, float c) { return f0 + (1 - f0) * pow5(1 - sat(c)); }
static V cos_dir(V n, Rng *r) { float a, b; rnd2(r, &a, &b); V t, s; onb(n, &t, &s); float q = sqrtf(a), p = 2 * PI * b; return norm(add(add(mul(t, q * cosf(p)), mul(s, q * sinf(p))), mul(n, sqrtf(fmaxf(1e-6f, 1 - a))))); }
static inline V reflect_(V d, V n) { return sub(d, mul(n, 2 * dot(d, n))); }
static int refract_(V d, V n, float eta, V *t) { float c = -dot(d, n), k = 1 - eta * eta * (1 - c * c); if (k < 0) return 0; *t = norm(add(mul(d, eta), mul(n, eta * c - sqrtf(k)))); return 1; }
static float fr_diel(float c, float eta) {   // unpolarised Fresnel, eta = n_inside / n_outside
    c = sat(fabsf(c)); float s2 = (1 - c * c) / (eta * eta); if (s2 >= 1) return 1; float t = sqrtf(1 - s2), a = (eta * c - t) / (eta * c + t), b = (c - eta * t) / (c + eta * t); return .5f * (a * a + b * b);
}
// --- dual-lobe GGX. returns f*cos, pdf of the matching sampler
static float ggx_l(float c, float a) { float c2 = fmaxf(c * c, 1e-7f); return .5f * (sqrtf(1 + a * a * (1 - c2) / c2) - 1); }
static float ggx1(V n, V wo, V wi, float a, float f0, float *pdf) {
    float nl = dot(n, wi), nv = fmaxf(dot(n, wo), 1e-3f); *pdf = 0; if (nl <= 0) return 0;
    V h = norm(add(wo, wi)); float nh = dot(n, h), a2 = a * a, k = nh * nh * (a2 - 1) + 1, D = a2 / (PI * k * k + 1e-14f), Lo = ggx_l(nv, a), Li = ggx_l(nl, a);
    *pdf = D / ((1 + Lo) * 4 * nv); return D * schlick(f0, dot(wo, h)) / ((1 + Lo + Li) * 4 * nv);
}
typedef struct { float a1, a2, mix, f0, k; } Spec;   // k scales the whole layer
static float spec_f(V n, V wo, V wi, const Spec *s, float *pdf) { float p1, p2, f1 = ggx1(n, wo, wi, s->a1, s->f0, &p1), f2 = ggx1(n, wo, wi, s->a2, s->f0, &p2); *pdf = lerp(p1, p2, s->mix); return s->k * lerp(f1, f2, s->mix); }
static V spec_dir(V n, V wo, const Spec *s, Rng *r) {
    float a = rnd(r) < s->mix ? s->a2 : s->a1; V t, b; onb(n, &t, &b); V v = norm(v3(a * dot(wo, t), a * dot(wo, b), fmaxf(dot(wo, n), 1e-3f)));
    float l2 = v.x * v.x + v.y * v.y; V T1 = l2 > 0 ? mul(v3(-v.y, v.x, 0), 1 / sqrtf(l2)) : v3(1, 0, 0), T2 = cross(v, T1); float u1, u2; rnd2(r, &u1, &u2);
    float q = sqrtf(u1), p = 2 * PI * u2, x = q * cosf(p), y = q * sinf(p), z = .5f * (1 + v.z); y = (1 - z) * sqrtf(fmaxf(0, 1 - x * x)) + z * y;
    V h = add(add(mul(T1, x), mul(T2, y)), mul(v, sqrtf(fmaxf(0, 1 - x * x - y * y)))); h = norm(v3(a * h.x, a * h.y, fmaxf(1e-6f, h.z)));
    return reflect_(mul(wo, -1), add(add(mul(t, h.x), mul(b, h.y)), mul(n, h.z)));
}
static float spec_albedo(float nv, const Spec *s) {   // directional albedo, fitted to the GGX + Schlick integral (Karis 2014)
    float g = 0, w[2] = {1 - s->mix, s->mix}, a[2] = {sqrtf(s->a1), sqrtf(s->a2)};
    for (int i = 0; i < 2; i++) { float r = a[i], c = 1 - r, a4 = fminf(c * c, exp2f(-9.28f * nv)) * c + (-.0275f * r + .0425f), A = -1.04f * a4 + (-.572f * r + 1.04f), Bk = 1.04f * a4 + (.022f * r - .04f); g += w[i] * (s->f0 * A + Bk); }
    return sat(s->k * g);
}
// --- hair fibre
typedef struct { float v[4], s, so, co, go, gt, sk[3], ck[3], phio, h; V ap[4]; float app[4]; V x, y, z; } Fibre;
static float logI0(float x) { if (x > 12) return x + .5f * (-logf(2 * PI) - logf(x) + 1 / (8 * x)); float t = x * x / 4, s = 1, k = 1; for (int i = 1; i < 14; i++) { k *= t / (i * i); s += k; } return logf(s); }
static float fib_m(float ci, float co, float si, float so, float v) {
    float a = ci * co / v, b = si * so / v; return v <= .1f ? expf(logI0(a) - b - 1 / v + .6931f + logf(1 / (2 * v))) : expf(logI0(a) - b) / (sinhf(1 / v) * 2 * v);
}
static float logis_cdf(float x, float s) { return 1 / (1 + expf(-x / s)); }
static float fib_n(float phi, int p, const Fibre *f) {
    float d = phi - (2 * p * f->gt - 2 * f->go + p * PI); d = d - 2 * PI * floorf((d + PI) / (2 * PI)); float e = expf(-fabsf(d) / f->s);
    return e / (f->s * (1 + e) * (1 + e)) / (logis_cdf(PI, f->s) - logis_cdf(-PI, f->s));
}
static void fibre_make(Fibre *f, V tan, V wo, float h, V siga, float bm, float bn, float alpha, float coat) {
    f->x = tan; V z = ortho(wo, tan); float l = len(z); if (l < 1e-4f) { V q; onb(tan, &z, &q); } else z = mul(z, 1 / l); f->z = z; f->y = cross(z, tan);
    f->so = clampf(dot(wo, tan), -.9999f, .9999f); f->co = sqrtf(1 - f->so * f->so); f->phio = PI / 2; h = clampf(h, -.999f, .999f); f->h = h;
    float t = .726f * bm + .812f * bm * bm + 3.7f * powf(bm, 20); f->v[0] = t * t; f->v[1] = .25f * f->v[0]; f->v[2] = 4 * f->v[0]; f->v[3] = f->v[2];
    f->s = .626657f * (.265f * bn + 1.194f * bn * bn + 5.372f * powf(bn, 22));
    f->sk[0] = sinf(alpha); f->ck[0] = sqrtf(1 - sq(f->sk[0])); for (int i = 1; i < 3; i++) { f->sk[i] = 2 * f->ck[i - 1] * f->sk[i - 1]; f->ck[i] = sq(f->ck[i - 1]) - sq(f->sk[i - 1]); }
    const float eta = 1.55f; float st = f->so / eta, ct = sqrtf(1 - st * st), etap = sqrtf(eta * eta - f->so * f->so) / f->co; f->go = asinf(h); f->gt = asinf(clampf(h / etap, -1, 1));
    float F = fr_diel(f->co * sqrtf(1 - h * h), eta), path = 2 * cosf(f->gt) / ct; V T = v3(expf(-siga.x * path), expf(-siga.y * path), expf(-siga.z * path));
    f->ap[0] = v3(F * coat, F * coat, F * coat); f->ap[1] = mul(T, sq(1 - F)); f->ap[2] = mul(had(f->ap[1], T), F);
    f->ap[3] = v3(f->ap[2].x * F * T.x / (1 - F * T.x), f->ap[2].y * F * T.y / (1 - F * T.y), f->ap[2].z * F * T.z / (1 - F * T.z));
    float s = 0; for (int i = 0; i < 4; i++) s += f->app[i] = lum(f->ap[i]) + 1e-5f; for (int i = 0; i < 4; i++) f->app[i] /= s;
}
static void fib_tilt(const Fibre *f, int p, float *so, float *co) {   // cuticle scales shift each lobe along the fibre
    *so = f->so; *co = f->co; if (p == 0) { *so = f->so * f->ck[1] - f->co * f->sk[1]; *co = f->co * f->ck[1] + f->so * f->sk[1]; }
    if (p == 1) { *so = f->so * f->ck[0] + f->co * f->sk[0]; *co = f->co * f->ck[0] - f->so * f->sk[0]; } if (p == 2) { *so = f->so * f->ck[2] + f->co * f->sk[2]; *co = f->co * f->ck[2] - f->so * f->sk[2]; } *co = fabsf(*co);
}
static V fibre_f(const Fibre *f, V wi, float *pdf) {   // f*cos summed over R, TT, TRT, rest
    float si = clampf(dot(wi, f->x), -.9999f, .9999f), ci = sqrtf(1 - si * si), phi = atan2f(dot(wi, f->z), dot(wi, f->y)) - f->phio; V L = {0}; *pdf = 0;
    for (int p = 0; p < 4; p++) { float so, co; fib_tilt(f, p, &so, &co); float m = fib_m(ci, co, si, so, f->v[p]) * (p < 3 ? fib_n(phi, p, f) : 1 / (2 * PI)); L = add(L, mul(f->ap[p], m)); *pdf += f->app[p] * m; }
    return L;
}
static V fibre_dir(const Fibre *f, Rng *r) {
    float u = rnd(r); int p = 0; while (p < 3 && u >= f->app[p]) u -= f->app[p++]; float so, co; fib_tilt(f, p, &so, &co); float a, b; rnd2(r, &a, &b); a = fmaxf(a, 1e-5f);
    float v = f->v[p], ct = 1 + v * logf(a + (1 - a) * expf(-2 / v)), st = sqrtf(fmaxf(0, 1 - ct * ct)), si = clampf(-ct * so + st * cosf(2 * PI * b) * co, -.9999f, .9999f), ci = sqrtf(1 - si * si), d;
    if (p < 3) { float lo = logis_cdf(-PI, f->s), k = logis_cdf(PI, f->s) - lo, q = clampf(rnd(r) * k + lo, 1e-6f, 1 - 1e-6f); d = 2 * p * f->gt - 2 * f->go + p * PI + clampf(-f->s * logf(1 / q - 1), -PI, PI); } else d = 2 * PI * rnd(r);
    d += f->phio; return norm(add(mul(f->x, si), add(mul(f->y, ci * cosf(d)), mul(f->z, ci * sinf(d)))));
}
static V melanin(float eu, float ph) { return add(mul(v3(.419f, .697f, 1.37f), eu), mul(v3(.187f, .4f, 1.05f), ph)); }
// --- subsurface: photons random-walk through the real mesh, so ears glow and creases stay dark for the right reason
static V SSS_R; static int SSS_MAX = 160;
static void sss_coeff(V A, V *a, V *st) {
    float *x = &A.x, *y = &a->x, *z = &st->x, *m = &SSS_R.x;
    for (int i = 0; i < 3; i++) { float q = clampf(x[i], .002f, .985f); y[i] = 1 - expf(-5.09406f * q + 2.61188f * q * q - 4.31805f * q * q * q); z[i] = 1 / (m[i] * (1.9f - q + 3.5f * sq(q - .8f))); }
}
static int sss_walk(const Bvh *b, V *p, V *n, V *T, V alb, float far, Rng *r) {   // moves p,n to the exit; 0 if absorbed. far: local stretch of the walk
    V a, st; sss_coeff(alb, &a, &st); if (far != 1) st = mul(st, 1 / far); V o = *p, d = cos_dir(mul(*n, -1), r), w = {1, 1, 1}; o = mad(o, *n, -2e-6f);
    for (int i = 0; i < SSS_MAX; i++) {
        V pc = had(w, a); float s = pc.x + pc.y + pc.z; if (s < 1e-6f) return 0; pc = mul(pc, 1 / s); float u = rnd(r); int c = u < pc.x ? 0 : u < pc.x + pc.y ? 1 : 2;
        float dist = -logf(1 - rnd(r) + 1e-9f) / comp(st, c); Hit h = {dist, 0, 0, -1}; int hit = bvh_hit(b, o, d, 1e-7f, &h, 0, 0, 0); float t = hit ? h.t : dist;
        V tr = v3(expf(-st.x * t), expf(-st.y * t), expf(-st.z * t));
        if (hit) { w = mul(had(w, tr), 1 / (dot(pc, tr) + 1e-12f)); *p = mad(o, d, t); V ng = tri_ng(h.id), ns = norm(tri_mix(VN, h)); *n = dot(ns, ng) > .1f ? ns : ng; *T = had(*T, w); return h.id + 1; }
        V f = had(st, tr); w = mul(had(had(w, a), f), 1 / (dot(pc, f) + 1e-12f)); o = mad(o, d, t); d = sph_unit(r);
        float q = maxc(w); if (i > 8 && q < .6f) { if (rnd(r) > q) return 0; w = mul(w, 1 / q); }
    }
    return 0;
}
// --- procedural skin relief, in metres, evaluated in object space (pores, fine crossing lines, lip creases)
static float K_PORE, K_LINE, K_LIP, K_CREASE = 1, K_MESO, CREASE_UP, K_EAR, EAR_DEPTH;   // round7 Carbon, default 0, loaded in skin4_load
static struct { V c; float r, dark, rise; } MOLE[32]; static int nMOLE;
static inline float groove(float d, float w) { float q = d / w; return q * q > 9 ? 0 : -expf(-q * q); }
static float creases(V p) {   // where an adult face folds when it moves: millimetre-wide, tenths of a millimetre deep
    if (p.y > -.105f || p.z < 1.53f || p.z > 1.70f) return 0; if (p.z > 1.628f) p.z -= CREASE_UP; float x = fabsf(p.x), h = 0, s = p.x > 0 ? 1.12f : .9f, w = .0007f * vnoise(mul(p, 150));
    if (p.z < 1.592f && p.z > 1.540f && x > .012f && x < .042f) { float t = (1.5860f - p.z) / .034f; h += .00030f * s * smooth(-.02f, .22f, t) * smooth(1.05f, .55f, t) * groove(x - (.0186f + .0128f * t + .0030f * t * t) + w, .0019f); }   // nasolabial
    if (p.z > 1.594f && p.z < 1.616f && x > .010f && x < .046f) {
        float t = (x - .0150f) / .026f; h += .00016f * smooth(-.05f, .15f, t) * smooth(1.0f, .45f, t) * groove(p.z - (1.6105f - .0125f * t + .0050f * t * t) + w, .0016f);   // tear trough
        t = (x - .017f) / .027f; h += .00005f * smooth(0, .2f, t) * smooth(1.05f, .7f, t) * (groove(p.z - (1.6112f - .0045f * sinf(PI * sat(t))) + .5f * w, .0006f) + .7f * groove(p.z - (1.6092f - .0055f * sinf(PI * sat(t))) - .4f * w, .0006f)); }   // lower lid
    if (p.z > 1.652f && x < .044f) for (int i = 0; i < 3; i++) { float z = 1.6625f + .0098f * i + .0016f * vnoise(v3(p.x * 55, i * 7.f, 1)) - .0011f * cosf(p.x * 70); h += .000045f * smooth(.044f, .020f, x) * (.55f + .45f * vnoise(v3(p.x * 80, i * 3.f, 5))) * groove(p.z - z, .0008f); }   // forehead
    if (p.z > 1.632f && p.z < 1.652f && x < .010f) h += .00007f * groove(x - .0052f - .0004f * s + .4f * w, .0009f) * smooth(1.632f, 1.638f, p.z) * smooth(1.652f, 1.645f, p.z);   // between the brows
    return h * K_CREASE;
}
static float meso(V p) {   // the scale between wrinkles and pores: short crossing furrows that follow the relaxed tension lines
    float x = fabsf(p.x), brow = smooth(1.638f, 1.650f, p.z), eye = expf(-sq((x - .031f) / .024f) - sq((p.z - 1.610f) / .010f)), a = lerp(.95f, .05f, fmaxf(brow, eye)) * (p.x > 0 ? 1 : -1), c = cosf(a), s = sinf(a);
    float u = p.x * c - p.z * s, v = p.x * s + p.z * c, h = 0; for (int i = 0; i < 2; i++) { float k = i ? 1.9f : 1; V q = v3(u * 330 * k + 3 * i, v * 1050 * k, p.y * 420 * k); float n = 1 - fabsf(vnoise(q)); h -= n * n * n * (i ? .5f : 1); }
    return h;
}
static float ear_height(V p) {   // cartilage the scan smoothed away: helix rim, antihelix fork, concha bowl, tragus. canonical ear box only
    float x = fabsf(p.x); if (K_EAR <= 0 || x < .060f || p.y < -.075f || p.y > -.018f || p.z < 1.548f || p.z > 1.645f) return 0;   // round4: lobe was cut off
    float s = p.x > 0 ? 1 : .88f, u = (p.y + .047f) / .0135f, v = (p.z - 1.603f) / .0275f, r = sqrtf(u * u + v * v);
    float h = .70f * expf(-sq((r - .88f) / .10f)) - .95f * expf(-sq((r - .64f) / .10f)) + .55f * expf(-sq((r - .42f) / .11f)) - .70f * expf(-sq(r / .28f));
    // antihelix: a ridge inside the helix that forks upward into two crura, with the triangular fossa between them
    float th = atan2f(v, u), fork = smooth(-.2f, .5f, v);
    h += .38f * expf(-sq((r - .55f) / .09f)) * smooth(-1.2f, -.2f, th) * smooth(2.6f, 1.6f, th);
    h += fork * (.30f * expf(-sq((u + .28f - .35f * v) / .13f)) + .30f * expf(-sq((u - .30f + .10f * v) / .13f))) * smooth(.1f, .45f, v) * smooth(1.05f, .75f, v);
    h -= fork * .35f * expf(-sq(u / .22f) - sq((v - .62f) / .20f));   // triangular fossa
    h += .55f * expf(-sq((p.y + .064f) / .005f) - sq((p.z - 1.600f) / .008f));   // tragus
    h += .40f * expf(-sq((p.y + .036f) / .006f) - sq((p.z - 1.586f) / .007f));   // antitragus
    h += .35f * expf(-sq((p.y + .040f) / .008f) - sq((p.z - 1.578f) / .008f));   // lobe crease shoulder
    h -= .85f * expf(-sq((p.y + .055f) / .0045f) - sq((p.z - 1.599f) / .0055f));   // round7: auditory meatus recess behind tragus
    if (EAR_DEPTH > 0) { h -= .30f * expf(-sq((r - .74f) / .07f)) * smooth(-.5f, .1f, th) * smooth(1.9f, 1.2f, th);   // scaphoid trench (Carbon)
        h -= .28f * expf(-sq((p.y + .050f) / .0045f) - sq((p.z - 1.583f) / .006f)); }   // intertragic notch
    return K_EAR * s * h * smooth(.060f, .070f, x);
}
static float skin_height(V p, float lip, float tz) {
    V q = mul(p, 1 / .00115f); float f2, f1 = worley(q, &f2), h = creases(p) + ear_height(p); if (K_MESO > 0) h += K_MESO * (1 - lip) * meso(p);
    for (int i = 0; i < nMOLE; i++) if (MOLE[i].rise > 0) h += MOLE[i].rise * gauss3(p, MOLE[i].c, MOLE[i].r);
    h -= K_PORE * (.35f + .85f * tz) * expf(-sq(f1 / .30f)) * (.4f + 1.2f * h3((int)floorf(q.x * .37f + 90), (int)floorf(q.y * .37f + 90), (int)floorf(q.z * .37f + 90)));
    h += K_LINE * (1 - lip) * (smooth(0, .22f, f2 - f1) - 1) * .5f + K_LINE * .9f * vnoise(mul(p, 1 / .0004f));
    if (lip > .01f) { float c = p.x + .0010f * vnoise(mul(p, 260)); h += lip * K_LIP * (vnoise(v3(c * 1450, p.z * 130, 3)) + .55f * vnoise(v3(c * 3100, p.z * 260, 9))); }
    return h;
}
static V bump_skin(V p, V n, float lip, float tz) {
    V t, b; onb(n, &t, &b); const float e = .00009f; float h0 = skin_height(p, lip, tz), hu = skin_height(mad(p, t, e), lip, tz), hv = skin_height(mad(p, b, e), lip, tz);
    return norm(sub(n, add(mul(t, (hu - h0) / e), mul(b, (hv - h0) / e))));
}
static Tex TC; static float CL_PHOTO, CL_TILE = .2636f;   // photographed cloth: r shade about its mean (half = mean), g height, b occlusion
static V cloth_at(float u, float v) { u /= CL_TILE; v /= CL_TILE; return tex_get(&TC, u - floorf(u), v - floorf(v), 0); }
// --- jersey knit: V-stitches in metric cloth uv (metres)
static float WALE = .0011f, COURSE = .00095f, KNIT_SOFT;   // round7, default 0 (rattle_pt.c loads knit_soft)
static float knit_height_ex(float u, float v, float soft) {
    float x = u / WALE, y = v / COURSE; float fx = x - floorf(x), s = fx < .5f ? fx * 2 : 2 - fx * 2, yy = y + s * .85f; yy -= floorf(yy);
    float a = sinf(PI * yy), b = sinf(PI * (fx < .5f ? fx * 2 : fx * 2 - 1));
    float twist = .12f * sinf(2 * PI * (x * 2.f + y * 3.f));   // Neon yarn-ply catchlight, gated by soft so clip collar is unchanged at 0
    return a * powf(fmaxf(0, b), lerp(.5f, .72f, clampf(soft, 0.f, 1.f))) + clampf(soft, 0.f, 1.f) * twist;
}
static float knit_height(float u, float v) { return knit_height_ex(u, v, KNIT_SOFT); }
