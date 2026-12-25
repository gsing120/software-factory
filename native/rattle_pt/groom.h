// Strand growth on the real scalp, brow ridge, lid margins and jaw. MIT, clean-room.
// Every root is a point on the CC0 surface; every knot is kept outside it by a closest-point query.
#pragma once
#include "scene.h"
#define KN 10
typedef struct { V p[KN]; float L; } Guide;
static int g_count[NKIND], g_pushed; static float g_coh, g_px; static V WHORL;
static float zone_beard(V p) {
    float x = fabsf(p.x), lip = expf(-sq(p.x / .0262f) - sq((p.z - 1.5560f) / .0085f)), t = smooth(1.590f, 1.552f, p.z + .35f * (x - .05f)) * smooth(.018f, .040f, x) * smooth(1.468f, 1.500f, p.z) * smooth(-.034f, -.066f, p.y);
    float m = expf(-sq(p.x / .0235f) - sq((p.z - 1.5715f) / .0052f)), c = expf(-sq(p.x / .028f) - sq((p.z - 1.522f) / .019f)); return sat(fmaxf(fmaxf(m, c), .85f * t)) * (1 - sat(1.5f * lip)) * (p.y < -.03f);
}
static V skin_closest(V p, V *n, float *dist) {   // nearest skin point, smooth normal, signed distance
    Hit h = {BIG, 0, 0, -1}; V q = p; if (!bvh_closest(&B[S_SKIN], p, .08f, &h, &q, 0, 0)) { *n = v3(0, 0, 1); *dist = .08f; return p; }
    *n = norm(tri_mix(VN, h)); V d = sub(p, q); *dist = dot(d, *n) >= 0 ? len(d) : -len(d); return q;
}
// area-weighted roots on skin triangles, density given per vertex
typedef float (*Dens)(int vert, V p);
typedef struct { float *cdf; int *id, n; } Sampler;
static Sampler sampler(Dens f) {
    Sampler s = {0}; int n = B[S_SKIN].nprim; s.cdf = xmalloc(n * 4); s.id = xmalloc(n * 4); float a = 0;
    for (int i = 0; i < n; i++) { int *t = TI[i]; float w = 0; for (int k = 0; k < 3; k++) w += f(t[k], VC[t[k]]); if (w <= 0) continue; a += w * len(cross(sub(VP[t[1]], VP[t[0]]), sub(VP[t[2]], VP[t[0]]))); s.cdf[s.n] = a; s.id[s.n++] = i; }
    return s;
}
static V sample_root(const Sampler *s, Rng *r, V *n, float *scalp) {
    float u = rnd(r) * s->cdf[s->n - 1]; int a = 0, b = s->n - 1; while (a < b) { int m = (a + b) / 2; if (s->cdf[m] < u) a = m + 1; else b = m; }
    float x = sqrtf(rnd(r)), y = rnd(r); Hit h = {0, x * (1 - y), x * y, s->id[a]}; *n = norm(tri_mix(VN, h)); if (scalp) *scalp = tri_attr(h, 1); return tri_mix(VP, h);
}
static void sampler_free(Sampler *s) { free(s->cdf); free(s->id); }
static void strand_emit(const V *p, int k, float r0, float r1, Strand s, float rmin) {   // widen sub-pixel fibres, keep their coverage as probability
    float m = .5f * (r0 + r1), w = fmaxf(1, rmin / m); s.alpha = (uint8_t)clampf(255 / w + .5f, 6, 255); int id = strand_new(s); g_count[s.kind]++;
    for (int i = 0; i < k - 1; i++) { float a = (float)i / (k - 1), b = (float)(i + 1) / (k - 1); seg_add((Seg){p[i], p[i + 1], lerp(r0, r1, a * a) * w, lerp(r0, r1, b * b) * w, id, a, b}); }
}
// ---------------------------------------------------------------- scalp
static float topness(V p) { return smooth(1.664f, 1.712f, p.z + .10f * clampf(-p.y - .06f, 0, .06f)); }
static V flow_scalp(V p, V n) {   // crown whorl, brushed forward and across on top, down at the sides
    V r = sub(p, WHORL); float d = len(r), top = topness(p), side = p.x >= 0 ? 1 : -1; V rad = norm(ortho(r, n)), spin = cross(n, rad); rad = norm(add(rad, mul(spin, .9f * expf(-sq(d / .030f)))));
    V sweep = norm(ortho(v3(.62f, -.66f, .10f), n)), down = norm(ortho(v3(side * .10f, .34f, -1), n)); float front = smooth(-.020f, -.085f, p.y);
    V top_d = norm(lerp3(rad, sweep, smooth(.012f, .045f, d) * (.55f + .35f * front))); V side_d = norm(lerp3(down, rad, .30f * smooth(-.02f, .03f, p.y)));
    if (p.y < -.075f && top < .6f) side_d = norm(add(side_d, mul(norm(ortho(v3(0, .5f, -.8f), n)), .6f))); return norm(ortho(lerp3(side_d, top_d, smooth(.10f, .75f, top)), n));
}
static float HAIR_TOP = .036f, HAIR_SIDE = .0065f, HAIR_VOL = .0125f, HAIR_LOCK = .85f, HAIR_R = .000043f;
static void guide_grow(Guide *g, V root, V n0, float scalp, Rng *r) {
    float top = topness(root), front = smooth(-.085f, -.125f, root.y) * top, edge = smooth(.35f, 1, scalp), a1 = vnoise(add(mul(root, 62), v3(4, 0, 0))), a2 = vnoise(add(mul(root, 140), v3(0, 9, 0)));
    g->L = lerp(HAIR_SIDE, HAIR_TOP, powf(top, 1.35f)) * (.80f + .34f * rnd(r)) * lerp(.42f, 1, edge) * (1 + .16f * a1); float vol = lerp(.0014f, HAIR_VOL, powf(top, 1.2f)) * (.40f + .66f * sqrtf(rnd(r))) * (1 + .30f * a1 + .16f * a2 + .30f * front);
    V f = flow_scalp(root, n0); V up_ = norm(ortho(v3(.86f, .10f, .50f), n0)); f = norm(lerp3(f, up_, .90f * smooth(-.070f, -.120f, root.y) * top)); float yaw = (.40f * a1 + .16f * a2) * lerp(.35f, 1, top) + .045f * rgauss(r); f = rot(f, n0, yaw); float lift = lerp(.30f, .95f, top) + .35f * front + .12f * rgauss(r);
    V p = root, d = norm(add(mul(f, cosf(lift)), mul(n0, sinf(lift)))); g->p[0] = mad(p, n0, -.0004f); float ds = g->L / (KN - 1), twist = .34f * rnd(r) - .17f;
    for (int k = 1; k < KN; k++) {
        p = mad(p, d, ds); V n; float h; V q = skin_closest(p, &n, &h); float t = (float)k / (KN - 1), want = vol * smooth(0, .45f, t) * (1 - .38f * t * t) + .0004f; if (h < .00045f) { p = mad(q, n, .00045f + .0002f * t); h = .00045f; }
        V fl = flow_scalp(q, n); fl = norm(lerp3(fl, norm(ortho(v3(.92f, .30f, -.10f), n)), .88f * smooth(-.060f, -.110f, root.y) * top)); fl = rot(fl, n, yaw * (1 - .5f * t) + twist * t * t * top); float vn = clampf((want - h) / (3.2f * ds), -.75f, 1.1f); V tgt = norm(add(add(fl, mul(n, vn)), v3(0, 0, -.18f * t * top))); d = norm(lerp3(d, tgt, .52f)); g->p[k] = p;
    }
}
static float dens_scalp(int v, V p) { float s = VA[v][1]; (void)p; return .05f * s + .95f * s * s * s; }
static float dens_beard(int v, V p) { return zone_beard(p) * (1 - VA[v][0]) * (1 - VA[v][1]); }
static float dens_face(int v, V p) { return p.y < -.02f && p.z > 1.46f && p.z < 1.70f ? (1 - VA[v][0]) * (1 - VA[v][1]) * (1 - VA[v][2]) : 0; }
static void groom_scalp(int guides, int hairs, float mel) {
    if (!hairs) return; Sampler s = sampler(dens_scalp); Guide *G = xmalloc(guides * sizeof *G); V (*P)[KN] = xmalloc((size_t)hairs * sizeof *P); float *w = xmalloc(hairs * 4), *tone = xmalloc(hairs * 4); uint8_t *bad = xmalloc(hairs); int pushed = 0;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < guides; i++) { Rng r = rng_make(i, 11); r.dim = 99; V n; float sc; V p = sample_root(&s, &r, &n, &sc); guide_grow(&G[i], p, n, sc, &r); }
    #pragma omp parallel for schedule(dynamic, 256) reduction(+ : pushed)
    for (int i = 0; i < hairs; i++) {
        Rng r = rng_make(i, 23); r.dim = 99; V n; float sc; V root = sample_root(&s, &r, &n, &sc); int b[2] = {0, 0}; float d[2] = {BIG, BIG};
        for (int g = 0; g < guides; g++) { V e = sub(G[g].p[0], root); float q = dot(e, e); if (q < d[0]) { d[1] = d[0]; b[1] = b[0]; d[0] = q; b[0] = g; } else if (q < d[1]) d[1] = q, b[1] = g; }
        Guide *g = &G[b[0]], *g2 = &G[b[1]]; float top = topness(root), stray = rnd(&r) < .018f + .03f * (1 - sc) ? 1 : 0, cl = stray ? .12f : (HAIR_LOCK + .16f * (rnd(&r) - .5f)) * lerp(.55f, 1, top), mixg = .14f * rnd(&r), keep = clampf(.92f + .18f * rgauss(&r), .42f, 1.15f) * lerp(.55f, 1, smooth(.15f, .85f, sc));
        V off = sub(root, g->p[0]), bend = mul(v3(rgauss(&r), rgauss(&r), rgauss(&r)), (stray ? .0034f : .0011f) * lerp(.35f, 1, top)); float ph = 6.28f * rnd(&r), cr = (.00010f + .00014f * top) * (.5f + rnd(&r)); V ax, ay; onb(n, &ax, &ay); if (d[0] > sq(.014f)) keep = 0;
        for (int k = 0; k < KN; k++) {
            float t = (float)k / (KN - 1), u = t * keep * (KN - 1), f = u - floorf(u); int j = (int)u; if (j > KN - 2) j = KN - 2, f = u - j; V gp = lerp3(g->p[j], g->p[j + 1], f), gq = lerp3(g2->p[j], g2->p[j + 1], f);
            V rel = lerp3(sub(gp, g->p[0]), sub(gq, g2->p[0]), mixg), free_ = add(root, rel), tied = add(gp, mul(off, .16f)); V p = lerp3(free_, tied, sat(cl) * powf(t, .85f)); p = add(p, mul(bend, t * t)); p = add(p, mul(add(mul(ax, cosf(ph + 9 * t)), mul(ay, sinf(ph + 9 * t))), cr * t));
            if (k) { V m; float h; V q = skin_closest(p, &m, &h); if (h < .00012f) { p = mad(q, m, .00012f + .0004f * t); pushed++; } } else p = mad(root, n, -.0004f); P[i][k] = p;
        }
        w[i] = sc; bad[i] = keep <= 0; { Rng q = rng_make(b[0], 5); q.dim = 99; tone[i] = .50f + 1.05f * rnd(&q); }
    }
    for (int i = 0; i < hairs; i++) if (!bad[i]) { Rng r = rng_make(i, 37); r.dim = 99; float thin = lerp(.55f, 1, smooth(.2f, .9f, w[i])) * (.85f + .3f * rnd(&r)), grey = rnd(&r) < .006f; strand_emit(P[i], KN, HAIR_R * thin, HAIR_R * .42f * thin, (Strand){K_SCALP, 255, grey ? .12f : mel * tone[i] * (.78f + .44f * rnd(&r)),   .09f + .14f * rnd(&r), .80f + .45f * rnd(&r)}, g_px * .15f); }
    // orientation coherence of neighbours: 1 = combed glass, 0 = fur explosion
    double c = 0; int m = 0; for (int i = 0; i < hairs && m < 1500; i += hairs / 1500 + 1) { if (bad[i]) continue; int b = -1; float bd = BIG; for (int j = 0; j < hairs; j += 1) if (j != i && !bad[j]) { V e = sub(P[j][0], P[i][0]); float q = dot(e, e); if (q < bd) bd = q, b = j; } if (b < 0) continue; c += dot(norm(sub(P[i][KN - 1], P[i][0])), norm(sub(P[b][KN - 1], P[b][0]))); m++; } g_coh = m ? c / m : 0;
    g_pushed = pushed; free(G); free(P); free(w); free(tone); free(bad); sampler_free(&s);
}
// ---------------------------------------------------------------- brows, lashes, stubble, vellus
static int front_hit(float x, float z, V *p, V *n, int *set) {   // look at the face from the front
    Hit h = {.2f, 0, 0, -1}; V o = v3(x, -.26f, z), d = v3(0, 1, 0); *set = -1; for (int s = 0; s < 2; s++) if (bvh_hit(&B[s], o, d, 1e-6f, &h, 0, 0, 0)) *set = s; if (*set < 0) return 0; *p = mad(o, d, h.t); *n = norm(tri_mix(VN, h)); return 1;
}
static void hug(V *P, int k, V root, V n, V dir, float L, float lift, float height, Rng *r) {   // lay a short hair along the skin
    V p = root, d = norm(add(dir, mul(n, lift))); P[0] = mad(root, n, -.0003f); float wob = .10f * rgauss(r);
    for (int i = 1; i < k; i++) { p = mad(p, d, L / (k - 1)); V m; float h; V q = skin_closest(p, &m, &h); if (h < .00012f) { p = mad(q, m, .00012f); h = .00012f; } float t = (float)i / (k - 1); V tn = norm(ortho(rot(dir, m, wob * t), m)); d = norm(add(d, add(mul(tn, .5f), mul(m, clampf((height * (.4f + t) - h) / (L * .4f), -.6f, .5f))))); P[i] = p; }
}
static void groom_brows(int per, float mel) {
    for (int side = -1; side <= 1; side += 2) for (int i = 0; i < per; i++) {
        Rng r = rng_make(i + (side > 0) * 100000, 41); r.dim = 99; float t = rnd(&r); if (rnd(&r) > smooth(-.10f, .20f, t) * smooth(1.06f, .72f, t)) continue; float lean = side > 0 ? .0006f : -.0002f;
        float x = lerp(.0105f, .0560f, t), mid = 1.6352f + lean + .0052f * smooth(0, .70f, t) - .0060f * smooth(.62f, 1.05f, t), half = lerp(.0052f, .0020f, smooth(.40f, 1, t)) * lerp(.86f, 1, smooth(0, .25f, t)), v = clampf(rgauss(&r) * .52f, -1.25f, 1.25f), z = mid + v * half;
        V p, n; int s; if (!front_hit(x * side, z, &p, &n, &s) || s != S_SKIN) continue; float ang = lerp(1.15f, -.10f, smooth(-.02f, .62f, t)) - .46f * v * smooth(.08f, .4f, t) + .16f * rgauss(&r); V dir = norm(ortho(v3(side * cosf(ang), 0, sinf(ang)), n)), P[6];
        float L = lerp(.0062f, .0088f, smooth(0, .4f, t)) * lerp(1, .68f, smooth(.62f, 1, t)) * (.62f + .5f * rnd(&r)); hug(P, 6, p, n, dir, L, .34f, .0008f + .0005f * rnd(&r), &r);
        strand_emit(P, 6, .000036f * (.8f + .4f * rnd(&r)), .000010f, (Strand){K_BROW, 255, mel * (.85f + .5f * rnd(&r)), .25f, 1.1f}, g_px * .12f);
    }
}
static int lid_edge(float x, int up, V *p, V *n) {   // walk from the open eye to where skin first covers it
    float z = 1.6195f; V q, m; int s; if (!front_hit(x, z, &q, &m, &s) || s != S_EYE) { z = 1.6165f; if (!front_hit(x, z, &q, &m, &s) || s != S_EYE) return 0; } float a = z, b = z + (up ? .014f : -.014f); if (!front_hit(x, b, &q, &m, &s) || s != S_SKIN) return 0;
    for (int i = 0; i < 22; i++) { float c = .5f * (a + b); if (front_hit(x, c, &q, &m, &s) && s == S_EYE) a = c; else b = c; } return front_hit(x, b + (up ? 2e-5f : -2e-5f), p, n, &s) && s == S_SKIN;
}
static void groom_lashes(int upper, int lower, float mel) {
    for (int side = -1; side <= 1; side += 2) for (int lid = 0; lid < 2; lid++) {
        int n = lid ? lower : upper; float x0 = 1, x1 = 0; for (float x = .010f; x < .056f; x += .00025f) { V p, m; if (lid_edge(x * side, !lid, &p, &m)) { x0 = fminf(x0, x); x1 = fmaxf(x1, x); } } if (x1 <= x0) continue;
        for (int i = 0; i < n; i++) {
            Rng r = rng_make(i + side * 5000 + lid * 20000 + 60000, 53); r.dim = 99; float t = (i + .5f + .9f * (rnd(&r) - .5f)) / n; if (lid) t = .16f + .82f * t; else t = .07f + .92f * t; int tuft = (int)(t * (lid ? 22 : 34)); float tc = (tuft + .5f) / (lid ? 22 : 34); V p, m; if (!lid_edge(lerp(x0, x1, t) * side, !lid, &p, &m)) continue;
            float mid = smooth(0, .35f, t) * smooth(1.10f, .75f, t), L = (lid ? .0036f + .0022f * mid : .0052f + .0040f * mid) * (.72f + .42f * rnd(&r)), fan = (lid ? .70f : .85f) * (t - .42f) + 2.6f * (tc - t) + .07f * rgauss(&r);
            V f = norm(v3(side * fan, -1, lid ? -.62f : -.10f + .10f * rgauss(&r))), up = v3(side * fan * .35f, .12f, lid ? .28f : .62f + .14f * rgauss(&r)), P[7]; p = add(p, v3(0, -.00015f, lid ? -.00025f : .00030f)); for (int k = 0; k < 7; k++) { float q = k / 6.f; P[k] = add(p, mul(add(mul(f, q), mul(up, q * q)), L)); } P[0] = add(P[0], v3(0, .0004f, 0));
            strand_emit(P, 7, lid ? .000032f : .000046f, .000008f, (Strand){K_LASH, 255, mel * 1.35f, .1f, 1}, g_px * .11f);
        }
    }
}
static void groom_short(Dens f, int n, int kind, float mel) {
    if (!n) return; Sampler s = sampler(f); const int skin2 = cf("skin_model", 1) >= 2;
    for (int i = 0; i < n; i++) {
        Rng r = rng_make(i, 71 + kind); r.dim = 99; V m; V p = sample_root(&s, &r, &m, 0), dir = norm(ortho(v3((p.x > 0 ? 1 : -1) * (.35f + 6 * fabsf(p.x)), .15f, p.z > 1.625f ? .5f : -.9f), m)); dir = rot(dir, m, .45f * rgauss(&r)); V P[4];
        if (skin2) {   // seen from the front, a hair thinner than a pixel is only a grey dot: down stays where it catches light at the outline, stubble below the cheek line
            float x = fabsf(p.x), top = x < .027f ? 1.577f : lerp(1.556f, 1.603f, smooth(.030f, .072f, x)); if (kind == K_STUBBLE ? p.z > top + .004f * rgauss(&r) : m.y < -.42f) continue;
        }
        if (kind == K_STUBBLE) { float L = .00030f + .00045f * rnd(&r); V d = norm(add(mul(dir, .8f), mul(m, .75f))); for (int k = 0; k < 3; k++) P[k] = add(mad(p, m, -.00015f), mul(d, L * k * .5f)); strand_emit(P, 3, .000036f * (.8f + .4f * rnd(&r)), .000030f, (Strand){K_STUBBLE, 255, mel * (.8f + .6f * rnd(&r)), .3f, 1}, g_px * .10f); }
        else { hug(P, 4, p, m, dir, .0009f + .0014f * rnd(&r), .55f, .0004f + .0004f * rnd(&r), &r); strand_emit(P, 4, .000011f, .000005f, (Strand){K_VELLUS, 255, .1f, .1f, 1}, g_px * .09f); }
    }
    sampler_free(&s);
}
static void groom_fuzz(int n) {   // loose fibre ends standing off the knit
    Bvh *b = &B[S_CLOTH]; if (!n || !b->nprim) return; int t0 = 0; for (int s = 0; s < S_CLOTH; s++) t0 += B[s].nprim; float *cdf = xmalloc(b->nprim * 4), a = 0; for (int i = 0; i < b->nprim; i++) { int *t = TI[t0 + i]; a += len(cross(sub(VP[t[1]], VP[t[0]]), sub(VP[t[2]], VP[t[0]]))); cdf[i] = a; }
    for (int i = 0; i < n; i++) {
        Rng r = rng_make(i, 97); r.dim = 99; float u = rnd(&r) * a; int lo = 0, hi = b->nprim - 1; while (lo < hi) { int m = (lo + hi) / 2; if (cdf[m] < u) lo = m + 1; else hi = m; } float x = sqrtf(rnd(&r)), y = rnd(&r); Hit h = {0, x * (1 - y), x * y, t0 + lo}; V p = tri_mix(VP, h), m = norm(tri_mix(VN, h)), d = norm(add(mul(m, .55f), sph_unit(&r))), P[5]; if (dot(d, m) < .05f) d = norm(add(d, mul(m, .3f)));
        float L = .0006f + .0016f * sq(rnd(&r)); P[0] = p; for (int k = 1; k < 5; k++) { p = mad(p, d, L / 4); d = norm(add(d, mul(sph_unit(&r), .55f))); if (dot(d, m) < 0) d = norm(ortho(d, m)); P[k] = p; } strand_emit(P, 5, .000010f, .000007f, (Strand){K_FUZZ, 255, 0, 0, 1}, g_px * .08f);
    }
    free(cdf);
}
static void groom_all(float px) {
    g_px = fminf(px, .0009f); WHORL = cv("whorl", v3(.012f, .030f, 1.7200f)); HAIR_TOP = cf("hair_top_mm", 36) * .001f; HAIR_SIDE = cf("hair_side_mm", 6.5f) * .001f; HAIR_VOL = cf("hair_volume_mm", 12.5f) * .001f; HAIR_LOCK = cf("hair_lock", .85f); HAIR_R = cf("hair_radius_um", 43) * 1e-6f; float mel = cf("hair_melanin", 2.1f);
    groom_scalp((int)cf("guides", 1500), (int)cf("hairs", 0), mel); groom_brows((int)cf("brows", 0), mel); groom_lashes((int)cf("lashes", 0), (int)cf("lashes_low", 0), mel); groom_short(dens_beard, (int)cf("stubble", 0), K_STUBBLE, mel); groom_short(dens_face, (int)cf("vellus", 0), K_VELLUS, 0); groom_fuzz((int)cf("fuzz", 0));
}
static void groom_dump(const char *path) {   // int32 count; then per segment: kind strand a(3) b(3) r0 r1 alpha
    FILE *f = fopen(path, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(2); } fwrite(&nSG, 4, 1, f);
    for (int i = 0; i < nSG; i++) { Seg *s = &SG[i]; float o[11] = {ST[s->s].kind, s->s, s->a.x, s->a.y, s->a.z, s->b.x, s->b.y, s->b.z, s->r0, s->r1, ST[s->s].alpha / 255.f}; fwrite(o, 4, 11, f); } fclose(f);
}
static void groom_stats(void) { printf(",\"scalp_hairs\":%d,\"brow_hairs\":%d,\"lashes\":%d,\"vellus\":%d,\"stubble\":%d,\"cloth_fuzz\":%d,\"coherence\":%.3f,\"knots_pushed_out\":%d", g_count[K_SCALP], g_count[K_BROW], g_count[K_LASH], g_count[K_VELLUS], g_count[K_STUBBLE], g_count[K_FUZZ], g_coh, g_pushed); }
