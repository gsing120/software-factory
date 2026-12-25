// Groom system 2: a textured crop with short faded sides. MIT, clean-room.
//   Placement is decided in canonical space (one reference head), growth happens on the real, individual skin,
//   so one groom fits every identity. Locks are nested: smooth guide field > locks > strand groups > fibre frizz.
#pragma once
#include "groom.h"
typedef struct { V p, n, c; float s; } Root;   // skin point, normal, canonical point, scalp weight
static V EYEC[2]; static float EYER; static Bvh BCAN;   // canonical skin, for placing features by reference-head coordinates
static Root root_at(Hit h) { return (Root){tri_mix(VP, h), norm(tri_mix(VN, h)), tri_mix(VC, h), tri_attr(h, 1)}; }
static Root root_draw(const Sampler *s, Rng *r) {
    float u = rnd(r) * s->cdf[s->n - 1]; int a = 0, b = s->n - 1; while (a < b) { int m = (a + b) / 2; if (s->cdf[m] < u) a = m + 1; else b = m; }
    float x = sqrtf(rnd(r)), y = rnd(r); return root_at((Hit){0, x * (1 - y), x * y, s->id[a]});
}
static float near_skin(V p, Root *q) { Hit h = {BIG, 0, 0, -1}; V x; if (!bvh_closest(&B[S_SKIN], p, .08f, &h, &x, 0, 0)) return .08f; *q = root_at(h); q->p = x; V d = sub(p, x); return dot(d, q->n) >= 0 ? len(d) : -len(d); }
static float CROP_FRONT, CROP_TOP, CROP_SIDE, CROP_VOL, CROP_SWEEP, CROP_LOCK, CROP_GROUP, CROP_FRIZZ, CROP_R, CROP_MESS, FRINGE_SWEEP, EDGE_RAG, EDGE_GAP, SIDE_FADE, LOCK_SHEEN, FLYAWAY, TEMPLE_FADE;
static float TOP_SEP, TEMPLE_FIX, FRINGE_BREAK, BROW_BREAK, TEMPLE_COAT, LOCK_PART, BROW_STRAY, LOCK_LIFT;   // round7 Helium+Neon, all default 0
static uint32_t lock_of(V c, float cell, V *ctr);   // barber fade: density, length, thickness and pigment all taper to skin at the edge, so no arc can form
static float on_top(V c) { return smooth(1.676f, 1.708f, c.z + .25f * clampf(-c.y - .05f, 0, .09f)); }   // 1 = long hair of the top, 0 = clipped sides
static V flow2(V c, V n) {   // growth direction: out of the crown whorl, forward over the top, down and back at the sides
    V r = sub(c, WHORL); float d = len(r), top = on_top(c), side = c.x >= 0 ? 1 : -1, brow = smooth(1.700f, 1.682f, c.z) * smooth(-.105f, -.125f, c.y);
    V rad = norm(ortho(r, n)); rad = norm(add(rad, mul(cross(n, rad), .8f * expf(-sq(d / .024f)))));
    V fwd = norm(ortho(v3(CROP_SWEEP + .55f * c.x / .07f * .35f, -1, .05f), n)), fall = norm(ortho(v3(CROP_SWEEP * .8f + c.x * 3, -.1f, -1), n)), down = norm(ortho(v3(side * .05f, c.y < -.058f ? .10f : .45f, -1), n));
    V t = norm(lerp3(rad, fwd, smooth(.008f, .040f, d))); t = norm(lerp3(t, fall, brow * (1 - FRINGE_SWEEP)));
    if (FRINGE_SWEEP > 0) { V up_old = norm(ortho(v3(.92f - 2.2f * fmaxf(0, c.x), .16f, .55f), n));
        float side_t = clampf((c.x + .018f) / .055f, 0.f, 1.f);   // off-centre part, no x=0 kink (Helium)
        V up_new = norm(ortho(v3(lerp(.78f, -.22f, side_t) + .35f * vnoise(v3(c.x * 68, c.y * 42, 3.1f)), -.12f, .30f), n));
        V up = FRINGE_BREAK > 0 ? norm(lerp3(up_old, up_new, clampf(FRINGE_BREAK, 0.f, 1.f))) : up_old;
        t = norm(lerp3(t, up, FRINGE_SWEEP * smooth(-.040f, -.098f, c.y))); }   // front hair is brushed up and across, so nothing hangs in the middle of the forehead
    return norm(ortho(lerp3(down, t, smooth(.08f, .65f, top)), n));
}
static void crop_guide(Guide *g, Root o, Rng *r) {
    float top = on_top(o.c), front = smooth(-.095f, -.130f, o.c.y) * top, a1 = vnoise(add(mul(o.c, 55), v3(4, 0, 0))), a2 = vnoise(add(mul(o.c, 130), v3(0, 9, 0)));
    float g_strip = h3((int)floorf(o.c.x / .007f) + 40, 17, 3);
    if (FRINGE_BREAK > 0) g_strip = lerp(g_strip, h3((int)floorf(o.c.x / .011f) + 73, 29, 7), clampf(FRINGE_BREAK, 0.f, 1.f));   // Neon Medium: guide hash decorrelated from crop hash (identical hash squared centre strip)
    g->L = lerp(CROP_SIDE, CROP_TOP, powf(top, 1.3f)) * (.74f + .40f * rnd(r)) * (1 + .18f * a1) * lerp(1, .80f, front) * (TEMPLE_FADE > 0 ? lerp(1, FRINGE_BREAK > 0 ? .82f + .36f * g_strip : .70f + .60f * g_strip, TEMPLE_FADE * front) : 1); if (FRINGE_SWEEP > 0) g->L *= lerp(1, .52f + .48f * smooth(.25f, 1, o.s), FRINGE_SWEEP * front); float layer = lerp(.0022f, CROP_VOL, top) * (.16f + .84f * powf(rnd(r), .7f)) * (1 + .35f * a1 + .2f * a2);
    float yaw = CROP_MESS * (.55f * a1 + .34f * a2 + .22f * rgauss(r)) * lerp(.4f, 1, top), lift = lerp(.55f, 1.05f, top) * lerp(1, CROP_FRONT, front) + .14f * rgauss(r), curl = .30f * rgauss(r); V f = rot(flow2(o.c, o.n), o.n, yaw), d = norm(add(mul(f, cosf(lift)), mul(o.n, sinf(lift)))), p = o.p;
    g->p[0] = mad(o.p, o.n, -.0004f); float ds = g->L / (KN - 1);
    for (int k = 1; k < KN; k++) {
        p = mad(p, d, ds); Root q = o; float h = near_skin(p, &q), t = (float)k / (KN - 1), over = smooth(1.690f, 1.672f, q.c.z) * smooth(-.11f, -.13f, q.c.y), want = lerp(layer, fminf(layer, .0035f) , over) * smooth(0, .40f, t) * (1 - .30f * t * t) + .0005f;
        if (h < .0006f) { p = mad(q.p, q.n, .0006f + .0002f * t); h = .0006f; }
        V fl = rot(flow2(q.c, q.n), q.n, yaw * (1 - .4f * t) + curl * t * top), tgt = norm(add(add(fl, mul(q.n, clampf((want - h) / (3.0f * ds), -.8f, 1.1f))), v3(0, 0, -.22f * t * top))); d = norm(lerp3(d, tgt, .50f)); g->p[k] = p;
    }
}
static uint32_t lock_of(V c, float cell, V *ctr) {   // nearest jittered cell centre: which strand group a root belongs to
    V q = mul(c, 1 / cell); int x = floorf(q.x), y = floorf(q.y), z = floorf(q.z); float best = BIG; uint32_t id = 0;
    for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) for (int k = -1; k < 2; k++) { int X = x + i, Y = y + j, Z = z + k; V f = v3(X + h3(X, Y, Z), Y + h3(Y + 57, Z, X), Z + h3(Z, X + 113, Y)); float d = dot(sub(q, f), sub(q, f)); if (d < best) best = d, *ctr = mul(f, cell), id = hash32(X * 73856093u ^ Y * 19349663u ^ Z * 83492791u); }
    return id;
}
static V jitter3(uint32_t id, int k) { Rng q = rng_make(id, 101 + k); q.dim = 99; return v3(rgauss(&q), rgauss(&q), rgauss(&q)); }
static float RECEDE, LOCK_SPREAD, BROW_TUFT;   // round 4, off by default
static float bald(V c) {   // 0..1 of scalp weight taken away: the two corners of a hairline never go back equally far, and the front between them wanders
    if (RECEDE <= 0 || c.y > -.030f) return 0; float x = fabsf(c.x), corner = expf(-sq((x - .040f) / .0125f)) * smooth(1.655f, 1.675f, c.z) * smooth(-.035f, -.070f, c.y);
    return RECEDE * ((c.x > 0 ? .62f : .30f) * corner + .20f * vnoise(v3(c.x * 95, 3, c.z * 60)) + .13f * vnoise(v3(c.x * 260, 9, c.z * 150)) + (c.x > 0 ? 0 : .06f));
}
static float dens_crop(int v, V p) { float s = VA[v][1]; if (RECEDE > 0) { float b = bald(p); s = sat(s - b * (1 - smooth(.80f, 1.0f, s) * .55f)); } if (TEMPLE_FADE <= 0) return s * (.25f + .75f * s);
    float d = lerp(s * (.25f + .75f * s), s * s * (.12f + .88f * s), TEMPLE_FADE);
    float tab = smooth(.052f, .066f, fabsf(p.x)) * smooth(-.045f, -.065f, p.y) * smooth(-.105f, -.085f, p.y) * smooth(1.592f, 1.612f, p.z) * smooth(1.652f, 1.632f, p.z);   // the sideburn tab in front of the ear
    if (SIDE_FADE > 0) { float side = smooth(.050f, .064f, fabsf(p.x)); d *= lerp(1, .30f + .70f * smooth(1.612f, 1.686f, p.z + .5f * clampf(p.y + .07f, 0, .05f)), SIDE_FADE * side); }   // clippers: skin shows more and more towards the ear
    return d * lerp(1, .22f + .78f * sat(.5f + .5f * vnoise(mul(p, 210))), TEMPLE_FADE * tab); }   // break the tab into patches, no rectangle
static int bare_root(V c, float s, int i) {   // a hairline is not a line: groups of roots stand forward or are missing, single hairs more so
    if (EDGE_RAG <= 0 && EDGE_GAP <= 0) return 0; float near = 1 - smooth(.35f, .98f, s); if (near <= 0) return 0; V at; uint32_t id = lock_of(c, .0034f, &at);
    float shift = EDGE_RAG * (.60f * vnoise(mul(c, 190)) + .45f * vnoise(add(mul(c, 520), v3(3, 8, 1))) + .30f * (h3(i, 29, 5) - .5f)); return s + shift < .24f || h3(id & 65535, 13, 7) < EDGE_GAP * near;
}
static void groom_crop(int guides, int hairs, float mel) {
    if (!hairs) return; Sampler s = sampler(dens_crop); Guide *G = xmalloc(guides * sizeof *G); Root *R = xmalloc(guides * sizeof *R); V (*P)[KN] = xmalloc((size_t)hairs * sizeof *P); Strand *S = xmalloc(hairs * sizeof *S); float *W = xmalloc(hairs * 4); uint8_t *K = xmalloc(hairs); int pushed = 0;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int i = 0; i < guides; i++) { Rng r = rng_make(i, 211); r.dim = 99; R[i] = root_draw(&s, &r); crop_guide(&G[i], R[i], &r); }
    #pragma omp parallel for schedule(dynamic, 256) reduction(+ : pushed)
    for (int i = 0; i < hairs; i++) {
        Rng r = rng_make(i, 223); r.dim = 99; Root o = root_draw(&s, &r); float top = on_top(o.c), edge = smooth(.10f, .85f, o.s); V a, b; onb(o.n, &a, &b); int kn = top > .04f + .34f * h3(i, 7, 3) ? KN : 4;   /* round4: no top>.06 cliff */ if (bare_root(o.c, o.s, i)) { K[i] = 0; continue; } K[i] = kn; float mean = 1, gleam = 1, coat_k = 1, bm = .10f + .14f * rnd(&r); float tf = clampf(TEMPLE_FIX, 0.f, 1.f), ts = clampf(TOP_SEP, 0.f, 1.f), fb = clampf(FRINGE_BREAK, 0.f, 1.f);
        if (kn == 4) {   // clipped side hair: no locks, just growth direction and a little disorder
            float a1 = vnoise(mul(o.c, 70)), L = lerp(.0018f, CROP_SIDE, smooth(1.585f, 1.672f, o.c.z)) * (.78f + .34f * rnd(&r)) * lerp(lerp(.55f, 1, edge), .16f + .84f * edge * edge, TEMPLE_FADE), lift = lerp(.62f, .30f, tf) + lerp(.20f, .12f, tf) * rgauss(&r); V f = rot(flow2(o.c, o.n), o.n, .45f * a1 + .24f * rgauss(&r)), d = norm(add(mul(f, cosf(lift)), mul(o.n, sinf(lift)))), p = o.p; P[i][0] = mad(o.p, o.n, -.0004f);
            for (int k = 1; k < 4; k++) { p = mad(p, d, L / 3); Root q = o; float h = near_skin(p, &q); if (h < .0002f) { p = mad(q.p, q.n, .0002f); pushed++; } d = norm(add(d, add(mul(f, lerp(.22f, .40f, tf)), v3(0, 0, lerp(-.10f, -.12f, tf))))); P[i][k] = p; }
            float m_floor = lerp(.55f, .72f, sat(TEMPLE_COAT));
            mean = (.85f + .3f * rnd(&r)) * lerp(1, lerp(m_floor + (1 - m_floor) * edge, .78f + .22f * edge, tf), TEMPLE_FADE);   // faded hair paler, but not grey-wool pale
            gleam = lerp(1.f, .52f, tf); coat_k = lerp(1.f, .38f + .35f * edge, sat(TEMPLE_COAT)); bm = lerp(bm, .08f + .06f * rnd(&r), tf);
        } else {
            int nb[3] = {0, 0, 0}; float nd[3] = {BIG, BIG, BIG}; for (int g = 0; g < guides; g++) { V e = sub(R[g].c, o.c); float q = dot(e, e); if (q < nd[0]) { nd[2] = nd[1]; nb[2] = nb[1]; nd[1] = nd[0]; nb[1] = nb[0]; nd[0] = q; nb[0] = g; } else if (q < nd[1]) { nd[2] = nd[1]; nb[2] = nb[1]; nd[1] = q; nb[1] = g; } else if (q < nd[2]) nd[2] = q, nb[2] = g; }
            float w[3], ws = 0; for (int j = 0; j < 3; j++) ws += w[j] = 1 / (nd[j] + sq(.0016f)); for (int j = 0; j < 3; j++) w[j] /= ws;
            int stray = rnd(&r) < .035f + .05f * (1 - edge) + TEMPLE_FADE * .13f * (1 - edge) * (1 - edge); float keep = clampf(.90f + .16f * rgauss(&r), .40f, 1.0f) * lerp(.55f, 1, edge), lk = (stray ? .10f : CROP_LOCK * (.7f + .5f * rnd(&r))) * top, gk = (stray ? .15f : CROP_GROUP * (.8f + .3f * rnd(&r))) * lerp(.45f, 1, top);
            V c1 = o.c, c2 = o.c; uint32_t id = lock_of(o.c, .0030f, &c1), id2 = lock_of(add(o.c, v3(.3f, .3f, .3f)), .0085f, &c2); c2 = sub(c2, v3(.3f, .3f, .3f));
            float lp = sat(LOCK_PART) * top, lyaw = lp * .32f * (h3(id2 & 4095, 43, 11) - .5f) * 2.f;   // Neon per-macro-lock parting
            if (!stray && lp > 0) lk += lp * (h3(id2 & 4095, 41, 7) < .22f ? .24f : .12f);
            if (ts > 0) lk = clampf(lk, 0.f, lerp(1.2f, .74f, ts));   // Helium bugfix: lk>1 inverted (1-lk) and repelled hairs from sub-lock centres; clamp AFTER lock_part
            V nv = mul(add(mul(jitter3(id, 0), .0011f), mul(jitter3(id2, 1), .0019f)), 1 + LOCK_SPREAD); if (ts > 0) { nv = add(nv, mul(jitter3(id2, 5), .0016f * ts * top));
            V c3 = o.c; uint32_t id3 = lock_of(add(o.c, v3(.6f, .6f, .6f)), .016f, &c3); nv = add(nv, mul(jitter3(id3, 6), .0012f * ts * top)); }   // Neon Low 16mm macro layer
            V nw = mul(jitter3(id, 2), .0007f); float glen = .86f + .24f * h3(id & 4095, 3, 7); float frontmask = smooth(-.098f, -.122f, o.c.y) * top;
            float s_len = lerp(h3((int)floorf(o.c.x / .007f) + 40, 17, 3), h3((int)(id2 & 4095), 17, 3), fb);
            if (TEMPLE_FADE > 0) glen *= lerp(1, (.62f + .68f * s_len) * (1.f - sat(LOCK_PART) * .16f * expf(-sq(o.c.x / .014f))), TEMPLE_FADE * frontmask);
            V off = sub(o.c, c1), off2 = sub(o.c, c2); keep *= glen;
            V bend = mul(v3(rgauss(&r), rgauss(&r), rgauss(&r)), stray ? .0040f * FLYAWAY : .0007f); float ph = 6.28f * rnd(&r), cr = CROP_FRIZZ * (.4f + rnd(&r)), fq = 5 + 5 * rnd(&r);
            for (int k = 0; k < KN; k++) {
                float t = (float)k / (KN - 1), u = t * fminf(keep, 1) * (KN - 1); int j = (int)u; if (j > KN - 2) j = KN - 2; float f = u - j; V dsp = {0}; for (int m = 0; m < 3; m++) dsp = mad(dsp, sub(lerp3(G[nb[m]].p[j], G[nb[m]].p[j + 1], f), G[nb[m]].p[0]), w[m]);
                if (fabsf(lyaw) > 1e-4f) dsp = rot(dsp, o.n, lyaw * smooth(.15f, .95f, t)); V p = add(o.p, dsp); if (LOCK_LIFT > 0) p = mad(p, o.n, LOCK_LIFT * (h3(id2 & 4095, 41, 7) - .42f) * top * sinf(PI * powf(t, .75f)));   // Carbon macro-lock arch valleys p = mad(p, off2, -lk * smooth(.10f, .95f, t)); p = mad(p, off, -gk * smooth(.12f, .80f, t) * (1 - lk)); p = add(p, mul(nv, powf(t, 1.4f) * lerp(.35f, 1, top))); p = add(p, mul(nw, sinf(3.1f * t)));
                p = add(p, mul(bend, t * t)); p = add(p, mul(add(mul(a, cosf(ph + fq * t)), mul(b, sinf(ph + fq * 1.13f * t))), cr * t));
                if (k) { Root q = o; float h = near_skin(p, &q); if (h < .0004f) { p = mad(q.p, q.n, .0004f + .0006f * t * h3(i, k, 1)); pushed++; } } else p = mad(o.p, o.n, -.0004f); P[i][k] = p;
            }
            mean = .74f + .52f * h3(id2 & 4095, 5, 1) * (.8f + .4f * h3(id & 4095, 1, 5)); if (LOCK_SHEEN > 0) { mean *= lerp(1, .55f + .95f * h3(id2 & 4095, 23, 9), LOCK_SHEEN); gleam = lerp(1, .62f + .95f * h3(id2 & 4095, 31, 4), LOCK_SHEEN); }   // one lock takes the light, the next one keeps it
            if (ts > 0) mean = clampf(mean, .58f, 1.38f);
            if (TEMPLE_COAT > 0 && top < .35f) coat_k = lerp(1.f, .52f + .48f * (top / .35f), sat(TEMPLE_COAT));
        }
        float thin = lerp(.52f, 1, edge) * (.80f + .36f * rnd(&r)) * (K[i] == 4 ? lerp(1, .42f + .58f * edge, TEMPLE_FADE) * lerp(1, .55f + .45f * smooth(1.605f, 1.680f, o.c.z), SIDE_FADE) : 1); W[i] = thin;
        float allow_grey = (kn == 4 && tf > .5f) ? 0.f : .004f;   // no white lint strands inside faded temples
        S[i] = (Strand){K_SCALP, 255, rnd(&r) < allow_grey ? .15f : mel * mean * (.82f + .36f * rnd(&r)), bm, (.85f + .40f * rnd(&r)) * gleam * coat_k};
    }
    for (int i = 0; i < hairs; i++) if (K[i]) strand_emit(P[i], K[i], CROP_R * W[i], CROP_R * (K[i] == 4 ? .75f : .45f) * W[i], S[i], g_px * .14f);
    double c = 0; int m = 0; for (int i = 0; i + 1 < hairs && m < 1200; i += hairs / 1200 + 1) { if (K[i] == 4 || !K[i]) continue; int q = -1; float bd = BIG; for (int j = 0; j < hairs; j++) if (j != i && K[j] != 4 && K[j]) { V e = sub(P[j][0], P[i][0]); float l = dot(e, e); if (l < bd) bd = l, q = j; } if (q < 0) continue; c += dot(norm(sub(P[i][KN - 1], P[i][0])), norm(sub(P[q][KN - 1], P[q][0]))); m++; } g_coh = m ? c / m : 0;
    g_pushed = pushed; free(G); free(R); free(P); free(S); free(W); free(K); sampler_free(&s);
}
static float dens_edge(int v, V p) { if (!(VA[v][1] > .02f && VA[v][1] < .80f)) return 0; float temple = smooth(.032f, .058f, fabsf(p.x)) * smooth(-.035f, -.085f, p.y) * smooth(1.640f, 1.672f, p.z) * smooth(1.708f, 1.685f, p.z);   /* round4: frontotemporal hairline, was ear height */ return 1 + TEMPLE_FADE * 2.6f * temple; }   // spend edge hairs where judges look: the temples
static void groom_edge(int n, float mel) {   // the short fine hairs a real hairline fades out into: rooted at the edge, then stepped outwards onto bare skin
    if (n <= 0) return; Sampler s = sampler(dens_edge);
    for (int i = 0; i < n && s.n; i++) {
        Rng r = rng_make(i, 263); r.dim = 99; float u = rnd(&r) * s.cdf[s.n - 1]; int a = 0, b = s.n - 1; while (a < b) { int m = (a + b) / 2; if (s.cdf[m] < u) a = m + 1; else b = m; }
        int id = s.id[a], *t = TI[id]; V e1 = sub(VP[t[1]], VP[t[0]]), e2 = sub(VP[t[2]], VP[t[0]]), N = cross(e1, e2); float q = dot(N, N); if (q <= 0) continue;
        V g = mul(add(mul(cross(e2, N), VA[t[1]][1] - VA[t[0]][1]), mul(cross(N, e1), VA[t[2]][1] - VA[t[0]][1])), -1 / q); if (dot(g, g) < 1e-12f) continue; float x = sqrtf(rnd(&r)), y = rnd(&r); Root o = root_at((Hit){0, x * (1 - y), x * y, id}), e = o;
        float reach = .0110f * (1 + .55f * TEMPLE_FADE), far = reach * powf(rnd(&r), 1.4f), fade = 1 - far / reach; V out = norm(add(norm(ortho(g, o.n)), mul(v3(rgauss(&r), rgauss(&r), rgauss(&r)), .35f))); if (fabsf(near_skin(mad(o.p, out, far), &e)) > .012f) continue;
        if (e.c.y > -.066f && e.c.z < 1.646f && fabsf(e.c.x) > .065f) continue;   // never on the ear, nor so near that the closest vertex is
        float tf_e = clampf(TEMPLE_FIX, 0.f, 1.f);
        V d = rot(flow2(e.c, e.n), e.n, .55f * rgauss(&r)), P[6]; float L = lerp(.0020f, .0095f, fade) * (.55f + .60f * rnd(&r)); hug(P, 6, e.p, e.n, d, L, lerp(.30f, .18f, tf_e) + .15f * rgauss(&r), .0006f + .0012f * rnd(&r), &r);
        strand_emit(P, 6, CROP_R * lerp(.42f, .80f, fade) * (.8f + .4f * rnd(&r)), CROP_R * .20f, (Strand){K_SCALP, 255, mel * lerp(lerp(.45f, .68f, sat(TEMPLE_COAT)), .95f, fade) * (.8f + .4f * rnd(&r)), lerp(.16f, .10f, tf_e), lerp(1.1f, .45f, fmaxf(tf_e, sat(TEMPLE_COAT)))}, g_px * .12f);
    }
    sampler_free(&s);
}
static float dens_loose(int v, V p) { return VA[v][1] > .85f && p.z > 1.660f ? .35f + on_top(p) : 0; }
static void groom_loose(int n, float mel) {   // single hairs that left their lock: they stand off the outline, each with its own bend
    if (n <= 0) return; Sampler s = sampler(dens_loose);
    for (int i = 0; i < n && s.n; i++) {
        Rng r = rng_make(i, 283); r.dim = 99; Root o = root_draw(&s, &r); float top = on_top(o.c), L = lerp(.009f, .030f, top) * (.55f + .75f * rnd(&r)), lift = lerp(.35f, .75f, top) + .28f * rgauss(&r); V a, b; onb(o.n, &a, &b);
        V f = rot(flow2(o.c, o.n), o.n, .55f * rgauss(&r)), d = norm(add(mul(f, cosf(lift)), mul(o.n, sinf(lift)))), p = mad(o.p, o.n, -.0004f), P[8], turn_ = mul(add(mul(a, rgauss(&r)), mul(b, rgauss(&r))), .11f); P[0] = p;
        for (int k = 1; k < 8; k++) { p = mad(p, d, L / 7); Root q = o; float h = near_skin(p, &q); if (h < .0006f) p = mad(q.p, q.n, .0006f); d = norm(add(d, add(turn_, add(mul(f, .10f), v3(0, 0, -.05f))))); P[k] = p; }
        strand_emit(P, 8, CROP_R * (.75f + .3f * rnd(&r)), CROP_R * .25f, (Strand){K_SCALP, 255, mel * (.45f + .5f * rnd(&r)), lerp(.16f, .10f, clampf(TEMPLE_FIX, 0.f, 1.f)), lerp(1.1f, .55f, clampf(TEMPLE_FIX, 0.f, 1.f))}, g_px * .14f);   // Neon Medium loose sheen
    }
    sampler_free(&s);
}
static float dens_wisp(int v, V p) { float s = VA[v][1]; if (s < .02f || s > .55f || p.y > -.030f) return 0; return smooth(1.630f, 1.655f, p.z); }
static void groom_wisps(int n, float mel) {   // baby hairs: finer, paler, a few to a group, each group bending its own way
    if (n <= 0) return; Sampler s = sampler(dens_wisp);
    for (int i = 0; i < n && s.n; i++) {
        int g = i / 5; Rng q = rng_make(g, 271), r = rng_make(i, 277); q.dim = r.dim = 99; Root o = root_draw(&s, &q); float yaw = .75f * rgauss(&q), size = .55f + .75f * rnd(&q); V a, b; onb(o.n, &a, &b); Root e = o;
        V at = add(o.p, add(mul(a, .0011f * rgauss(&r)), mul(b, .0011f * rgauss(&r)))); if (fabsf(near_skin(at, &e)) > .010f) continue;
        float tf_w = clampf(TEMPLE_FIX, 0.f, 1.f);
        V d = rot(flow2(e.c, e.n), e.n, yaw + .22f * rgauss(&r)), P[8]; float L = (.0035f + .0075f * size) * (.6f + .55f * rnd(&r)); hug(P, 8, e.p, e.n, d, L, lerp(.34f, .20f, tf_w) + .16f * rgauss(&r), .0007f + .0016f * rnd(&r), &r);
        float bow = .0016f * rgauss(&r); V side = norm(cross(e.n, d)); for (int k = 1; k < 8; k++) P[k] = mad(P[k], side, bow * sq(k / 7.f));
        strand_emit(P, 8, .000021f * (.7f + .6f * rnd(&r)), .000007f, (Strand){K_SCALP, 255, mel * (lerp(.62f, .68f, sat(TEMPLE_COAT)) + .36f * rnd(&r)), .07f, lerp(1.15f, .40f, fmaxf(tf_w, sat(TEMPLE_COAT)))}, g_px * .11f);
    }
    sampler_free(&s);
}
// ---------------------------------------------------------------- brows and lashes placed on the individual face
static int face_at(float x, float z, Root *o) { Hit h = {.2f, 0, 0, -1}; if (!bvh_hit(&BCAN, v3(x, -.26f, z), v3(0, 1, 0), 1e-6f, &h, 0, 0, 0)) return 0; *o = root_at(h); return 1; }
static void groom_brows2(int per, float mel) {
    float tail = cf("brow_tail", 1.08f), thick = cf("brow_thick", 1), hi = cf("brow_lift_mm", 0) * .001f;
    for (int side = -1; side <= 1; side += 2) for (int i = 0; i < per; i++) {
        Rng r = rng_make(i + (side > 0) * 100000, 241); r.dim = 99; float t = rnd(&r); if (rnd(&r) > smooth(-.12f, .24f, t) * smooth(tail, tail - .42f, t)) continue; float lean = side > 0 ? .0007f : -.0003f;
        float bb = clampf(BROW_BREAK, 0.f, 1.f), bs = sat(BROW_STRAY);
        int is_stray = bs > 0 && rnd(&r) < .075f * bs;   // Neon unplucked strays; Helium envelope break below
        if (!is_stray && BROW_TUFT > 0) { int nt = 30, k = (int)(t * nt); t = lerp(t, (k + .15f + .7f * h3(k, side, 17)) / nt, BROW_TUFT * .8f); if (h3(k, side, 23) < .16f * BROW_TUFT) continue; }   // brow hairs gather, and skin shows in between
        float x = lerp(.0098f, .0575f, t) + .0006f * rgauss(&r);
        float mid = 1.6362f + hi + lean + bs * .00085f * vnoise(v3(x * 75.f + side * 4.3f, side * 2.1f, 5.f)) + bb * .00055f * vnoise(v3(t * 9.f, side * 3.f, 11.f)) + .0046f * smooth(0, .66f, t) - .0070f * smooth(.60f, 1.06f, t);
        float half = lerp(.0056f, .0019f, smooth(.42f, 1, t)) * lerp(.78f, 1, smooth(0, .22f, t)) * thick;
        half *= lerp(1.f, .78f + .46f * h3((int)(t * 14), side, 41), bb);
        float v = is_stray ? clampf(rgauss(&r) * .95f, -2.1f, 2.0f) : clampf(rgauss(&r) * .50f, -1.3f, 1.3f);
        Root o; if (!face_at(x * side, mid + v * half + .0005f * vnoise(v3(x * 300, side, 2)), &o)) continue; float ang = lerp(1.32f, -.30f, smooth(-.04f, .78f, t)) - .50f * v * smooth(.10f, .42f, t) + (is_stray ? .42f : .20f) * rgauss(&r); V dir = norm(ortho(v3(side * cosf(ang), 0, sinf(ang)), o.n)), P[6];
        float L = lerp(.0066f, .0092f, smooth(0, .4f, t)) * lerp(1, .62f, smooth(.60f, 1, t)) * (.55f + .60f * rnd(&r)) * (is_stray ? .72f : 1.f); hug(P, 6, o.p, o.n, dir, L, .42f + .12f * rgauss(&r), .0010f + .0008f * rnd(&r), &r);
        strand_emit(P, 6, .000034f * (.75f + .5f * rnd(&r)) * (is_stray ? .78f : 1.f), .000009f, (Strand){K_BROW, 255, mel * (.75f + .6f * rnd(&r)) * (is_stray ? .78f : 1.f), .22f, 1.15f}, g_px * .12f);
    }
}
static int lid_edge2(float x, int up, V c, V *p, V *n) {   // extreme point of the open eye in this column, then the first skin beyond it
    V q, m; int s; float a = 0; int seen = 0; for (float z = c.z - .0095f; z < c.z + .0085f; z += .0005f) if (front_hit(x, z, &q, &m, &s) && s == S_EYE) { a = seen && !up ? a : z; seen = 1; } if (!seen) return 0;
    float b = a + (up ? .0006f : -.0006f); for (int i = 0; i < 14; i++) { float k = .5f * (a + b); if (front_hit(x, k, &q, &m, &s) && s == S_EYE) a = k; else b = k; } return front_hit(x, b + (up ? 4e-5f : -4e-5f), p, n, &s) && s == S_SKIN;
}
static float LASHC[2][2][3][19][6][3]; static int LASH_ON; static float LASH_LIFT, LASH_THICK = 1;  // FaceKit's lash strips as courses from the root: side, lid, layer, column from the nose out, row
static void lash_load(void) { LASH_THICK = cf("lash_thick", 1); LASH_ON = cf("lash_strips", 0) > 0; LASH_LIFT = cf("lash_lift_deg", 0) * PI / 180; if (!LASH_ON) return; const char *p = cs("lash_curves", ""); FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "no lash strips at %s\n", p); exit(2); } rd(LASHC, sizeof LASHC, f, p); fclose(f); }
static V lash_at(int s, int lid, int k, float col, float row) { col = clampf(col, 0, 17.999f); row = clampf(row, 0, 4.999f); int c = col, r = row; float x = col - c, y = row - r; float *a = LASHC[s][lid][k][c][r], *b = LASHC[s][lid][k][c + 1][r], *d = LASHC[s][lid][k][c][r + 1], *e = LASHC[s][lid][k][c + 1][r + 1], o[3]; for (int i = 0; i < 3; i++) o[i] = lerp(lerp(a[i], b[i], x), lerp(d[i], e[i], x), y); return v3(o[0], o[1], o[2]); }
static void groom_lashes2(int upper, int lower, float mel) {
    for (int e = 0; e < 2; e++) for (int lid = 0; lid < 2; lid++) {
        V c = EYEC[e]; int side = c.x > 0 ? 1 : -1, n = lid ? lower : upper; float x0 = 1, x1 = -1; for (float d = -.021f; d < .021f; d += .0003f) { V p, m; if (lid_edge2(c.x + d * side, !lid, c, &p, &m)) { x0 = fminf(x0, d); x1 = fmaxf(x1, d); } } if (x1 <= x0) continue;
        for (int i = 0; i < n; i++) {
            Rng r = rng_make(i + e * 5000 + lid * 20000 + 60000, 253); r.dim = 99; float t = (i + .5f + 1.3f * (rnd(&r) - .5f)) / n; t = lid ? .18f + .80f * t : .10f + .89f * t; int nt = lid ? 19 : 29, tuft = (int)(t * nt); float tc = (tuft + .2f + .6f * h3(tuft, e, lid)) / nt; V p, m; if (!lid_edge2(c.x + lerp(x0, x1, t) * side, !lid, c, &p, &m)) continue;
            float mid = smooth(0, .40f, t) * smooth(1.15f, .80f, t), L = (lid ? .0030f + .0026f * mid : .0044f + .0046f * mid) * (.55f + .62f * rnd(&r)), fan = (lid ? .75f : .95f) * (t - .40f) + 2.2f * (tc - t) + .12f * rgauss(&r);
            V f = norm(v3(side * fan, -1, lid ? -.55f + .15f * rgauss(&r) : -.14f + .14f * rgauss(&r))), up = v3(side * fan * .35f, .10f, lid ? .22f : .60f + .18f * rgauss(&r)), P[7]; p = add(p, v3(0, -.0001f, lid ? -.0002f : .0002f)); for (int k = 0; k < 7; k++) { float q = k / 6.f; P[k] = add(p, mul(add(mul(f, q), mul(up, q * q)), L)); } P[0] = add(P[0], v3(0, .0004f, 0));
            if (LASH_ON) { int s_ = side > 0 ? 0 : 1, k = (int)(rnd(&r) * 2.999f); float col = 18 * t, len_ = .55f + .50f * rnd(&r), roll = .10f * rgauss(&r), gather = 18 * (tc - t); for (int j = 0; j < 7; j++) { float q = j / 6.f; V w = lash_at(s_, lid, k, col + .8f * gather * q, 5 * q * len_); float cl = cosf(LASH_LIFT), sl = sinf(LASH_LIFT) * (lid ? -.3f : 1); w = v3(w.x, w.y * cl + w.z * sl, w.z * cl - w.y * sl); w = add(w, v3(gather / 18 * (x1 - x0) * side * .8f * q, roll * w.z, -roll * w.y)); P[j] = add(p, w); } P[0] = add(p, v3(0, .0004f, 0)); }
            strand_emit(P, 7, (lid ? .000026f : .000038f) * LASH_THICK * (.8f + .4f * rnd(&r)), .000007f, (Strand){K_LASH, 255, mel * 1.05f, .1f, 1}, g_px * .11f);
        }
    }
}
static void groom2_all(void) {
    WHORL = cv("whorl", v3(.010f, .020f, 1.7210f)); CROP_TOP = cf("crop_top_mm", 34) * .001f; CROP_SIDE = cf("crop_side_mm", 7) * .001f; CROP_VOL = cf("crop_volume_mm", 15) * .001f; CROP_SWEEP = cf("crop_sweep", .25f); CROP_LOCK = cf("crop_lock", .42f); CROP_FRONT = cf("crop_front_lift", .55f); CROP_GROUP = cf("crop_group", .72f); CROP_FRIZZ = cf("crop_frizz_mm", .22f) * .001f; CROP_R = cf("hair_radius_um", 38) * 1e-6f; CROP_MESS = cf("crop_mess", 1); TEMPLE_FADE = cf("temple_fade", 0); FRINGE_SWEEP = cf("fringe_sweep", 0); EDGE_RAG = cf("edge_rag", 0); EDGE_GAP = cf("edge_gap", 0); SIDE_FADE = cf("side_fade", 0); LOCK_SHEEN = cf("lock_sheen", 0); FLYAWAY = cf("flyaway", 1); RECEDE = cf("recede", 0); LOCK_SPREAD = cf("lock_spread", 0); BROW_TUFT = cf("brow_tuft", 0); TOP_SEP = cf("top_sep", 0); TEMPLE_FIX = cf("temple_fix", 0); FRINGE_BREAK = cf("fringe_break", 0); BROW_BREAK = cf("brow_break", 0); TEMPLE_COAT = cf("temple_coat", 0); LOCK_PART = cf("lock_part", 0); BROW_STRAY = cf("brow_stray", 0); LOCK_LIFT = cf("lock_lift_mm", 0) * .001f;
    for (int e = 0; e < 2; e++) { Cfg *g = cfg_at("eye", e); if (g && g->n > 3) EYEC[e] = v3(g->v[0], g->v[1], g->v[2]), EYER = g->v[3]; }
    V *keep = VP; VP = VC; build_off = 0; bvh_build(&BCAN, B[S_SKIN].nprim, 0, tri_bb, tri_pack); VP = keep; float mel = cf("hair_melanin", 1.6f);
    groom_crop((int)cf("guides", 1100), (int)cf("hairs", 0), mel); groom_edge((int)cf("edge_hairs", 0), mel); groom_wisps((int)cf("wisps", 0), mel); groom_brows2((int)cf("brows", 0), mel * cf("brow_melanin", 1)); lash_load(); if (EYER > 0) groom_lashes2((int)cf("lashes", 0), (int)cf("lashes_low", 0), mel * cf("lash_melanin", 1)); groom_loose((int)cf("loose_hairs", 0), mel);
    groom_short(dens_beard, (int)cf("stubble", 0), K_STUBBLE, mel); groom_short(dens_face, (int)cf("vellus", 0), K_VELLUS, 0); groom_fuzz((int)cf("fuzz", 0)); bvh_free(&BCAN);
}
