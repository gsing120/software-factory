// Numbers the Python unit tests check against theory. No scene needed. MIT.
#pragma once
static V *QP; static int QN;
static void q_bb(int i, float b[6]) { bb_empty(b); for (int k = 0; k < 3; k++) { V p = QP[i * 3 + k]; float q[6] = {p.x, p.y, p.z, p.x, p.y, p.z}; bb_grow(b, q); } }
static void q_pack(int i, Pack *P, int s) { V a = QP[i * 3]; pack3(P->a, s, a); pack3(P->e1, s, sub(QP[i * 3 + 1], a)); pack3(P->e2, s, sub(QP[i * 3 + 2], a)); P->id[s] = i; }
static int selftest(const char *w) {
    Rng r = rng_make(3, 5); const int N = 200000;
    if (!strcmp(w, "bvh")) {   // mismatches against brute force
        QN = 6000; QP = xmalloc(QN * 3 * sizeof(V)); for (int i = 0; i < QN; i++) { V c = v3(runi(&r, -1, 1), runi(&r, -1, 1), runi(&r, -1, 1)); for (int k = 0; k < 3; k++) QP[i * 3 + k] = add(c, v3(runi(&r, -.08f, .08f), runi(&r, -.08f, .08f), runi(&r, -.08f, .08f))); }
        Bvh h; bvh_build(&h, QN, 0, q_bb, q_pack); int bad = 0, hits = 0;
        for (int q = 0; q < 1500; q++) {
            V o = v3(runi(&r, -2, 2), runi(&r, -2, 2), runi(&r, -2, 2)), d = norm(sub(v3(runi(&r, -.8f, .8f), runi(&r, -.8f, .8f), runi(&r, -.8f, .8f)), o)); Hit H = {BIG, 0, 0, -1}; bvh_hit(&h, o, d, 1e-5f, &H, 0, 0, 0); float best = BIG;
            for (int i = 0; i < QN; i++) { V a = QP[i * 3], e1 = sub(QP[i * 3 + 1], a), e2 = sub(QP[i * 3 + 2], a), p = cross(d, e2); float det = dot(e1, p); if (fabsf(det) < 1e-20f) continue; V t = sub(o, a); float u = dot(t, p) / det; if (u < 0 || u > 1) continue; V z = cross(t, e1); float v = dot(d, z) / det; if (v < 0 || u + v > 1) continue; float tt = dot(e2, z) / det; if (tt > 1e-5f && tt < best) best = tt; }
            hits += best < BIG; bad += fabsf(best - H.t) > 1e-3f * fminf(best, 10) && !(best >= BIG && H.t >= BIG);
        }
        printf("%d\n%d\n", hits, bad); return 0;
    }
    if (!strcmp(w, "ggx")) {   // white furnace: f0 = 1 must reflect <= 1; sampler pdf must integrate to 1
        for (int a = 0; a < 3; a++) { Spec s = {.02f + .2f * a, .3f, .3f, 1, 1}; V n = v3(0, 0, 1), wo = norm(v3(.5f, 0, .8f)); double e = 0, u = 0; for (int i = 0; i < N; i++) { r.dim = 99; V wi = spec_dir(n, wo, &s, &r); float p, f = spec_f(n, wo, wi, &s, &p); if (p > 0) e += f / p; V q = sph_unit(&r); spec_f(n, wo, q, &s, &p); u += p * 4 * PI; } printf("%.4f\n%.4f\n", e / N, u / N); }
        return 0;
    }
    if (!strcmp(w, "fibre")) {   // no absorption: a fibre gives back exactly what it receives, by both estimators
        for (int a = 0; a < 3; a++) { float h = -.8f + .7f * a; V wo = norm(v3(.3f, .2f * a, .8f)); Fibre f; fibre_make(&f, v3(1, 0, 0), wo, h, v3(0, 0, 0), .3f, .3f, .04f, 1); double e = 0, u = 0; for (int i = 0; i < N; i++) { r.dim = 99; float p; V wi = fibre_dir(&f, &r), L = fibre_f(&f, wi, &p); if (p > 0) e += L.x / p; L = fibre_f(&f, sph_unit(&r), &p); u += L.x * 4 * PI; } printf("%.4f\n%.4f\n", e / N, u / N); }
        return 0;
    }
    if (!strcmp(w, "sss")) {   // slab: albedo inversion returns the requested colour; red wanders furthest (mm)
        SSS_R = v3(.0019f, .00085f, .00045f); QN = 4; QP = xmalloc(12 * sizeof(V)); float s = .2f, d = -.2f; V q[12] = {{-s, -s, 0}, {s, -s, 0}, {s, s, 0}, {-s, -s, 0}, {s, s, 0}, {-s, s, 0}, {-s, -s, d}, {s, s, d}, {s, -s, d}, {-s, -s, d}, {-s, s, d}, {s, s, d}}; memcpy(QP, q, sizeof q);
        VP = QP; VN = xmalloc(12 * sizeof(V)); TI = xmalloc(4 * 12); for (int i = 0; i < 12; i++) { VN[i] = v3(0, 0, i < 6 ? 1 : -1); TI[i / 3][i % 3] = i; } Bvh b; build_off = 0; bvh_build(&b, 4, 0, tri_bb, tri_pack);
        for (int c = 0; c < 3; c++) { float al[3] = {.6f, .36f, .26f}; V A = {al[c], al[c], al[c]}, keep = SSS_R; float m = comp(keep, c); SSS_R = v3(m, m, m); double e = 0, r2 = 0; for (int i = 0; i < N; i++) { V p = {0, 0, 0}, n = {0, 0, 1}, T = {1, 1, 1}; r.dim = 99; if (sss_walk(&b, &p, &n, &T, A, 1, &r)) { e += T.x; r2 += T.x * sqrtf(p.x * p.x + p.y * p.y); } } SSS_R = keep; printf("%.4f\n%.4f\n", e / N, r2 / e * 1000); }
        return 0;
    }
    if (!strcmp(w, "iris")) {   // mean light of the stroma, of its rim; how much it changes around the eye, and along a radius
        EYE_IN = cv("iris_in", v3(.30f, .17f, .07f)); EYE_OUT = cv("iris_out", v3(.16f, .17f, .13f)); LIMBAL = cf("limbal", 0); FIBRES = cf("iris_fibre", 0); double mid = 0, rim = 0, turn_ = 0, out = 0; int n = 720;
        for (int i = 0; i < n; i++) { float az = 2 * PI * i / n, a = lum(iris_albedo(.60f, az, 0)); mid += a; rim += lum(iris_albedo(.93f, az, 0)); turn_ += fabsf(a - lum(iris_albedo(.60f, az + .035f, 0))); out += fabsf(a - lum(iris_albedo(.60f + .035f * .6f, az, 0))); }
        printf("%.5f %.5f %.5f %.5f\n", mid / n, rim / n, turn_ / mid, out / mid); return 0;
    }
    if (!strcmp(w, "lines4")) {   // every fold: roughness of its patch (um) at rest and pulled, then the same for a patch no fold belongs to
        skin2_load(); static const float at[9][3] = {{.004f, -.151f, 1.668f}, {.006f, -.154f, 1.645f}, {.053f, -.130f, 1.6175f}, {-.053f, -.130f, 1.6175f}, {.026f, -.145f, 1.570f}, {-.026f, -.145f, 1.570f}, {0, -.152f, 1.519f}, {.028f, -.146f, 1.6055f}, {.045f, -.120f, 1.560f}};
        for (int k = 0; k < 9; k++) { float out[2]; for (int on = 0; on < 2; on++) { for (int i = 0; i < 8; i++) WR[i] = on && (k == 8 || i == k); double s = 0, s2 = 0; int n = 0; Pore o = {0, 0, 0}; for (int i = 0; i < 80; i++) for (int j = 0; j < 80; j++) { float h = lines4(v3(at[k][0] + (i - 40) * .00015f, at[k][1], at[k][2] + (j - 40) * .00015f), &o) * 1e6f; s += h; s2 += h * h; n++; } out[on] = sqrt(fmax(0, s2 / n - sq(s / n))); } printf("%.4f %.4f\n", out[0], out[1]); } return 0;
    }
    if (!strcmp(w, "sand")) {   // slope of the relief between points 0.1 mm apart (sand) and 1 mm apart (skin a phone shows), cheek then forehead, um
        skin2_load(); static const float at[2][3] = {{.036f, -.140f, 1.585f}, {.004f, -.151f, 1.664f}};
        for (int k = 0; k < 2; k++) { double f = 0, c = 0; for (int i = 0; i < 6000; i++) { V p = v3(at[k][0] + (h3(i, 1, k) - .5f) * .012f, at[k][1], at[k][2] + (h3(i, 2, k) - .5f) * .012f); Zone z = zone_at(p, 0); Pore o; float h = relief(p, &z, &o); f += sq((relief(add(p, v3(.0001f, 0, 0)), &z, &o) - h) * 1e6f); c += sq((relief(add(p, v3(.001f, 0, 0)), &z, &o) - h) * 1e6f); } printf("%.4f %.4f\n", sqrt(f / 6000), sqrt(c / 6000)); } return 0;
    }
    if (!strcmp(w, "sclera")) {   // red minus green over green beside the iris and in the corner, then how much brightness varies out there
        LIMBAL = cf("limbal", 0); VEINS = cf("veins", 0); SCLERA_T = cv("sclera_tint", v3(1, 1, 1)); double red[2] = {0, 0}, s = 0, s2 = 0; int n = 0; for (int k = 0; k < 2; k++) for (int i = 0; i < 2000; i++) { float rr = (k ? 11.5f : 7.2f) + 1.5f * h3(i, 3, k), az = (h3(i, 4, k) - .5f) * 1.2f, th = rr / 12.f; V a = sclera_albedo(v3(sinf(th) * cosf(az), -cosf(th), sinf(th) * sinf(az)), rr, az, 1); red[k] += (a.x - a.y) / a.y / 2000; if (k) { s += lum(a); s2 += sq(lum(a)); n++; } } printf("%.5f %.5f %.5f\n", red[0], red[1], sqrt(fmax(0, s2 / n - sq(s / n))) / (s / n)); return 0;
    }
    if (!strcmp(w, "darkhue")) {   // a dim red mouth beside a bright pale lip, after the colour filter: red minus green in the dark, and brightness kept
        enum { S = 24 }; W_ = H_ = S; HUE_REL = cf("hue_rel", 0) > 0; static V im[S * S]; static float one[S * S]; for (int i = 0; i < S * S; i++) one[i] = 1, im[i] = i % S < 12 ? v3(.010f, .007f, .006f) : v3(.55f, .62f, .60f); float was = lum(im[12 * S + 10]); calm_colour(im, one, 2.6f); V c = im[12 * S + 10];
        printf("%.5f %.5f\n", (c.x - c.y) / was, lum(c) / was); return 0;
    }
    if (!strcmp(w, "pane")) {   // a window as a light: brightness on its bar, in a pane, and mean over all of it
        BOXSOFT = cf("boxsoft", .03f); BOXHOT = cf("boxhot", 2.6f); BOXPANE = cf("boxpane", 0); LT[0].hu = .20f; LT[0].hv = .27f; double m = 0; for (int i = 0; i < 400; i++) for (int j = 0; j < 400; j++) m += box_edge(&LT[0], ((i + .5f) / 200 - 1) * .20f, ((j + .5f) / 200 - 1) * .27f);
        printf("%.4f %.4f %.4f\n", box_edge(&LT[0], 0, .1f), box_edge(&LT[0], .1f, .13f), m / 160000); return 0;
    }
    if (!strcmp(w, "film")) { for (int i = 0; i < 24; i++) { V c = film(v3(.002f * powf(1.6f, i), .0013f * powf(1.55f, i), .001f * powf(1.5f, i))); printf("%.6f %.6f %.6f\n", c.x, c.y, c.z); } return 0; }
    if (!strcmp(w, "snell")) { for (int i = 0; i < 4; i++) { float a = (i * 20 + 5) * PI / 180; V t; refract_(v3(sinf(a), 0, -cosf(a)), v3(0, 0, 1), 1 / 1.376f, &t); printf("%.6f %.6f\n", sinf(a), 1.376f * t.x); } return 0; }
    if (!strcmp(w, "env")) {   // a room photograph as a light: directions round-trip, the sampler's density integrates to 1, the metered plane receives what was asked
        env_load(); V n = norm(cv("env_meter", v3(-.35f, -1, .15f))); double one = 0, E = 0; float worst = 0;
        for (int i = 0; i < N; i++) { r.dim = 99; V d = sph_unit(&r); one += env_pdf(d) * 4 * PI; float u, v, p; env_uv(d, &u, &v); worst = fmaxf(worst, len(sub(env_dir(u, v), d))); V l = env_draw(&r, &p); float c = dot(l, n); if (c > 0 && p > 0) E += lum(env_photo(l)) * c / p; }
        printf("%.5f\n%.5f\n%.6f\n", one / N, E / N, worst); return 0;
    }
    if (!strcmp(w, "glints")) {   // a lone bright pixel is held down; a lit strand and an eye's catchlight stay
        W_ = H_ = 16; static V a[256], b[256]; static float v[256]; static uint8_t e[256]; for (int i = 0; i < 256; i++) a[i] = b[i] = i % 16 == 13 ? v3(.9f, .9f, .9f) : v3(.2f, .2f, .2f), v[i] = 1; int lone = 5 * 16 + 5, eye = 10 * 16 + 9; a[lone] = b[lone] = a[eye] = b[eye] = v3(5, 5, 5); e[eye] = 1;
        int n = despeckle(a, b, v, e, 1.25f); printf("%d\n%.4f\n%.4f\n%.4f\n", n, a[lone].x, a[eye].x, a[8 * 16 + 13].x); return 0;
    }
    if (!strcmp(w, "layers")) {   // the three picture filters, each against a picture whose right answer is known
        enum { S = 48 }; W_ = H_ = S; CR = v3(1, 0, 0); CU = v3(0, 0, 1); static V im[S * S], cl[S * S], bk[S * S]; static Lay lay[S * S]; static int cnt[S * S]; static float one[S * S], hit[S * S], y0[S * S]; double e0 = 0, e1 = 0, b = 0, d = 0, h0 = 0, h1 = 0, dy = 0; int n = 0, nb = 0, nd = 0;
        for (int i = 0; i < S * S; i++) { int y = i / S, x = i % S; float lit = y % 6 < 3 ? .6f : .2f; im[i] = mul(v3(1, 1, 1), lit * (1 + .4f * rgauss(&r))); lay[i].t = v3(y % 2 ? 4 : -4, 0, 0); lay[i].n = 4; cnt[i] = 4; cl[i] = v3(.4f + .1f * rgauss(&r), .4f + .1f * rgauss(&r), .4f + .1f * rgauss(&r)); one[i] = 1; y0[i] = lum(cl[i]); h0 += sq(cl[i].x - y0[i]); hit[i] = x < 24 ? 4 : x == 24 ? 2 : 0; bk[i] = mul(v3(1, 1, 1), hit[i]); if (x > 9 && x < 38) e0 += sq(im[i].x - lit) / (lit * lit), n++; }
        comb(im, lay, cnt, 6, 1); calm_colour(cl, one, 2.6f); soft_backdrop(bk, hit, cnt, 2.5f); float bleed = 0, edge = bk[20 * S + 24].x, full = bk[20 * S + 10].x;
        for (int i = 0; i < S * S; i++) { int y = i / S, x = i % S; float lit = y % 6 < 3 ? .6f : .2f; if (x > 9 && x < 38) { e1 += sq(im[i].x - lit) / (lit * lit); if (y % 6 == 1) b += im[i].x, nb++; if (y % 6 == 4) d += im[i].x, nd++; } h1 += sq(cl[i].x - lum(cl[i])); dy = fmax(dy, fabs(lum(cl[i]) - y0[i])); if (x > 24) bleed = fmaxf(bleed, bk[i].x); }
        printf("%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n%.4f\n", sqrt(e0 / n), sqrt(e1 / n), b / nb, d / nd, sqrt(h0 / (S * S)), sqrt(h1 / (S * S)), dy, full, edge, bleed); return 0;
    }
    if (!strcmp(w, "pores")) {   // a 12 mm square of each region: openings per cm2, their mean width (mm) and depth (um), roughness of the relief (um)
        skin2_load(); static const float at[5][3] = {{0, -.1755f, 1.585f}, {.036f, -.140f, 1.585f}, {0, -.152f, 1.519f}, {.010f, -.152f, 1.668f}, {.060f, -.060f, 1.500f}}; enum { S = 400 }; static float hh[S * S], pp[S * S]; static uint8_t seen[S * S]; static int st[S * S]; const float d = .00003f;
        for (int g = 0; g < 5; g++) {
            double m = 0, v = 0, deep = 0, wide = 0; int n = 0; Pore o;
            for (int i = 0; i < S * S; i++) { V p = v3(at[g][0] + (i % S - S / 2) * d, at[g][1], at[g][2] + (i / S - S / 2) * d); Zone z = zone_at(p, 0); hh[i] = relief(p, &z, &o); pp[i] = o.pit; m += hh[i]; } m /= S * S; for (int i = 0; i < S * S; i++) v += sq(hh[i] - m); memset(seen, 0, sizeof seen);
            for (int i = 0; i < S * S; i++) if (!seen[i] && pp[i] > .18f) {   // flood one opening
                int k = 0, area = 0; float lo = 1, best = 0; st[k++] = i; seen[i] = 1; while (k) { int q = st[--k], x = q % S, y = q / S; area++; lo = fminf(lo, hh[q]); best = fmaxf(best, pp[q]); int nb[4] = {x ? q - 1 : -1, x < S - 1 ? q + 1 : -1, y ? q - S : -1, y < S - 1 ? q + S : -1}; for (int e = 0; e < 4; e++) if (nb[e] >= 0 && !seen[nb[e]] && pp[nb[e]] > .18f) { seen[nb[e]] = 1; st[k++] = nb[e]; } }
                if (area > 4) { n++; wide += 2 * sqrtf(area / PI) * d * 1000; deep += (m - lo) * 1e6; }
            }
            printf("%.1f\n%.4f\n%.2f\n%.2f\n", n / sq(S * d * 100), wide / fmax(1, n), deep / fmax(1, n), sqrt(v / (S * S)) * 1e6);
        }
        return 0;
    }
    if (!strcmp(w, "grid")) {   // does noise prefer the directions of its own lattice? mean of cos 4a over the slope directions a in the picture plane, 0 = no preference
        for (int g = 0; g < 3; g++) { double a = 0, b = 0; const float e = .02f; for (int i = 0; i < N; i++) { V p = v3(runi(&r, 0, 90), 3.3f, runi(&r, 0, 90)); float (*f)(V) = g ? gnoise : vnoise; float s = g == 2 ? .31f : 1; p = mul(p, s); float x = f(add(p, v3(e, 0, 0))) - f(sub(p, v3(e, 0, 0))), z = f(add(p, v3(0, 0, e))) - f(sub(p, v3(0, 0, e))), m = x * x + z * z; if (m > 0) a += m * cos(4 * atan2(z, x)), b += m; } printf("%.4f\n", a / b); }
        return 0;
    }
    if (!strcmp(w, "weave")) {   // reach of the relief sideways / downwards on forehead, lower lid and chin: distance at which it is half forgotten
        skin2_load(); static const float at[3][3] = {{.010f, -.152f, 1.668f}, {.031f, -.146f, 1.611f}, {0, -.152f, 1.519f}}; enum { S = 256 }; static float hh[S * S]; const float d = .00006f;
        for (int g = 0; g < 3; g++) {
            double m = 0, v = 0; Pore o; for (int i = 0; i < S * S; i++) { V p = v3(at[g][0] + (i % S - S / 2) * d, at[g][1], at[g][2] + (i / S - S / 2) * d); Zone z = zone_at(p, 0); hh[i] = relief(p, &z, &o); }
            for (int i = 0; i < S * S; i++) m += hh[i]; m /= S * S; for (int i = 0; i < S * S; i++) v += sq(hh[i] - m);
            float reach[2]; for (int k = 0; k < 2; k++) { reach[k] = 60; float last = 1; for (int l = 1; l < 60; l++) { double c = 0; int n = 0; for (int y = 0; y < S - (k ? l : 0); y++) for (int x = 0; x < S - (k ? 0 : l); x++) c += (hh[y * S + x] - m) * (hh[(y + (k ? l : 0)) * S + x + (k ? 0 : l)] - m), n++; float q = c / n / (v / (S * S)); if (q < .5f) { reach[k] = l - 1 + (last - .5f) / (last - q); break; } last = q; } }
            printf("%.4f\n", reach[0] / reach[1]);
        }
        return 0;
    }
    if (!strcmp(w, "sheen")) {   // brute force, closed form, spread between two pixels: softbox then room, for matt / oily / wet skin seen from two sides
        lights_load(); env_load(); sheen_load(); V p = v3(-.030f, -.148f, 1.588f), wo = norm(sub(v3(.11f, -1.49f, 1.61f), p)), nn[2] = {norm(v3(-.35f, -1, .35f)), norm(v3(-.75f, -.8f, .1f))}; const float al[3] = {.21f, .14f, .07f}; enum { M = 1200 };
        for (int part = 0; part < 2; part++) for (int g = 0; g < 2; g++) for (int a = 0; a < 3; a++) {
            Spec s = {al[a], al[a] * .32f, .3f, .028f, 1}; V n = nn[g]; double want = 0;
            if (!part) { for (int j = 0; j < M; j++) for (int i = 0; i < M; i++) { float x = (2 * (i + .5f) / M - 1) * LT[0].hu, y = (2 * (j + .5f) / M - 1) * LT[0].hv, pb; V q = sub(add(LT[0].c, add(mul(LT[0].u, x), mul(LT[0].v, y))), p); float d2 = dot(q, q); V wi = mul(q, 1 / sqrtf(d2)); want += lum(LT[0].Le) * box_edge(&LT[0], x, y) * spec_f(n, wo, wi, &s, &pb) * -dot(wi, LT[0].n) / d2; } want *= LT[0].area / ((double)M * M); }
            else { double sum = 0; for (int i = 0; i < 4 * N; i++) { r.dim = 99; float pb; V wi = spec_dir(n, wo, &s, &r); float f = spec_f(n, wo, wi, &s, &pb); if (pb > 0) sum += lum(sky(wi)) * f / pb; } want = sum / (4 * N); }
            double m = 0, v = 0; for (int i = 0; i < 64; i++) { float open[2] = {1, 1}, x = part ? lum(sheen_env(n, wo, &s, open)) : lum(sheen_box(p, n, wo, &s, 0, rnd(&r), rnd(&r))); m += x; v += x * x; } m /= 64; printf("%.6f %.6f %.5f\n", want, m, sqrt(fmax(0, v / 64 - m * m)) / m);
        }
        return 0;
    }
    if (!strcmp(w, "relief_light")) {   // the ratio must be 1 on smooth skin, keep the average, side with the light, and be weakest in red
        skin2_load(); nL = 1; LT[0].c = v3(-1, -1, 1); LT[0].n = norm(v3(1, 1, -1)); LT[0].Le = v3(30, 30, 30); LT[0].area = .1f; for (int k = 0; k < 9; k++) ROOM9[k] = v3(0, 0, 0); ROOM9[0] = v3(1, 1, 1); float lit[1] = {1}, dark[1] = {0}; V flat = v3(0, -1, 0), a = relief_light(v3(0, 0, 0), flat, flat, 0, 0, lit); double sum = 0, noise = 0;
        for (int i = 0; i < N; i++) { V n = norm(add(flat, v3(.25f * rgauss(&r), 0, .25f * rgauss(&r)))), x = relief_light(v3(0, 0, 0), n, flat, 0, 0, lit), y = relief_light(v3(0, 0, 0), n, flat, 0, 0, lit); sum += x.y; noise += fabsf(x.y - y.y); }
        V to = relief_light(v3(0, 0, 0), norm(v3(-.3f, -1, .3f)), flat, 0, 0, lit), off = relief_light(v3(0, 0, 0), norm(v3(.3f, -1, -.3f)), flat, 0, 0, lit), hid = relief_light(v3(0, 0, 0), norm(v3(.3f, -1, -.3f)), flat, 0, 0, dark), pit = relief_light(v3(0, 0, 0), flat, flat, 1, 1, lit);
        printf("%.5f\n%.5f\n%.6f\n%.5f %.5f %.5f\n%.5f %.5f %.5f\n%.5f\n%.5f %.5f %.5f\n", a.y, sum / N, noise, to.x, to.y, to.z, off.x, off.y, off.z, hid.y, pit.x, pit.y, pit.z); return 0;
    }
    fprintf(stderr, "unknown selftest %s\n", w); return 2;
}
