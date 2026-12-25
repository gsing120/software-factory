// rattle_pt: a CPU path tracer for one human head. MIT, clean-room, no dependencies beyond libc and OpenMP.
//   rattle_pt scene.cfg out_prefix     renders out_prefix.{rgb,hdr,aov}  and prints a JSON line of statistics
//   rattle_pt --selftest name          prints one number per line for the unit tests
#include "shade.h"
#include "env.h"
#include "skin2.h"
#include "sheen.h"
#include "groom2.h"
#include "bake.h"

typedef struct { Rng *r; int strand; } Ctx;
static int hair_skip(int id, float u, float v, void *c) {   // never hit the fibre we are leaving; thin widened fibres back to their true width
    Ctx *x = c; int s = SG[id].s; if (s == x->strand) return 1; int a = ST[s].alpha; return a < 255 && rnd(x->r) * 255 > a;
}
static int scene_hit(V o, V d, float tmin, Hit *h, Ctx *c, int water) {
    int s = S_NONE; for (int i = 0; i < NSET; i++) if (i != S_WATER || water) if (bvh_hit(&B[i], o, d, tmin, h, 0, 0, 0)) s = i;
    if (bvh_hit(&BH, o, d, tmin, h, 0, hair_skip, c)) s = S_HAIR; return s;
}
static int blocked(V o, V d, float dist, Ctx *c) {
    Hit h = {dist - 1e-4f, 0, 0, -1}; if (bvh_hit(&B[S_SKIN], o, d, 2e-6f, &h, 1, 0, 0) || bvh_hit(&BH, o, d, 2e-6f, &h, 1, hair_skip, c)) return 1;
    for (int i = 1; i < NSET; i++) if (i != S_WATER && bvh_hit(&B[i], o, d, 2e-6f, &h, 1, 0, 0)) return 1; return 0;
}
static float light_pdf(int i, float t, V d) { return t * t / (fmaxf(1e-4f, -dot(d, LT[i].n)) * LT[i].area); }
static int light_sample(V p, V n, Rng *r, V *wi, float *dist, V *Le, float *pdf) {
    if (EV_Q > 0 && rnd(r) < EV_Q) { *wi = env_draw(r, pdf); *pdf *= EV_Q; *dist = BIG; *Le = env_photo(*wi); return *pdf > 0; }
    float w[8]; light_probs(p, n, w); float u = rnd(r) * (1 - EV_Q); int i = 0; while (i < nL - 1 && u >= w[i]) u -= w[i++]; Light *l = &LT[i]; float a, b; rnd2(r, &a, &b);
    float x = (2 * a - 1) * l->hu, y = (2 * b - 1) * l->hv; V q = sub(add(l->c, add(mul(l->u, x), mul(l->v, y))), p); *dist = len(q); *wi = mul(q, 1 / *dist); if (-dot(*wi, l->n) <= 1e-4f || w[i] <= 0) return 0;
    *Le = mul(l->Le, box_edge(l, x, y)); *pdf = w[i] * light_pdf(i, *dist, *wi); return 1;
}
static V lights_seen(V o, V d, float tmax, V pn, float pb) {   // boxes met by a scattered ray, balance-heuristic weighted; pb<0 = delta path
    V L = {0}, Le = {0}; float w[8]; int have = 0;
    for (int i = 0; i < nL; i++) { float t = light_hit(&LT[i], o, d, &Le); if (t >= tmax) continue; float k = 1; if (pb >= 0) { if (!have++) light_probs(o, pn, w); k = pb / (pb + w[i] * light_pdf(i, t, d)); } L = add(L, mul(Le, k)); }
    return L;
}
static V direct_diffuse(V p, V n, Ctx *c) {
    V wi, Le; float dist, pl; if (!light_sample(p, n, c->r, &wi, &dist, &Le, &pl)) return v3(0, 0, 0); float cs = dot(n, wi); if (cs <= 0) return v3(0, 0, 0);
    float f = cs / PI; if (blocked(p, wi, dist, c)) return v3(0, 0, 0); return mul(Le, f / (pl + f));   // f doubles as the cosine pdf
}
static V glimpse(V p, V d, Ctx *c) {   // what a mirror-like layer sees; geometry returns a dim skin-coloured bounce
    Hit h = {BIG, 0, 0, -1}; int s = scene_hit(p, d, 2e-6f, &h, c, 0); if (s == S_NONE) return add(sky(d), lights_seen(p, d, BIG, v3(0, 0, 0), -1)); return s == S_HAIR ? v3(.006f, .004f, .003f) : v3(.05f, .03f, .022f);
}
static V direct_spec(V p, V n, V wo, const Spec *s, Ctx *c) {   // light + lobe sampling
    V L = {0}, wi, Le; float dist, pl, pb;
    if (light_sample(p, n, c->r, &wi, &dist, &Le, &pl)) { float f = spec_f(n, wo, wi, s, &pb); if (f > 1e-6f && !blocked(p, wi, dist, c)) L = add(L, mul(Le, f / (pl + pb))); }
    wi = spec_dir(n, wo, s, c->r); float f = spec_f(n, wo, wi, s, &pb); if (f <= 0 || pb < 1e-8f) return L;
    Hit h = {BIG, 0, 0, -1}; if (scene_hit(p, wi, 2e-6f, &h, c, 0) == S_NONE) L = add(L, mul(add(lights_seen(p, wi, BIG, n, pb), mul(sky(wi), env_w(wi, pb))), f / pb)); return L;
}

// ------------------------------------------------------------------ materials
static float SK_ROUGH, SK_SPEC, SK_OIL, SK_NRM, SK_RED, SK_BEARD; static V SK_TINT; static V EYE_IN, EYE_OUT; static float PUPIL, IRIS_R, BUMP_ON; static V CL_ALB; static float CL_BUMP; static V HAIRC, SCALPC; static float SCALP_SOFT, K_GRAIN, K_DEPAINT, K_MICRO; static float HB_M, HB_N, HB_T;
static float LIMBAL, FIBRES, EYE_AO, LIP_MIX, LIP_EDGE, RIB_CAV, STITCH, HEATHER, WALL_GLOW, WALL_FALL; static V SCLERA_T, LIP_TONE, WALL_TINT, WALL_AT;
static float LIP_GRAD, LIP_WET, CAUSTIC, VEINS, MENISC, RIPPLE, TOOTH4, MOUTH_FILL, TONGUE_WET, ROOT_TIP;   // round 4, all off by default
static float ell(V p, float x, float y, float z, float a, float b, float c) { return expf(-sq((p.x - x) / a) - sq((p.y - y) / b) - sq((p.z - z) / c)); }
static float beard_zone(V p) {   // where a shaved adult shows shadow
    float x = fabsf(p.x), lip = ell(p, 0, -.160f, 1.5565f, .0270f, .03f, .0088f);
    float z = fmaxf(fmaxf(ell(p, 0, -.158f, 1.5715f, .0250f, .02f, .0065f), ell(p, 0, -.150f, 1.522f, .030f, .04f, .021f)), .9f * smooth(1.592f, 1.556f, p.z + .35f * (x - .05f)) * smooth(.020f, .040f, x) * smooth(1.470f, 1.500f, p.z) * smooth(-.030f, -.062f, p.y));
    return sat(z) * (1 - sat(1.25f * lip));
}
typedef struct { V alb, n; Spec s; float lip, far, pit, line; } Skin;
static Skin skin_at(Hit h, V p, V ng, V wo, int fine) {
    Skin k; float u, v; tri_uv(h, &u, &v); if (VC != VP) p = tri_mix(VC, h); V n = norm(tri_mix(VN, h)); if (dot(n, wo) < .02f) n = norm(add(n, mul(wo, .02f - dot(n, wo)))); V a = tex_get(&TA, u, v, 1); float x = fabsf(p.x);
    float mouth = ell(p, 0, -.163f, 1.5568f, .030f, .03f, .0125f), redness = (a.x - .5f * (a.y + a.z)) / (a.x + a.y + a.z + .01f); k.lip = sat(tri_attr(h, 0)); (void)mouth; (void)redness;
    float scalp = tri_attr(h, 1), lid = tri_attr(h, 2), beard = beard_zone(p) * (1 - k.lip);
    if (K_DEPAINT > 0) { float g = lum(a); V skinratio = SK2 ? mul(P_TONE, g) : v3(g * 1.22f, g * .88f, g * .74f); a = lerp3(a, skinratio, K_DEPAINT * (1 - k.lip) * (1 - scalp)); }   // de-paint: keep the 2K map's value detail, drop its painted hue blotches; blood/melanin below re-colour it procedurally
    float roots = RECEDE > 0 && scalp > .30f ? sat(scalp - bald(p)) : scalp;   // where the hairline went back, the skin is forehead: left dark, it is a smear with no hair on it
    a = lerp3(a, SCALPC, SCALP_SOFT > 0 ? SCALP_SOFT * smooth(.30f, 1, roots) : sat(scalp * 1.0f)); a = lerp3(a, v3(.56f, .325f, .235f), lid);        // photo scalp and photo lashes give way to real strands
    a = LIP_MIX > 0 ? mul(lerp3(a, LIP_TONE, LIP_MIX * k.lip), 1 - LIP_EDGE * sq(4 * k.lip * (1 - k.lip))) : lerp3(a, K_DEPAINT > 0 ? v3(.365f, .185f, .155f) : v3(.405f, .150f, .120f), .72f * k.lip);   // vermilion, not lipstick
    float inner = LIP_GRAD > 0 || LIP_WET > 0 ? k.lip * fmaxf(smooth(.0f, .8f, tri_attr(h, 3)), .55f * expf(-sq((p.z - 1.5505f) / .0030f))) : 0; if (LIP_GRAD > 0) { float st = 1 - fabsf(vnoise(v3((p.x + .0010f * vnoise(mul(p, 240))) * 900, p.z * 80, 5))); a = lerp3(a, v3(.40f, .125f, .105f), LIP_GRAD * .60f * inner); a = mul(a, 1 + LIP_GRAD * k.lip * (.14f * fbm(mul(p, 330), 2) - .22f * st * st * st * st + .05f)); }   // wetter and redder towards the mouth line; upright folds hold colour
    float blood = SK_RED * (.55f * ell(p, .040f, -.140f, 1.587f, .021f, .05f, .017f) + .50f * ell(p, -.041f, -.140f, 1.585f, .021f, .05f, .018f) + .75f * ell(p, 0, -.172f, 1.583f, .013f, .02f, .012f) + .42f * ell(p, 0, -.155f, 1.517f, .015f, .03f, .012f) + .8f * smooth(.074f, .083f, x) * smooth(1.575f, 1.59f, p.z)
        + .35f * ell(v3(x, p.y, p.z), .031f, -.146f, 1.6085f, .015f, .02f, .0055f) + .35f * ell(v3(x, p.y, p.z), .0165f, -.146f, 1.619f, .006f, .02f, .008f));
    Tissue tis; if (SK2) { tis = tissue_ex(p, n, k.lip, fmaxf(scalp, lid), fine && BUMP_ON > 0, 1, fmaxf(ell(p, 0, -.168f, 1.590f, .017f, .03f, .024f), .75f * ell(p, 0, -.155f, 1.668f, .034f, .04f, .020f)), blood, tri_stretch(h), tri_mix_f(VSH, h), tri_mix_f(VBL, h), VBL && BLOOD_LAG > 0); a = had(a, tis.tint); } else {
    blood += SK_RED * .55f * (fbm(mul(p, 110), 3) + .45f * fbm(mul(p, 420), 2)); a = had(a, v3(1 + .05f * blood, 1 - .26f * blood, 1 - .24f * blood));
    float mel = .85f * fbm(mul(p, 65), 3) + .6f * fbm(add(mul(p, 900), v3(3, 1, 4)), 2); a = had(a, v3(1 - .055f * mel, 1 - .085f * mel, 1 - .11f * mel));
    if (K_GRAIN > 0) { float e2, pore = expf(-sq(worley(mul(p, 1 / .00115f), &e2) / .30f)), g = K_GRAIN * (.55f * vnoise(mul(p, 1600)) + .60f * vnoise(add(mul(p, 640), v3(7, 2, 9))) - .9f * pore) + K_MICRO * (.6f * vnoise(mul(p, 2900)) + .5f * vnoise(add(mul(p, 1150), v3(4, 8, 1))) - .8f * expf(-sq(worley(mul(p, 1 / .00038f), &e2) / .30f))); a = had(a, v3(1 + .8f * g, 1 + g, 1 + 1.05f * g)); }   // pores hold a little shadow and colour; same cells as the relief
    float f2, fk = worley(mul(p, 1 / .0062f), &f2); int c = (int)(floorf(p.x / .0062f) * 7 + floorf(p.z / .0062f) * 131); float spot = smooth(.115f, .05f, fk) * (h3(c, 5, 9) > .86f) * .22f; a = had(a, v3(1 - .5f * spot, 1 - .75f * spot, 1 - .85f * spot)); }   // a few freckles
    a = had(a, v3(1 - .20f * SK_BEARD * beard, 1 - .13f * SK_BEARD * beard, 1 - .055f * SK_BEARD * beard)); for (int i = 0; i < nMOLE; i++) { float m = gauss3(p, MOLE[i].c, MOLE[i].r * 1.15f); m = sat(m * 1.5f) * MOLE[i].dark; a = had(a, v3(1 - .62f * m, 1 - .78f * m, 1 - .84f * m)); } float hollow = ell(v3(x, p.y, p.z), .030f, -.146f, 1.6055f, .014f, .02f, .0045f); a = had(a, v3(1 - .10f * hollow, 1 - .13f * hollow, 1 - .06f * hollow));
    k.alb = had(a, SK_TINT); k.alb = v3(clampf(k.alb.x, .01f, .92f), clampf(k.alb.y, .008f, .9f), clampf(k.alb.z, .006f, .9f));
    float tz = fmaxf(ell(p, 0, -.168f, 1.590f, .017f, .03f, .024f), .75f * ell(p, 0, -.155f, 1.668f, .034f, .04f, .020f)); tz = fmaxf(tz, .45f * ell(p, 0, -.155f, 1.518f, .014f, .03f, .012f));
    float rgh = SK_ROUGH * (TR.d ? .62f + .76f * tex_get(&TR, u, v, 0).x : 1) * (1 - SK_OIL * tz) * (1 + .22f * fbm(mul(p, 300), 2)); rgh = lerp(rgh, .30f, .8f * k.lip); if (LIP_WET > 0) rgh = lerp(rgh, .19f, LIP_WET * sat(inner * 1.3f)); rgh = lerp(rgh, .60f, scalp * .6f); k.far = 1; k.pit = k.line = 0; float oily = 1; if (SK2) { rgh *= tis.rough; oily = tis.spec; k.far = tis.far; k.pit = tis.pit; k.line = tis.line; n = tis.n; if (dot(n, wo) < .03f) n = norm(add(n, mul(wo, .03f - dot(n, wo)))); }
    else if (fine && BUMP_ON > 0) {
        if (TN_.d) { V t, b; tri_tangent(h.id, n, &t, &b); V m = tex_get(&TN_, u, v, 0); float g = SK_NRM * (1 - .7f * k.lip); n = norm(add(n, add(mul(t, g * (m.x * 2 - 1)), mul(b, g * (m.y * 2 - 1))))); }
        n = bump_skin(p, n, k.lip, tz); if (dot(n, wo) < .03f) n = norm(add(n, mul(wo, .03f - dot(n, wo))));
    }
    k.n = n; float al = sq(clampf(rgh, .12f, .9f)); k.s = (Spec){al, sq(clampf(rgh * .55f, .10f, .6f)), .15f + .18f * tz + .28f * k.lip, .028f, SK_SPEC * oily * (1 + .30f * tz + .55f * k.lip) * (1 - .55f * scalp)}; return k;
}
static V iris_albedo(float rr, float az, float side) {   // rr: 0 at the pupil edge, 1 at the limbus
    float a = az * 180 / PI + side * 40, w = .10f * vnoise(v3(rr * 5, az * 3, side)); V q = v3(cosf(az + w) * 26, sinf(az + w) * 26, rr * 1.1f + side * 9), q2 = mul(v3(cosf(az + w * .5f) * 60, sinf(az + w * .5f) * 60, rr * 2.2f + side * 5), 1);
    float f = .5f + .5f * vnoise(q), g = .5f + .5f * vnoise(q2), fib = powf(f, 1.6f) * .75f + .35f * g; (void)a; float zig = .30f + .05f * vnoise(v3(cosf(az) * 7, sinf(az) * 7, side)) + .02f * vnoise(v3(cosf(az) * 22, sinf(az) * 22, side));
    float col = expf(-sq((rr - zig) / .055f)), inner = smooth(zig + .03f, zig - .06f, rr), f2, cr = worley(v3(cosf(az) * (3 + rr * 5), sinf(az) * (3 + rr * 5), side * 3), &f2), crypt = smooth(.34f, .12f, cr) * smooth(.95f, .6f, rr) * smooth(.1f, .3f, rr);
    V c = lerp3(EYE_OUT, EYE_IN, sat(inner + .5f * col)); if (FIBRES > 0) { float s1 = 1 - fabsf(vnoise(v3(cosf(az + .5f * w) * 21, sinf(az + .5f * w) * 21, rr * .7f + side * 3))), s2 = 1 - fabsf(vnoise(v3(cosf(az) * 47, sinf(az) * 47, rr * 1.0f + side * 7))); fib *= 1 + FIBRES * (1.1f * s1 * s1 * s1 + .7f * s2 * s2 - .75f); }   // threads of stroma, from the collarette to the rim
    c = mul(c, .42f + 1.05f * fib + .55f * col); c = mul(c, 1 - .55f * crypt); c = mul(c, 1 - .82f * smooth(.80f, 1.0f, rr)); c = mul(c, 1 - .75f * smooth(.055f, .0f, rr)); if (LIMBAL > 0) c = mul(c, 1 - LIMBAL * smooth(.70f, .93f, rr)); return v3(sat(c.x), sat(c.y), sat(c.z));
}
static V sclera_albedo(V l, float rr, float az, float side) {   // l: eye-local direction; veins thicken towards the corners
    float edge = smooth(6.8f, 14, rr), m = fabsf(fbm(v3(l.x * 620 + .6f * vnoise(mul(l, 900)), l.z * 1500, side * 7), 3)), vein = smooth(.045f, .0f, m) * smooth(6.6f, 11.5f, rr) * (.35f + .65f * h3((int)(az * 5 + 50), 2, 3));
    V c = lerp3(v3(.60f, .56f, .515f), v3(.54f, .42f, .37f), .75f * edge); c = lerp3(c, v3(.50f, .13f, .10f), .55f * vein); if (VEINS > 0) { float q = fabsf(fbm(v3(l.x * 330 + .8f * vnoise(mul(l, 420)), l.z * 760, side * 3), 2)), far = smooth(7.5f, 12.5f, rr); c = lerp3(c, v3(.52f, .20f, .16f), VEINS * .42f * smooth(.10f, 0, q) * far * (.4f + .6f * h3((int)(az * 4 + 40), 6, 1))); c = lerp3(c, v3(.60f, .34f, .29f), VEINS * .55f * smooth(9.5f, 14.0f, rr)); }   // vessels wide enough to be seen, and pink corners
    if (LIMBAL > 0) c = had(c, lerp3(v3(1, 1, 1), v3(.40f, .43f, .50f), LIMBAL * smooth(6.9f, 5.8f, rr))); return mul(had(c, SCLERA_T), 1 - .10f * smooth(6.9f, 5.9f, rr));
}

static V ENAMEL = {1, 1, 1}, TONGUE = {1, 1, 1}; static int MUCOSA = 0;
static V mouth_albedo(Hit h, int m, V p, V n, V wo, Spec *sp) {   // attr: height along the crown or 1 = tongue, tint, how thin the edge is, 1 = these numbers are set
    *sp = (Spec){.03f, .10f, .3f, .04f, 1}; int known = tri_attr(h, 3) > .5f, s_skin = m == M_SKIN; float t = tri_attr(h, 0), tint = tri_attr(h, 1), thin = tri_attr(h, 2);
    if (m == M_TOOTH) {
        V a = v3(.62f, .56f, .46f); if (!known) return a; a = lerp3(v3(.45f, .315f, .21f), v3(.565f, .455f, .355f), smooth(-.05f, .55f, t)); a = mul(a, 1 + tint);   // dentine shows through at the neck
        if (TOOTH4 > 0) a = had(a, v3(1, 1 + .22f * TOOTH4 * fminf(tint, 0) + .03f * vnoise(mul(p, 420)), 1 + .85f * TOOTH4 * fminf(tint, 0) + .05f * vnoise(mul(p, 420))));   // a darker tooth is a yellower one, and none is one colour
        float edge = thin * smooth(.74f, .97f, t); a = lerp3(a, v3(.375f, .325f, .30f), .62f * edge); a = lerp3(a, v3(.575f, .47f, .385f), .5f * thin * smooth(.975f, 1.0f, t));   // bare enamel lets the dark mouth through, then a pale rim where light is trapped
        sp->a1 = .045f; sp->a2 = .16f; return had(ENAMEL, mul(a, 1 + .05f * vnoise(v3(p.x * 2600, p.y * 2600, p.z * 190))));   // faint vertical craze lines
    }
    if (s_skin) return mul(v3(.50f, .185f, .155f), 1 + .10f * vnoise(mul(p, 700))); if (!known) return v3(.42f, .13f, .11f); (void)n; (void)wo; if (t < .5f) { sp->a1 = .06f; return mul(lerp3(v3(.50f, .215f, .185f), v3(.44f, .15f, .13f), smooth(.0f, .4f, t)), 1 + .10f * vnoise(mul(p, 900))); }
    sp->a1 = lerp(.16f, .055f, TONGUE_WET); sp->a2 = .30f; sp->k = 1 + .6f * TONGUE_WET; float f2, pap = worley(mul(p, 1 / .0011f), &f2); return mul(had(TONGUE, v3(.46f, .20f, .175f)), .80f + .35f * smooth(.1f, .6f, pap) + .10f * vnoise(mul(p, 260)));   // tongue: papillae, a matt wet skin
}

// ------------------------------------------------------------------ transport
static int MAXD = 9, SPEC_N = 1; static float HAIR_CAP = 2.2f; static float CLAMP = 9; static V BG0, BG1; static V CP, CR, CU, CF; static float THV, APER, FOCUS; static int W_, H_, FW, FH, OX, OY;   // the buffers hold W_ x H_ pixels of an FW x FH frame, from pixel OX, OY
static V backdrop(float x, float y) { float r = sqrtf(sq((x - .08f) / 1.05f) + sq((y + .22f) / 1.15f)); V c = lerp3(BG0, BG1, smooth(.05f, 1.15f, r)); return mul(c, 1 + .05f * fbm(v3(x * 2.1f, y * 2.1f, 4), 3)); }
static V wall(V d) {   // the room behind the head: the same photograph, graded, with a pool of light on it and falling off from there
    V c = mul(had(env_photo(d), WALL_TINT), EV.bg); if (WALL_FALL <= 0) return c; float x = d.x / fmaxf(.2f, d.y) - WALL_AT.x, z = d.z / fmaxf(.2f, d.y) - WALL_AT.z; return mul(c, WALL_FALL + WALL_GLOW * expf(-(x * x + z * z) / sq(WALL_AT.y)));
}
static float BROW_SHARE = 1;   // how much of a brow hair counts as hair for the filters: brows are thin enough for them to settle, scalp hair is not
typedef struct { V alb, n; float z; int set; V sp; int brow; } Aov;   // sp: mirror-like part of the sample, kept apart from what the denoiser may smooth
static V trace(V o, V d, Rng *r, V bg, Aov *A) {
    V L = {0}, T = {1, 1, 1}, pn = {0}; float pb = -1; int cam = 1, depth = 0, inside = 0; Ctx c = {r, -1};
    for (int ev = 0; ev < 24 && depth < MAXD; ev++) {
        Hit h = {BIG, 0, 0, -1}; int s = scene_hit(o, d, 2e-6f, &h, &c, depth == 0 && !inside); V add_ = {0};
        if (!cam && !inside) add_ = lights_seen(o, d, h.t, pn, pb);
        if (s == S_NONE) add_ = add(add_, cam ? (EV.px && EV.bg > 0 ? wall(d) : bg) : mul(sky(d), env_w(d, pb)));
        if (depth > 1 || (depth == 1 && pb < 0)) { float m = maxc(had(T, add_)), top = c.strand >= 0 ? HAIR_CAP : pb < 0 ? 1.4f : CLAMP; if (m > top) add_ = mul(add_, top / m); } L = add(L, had(T, add_)); if (s == S_NONE) break;
        V p = mad(o, d, h.t), wo = mul(d, -1); c.strand = -1; if (cam && A->set < 0) { A->set = s; A->z = h.t; }
        if (s == S_HAIR) {
            Seg *g = &SG[h.id]; Strand *st = &ST[g->s]; V tan = norm(sub(g->b, g->a)); if (cam) { A->n = tan; A->alb = v3(.3f, .2f, .15f); A->brow = st->kind == K_BROW; } c.strand = g->s; float along = lerp(g->u0, g->u1, h.u);
            float eu = st->mel * (1.12f - .30f * along) * (ROOT_TIP > 0 && st->kind == K_SCALP ? 1 + ROOT_TIP * (.18f - .62f * along * along) : 1), bm = HB_M * st->gloss, bn = HB_N, coat = 1; if (st->kind == K_VELLUS) { eu = .10f; bm = .38f; bn = .5f; } if (st->kind == K_LASH || st->kind == K_BROW) coat = .6f;
            if (st->kind == K_FUZZ) { V n = norm(add(ortho(wo, tan), mul(tan, 0))); T = had(T, mul(CL_ALB, 1.25f)); L = add(L, had(T, direct_diffuse(p, n, &c))); d = cos_dir(n, r); pn = n; pb = sat(dot(n, d)) / PI; o = p; cam = 0; depth++; continue; }
            Fibre f; fibre_make(&f, tan, wo, h.v, had(melanin(eu, st->red), HAIRC), bm, bn, HB_T, coat); V wi, Le; float dist, pl, pf;
            if (light_sample(p, v3(0, 0, 0), r, &wi, &dist, &Le, &pl)) { V fv = fibre_f(&f, wi, &pf); if (maxc(fv) > 1e-6f && !blocked(p, wi, dist, &c)) { V k = had(T, mul(had(Le, fv), 1 / (pl + pf))); float m = maxc(k); if (m > HAIR_CAP) k = mul(k, HAIR_CAP / m); L = add(L, k); } }
            wi = fibre_dir(&f, r); V fv = fibre_f(&f, wi, &pf); if (pf < 1e-7f) break; T = had(T, mul(fv, 1 / pf)); d = wi; o = p; pb = pf; pn = v3(0, 0, 0); cam = 0; depth++;
        } else if (s == S_WATER) {   // tear film along the lid: a mirror you can see through
            V n = norm(tri_mix(VN, h)); if (dot(n, wo) < 0) n = mul(n, -1); float F = fr_diel(dot(n, wo), 1.336f); V sp = mul(had(T, glimpse(mad(p, n, 2e-6f), reflect_(d, n), &c)), F); A->sp = add(A->sp, sp); L = add(L, sp); T = mul(T, 1 - F); o = mad(p, d, 3e-6f); continue;
        } else if (s == S_EYE) {
            V ng = tri_ng(h.id), n = norm(tri_mix(VN, h)); float u, v; tri_uv(h, &u, &v); float side = tri_attr(h, 0), az = 2 * PI * v, rr = u; if (cam && depth == 0) { A->n = n; }
            if (TM[h.id] == M_IRIS) {
                if (rr < PUPIL) break; float q = (rr - PUPIL) / (IRIS_R - PUPIL); V a = iris_albedo(sat(q), az, side), t, b; onb(n, &t, &b); if (CAUSTIC > 0 && nL) { V l = sub(LT[0].c, p); float m = sqrtf(l.x * l.x + l.z * l.z) + 1e-6f, c_ = -(cosf(az) * l.x + sinf(az) * l.z) / m; a = mul(a, 1 + CAUSTIC * smooth(-.1f, 1, c_) * smooth(.15f, .60f, q) * smooth(1.02f, .75f, q)); }   // the cornea is a lens: it gathers the window on the far side of the iris
                float e = .02f, g0 = lum(a), g1 = lum(iris_albedo(sat(q), az + e, side)); V taz = norm(v3(-sinf(az), 0, cosf(az))); n = norm(sub(n, mul(taz, clampf((g1 - g0) / e * .10f, -.5f, .5f)))); if (dot(n, wo) < 0) n = mul(n, -1);
                if (cam || depth == 0) { A->alb = a; } T = had(T, a); d = cos_dir(n, r); o = mad(p, n, 2e-6f); pb = -1; cam = 0; inside = 1; depth++; continue;
            }
            float op = smooth(IRIS_R - .55f, IRIS_R + .55f, rr); int front = dot(d, ng) < 0;
            if (front) {
                V w = v3(vnoise(mul(p, 900)), vnoise(add(mul(p, 900), v3(9, 1, 5))), vnoise(add(mul(p, 900), v3(2, 8, 3)))); V nt = norm(add(n, mul(w, .012f + .030f * op))); if (RIPPLE > 0) nt = norm(add(nt, mul(v3(vnoise(mul(p, 380)), vnoise(add(mul(p, 380), v3(5, 2, 8))), vnoise(add(mul(p, 380), v3(1, 7, 3)))), .035f * RIPPLE)));
                if (MENISC > 0 && depth == 0) { Hit z = {BIG, 0, 0, -1}; V x; if (bvh_closest(&B[S_SKIN], p, .0016f, &z, &x, 0, 0) && x.z < p.z) { float g = len(sub(p, x)), k = MENISC * smooth(.0013f, .0002f, g); nt = norm(add(nt, mul(add(v3(0, -.12f, 1), mul(v3(rnd(r) - .5f, 0, rnd(r) - .5f), .8f)), .75f * k))); } }   // tears stand in a hollow bead along the lower lid: between the eye's direction and up, some of it always finds the window
                if (dot(nt, wo) < .02f) nt = n; float F = fr_diel(dot(nt, wo), 1.376f);
                if (depth == 0) { V sp = mul(had(T, glimpse(mad(p, ng, 3e-6f), reflect_(d, nt), &c)), F); A->sp = add(A->sp, sp); L = add(L, sp); if (EYE_AO > 0) { Hit z = {BIG, 0, 0, -1}; V x; float gap = bvh_closest(&B[S_SKIN], p, .012f, &z, &x, 0, 0) ? len(sub(p, x)) : .012f; T = mul(T, 1 - .62f * expf(-gap / EYE_AO)); } } T = mul(T, 1 - F);   // lids and lashes stand a millimetre off and keep the sky from the edge of the eye
                if (rnd(r) < op) {
                    V a = sclera_albedo(n, rr, az, side); if (depth == 0) A->alb = a; T = had(T, a); V q = mad(p, ng, 4e-6f), nn = n; L = add(L, had(T, direct_diffuse(q, nn, &c))); d = cos_dir(nn, r); pn = nn; pb = sat(dot(nn, d)) / PI; o = q; cam = 0; depth++;
                } else { V t; if (!refract_(d, n, 1 / 1.376f, &t)) break; d = t; o = mad(p, ng, -3e-6f); inside = 1; cam = 0; pb = -1; }
            } else { if (rnd(r) < op) break; V t; if (!refract_(d, mul(n, -1), 1.376f, &t)) break; d = t; o = mad(p, ng, 3e-6f); inside = 0; pb = -1; }
        } else if (s == S_SKIN && !(MUCOSA && tri_attr(h, 3) > .5f)) {
            V ng = tri_ng(h.id); if (dot(ng, wo) < 0) { if (depth) break; ng = mul(ng, -1); } Skin k = skin_at(h, p, ng, wo, depth == 0); V q = mad(p, ng, 3e-6f);
            if (cam) { A->alb = k.alb; A->n = k.n; }
            if (depth == 0) { V sp = {0}; float seen[8] = {0};
                if (SK2) { Spec soft = k.s; if (SHEEN_G) { float edge = smooth(.82f, .45f, dot(ng, wo)); soft.a1 = lerp(soft.a1, fmaxf(soft.a1, .45f), edge); soft.a2 = lerp(soft.a2, soft.a1, edge); soft.k *= 1 - .45f * edge; }   // a lamp behind the head skims dry cells and down, it does not find a wet mirror
                    // which softboxes this spot sees; the same answer serves shine and relief
                    for (int i = 0; i < nL; i++) { if (SHEEN_G && box_below(q, k.n, norm(tri_mix(VN, h)), &LT[i])) continue; V x = sub(add(LT[i].c, add(mul(LT[i].u, (2 * rnd(r) - 1) * LT[i].hu), mul(LT[i].v, (2 * rnd(r) - 1) * LT[i].hv))), q); float l = len(x); seen[i] = !blocked(q, mul(x, 1 / l), l, &c); if (seen[i] > 0) sp = mad(sp, sheen_box(q, k.n, wo, SHEEN_G && i ? &soft : &k.s, i, rnd(r), rnd(r)), seen[i]); }
                    float open[2]; for (int i = 0; i < 2; i++) { Spec one = k.s; one.mix = i; V w = spec_dir(k.n, wo, &one, r); Hit g = {BIG, 0, 0, -1}; float under = dot(w, ng); if (under < .02f) w = norm(mad(w, ng, .04f - 2 * fminf(0, under))); open[i] = scene_hit(q, w, 2e-6f, &g, &c, 0) == S_NONE; } Spec side = k.s; float edge = smooth(.82f, .45f, dot(ng, wo)); side.a1 = lerp(side.a1, fmaxf(side.a1, .40f), edge); side.a2 = lerp(side.a2, side.a1, edge); sp = had(T, add(sp, sheen_env(k.n, wo, &side, open)));   // seen edge-on, skin is dry cells and down, not a mirror for the window
                } else { for (int i = 0; i < SPEC_N; i++) sp = add(sp, direct_spec(q, k.n, wo, &k.s, &c)); sp = had(T, mul(sp, 1.f / SPEC_N)); }
                if (PEACH > 0 && SK2) { float g = 1 - sat(dot(norm(tri_mix(VN, h)), wo)), e = g * g * g * g * (1 - k.lip) * (1 - tri_attr(h, 1)) * (.7f + .6f * vnoise(v3(p.x * 1500, p.y * 700, p.z * 500))); V f = {0}; for (int i = 0; i < nL; i++) { V x = sub(LT[i].c, q); float l2 = dot(x, x), a = -dot(x, LT[i].n) / sqrtf(l2); if (seen[i] > 0 && a > 0) f = mad(f, LT[i].Le, LT[i].area * a / l2); } sp = add(sp, had(T, mul(had(f, v3(.55f, .47f, .40f)), PEACH * e * .30f / PI))); }   // down on the skin: hairs too fine to draw catch any lamp where the face turns away
                if (cam) A->sp = add(A->sp, sp); L = add(L, sp); T = mul(T, 1 - spec_albedo(sat(dot(k.n, wo)), &k.s)); V n = norm(add(mul(k.n, .55f), mul(norm(tri_mix(VN, h)), .45f))); V pp = p;
                if (SK2) {   // relief shades the light under the skin too: a ratio, so it costs no noise, and it joins the albedo picture so the filter cannot smooth it away
                    V R = relief_light(q, k.n, norm(tri_mix(VN, h)), k.pit, k.line, seen); T = had(T, R); if (cam) A->alb = had(A->alb, R); }
                int e = sss_walk(&B[S_SKIN], &pp, &n, &T, k.alb, k.far, r); if (!e) break; q = mad(pp, tri_ng(e - 1), 3e-6f); pn = n; }
            else { T = mul(had(T, k.alb), .97f); pn = k.n; }
            L = add(L, had(T, direct_diffuse(q, pn, &c))); d = cos_dir(pn, r); pb = sat(dot(pn, d)) / PI; o = q; cam = 0; depth++;
        } else {   // cloth, teeth, gums, the lining of the mouth
            V ng = tri_ng(h.id), n = norm(tri_mix(VN, h)); if (dot(ng, wo) < 0) { ng = mul(ng, -1); n = mul(n, -1); } V a; Spec sp = {.25f, .25f, 0, .03f, 0}; int m = TM[h.id];
            if (m == M_CLOTH) {
                float u, v; tri_uv(h, &u, &v); V t, b; tri_tangent(h.id, n, &t, &b); float e = 6e-5f, k0 = knit_height(u, v), ku = knit_height(u + e, v), kv = knit_height(u, v + e), rib = tri_attr(h, 0), g = CL_BUMP * (1 + rib); n = norm(sub(n, add(mul(t, clampf((ku - k0) / e * g, -1.1f, 1.1f)), mul(b, clampf((kv - k0) / e * g, -1.1f, 1.1f)))));
                if (dot(n, wo) < .04f) n = norm(add(n, mul(wo, .04f - dot(n, wo)))); a = mul(CL_ALB, (.62f + .48f * k0) * (1 + .10f * fbm(v3(u * 700, v * 160, 2), 2) + .05f * fbm(v3(u * 40, v * 40, 8), 2))); a = add(a, mul(CL_ALB, .55f * pow5(1 - sat(dot(n, wo)))));   // fibre halo at grazing angles
                if (HEATHER > 0) { V q = v3(u, v, 0); a = mul(a, 1 + HEATHER * (.55f * vnoise(mul(q, 1500)) + .60f * fbm(v3(u * 420, v * 190, 5), 2) + .45f * fbm(mul(q, 30), 2))); }   // dyed and undyed fibres spun together
                if (TC.d && CL_PHOTO > 0) { V w = cloth_at(u, v), wu = cloth_at(u + 2.6e-4f, v), wv = cloth_at(u, v + 2.6e-4f); a = mul(a, fmaxf(.2f, 1 + CL_PHOTO * (2 * w.x - 1)) * lerp(1, .6f + .4f * w.z, CL_PHOTO)); n = norm(sub(n, add(mul(t, CL_PHOTO * .9f * (wu.y - w.y)), mul(b, CL_PHOTO * .9f * (wv.y - w.y))))); if (dot(n, wo) < .04f) n = norm(add(n, mul(wo, .04f - dot(n, wo)))); }   // a photographed jersey at its true size: shade, height, crevices
                if (rib > .5f) a = mul(a, 1 - RIB_CAV * sq(1 - tri_attr(h, 1)));   // the ditch between two ribs sees less of the room
                else if (STITCH > 0) { float far = tri_attr(h, 1) * 1000, along = tri_attr(h, 2) * 1000; a = mul(a, 1 - STITCH * .60f * expf(-sq((far - .5f) / .75f))); for (int row = 0; row < 2; row++) { float at = (far - (4.2f + 3.4f * row)) / .50f, ph = along / 2.9f + .5f * row; ph -= floorf(ph); float on = smooth(.0f, .10f, ph) * smooth(.80f, .68f, ph); a = mul(a, 1 + STITCH * (1.15f * on * expf(-at * at) - .42f * expf(-sq((far - (5.9f + 3.4f * (row - .5f) * 1.0f)) / .55f)) * (row == 0))); } }   // the band's seam, then a twin needle row holding it down
            } else { a = mouth_albedo(h, m, p, n, wo, &sp);
                if (TONGUE_WET > 0 && m == M_GUM) { n = norm(add(n, mul(v3(vnoise(mul(p, 1100)), vnoise(add(mul(p, 1100), v3(4, 1, 9))), vnoise(add(mul(p, 1100), v3(8, 3, 2)))), .22f * TONGUE_WET))); if (dot(n, wo) < .04f) n = norm(add(n, mul(wo, .04f - dot(n, wo)))); }
                if (MOUTH_FILL > 0 && depth == 0) L = add(L, had(T, mul(had(a, v3(.150f, .060f, .048f)), MOUTH_FILL))); }   // red light that has bounced about the mouth more often than this path can: a constant, not a simulation
            if (cam) { A->alb = a; A->n = n; } V q = mad(p, ng, 4e-6f); if (depth == 0 && sp.k > 0) L = add(L, had(T, direct_spec(q, n, wo, &sp, &c))); T = had(T, a); L = add(L, had(T, direct_diffuse(q, n, &c))); d = cos_dir(n, r); pn = n; pb = sat(dot(n, d)) / PI; o = q; cam = 0; depth++;
        }
        if (depth > 2) { float q = clampf(maxc(T), .04f, .96f); if (rnd(r) > q) break; T = mul(T, 1 / q); }
    }
    if (!(L.x + L.y + L.z < 1e8f)) return v3(0, 0, 0); return L;
}
static float BLUR_R; // lens resolution, pixels (gaussian sigma)
static V pixel_sample(int x, int y, Rng *r, Aov *A) {
    float a, b, lx, ly; rnd2(r, &a, &b); rnd2(r, &lx, &ly); float g = BLUR_R * sqrtf(-2 * logf(1 - a * .9997f)), fx = OX + x + .5f + g * cosf(2 * PI * b), fy = OY + y + .5f + g * sinf(2 * PI * b);
    float sx = (2 * fx / FW - 1) * FW / FH, sy = 1 - 2 * fy / FH; V dir = add(CF, add(mul(CR, sx * THV), mul(CU, sy * THV))), foc = mad(CP, dir, FOCUS); float q = APER * sqrtf(lx), t = 2 * PI * ly; V o = add(CP, add(mul(CR, q * cosf(t)), mul(CU, q * sinf(t))));
    return trace(o, norm(sub(foc, o)), r, backdrop(sx, sy), A);
}

// ------------------------------------------------------------------ dual-buffer non-local means (Rousselle et al. 2012)
static int ROW0 = 0, ROW1 = 1 << 30, COL0 = 0, COL1 = 1 << 30;   // a cropped render only filters what it traced
static void nlm(const V *in, const V *guide, const float *var, V *out, int W, int H, int R, float k) {
    int N = W * H; float *acc = xmalloc(N * 4); memset(acc, 0, N * 4); memset(out, 0, N * sizeof(V));
    #pragma omp parallel
    {
        float *D = xmalloc(W * 4 * 3), *row = xmalloc(W * 4); (void)D;
        #pragma omp for schedule(dynamic, 8)
        for (int y = ROW0; y < (H < ROW1 ? H : ROW1); y++) for (int dy = -R; dy <= R; dy++) { int yy = y + dy; if (yy < 0 || yy >= H) continue; for (int dx = -R; dx <= R; dx++) {
            int x0 = dx < 0 ? -dx : 0, x1 = dx > 0 ? W - dx : W; if (x0 < COL0) x0 = COL0; if (x1 > COL1) x1 = COL1; memset(row, 0, W * 4); int rows = 0;
            for (int j = -1; j <= 1; j++) { int a = y + j, b = yy + j; if (a < 0 || b < 0 || a >= H || b >= H) continue; rows++; const V *p = guide + (size_t)a * W, *q = guide + (size_t)b * W + dx; const float *vp = var + (size_t)a * W, *vq = var + (size_t)b * W + dx;
                #pragma omp simd
                for (int x = x0; x < x1; x++) { float r = p[x].x - q[x].x, g = p[x].y - q[x].y, l = p[x].z - q[x].z, v0 = vp[x], v1 = vq[x], m = v0 < v1 ? v0 : v1; row[x] += ((r * r + g * g + l * l) * (1 / 3.f) - (v0 + m)) / (1e-7f + k * k * (v0 + v1)); } }
            const V *src = in + (size_t)yy * W + dx; V *o = out + (size_t)y * W; float *ac = acc + (size_t)y * W;
            for (int x = x0; x < x1; x++) { float d = row[x]; if (x > x0) d += row[x - 1]; if (x < x1 - 1) d += row[x + 1]; d /= 3 * rows; float w = d <= 0 ? 1 : d > 6 ? 0 : expf(-d); if (w > .0025f) { o[x] = mad(o[x], src[x], w); ac[x] += w; } }
        } }
        free(D); free(row);
    }
    for (int i = 0; i < N; i++) out[i] = acc[i] > 0 ? mul(out[i], 1 / acc[i]) : in[i]; free(acc);
}
static int despeckle(V *a, V *b, float *var, const uint8_t *eye, float k) {   // a lone bright pixel on hair or an outline is an undersampled glint: hold it to its fourth-brightest neighbour. eyes keep their catchlights
    int N = W_ * H_, hit = 0; float *l = xmalloc(N * 4); for (int i = 0; i < N; i++) l[i] = lum(mul(add(a[i], b[i]), .5f));
    #pragma omp parallel for reduction(+ : hit)
    for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) {
        int i = y * W_ + x; if (eye[i] || l[i] <= 0) continue; float t[4] = {0};
        for (int j = -2; j <= 2; j++) for (int m = -2; m <= 2; m++) { int yy = y + j, xx = x + m; if ((!j && !m) || yy < 0 || xx < 0 || yy >= H_ || xx >= W_) continue; float v = l[yy * W_ + xx]; for (int q = 0; q < 4; q++) if (v > t[q]) { float o = t[q]; t[q] = v; v = o; } }
        float cap = k * t[3] + .002f; if (l[i] > cap) { float g = cap / l[i]; a[i] = mul(a[i], g); b[i] = mul(b[i], g); var[i] *= g * g; hit++; }
    }
    free(l); return hit;
}
typedef struct { V t; float n; } Lay;   // summed strand direction and hair hits of one pixel
static void comb(V *im, const Lay *lay, const int *cnt, float px, float mix) {   // light changes slowly along a strand and fast across it, so hair is averaged along its own direction only
    int N = W_ * H_; V *o = xmalloc(N * sizeof(V)); memcpy(o, im, N * sizeof(V)); float *f = xmalloc(N * 12);
    for (int i = 0; i < N; i++) { float x = dot(lay[i].t, CR), y = -dot(lay[i].t, CU), l = sqrtf(x * x + y * y) + 1e-9f; o[i].x = (x * x - y * y) / l; o[i].y = 2 * x * y / l; f[i * 3 + 2] = lay[i].n / fmaxf(1, cnt[i]); }   // doubled angle: a strand seen from either end is the same strand
    #pragma omp parallel for
    for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) {   // one pixel's direction is a guess, its neighbourhood's is not
        static const float B5[5] = {1, 4, 6, 4, 1}; float a = 0, b = 0; for (int j = -2; j <= 2; j++) for (int l = -2; l <= 2; l++) { int yy = y + j, xx = x + l; if (yy < 0 || xx < 0 || yy >= H_ || xx >= W_) continue; float w = B5[j + 2] * B5[l + 2]; a += o[yy * W_ + xx].x * w; b += o[yy * W_ + xx].y * w; }
        float t = .5f * atan2f(b, a); int i = y * W_ + x; f[i * 3] = cosf(t); f[i * 3 + 1] = sinf(t);
    }
    memcpy(o, im, N * sizeof(V));
    #pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) {
        int i = y * W_ + x; float hf = f[i * 3 + 2]; if (hf < .12f) continue; V c = im[i]; float h = hf, s2 = 2 / (px * px);
        for (int e = -1; e <= 1; e += 2) { float fx = x, fy = y, dx = f[i * 3] * e, dy = f[i * 3 + 1] * e; for (int k = 1; k <= px * 1.5f; k++) {
            fx += dx; fy += dy; int X = floorf(fx + .5f), Y = floorf(fy + .5f); if (X < 0 || Y < 0 || X >= W_ || Y >= H_) break; int q = Y * W_ + X; float g = f[q * 3 + 2]; if (g < .12f) break; float a = f[q * 3] * dx + f[q * 3 + 1] * dy; if (fabsf(a) < .35f) break;
            dx = f[q * 3] * (a < 0 ? -1 : 1); dy = f[q * 3 + 1] * (a < 0 ? -1 : 1); float w = expf(-k * k * s2); c = mad(c, im[q], w); h += g * w; } }
        o[i] = lerp3(im[i], mul(c, hf / h), mix * smooth(.12f, .40f, hf));
    }
    memcpy(im, o, N * sizeof(V)); free(o); free(f);
}
static void blur4(float *a, float sig) {   // separable gaussian on rgb + weight
    int R = ceilf(sig * 2.5f); float k[32]; if (R > 31) R = 31; for (int i = 0; i <= R; i++) k[i] = expf(-.5f * sq(i / sig)); float *b = xmalloc((size_t)W_ * H_ * 16);
    #pragma omp parallel for
    for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) for (int c = 0; c < 4; c++) { float s = 0; for (int i = -R; i <= R; i++) { int X = x + i; if (X >= 0 && X < W_) s += a[((size_t)y * W_ + X) * 4 + c] * k[i < 0 ? -i : i]; } b[((size_t)y * W_ + x) * 4 + c] = s; }
    #pragma omp parallel for
    for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) for (int c = 0; c < 4; c++) { float s = 0; for (int i = -R; i <= R; i++) { int Y = y + i; if (Y >= 0 && Y < H_) s += b[((size_t)Y * W_ + x) * 4 + c] * k[i < 0 ? -i : i]; } a[((size_t)y * W_ + x) * 4 + c] = s; }
    free(b);
}
static int HUE_REL;   // colour as a share of brightness: a dark mouth beside a bright lip then keeps its own hue, where an absolute offset turned it green
static void calm_colour(V *im, const float *w, float sig) {   // blur colour noise, never brightness: what a camera does
    int N = W_ * H_; float *a = xmalloc((size_t)N * 16); for (int i = 0; i < N; i++) { float y = lum(im[i]); a[i * 4] = (im[i].x - y) * w[i]; a[i * 4 + 1] = (im[i].y - y) * w[i]; a[i * 4 + 2] = (im[i].z - y) * w[i]; a[i * 4 + 3] = w[i] * (HUE_REL ? y : 1); }
    blur4(a, sig); for (int i = 0; i < N; i++) { float *s = a + (size_t)i * 4; if (w[i] <= 0 || s[3] < 1e-5f) continue; float l = lum(im[i]), k = HUE_REL ? l : 1; im[i] = v3(fmaxf(0, l + k * s[0] / s[3]), fmaxf(0, l + k * s[1] / s[3]), fmaxf(0, l + k * s[2] / s[3])); }
    free(a);
}
static void soft_backdrop(V *bk, const float *hits, const int *cnt, float sig) {   // the room is out of focus and has no detail to lose. weighted by how much of it each pixel sees
    int N = W_ * H_; float *a = xmalloc((size_t)N * 16); for (int i = 0; i < N; i++) { float k = 1 / fmaxf(1, cnt[i]); bk[i] = mul(bk[i], k); a[i * 4] = bk[i].x; a[i * 4 + 1] = bk[i].y; a[i * 4 + 2] = bk[i].z; a[i * 4 + 3] = hits[i] * k; }
    if (sig > 0) { blur4(a, sig); for (int i = 0; i < N; i++) { float *s = a + (size_t)i * 4, c = hits[i] / fmaxf(1, cnt[i]); if (c > 0 && s[3] > 1e-5f) bk[i] = mul(v3(s[0], s[1], s[2]), c / s[3]); } }
    free(a);
}
static void denoise_diffuse(V *a, V *c, const V *al, const float *q, const int *cnt, int N) {   // skin texture never meets the filter: divide the albedo out, smooth the light, multiply it back. result in a
    V *m = xmalloc(N * sizeof(V)), *x = xmalloc(N * sizeof(V)), *y = xmalloc(N * sizeof(V)); float *v = xmalloc(N * 4);
    #pragma omp parallel for
    for (int i = 0; i < N; i++) { float n = fmaxf(1, cnt[i]), na = fmaxf(1, (cnt[i] + 1) / 2), nb = cnt[i] / 2; m[i] = mul(al[i], 1 / n); V k = v3(1 / fmaxf(.02f, m[i].x), 1 / fmaxf(.02f, m[i].y), 1 / fmaxf(.02f, m[i].z)); float l = lum(mul(add(a[i], c[i]), 1 / n)), kl = 1 / fmaxf(.02f, lum(m[i])); v[i] = 2 * fmaxf(0, q[i] / n - l * l) / n * kl * kl; V p = mul(a[i], 1 / na); c[i] = had(nb ? mul(c[i], 1 / nb) : p, k); a[i] = had(p, k); }
    #pragma omp parallel for
    for (int Y = 0; Y < H_; Y++) for (int X = 0; X < W_; X++) { float s = 0, w = 0; for (int j = -1; j <= 1; j++) for (int l = -1; l <= 1; l++) { int yy = Y + j, xx = X + l; if (yy < 0 || xx < 0 || yy >= H_ || xx >= W_) continue; float g = (j ? 1 : 2) * (l ? 1 : 2); s += v[yy * W_ + xx] * g; w += g; } x[Y * W_ + X].x = s / w; }
    for (int i = 0; i < N; i++) v[i] = x[i].x; int R = cf("light_r", 6); float k = cf("light_k", .70f), mix = cf("denoise_light", .97f); nlm(a, c, v, x, W_, H_, R, k); nlm(c, a, v, y, W_, H_, R, k);
    for (int i = 0; i < N; i++) { a[i] = lerp3(mul(add(a[i], c[i]), .5f), mul(add(x[i], y[i]), .5f), mix); v[i] = sat(lum(m[i]) * 8); } float hue = cf("hue_px", 0); if (hue > 0) calm_colour(a, v, hue);
    #pragma omp parallel for
    for (int i = 0; i < N; i++) { V k_ = v3(fmaxf(.02f, m[i].x), fmaxf(.02f, m[i].y), fmaxf(.02f, m[i].z)); a[i] = had(a[i], k_); }
    free(m); free(x); free(y); free(v);
}
// ------------------------------------------------------------------ camera response, identical to human_opus56.view_transform
static float enc(float c) { return c <= .0031308f ? 12.92f * c : 1.055f * powf(c, 1 / 2.4f) - .055f; }
static V film(V c) {
    static const float M[3][3] = {{.88f, .09f, .03f}, {.05f, .90f, .05f}, {.03f, .10f, .87f}}; float in[3] = {fmaxf(0, c.x), fmaxf(0, c.y), fmaxf(0, c.z)}, o[3], G = cf("gamma", 1.22f), K = powf(cf("knee", .60f), G);
    for (int i = 0; i < 3; i++) { float e = powf(M[i][0] * in[0] + M[i][1] * in[1] + M[i][2] * in[2], G); o[i] = enc(e / (e + K)); } return v3(o[0], o[1], o[2]);
}
static void blur(V *im, int W, int H, float sig) {   // separable gaussian, for lens veil only
    int R = ceilf(sig * 2.5f); float *k = xmalloc((R + 1) * 4), s = 0; for (int i = 0; i <= R; i++) s += (k[i] = expf(-.5f * sq(i / sig))) * (i ? 2 : 1); for (int i = 0; i <= R; i++) k[i] /= s; V *t = xmalloc((size_t)W * H * sizeof(V));
    #pragma omp parallel for
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { V a = mul(im[y * W + x], k[0]); for (int i = 1; i <= R; i++) a = add(a, mul(add(im[y * W + (x - i < 0 ? 0 : x - i)], im[y * W + (x + i >= W ? W - 1 : x + i)]), k[i])); t[y * W + x] = a; }
    #pragma omp parallel for
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { V a = mul(t[y * W + x], k[0]); for (int i = 1; i <= R; i++) a = add(a, mul(add(t[(y - i < 0 ? 0 : y - i) * W + x], t[(y + i >= H ? H - 1 : y + i) * W + x]), k[i])); im[y * W + x] = a; }
    free(t); free(k);
}
static void dump(const char *pre, const char *ext, const void *p, size_t n) { char f[512]; snprintf(f, sizeof f, "%s.%s", pre, ext); FILE *o = fopen(f, "wb"); if (!o || fwrite(p, 1, n, o) != n) { fprintf(stderr, "cannot write %s\n", f); exit(2); } fclose(o); }
#include "selftest.h"

static int SEED_ADD, CLIP_ON;   // a clip renders many pictures from one loaded, once-groomed scene, each with its own noise: see clip.h
static int setup(const char *cfg) {   // everything that is read once: scene, textures, room, material constants, camera
    cfg_load(cfg); lights_load(); scene_meshes(); TC = tex_load("tex_cloth"); CL_PHOTO = cf("cloth_photo", 0); CL_TILE = cf("cloth_tile_mm", 263.6f) * .001f; TA = tex_load("tex_albedo"); TN_ = tex_load("tex_normal"); TR = tex_load("tex_rough"); canon_load(cs("canon", "")); env_load(); skin2_load(); if (SK2) { room_load(); sheen_load(); } SPEC_N = (int)cf("spec_n", 1); HAIR_CAP = cf("hair_cap", 2.2f); SCALPC = cv("scalp_rgb", v3(.50f, .30f, .195f)); SCALP_SOFT = cf("scalp_soft", 0); K_GRAIN = cf("skin_grain", 0); K_DEPAINT = cf("skin_depaint", 0); K_MICRO = cf("skin_micro", 0); K_EAR = cf("ear_um", 0) * 1e-6f; K_MESO = cf("meso_um", 0) * 1e-6f; CREASE_UP = cf("crease_up_mm", 0) * .001f;
    for (Cfg *g; nMOLE < 32 && (g = cfg_at("mole", nMOLE)); nMOLE++) { MOLE[nMOLE].c = v3(g->v[0], g->v[1], g->v[2]); MOLE[nMOLE].r = g->v[3] * .001f; MOLE[nMOLE].dark = g->v[4]; MOLE[nMOLE].rise = g->v[5] * 1e-6f; }
    SK_ROUGH = cf("skin_rough", .55f); SK_SPEC = cf("skin_spec", .80f); SK_OIL = cf("skin_oil", .20f); SK_NRM = cf("skin_normal", .60f); SK_RED = cf("skin_blood", 1); SK_BEARD = cf("skin_beard", 1.5f); SK_TINT = cv("skin_tint", v3(1, 1, 1)); SSS_R = mul(cv("sss_mm", v3(.75f, .25f, .14f)), .001f); K_PORE = cf("pore_um", 62) * 1e-6f; K_LINE = cf("line_um", 9) * 1e-6f; K_LIP = cf("lip_um", 60) * 1e-6f; K_CREASE = cf("crease", 1); BUMP_ON = cf("bump", 1);
    EYE_IN = cv("iris_in", v3(.30f, .17f, .07f)); EYE_OUT = cv("iris_out", v3(.16f, .17f, .13f)); PUPIL = cf("pupil_mm", 1.75f); IRIS_R = cf("iris_mm", 5.9f); CL_ALB = cv("cloth", v3(.055f, .070f, .095f)); CL_BUMP = cf("cloth_bump", 3.4e-4f); KNIT_SOFT = cf("knit_soft", 0); HAIRC = cv("hair_tint", v3(1, 1, 1)); HB_M = cf("hair_bm", .23f); HB_N = cf("hair_bn", .32f); HB_T = cf("hair_tilt", 2.5f) * PI / 180;
    LIP_GRAD = cf("lip_grad", 0); LIP_WET = cf("lip_wet", 0); CAUSTIC = cf("iris_caustic", 0); VEINS = cf("veins", 0); MENISC = cf("meniscus", 0); RIPPLE = cf("tear_ripple", 0); TOOTH4 = cf("tooth_shade", 0); MOUTH_FILL = cf("mouth_fill", 0); TONGUE_WET = cf("mouth_wet", 0); ROOT_TIP = cf("root_tip", 0); BROW_SHARE = cf("brow_share", 1);
    LIMBAL = cf("limbal", 0); FIBRES = cf("iris_fibre", 0); EYE_AO = cf("eye_ao_mm", 0) * .001f; SCLERA_T = cv("sclera_tint", v3(1, 1, 1)); LIP_MIX = cf("lip_mix", 0); LIP_EDGE = cf("lip_edge", 0); LIP_TONE = cv("lip_tone", v3(.365f, .185f, .155f)); RIB_CAV = cf("rib_cavity", 0); STITCH = cf("stitch", 0); HEATHER = cf("heather", 0); WALL_TINT = cv("wall_tint", v3(1, 1, 1)); WALL_FALL = cf("wall_fall", 0); WALL_GLOW = cf("wall_glow", 0); WALL_AT = cv("wall_at", v3(0, .1f, 0));
    SHEEN_G = cf("sheen_grid", 0); HUE_REL = cf("hue_rel", 0) > 0; ENAMEL = cv("enamel", ENAMEL); TONGUE = cv("tongue", TONGUE); MUCOSA = cf("mucosa", 0); MAXD = cf("depth", 9); CLAMP = cf("clamp", 9); BG0 = cv("backdrop_in", v3(.10f, .108f, .122f)); BG1 = cv("backdrop_out", v3(.018f, .020f, .024f)); W_ = FW = cf("width", 720); H_ = FH = cf("height", 900); Cfg *win = cfg_at("window", 0); if (win && win->n > 3) { OX = win->v[0]; OY = win->v[1]; W_ = win->v[2]; H_ = win->v[3]; if (OX < 0 || OY < 0 || W_ < 1 || H_ < 1 || OX + W_ > FW || OY + H_ > FH) { fprintf(stderr, "window leaves the %d x %d frame\n", FW, FH); return 2; } }
    CP = cv("cam_pos", v3(0, -.9f, 1.565f)); V tg = cv("cam_target", v3(0, -.03f, 1.55f)); CF = norm(sub(tg, CP)); CR = norm(cross(CF, v3(0, 0, 1))); CU = cross(CR, CF); THV = cf("cam_tan", .2647f); APER = cf("cam_aperture", 0); V fp = cv("cam_focus", tg); FOCUS = dot(sub(fp, CP), CF); BLUR_R = cf("lens_px", .40f);
    return 0;
}
static void camera_set(V pos, V tg, V fp) { CP = pos; CF = norm(sub(tg, CP)); CR = norm(cross(CF, v3(0, 0, 1))); CU = cross(CR, CF); FOCUS = dot(sub(fp, CP), CF); }
static void grow(void) {
    if (cf("groom", 1) == 2) { g_px = fminf(THV * 2 * FOCUS / FH, .0009f); groom2_all(); } else groom_all(THV * 2 * FOCUS / FH); bvh_build(&BH, nSG, 1, seg_bb, seg_pack); if (cfg_at("dump_strands", 0)) groom_dump(cs("dump_strands", "strands.bin"));
}
static uint8_t *finish(const V *O, int seed, int x0, int y0, int x1, int y1) {   // linear light -> the 8-bit picture a camera would hand over. caller frees
    int N = W_ * H_; V *P0 = xmalloc(N * sizeof(V)), *P1 = xmalloc(N * sizeof(V));
    float expo = cf("exposure", 1), veil = cf("veil", .025f), grain = cf("grain", .011f), vig = cf("vignette", .16f); memcpy(P0, O, N * sizeof(V)); if (veil > 0) { for (int i = 0; i < N; i++) { float m = maxc(P0[i]); if (m > 6) P0[i] = mul(P0[i], 6 / m); } blur(P0, W_, H_, FH * .012f); }
    uint8_t *rgb = xmalloc((size_t)N * 3); memset(rgb, 0, (size_t)N * 3); V *F = calloc(N, sizeof(V)); if (!F) return 0;
    #pragma omp parallel for
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
        int i = y * W_ + x; V c = lerp3(O[i], P0[i], veil); float sx = (2 * (OX + x + .5f) / FW - 1) * FW / FH, sy = 1 - 2 * (OY + y + .5f) / FH; c = mul(c, expo * (1 - vig * sq(smooth(.2f, 1.5f, sqrtf(sx * sx + sy * sy))))); F[i] = film(c); }
    float usm = cf("sharpen", 0); if (usm > 0) { memcpy(P1, F, N * sizeof(V)); blur(P1, W_, H_, cf("sharpen_px", .9f)); for (int i = 0; i < N; i++) F[i] = add(F[i], mul(sub(F[i], P1[i]), usm)); }   // the camera's own output sharpening
    #pragma omp parallel for
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
        int i = y * W_ + x; V c = F[i];
        float l = lum(c), g = grain * (.35f + 1.3f * sqrtf(sat(l)) * (1 - .6f * sat(l))); Rng r = rng_make((y + OY) * FW + x + OX, 777 + seed); float n0 = rgauss(&r), *o = &c.x; for (int j = 0; j < 3; j++) rgb[(size_t)i * 3 + j] = (uint8_t)clampf((o[j] + g * (.8f * n0 + .45f * rgauss(&r))) * 255 + rnd(&r), 0, 255);
    }
    free(P0); free(P1); free(F); return rgb;
}
static int shoot(const char *out, double t0, double t1, double t2) {   // trace, denoise and develop one picture of the scene as it stands
    int N = W_ * H_, x0 = 0, y0 = 0, x1 = W_, y1 = H_; Cfg *cr = cfg_at("crop", 0); if (cr) { x0 = cr->v[0] * W_; y0 = cr->v[1] * H_; x1 = cr->v[2] * W_; y1 = cr->v[3] * H_; ROW0 = y0 - 16 < 0 ? 0 : y0 - 16; ROW1 = y1 + 16; COL0 = x0 - 16 < 0 ? 0 : x0 - 16; COL1 = x1 + 16; }
    V *A = calloc(N, sizeof(V)), *C = calloc(N, sizeof(V)); float *Q = calloc(N, 4), *aov = calloc(N, 8 * 4); int split = cf("demodulate", 0) > 0; V *DA = split ? calloc(N, sizeof(V)) : 0, *DC = split ? calloc(N, sizeof(V)) : 0, *AL = split ? calloc(N, sizeof(V)) : 0; float *QD = split ? calloc(N, 4) : 0, *QS = split ? calloc(N, 4) : 0; if (split && (!DA || !DC || !AL || !QD || !QS)) { fprintf(stderr, "out of memory\n"); return 3; } int *cnt = calloc(N, 4); uint8_t *act = malloc(N), *eye = calloc(N, 1); Lay *lay = calloc(N, sizeof(Lay)); V *BK = calloc(N, sizeof(V)); float *BH = calloc(N, 4); if (!eye || !lay || !BK || !BH) return 3; memset(act, 1, N); if (!A || !C || !Q || !cnt || !act || !aov) { fprintf(stderr, "out of memory\n"); return 3; }
    int spp = cf("spp", 64), base = cf("spp_base", 16), step = cf("spp_step", 8), seed = cf("seed", 1) + SEED_ADD; float target = cf("noise", .012f), deadline = cf("deadline", 1e9f); long long total = 0; int done = 0, pass = 0; if (base > spp) base = spp;
    int extra = cf("hair_spp", 0), more = 0;
    while (done < spp || (extra > 0 && !more)) {
        int k = done ? step : base < step ? base : step; if (done + k > spp) k = spp - done; long long tot = 0;
        if (done >= spp) {   // then a second, equally fixed helping where a pixel met a strand or an eye: finer than a pixel, so the noisiest, and no clock decides
            more = 1; k = extra; for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) { int n = 0; for (int j = -1; j <= 1; j++) for (int l = -1; l <= 1; l++) { int yy = y + j, xx = x + l; if (yy >= y0 && yy < y1 && xx >= x0 && xx < x1) n |= lay[yy * W_ + xx].n > 0 || eye[yy * W_ + xx]; } act[y * W_ + x] = n; }
        }
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : tot) collapse(2)
        for (int ty = y0 / 16; ty < (y1 + 15) / 16; ty++) for (int tx = x0 / 16; tx < (x1 + 15) / 16; tx++) {
            if (done && omp_get_wtime() - t0 > deadline) continue;   // sample counts are per pixel, so stopping mid-pass is unbiased
            for (int y = ty * 16 < y0 ? y0 : ty * 16; y < y1 && y < ty * 16 + 16; y++) for (int x = tx * 16 < x0 ? x0 : tx * 16; x < x1 && x < tx * 16 + 16; x++) {
                int i = y * W_ + x; if (!act[i]) continue; int m = k * act[i]; if (act[i] == 255) continue;
                for (int s = 0; s < m; s++) { Rng r = rng_make((y + OY) * FW + x + OX + seed * 7919, cnt[i]); Aov a = {{0}, {0}, 0, -1}; V L = pixel_sample(x, y, &r, &a); V *buf = cnt[i] & 1 ? C : A; if (split) { int hair = a.set == S_HAIR; V s_ = hair ? L : a.sp.x + a.sp.y + a.sp.z < 1e8f ? a.sp : v3(0, 0, 0), d_ = sub(L, s_), *db = cnt[i] & 1 ? DC : DA; d_ = v3(fmaxf(0, d_.x), fmaxf(0, d_.y), fmaxf(0, d_.z)); if (hair) d_ = v3(0, 0, 0); if (a.set == S_NONE) { BK[i] = add(BK[i], L); BH[i]++; s_ = d_ = v3(0, 0, 0); } db[i] = add(db[i], d_); buf[i] = add(buf[i], s_); QD[i] += sq(lum(d_)); QS[i] += sq(lum(s_)); AL[i] = add(AL[i], hair || a.set == S_NONE ? v3(0, 0, 0) : a.alb); } else buf[i] = add(buf[i], L); Q[i] += sq(lum(L)); cnt[i]++; if (a.set == S_EYE) eye[i] = 1; if (a.set == S_HAIR) { lay[i].t = add(lay[i].t, a.n); lay[i].n += a.brow ? BROW_SHARE : 1; } float *g = aov + (size_t)i * 8; g[0] += a.alb.x; g[1] += a.alb.y; g[2] += a.alb.z; g[3] += a.n.x; g[4] += a.n.y; g[5] += a.n.z; g[6] += a.z; g[7] += a.set == S_HAIR ? 1 : a.set == S_EYE ? .7f : 0; tot++; }
            }
        }
        total += tot; done += k; pass++; if (more) break; if (omp_get_wtime() - t0 > deadline) break; if (done < base) continue;
        #pragma omp parallel for
        for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {   // sample where the eye would still see noise
            float e = 0; int empty = 1; for (int j = -1; j <= 1; j++) for (int l = -1; l <= 1; l++) { int yy = y + j, xx = x + l; if (yy < y0 || yy >= y1 || xx < x0 || xx >= x1) continue; int q = yy * W_ + xx; float n = cnt[q], m = (lum(add(A[q], C[q])) + (split ? lum(add(DA[q], DC[q])) + lum(BK[q]) : 0)) / n, v = fmaxf(0, Q[q] / n - m * m) / n; e = fmaxf(e, sqrtf(v) / (m + .06f) * .32f * (j || l ? .75f : 1)); if (aov[(size_t)q * 8 + 6] > 0) empty = 0; }
            int i = y * W_ + x; act[i] = act[i] == 0 ? 0 : empty ? 0 : e < target * .5f && cnt[i] >= base * 2 ? 255 : e < target ? 1 : e < 2 * target ? 2 : e < 4 * target ? 3 : 5;
        }
    }
    double t3 = omp_get_wtime(); V *P0 = xmalloc(N * sizeof(V)), *P1 = xmalloc(N * sizeof(V)); float *var = xmalloc(N * 4);
    for (int i = 0; i < N; i++) { float n = cnt[i], na = (cnt[i] + 1) / 2, nb = cnt[i] / 2; V a = mul(A[i], 1 / fmaxf(1, na)), b = nb ? mul(C[i], 1 / nb) : a; float m = lum(mul(add(A[i], C[i]), 1 / fmaxf(1, n))); var[i] = 2 * fmaxf(0, (split ? QS : Q)[i] / fmaxf(1, n) - m * m) / fmaxf(1, n); P0[i] = a; P1[i] = b; }
    float dsp = cf("despeckle", 0); int glints = dsp > 0 ? despeckle(P0, P1, var, eye, dsp) : 0;
    V *RAW = CLIP_ON && split && cf("clip_aov", 0) > 0 ? xmalloc(N * sizeof(V)) : 0;   // the light before any filter, for a denoiser outside
    if (RAW) for (int i = 0; i < N; i++) RAW[i] = add(mul(add(P0[i], P1[i]), .5f), mul(add(DA[i], DC[i]), 1 / fmaxf(1, cnt[i])));
    if (split) denoise_diffuse(DA, DC, AL, QD, cnt, N);
    { float *s = xmalloc(N * 4); for (int y = 0; y < H_; y++) for (int x = 0; x < W_; x++) { float a = 0, w = 0; for (int j = -1; j <= 1; j++) for (int l = -1; l <= 1; l++) { int yy = y + j, xx = x + l; if (yy < 0 || xx < 0 || yy >= H_ || xx >= W_) continue; float q = (j ? 1 : 2) * (l ? 1 : 2); a += var[yy * W_ + xx] * q; w += q; } s[y * W_ + x] = a / w; } memcpy(var, s, N * 4); free(s); }
    V *O = A; float mix = cf("denoise", .85f);
    if (mix > 0) { nlm(P0, P1, var, A, W_, H_, cf("nlm_r", 5), cf("nlm_k", .55f)); nlm(P1, P0, var, C, W_, H_, cf("nlm_r", 5), cf("nlm_k", .55f)); float hm = cf("denoise_hair", .62f); for (int i = 0; i < N; i++) { float hf = sat(aov[(size_t)i * 8 + 7] / fmaxf(1, cnt[i]) * 1.6f); O[i] = lerp3(mul(add(P0[i], P1[i]), .5f), mul(add(A[i], C[i]), .5f), lerp(mix, hm, hf)); } }   // strands keep their grain
    else for (int i = 0; i < N; i++) O[i] = mul(add(P0[i], P1[i]), .5f);
    float cpx = cf("comb_px", 0); if (split && cpx > 0) comb(O, lay, cnt, cpx, cf("comb", .9f));
    if (split) soft_backdrop(BK, BH, cnt, cf("backdrop_px", 0));
    float hue = cf("hue_px", 0); if (split && hue > 0) { for (int i = 0; i < N; i++) var[i] = eye[i] ? 0 : 1; calm_colour(O, var, hue); }
    if (RAW) { for (int i = 0; i < N; i++) RAW[i] = add(RAW[i], BK[i]); dump(out, "raw", RAW, N * sizeof(V)); free(RAW); }
    if (split) for (int i = 0; i < N; i++) O[i] = add(O[i], add(DA[i], BK[i]));   // the backdrop joins last, so it cannot bleed into an outline
    for (int i = 0; i < N; i++) { float k = 1.f / (cnt[i] ? cnt[i] : 1); for (int j = 0; j < 8; j++) aov[(size_t)i * 8 + j] *= k; if (CLIP_ON) aov[(size_t)i * 8 + 7] = lay[i].n * k; } dump(out, "hdr", O, N * sizeof(V)); if (!CLIP_ON || cf("clip_aov", 0) > 0) dump(out, "aov", aov, (size_t)N * 32);
    uint8_t *rgb = CLIP_ON ? 0 : finish(O, seed, x0, y0, x1, y1);
    if (rgb) dump(out, "rgb", rgb, (size_t)N * 3); double t4 = omp_get_wtime();
    printf("{\"load_s\":%.2f,\"groom_bvh_s\":%.2f,\"trace_s\":%.2f,\"post_s\":%.2f,\"total_s\":%.2f,\"samples\":%lld,\"mean_spp\":%.1f,\"passes\":%d,\"rounds_spp\":%d,\"triangles\":%d,\"strands\":%d,\"segments\":%zu,\"threads\":%d,\"width\":%d,\"height\":%d", t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, total, (double)total / ((double)(x1 - x0) * (y1 - y0)), pass, done, nT, nST, (size_t)nSG, omp_get_max_threads(), W_, H_);
    printf(",\"glints_held\":%d", glints); groom_stats(); printf("}\n"); fflush(stdout);
    free(A); free(C); free(Q); free(aov); free(DA); free(DC); free(AL); free(QD); free(QS); free(cnt); free(act); free(eye); free(lay); free(BK); free(BH); free(P0); free(P1); free(var); free(rgb); return 0;
}
#include "clip.h"
int main(int argc, char **argv) {
    for (int i = 0; i < 256; i++) { float c = i / 255.f; LIN[i] = c <= .04045f ? c / 12.92f : powf((c + .055f) / 1.055f, 2.4f); }
    if (argc > 2 && !strcmp(argv[1], "--selftest")) { if (argc > 3) cfg_load(argv[3]); return selftest(argv[2]); }
    if (argc > 3 && !strcmp(argv[1], "--bake")) return bake(argv[2], argv[3]);
    if (argc < 3) { fprintf(stderr, "usage: rattle_pt scene.cfg out_prefix\n"); return 2; }
    if (argc > 3 && !strcmp(argv[1], "--basis")) return basis_make(argv[2], argv[3]);
    if (argc > 3 && !strcmp(argv[1], "--clip")) return clip_run(argv[2], argv[3]);
    if (argc > 3 && !strcmp(argv[1], "--develop")) return clip_develop(argv[2], argv[3]);
    double t0 = omp_get_wtime(); int bad = setup(argv[1]); if (bad) return bad; double t1 = omp_get_wtime(); grow(); return shoot(argv[2], t0, t1, omp_get_wtime());
}
