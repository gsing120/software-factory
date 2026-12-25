// Skin as tissue, in millimetres: a net of furrows by face region, openings, blood, pigment, oil. MIT, clean-room.
//   Why a second skin (config `skin_model 2`): in the first one relief reached only the thin mirror-like layer. Light
//   that had wandered through the skin left it through the smooth mesh normal, and the rest met a filter that cannot
//   tell a pore from noise. Here relief shading is a ratio, light on the bumped skin / light on the smooth skin. It has
//   no noise and rides with the albedo, which the filter never sees (denoise_diffuse divides it out and puts it back).
//   What it aims at was measured on photographs with human_skin.texture(): furrows, not dots; hollows redder, not
//   greyer; crisp forehead, quiet cheek (docs/HUMAN-SKIN.md).
#pragma once
#include "env.h"
typedef struct { float nose, cheek, chin, fore, eye, mouth, lip, inner; } Zone;
typedef struct { float pit, rim, line; } Pore;             // darkness of the opening, the ring of skin around it, depth in the furrow net (mean 0)
typedef struct { V tint, n; float rough, spec, far, pit, line; } Tissue;   // far: how much deeper than average light wanders here
static int SK2; static float P_DEPTH, P_SIZE, P_LINE, P_PEEL, P_SHADE, P_CAVITY, P_MOTTLE, P_FRECKLE, P_OIL, P_FAR, P_PLUG, P_LIP, P_BLUSH; static V P_TONE;
static struct { V c; float r, red, dark, rise; } BLEM[32]; static int nBLEM;
// Round 4, all off by default. WR: how hard each fold is pulled in this picture (clip.h reads it behind the channel weights):
// forehead, between the brows, crow's foot left and right, nasolabial left and right, chin, under the eye.
static float WR[8], LINES4, PX_MM, MESO4, OIL_T, PEACH, EAR_WARM, LID_FOLD, NECK4, DEFORM, FAT_MAP;   // DEFORM: gain for deformation-driven colour/spec (combined facial+portrait loop)
// Round 7 (Gemini Helium+Neon High, audited): all default 0, portrait/clip opt-in only.
static float SKIN_FIX, EAR_FIX, SKIN_AA, FORE_TEX, NECK_CLEAN, DEFORM_SHEAR, BLOOD_LAG, TAU_BLANCH, TAU_FLUSH, CLIP_DT, FORE_FINE, CHEEK_DEWAX, FORE_RELIEF;
static float *VSH = 0, *VBL = 0; static int N_VEXT = 0;   // per-vertex shear / lagged blood (clip.h fills, tissue_ex reads)
static void vext_ensure(int n) { if (n <= N_VEXT) return; free(VSH); free(VBL); VSH = calloc((size_t)n, sizeof(float)); VBL = calloc((size_t)n, sizeof(float)); if (!VSH || !VBL) exit(3); N_VEXT = n; }
static void vext_free(void) { free(VSH); free(VBL); VSH = 0; VBL = 0; N_VEXT = 0; }
static void skin4_load(void) { LINES4 = cf("lines4", 0); PX_MM = cf("px_mm", 0); MESO4 = cf("meso4", 0); OIL_T = cf("oil_t", 0); PEACH = cf("peach", 0); EAR_WARM = cf("ear_warm", 0); LID_FOLD = cf("lid_fold", 0); NECK4 = cf("neck4", 0); DEFORM = cf("deform_color", 0); FAT_MAP = cf("fat_map", 0);
    SKIN_FIX = cf("skin_fix", 0); EAR_FIX = cf("ear_fix", 0); SKIN_AA = cf("skin_aa", 0); FORE_TEX = cf("fore_tex", 0); NECK_CLEAN = cf("neck_clean", 0); FORE_FINE = cf("fore_fine", 0); CHEEK_DEWAX = cf("cheek_dewax", 0); FORE_RELIEF = cf("fore_relief", 0); EAR_DEPTH = cf("ear_depth", 0);
    DEFORM_SHEAR = cf("deform_shear", 0); BLOOD_LAG = cf("blood_lag", 0); TAU_BLANCH = cf("blood_tau_blanch", .25f); TAU_FLUSH = cf("blood_tau_flush", 1.40f); CLIP_DT = cf("clip_dt", 1.f / 24.f);
    for (int i = 0; i < 8; i++) { char k[16]; snprintf(k, sizeof k, "pull%d", i); WR[i] = cf(k, 0); } }
static inline float held(float mm) { return PX_MM > 0 ? smooth(.9f, 2.4f, mm / PX_MM) : 1; }   // how much of a pattern of this size a pixel can show. finer ones do not add texture, only sand that changes with every picture
static void skin2_load(void) {
    skin4_load();
    SK2 = cf("skin_model", 1) >= 2; P_DEPTH = cf("pore_depth", 1); P_SIZE = cf("pore_size", 1); P_LINE = cf("furrow", 1); P_PEEL = cf("peel", 1); P_SHADE = cf("relief_shade", 1); P_CAVITY = cf("cavity", 1); P_MOTTLE = cf("mottle", 1); P_BLUSH = cf("blush", 1); P_TONE = cv("skin_tone", v3(1.22f, .88f, .74f));
    P_FRECKLE = cf("freckle", 1); P_OIL = cf("oil_map", 1); P_FAR = cf("sss_map", 1); P_PLUG = cf("plug", 1); P_LIP = cf("lip_fold_um", 110) * 1e-6f;
    for (Cfg *g; nBLEM < 32 && (g = cfg_at("blemish", nBLEM)); nBLEM++) { BLEM[nBLEM].c = v3(g->v[0], g->v[1], g->v[2]); BLEM[nBLEM].r = g->v[3] * .001f; BLEM[nBLEM].red = g->v[4]; BLEM[nBLEM].dark = g->v[5]; BLEM[nBLEM].rise = g->v[6] * 1e-6f; }
}
// --- noise that prints no grid: gradients instead of values, on a lattice turned away from the picture's axes
static inline V turn(V p) { return v3(.74808f * p.x + .6148f * p.y + .2498f * p.z, -.25659f * p.x + .61513f * p.y - .7455f * p.z, -.61199f * p.x + .4936f * p.y + .61792f * p.z); }
static inline uint32_t mix3(uint32_t x, uint32_t y, uint32_t z) { uint32_t h = x * 73856093u ^ y * 19349663u ^ z * 83492791u; h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; return h ^ h >> 16; }
static float gnoise(V p) {   // Perlin 2002 in spirit; mean 0, rms about .33
    p = turn(p); float X = floorf(p.x), Y = floorf(p.y), Z = floorf(p.z), fx = p.x - X, fy = p.y - Y, fz = p.z - Z, r = 0; int x = X, y = Y, z = Z;
    float ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10), uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    #pragma omp simd reduction(+ : r)
    for (int i = 0; i < 8; i++) {
        int a = i & 1, b = i >> 1 & 1, c = i >> 2; uint32_t h = mix3(x + a, y + b, z + c); const float k = 2 / 1023.f;
        r += (((h & 1023) * k - 1) * (fx - a) + ((h >> 10 & 1023) * k - 1) * (fy - b) + ((h >> 20 & 1023) * k - 1) * (fz - c)) * (a ? ux : 1 - ux) * (b ? uy : 1 - uy) * (c ? uz : 1 - uz);
    }
    return 1.6f * r;
}
static V gnoise3(V p) {   // three independent gnoise values for the price of about one and a half
    p = turn(p); float X = floorf(p.x), Y = floorf(p.y), Z = floorf(p.z), fx = p.x - X, fy = p.y - Y, fz = p.z - Z, r = 0, s = 0, t = 0; int x = X, y = Y, z = Z;
    float ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz);
    #pragma omp simd reduction(+ : r, s, t)
    for (int i = 0; i < 8; i++) {
        int a = i & 1, b = i >> 1 & 1, c = i >> 2; uint32_t h = mix3(x + a, y + b, z + c); const float k = 2 / 1023.f; float g = (h & 1023) * k - 1, u = (h >> 10 & 1023) * k - 1, v = (h >> 20 & 1023) * k - 1, l = fx - a, m = fy - b, n = fz - c, w = (a ? ux : 1 - ux) * (b ? uy : 1 - uy) * (c ? uz : 1 - uz);
        r += w * (g * l + u * m + v * n); s += w * (u * l - v * m + g * n); t += w * (v * l + g * m - u * n);
    }
    return v3(1.6f * r, 1.6f * s, 1.6f * t);
}
static float gfbm(V p, int o) { float a = .62f, r = 0; while (o--) { r += a * gnoise(p); p = add(mul(p, 2.07f), v3(17.1f, 9.2f, 3.7f)); a *= .55f; } return r; }
typedef struct { float f1, edge, node, id; } Net;   // distance to the middle of a cell, to its nearest boundary, to its nearest corner; which cell
static Net net_at(V p) {
    p = turn(p); float X = floorf(p.x), Y = floorf(p.y), Z = floorf(p.z), fx = p.x - X, fy = p.y - Y, fz = p.z - Z, d[27]; uint32_t w[27]; int x = X, y = Y, z = Z;
    #pragma omp simd
    for (int i = 0; i < 27; i++) {
        int a = i % 3 - 1, b = i / 3 % 3 - 1, c = i / 9 - 1; uint32_t h = mix3(x + a, y + b, z + c); const float k = 1 / 1023.f; w[i] = h;
        float u = a + (h & 1023) * k - fx, v = b + (h >> 10 & 1023) * k - fy, t = c + (h >> 20 & 1023) * k - fz; d[i] = u * u + v * v + t * t;
    }
    float f1 = 9, f2 = 9, f3 = 9; int at = 0; for (int i = 0; i < 27; i++) if (d[i] < f3) { if (d[i] < f1) { f3 = f2; f2 = f1; f1 = d[i]; at = i; } else if (d[i] < f2) { f3 = f2; f2 = d[i]; } else f3 = d[i]; }
    f1 = sqrtf(f1); return (Net){f1, sqrtf(f2) - f1, sqrtf(f3) - f1, (w[at] * 2654435761u >> 8) * 0x1p-24f};
}
static inline V stretch(V p, V d, float k) { return mad(p, d, dot(p, d) * (1 / k - 1)); }   // features become k times longer along d
static inline float egg(V p, float x, float y, float z, float a, float b, float c) { return expf(-sq((p.x - x) / a) - sq((p.y - y) / b) - sq((p.z - z) / c)); }
static Zone zone_at(V p, float lip) {   // canonical head, metres
    V q = v3(fabsf(p.x), p.y, p.z); Zone z; z.lip = lip;
    z.nose = fmaxf(egg(q, 0, -.170f, 1.585f, .018f, .034f, .016f), .5f * egg(q, 0, -.160f, 1.606f, .011f, .03f, .015f));
    z.cheek = egg(q, .034f, -.140f, 1.585f, .029f, .05f, .027f);   /* round4: cheek zone starved */ z.chin = egg(q, 0, -.152f, 1.519f, .024f, .04f, .015f); z.inner = egg(q, .0245f, -.148f, 1.587f, .010f, .04f, .013f);
    z.fore = smooth(1.640f, 1.653f, p.z) * smooth(.066f, .042f, q.x); z.eye = egg(q, .031f, -.146f, 1.612f, .022f, .03f, .0115f); z.mouth = egg(q, 0, -.160f, 1.557f, .036f, .03f, .018f); return z;
}
// Regional adiposity 0 (skin tight over bone/cartilage) .. 1 (fat pad under skin).
// Gurvir Dec 23: face too bland, no colour change by fat percent in area.
// Fat: paler yellow-pink, blood hidden, softer/wider SSS, larger pores, duller spec.
// Thin: redder, translucent, micro-vessels show, tighter specular.
static float fat_at(V p, const Zone *z) {
    V q = v3(fabsf(p.x), p.y, p.z);
    float pad = fmaxf(z->cheek, .85f * egg(q, .046f, -.118f, 1.545f, .020f, .035f, .022f));   // cheek + jowl
    pad = fmaxf(pad, .9f * egg(q, 0, -.120f, 1.505f, .030f, .040f, .016f));                    // submental
    pad = fmaxf(pad, .55f * z->mouth);
    float thin = fmaxf(z->fore, fmaxf(z->nose, fmaxf(z->chin, z->eye)));
    thin = fmaxf(thin, egg(q, .052f, -.132f, 1.602f, .014f, .030f, .014f));                    // cheekbone
    thin = fmaxf(thin, smooth(.068f, .078f, q.x) * smooth(1.560f, 1.585f, p.z));               // ear
    return clampf(.18f + .85f * pad - .75f * thin, 0.f, 1.f);
}
// One region's net of furrows. Bent, and deeper here than there, so that no two cells look alike; where three furrows meet
// a follicle may open. The colour of a hollow sits in the narrow valley only: painting whole cells turns skin into scales.
static float weave_ex(Pore *o, V p, V along, float k, float cell_mm, float deep_um, float open, float w, float vw, float fg, float fw) {
    if (w < .02f) return 0; V q = mul(stretch(p, along, k), 1000 / cell_mm), b = gnoise3(mul(q, .55f)); q = mad(q, b, .55f); Net c = net_at(q), f = net_at(add(mul(q, 1.9f), v3(3.1f, 7.7f, 5.3f)));
    float here = clampf(.85f + .8f * gnoise(add(mul(q, .30f), v3(9, 4, 1))), .30f, 1.4f), there = clampf(.60f + 1.0f * b.x, .12f, 1.3f), valley = here * expf(-sq(c.edge / vw)) * held(cell_mm), fine = there * expf(-sq(f.edge / fw)) * held(cell_mm / 1.9f), corner = here * expf(-sq(c.node / .19f)) * smooth(.45f, .95f, c.id);
    o->line += w * (.8f * valley + fg * fine - .26f); o->pit = fmaxf(o->pit, w * open * corner);
    return w * deep_um * 1e-6f * (.35f * smooth(0, .6f, c.edge) - valley - 1.2f * fg * fine - 1.6f * open * corner + .30f * (c.id - .5f) * smooth(.05f, .4f, c.edge));
}
static float weave(Pore *o, V p, V along, float k, float cell_mm, float deep_um, float open, float w) { return weave_ex(o, p, along, k, cell_mm, deep_um, open, w, .17f, .35f, .20f); }
// Openings that stand alone: cell and radius in mm, depth in um. The skin cuts the field at random heights, so sizes vary by themselves.
static float pores_ex(Pore *o, V q, float cell_mm, float r_mm, float deep_um, float dark, float w, int soft_edge) {
    if (w < .02f) return 0; w = sat(w) * held(cell_mm * 1.3f); Net c = net_at(mul(q, 1000 / cell_mm)); float t = c.f1 * cell_mm / (r_mm * P_SIZE * (.62f + .76f * c.id) * (.75f + .25f * w)); if (t > 2.8f) return 0;
    float open = w * smooth(-.15f, .55f, h3((int)(c.id * 9973), 11, 5)), pit = soft_edge ? expf(-t * t) : expf(-t * t * t), rim = .15f * expf(-sq((t - 1.6f) / .42f));
    o->pit = fmaxf(o->pit, dark * open * pit); o->rim = fmaxf(o->rim, open * rim * 6); return open * deep_um * 1e-6f * P_DEPTH * (rim - pit);
}
static float pores(Pore *o, V q, float cell_mm, float r_mm, float deep_um, float dark, float w) { return pores_ex(o, q, cell_mm, r_mm, deep_um, dark, w, 0); }
// Folds that belong to a movement: shallow at rest, deep while the muscle under them pulls. Metres; the hollow also reddens and darkens a little.
static float lines4(V p, Pore *o) {
    float x = fabsf(p.x), h = 0, dark = 0, w = .0009f * vnoise(mul(p, 170)); int side = p.x > 0 ? 0 : 1;
    if (LINES4 > 0 && p.y < -.03f) {
        if (p.z > 1.645f && p.z < 1.700f && x < .052f) for (int i = 0; i < 4; i++) {   // forehead: four broken furrows, no two alike
            float z = 1.6545f + .0083f * i + .0020f * vnoise(v3(p.x * 48, i * 5.f, 2)) + .0012f * sinf(p.x * 60 + 2.1f * i) - .10f * sq(p.x / .05f) * .05f, there = smooth(-.35f, .35f, vnoise(v3(p.x * 62 + 3 * i, i * 9.f, 4))) * smooth(.052f, .030f, x);
            float a = there * (.16f + 1.0f * WR[0]) * (i == 1 ? 1 : i == 3 ? .5f : .75f), g = groove(p.z - z, .00115f); h += 115e-6f * a * g; dark -= .50f * a * g; }
        if (p.z > 1.630f && p.z < 1.660f && x < .016f) { float t = smooth(1.630f, 1.637f, p.z) * smooth(1.660f, 1.648f, p.z), a = t * (.15f + 1.1f * WR[1]) * (side ? .7f : 1), g = groove(x - (side ? .0050f : .0064f) + w, .0012f); h += 130e-6f * a * g; dark -= .5f * a * g; }
        if (x > .043f && x < .068f && p.z > 1.596f && p.z < 1.640f) {   // crow's foot: rays out of the corner of the eye
            float u = x - .0425f, v = p.z - 1.6175f, r = sqrtf(u * u + v * v), th = atan2f(v, u) + w * 60; static const float at[4] = {-.62f, -.20f, .20f, .60f};
            for (int i = 0; i < 4; i++) { float a = smooth(.0035f, .0070f, r) * smooth(.0200f, .0110f, r) * (.10f + 1.0f * WR[2 + side]) * (.6f + .4f * h3(i, side, 3)), g = groove(r * (th - at[i]), .0008f); h += 95e-6f * a * g; dark -= .42f * a * g; } }
        if (p.z < 1.592f && p.z > 1.538f && x > .012f && x < .046f) {   // nasolabial: a wide soft fold, never a cut
            float t = (1.5860f - p.z) / .034f, a = smooth(-.02f, .25f, t) * smooth(1.25f, .60f, t) * (.18f + .95f * WR[4 + side]), g = groove(x - (.0186f + .0128f * t + .0030f * t * t) + w, .0027f); h += 230e-6f * a * g; dark -= .30f * a * g; }
        if (p.z < 1.552f && p.z > 1.520f && x > .014f && x < .042f) {   // marionette: mouth corner down toward jaw
            float t = (1.550f - p.z) / .026f, a = smooth(-.02f, .3f, t) * smooth(1.2f, .65f, t) * (.14f + .8f * WR[4 + side]), g = groove(x - (.024f + .006f * t) + w, .0022f); h += 170e-6f * a * g; dark -= .26f * a * g; }
        float chin = egg(v3(x, p.y, p.z), 0, -.152f, 1.519f, .017f, .04f, .011f); if (chin > .05f) h += chin * (6e-6f + 85e-6f * WR[6]) * gnoise(mul(p, 1 / .0034f));   // the pebbled chin of a mouth that is being shut
        if (p.z < 1.541f && p.z > 1.525f && x < .020f) { float g = groove(p.z - 1.5330f + .8f * x * x / .02f + w, .0022f), a = smooth(.020f, .008f, x) * (.3f + .8f * WR[6]); h += 150e-6f * a * g; dark -= .2f * a * g; }
        if (x > .014f && x < .046f && p.z > 1.598f && p.z < 1.614f) for (int i = 0; i < 2; i++) { float t = (x - .015f) / .029f, a = smooth(0, .25f, t) * smooth(1.05f, .7f, t) * (.22f + 1.0f * WR[7]), g = groove(p.z - (1.6106f - .0025f * i - (.0050f + .001f * i) * sinf(PI * sat(t))) + .5f * w, .00085f); h += 80e-6f * a * g; dark -= .35f * a * g; }
    }
    if (LID_FOLD > 0 && x > .013f && x < .048f && p.z > 1.616f && p.z < 1.633f && p.y < -.11f) {   // the upper lid folds a few millimetres over its rim
        float t = (x - .0140f) / .0325f, a = LID_FOLD * smooth(-.02f, .18f, t) * smooth(1.05f, .82f, t), g = groove(p.z - (1.6182f + (side ? .0088f : .0095f) * powf(sinf(PI * clampf(t, 0.f, 1.f)), .75f)) + .4f * w, .00095f); h += 190e-6f * a * g; dark -= .7f * a * g; }
    if (NECK4 > 0 && p.z < 1.512f) {   // rings of the neck, and coarser, looser skin than the face has
        float a = NECK4 * smooth(1.512f, 1.500f, p.z); for (int i = 0; i < 3; i++) { float z = 1.4905f - .0145f * i + .0030f * vnoise(v3(p.x * 22, i * 4.f, 7)) + .06f * x * (i - .5f), k = a * (.45f + .55f * smooth(-.3f, .4f, vnoise(v3(p.x * 40, p.y * 40, i * 6.f)))), g = groove(p.z - z, .0013f); h += 120e-6f * k * g; dark -= lerp(.40f, .18f, sat(NECK_CLEAN)) * k * g; }
        h += a * 16e-6f * gfbm(stretch(mul(p, 1 / .0021f), v3(1, 0, 0), 1.8f), 2); }
    o->line += dark; return h;
}
static float relief(V p, const Zone *z, Pore *o) {   // metres above the smooth mesh
    *o = (Pore){0, 0, 0}; float side = p.x > 0 ? 1 : -1, skin = 1 - z->lip, h = creases(p) + ear_height(p) + lines4(p, o); const V fall = {side * .5f, 0, -.866f}, hor = {1, 0, 0}, up = {0, 0, 1};
    for (int i = 0; i < nMOLE; i++) if (MOLE[i].rise > 0) h += MOLE[i].rise * gauss3(p, MOLE[i].c, MOLE[i].r); for (int i = 0; i < nBLEM; i++) if (BLEM[i].rise != 0) h += BLEM[i].rise * gauss3(p, BLEM[i].c, BLEM[i].r);
    float sum = z->fore + z->eye + z->cheek + z->mouth + z->chin + z->nose, f = P_LINE * skin * (1 + .45f * gnoise(mul(p, 1 / .0075f))) / fmaxf(1, sum), rest = fmaxf(0, 1 - sum);   // some patches are finer than others
    float sf = clampf(SKIN_FIX, 0.f, 1.f), ft = sat(FORE_TEX);
    // Round 7: forehead energy out of sub-pixel corner pits into wider horizontal furrows (Helium cell/open + Neon k/deep); cheek coarser and quieter.
    h += weave_ex(o, p, hor, lerp(1.9f, 2.55f, ft), lerp(.78f, .92f, sf), lerp(66.f, 74.f, fmaxf(sf, ft)), lerp(.24f, .07f, sf), f * z->fore, lerp(.17f, .24f, sf), lerp(.35f, .12f, sf), lerp(.20f, .28f, sf))
       + weave(o, p, hor, 2.7f, .62f, 20, .10f, f * z->eye)
       + weave_ex(o, p, fall, 1.7f, lerp(.94f, 1.04f, ft), lerp(9.f, 14.f, ft), lerp(.24f, .12f, ft), f * z->cheek, lerp(.17f, .24f, sf), lerp(.35f, .15f, sf), lerp(.20f, .27f, sf))
       + weave(o, p, up, 1.6f, .85f, 11, .30f, f * z->mouth)
       + weave(o, p, hor, 1.0f, .98f, 18, .40f, f * z->chin) + weave(o, p, hor, 1.3f, .62f, 14, .0f, f * z->nose) + weave(o, p, hor, 1.7f, .80f, 13, .24f, f * rest);
    if (z->fore > .03f) { h -= P_LINE * z->fore * lerp(9e-6f, 14e-6f, ft) * expf(-sq(gnoise(mul(stretch(p, hor, 7), 1 / .0013f)) / .085f));
        if (ft > 0) h -= P_LINE * z->fore * ft * 12e-6f * held(1.6f) * expf(-sq(gnoise(mul(stretch(p, hor, 5.5f), 1 / .0021f)) / .14f)); }   // fine lines that cross several cells
    if (FORE_FINE > 0 && z->fore > .02f) {   // Carbon continuous micro-furrows 0.21-0.31mm: fine band without pit specks
        float fw = FORE_FINE * P_LINE * skin * z->fore * (.72f + .50f * gnoise(mul(p, 1 / .0055f)));
        float w1 = gnoise(mul(stretch(p, hor, 2.4f), 1 / .00031f)) * held(.31f), w2 = gnoise(mul(add(stretch(p, hor, 1.8f), v3(.013f, .007f, .019f)), 1 / .00021f)) * held(.21f);
        float w3 = gnoise(mul(stretch(p, v3(.7f, 0, .7f), 2.0f), 1 / .00027f)) * held(.27f);   // Carbon Low criss-cross Langer sulci
        float ridge = .50f * (1 - 2 * fabsf(w1)) + .25f * w2 + .25f * (1 - 2 * fabsf(w3)); h += fw * 15e-6f * ridge; o->line += fw * .16f * sat(-ridge); }
    h += pores(o, p, .60f, .150f, 80, 1, skin * 1.05f * z->nose);                                                     // nose: wide, crowded, often filled
    h += pores_ex(o, add(stretch(p, fall, 1.6f), v3(.31f, .17f, .07f)), .74f, lerp(.122f, .142f, sf), lerp(45.f, 30.f, sf), lerp(.32f, .22f, sf), skin * (.95f * z->inner + lerp(.45f, .32f, ft) * z->cheek + .35f * z->chin), sf > .5f);   // inner cheek: soft, pulled long by the way a face hangs
    if (FAT_MAP > 0) {   // region pores: forehead medium, cheek/chin larger over fat, none periorbital (eye zone excluded)
        float fat = fat_at(p, z);
        h += pores(o, add(p, v3(.13f, .29f, .41f)), .82f, .095f, 55, .55f, FAT_MAP * skin * z->fore);
        h += pores(o, add(stretch(p, fall, 1.4f), v3(.47f, .11f, .23f)), .92f, .135f, 60, .45f, FAT_MAP * skin * fat * z->cheek);
        h += pores(o, add(p, v3(.59f, .37f, .17f)), .78f, .110f, 65, .6f, FAT_MAP * skin * z->chin);
        h += pores(o, add(p, v3(.71f, .53f, .31f)), .70f, .085f, 40, .4f, FAT_MAP * skin * z->mouth * (1 - z->lip));
    }
    float micro_k = SKIN_AA > 0 ? held(.28f) * fmaxf(0.f, 1 - .75f * z->cheek - .50f * z->fore) : (sf > 0 ? lerp(1.f, .80f - .62f * sat(z->cheek), sf) * held(.68f) : held(.68f));   // 0.34mm peel noise is Nyquist grit, worst on cheek
    h += P_PEEL * skin * 1e-6f * (17 *   /* round4: peel crackle */ (.30f + .20f * rest + .45f * z->cheek + .5f * z->chin + .3f * z->nose) * gfbm(mul(p, 1 / .0026f), 2) + 2.2f * micro_k * gnoise(mul(p, 1 / .00034f)));
    float was = o->line; if (MESO4 > 0) { float m = MESO4 * f; h += weave_ex(o, p, hor, lerp(2.1f, 2.7f, ft), 1.45f, lerp(17.f, 30.f, fmaxf(sf, ft)), lerp(.30f, .10f, ft), m * (z->fore + .5f * z->eye), lerp(.17f, .22f, sf), .35f, .20f) + weave(o, p, fall, 1.7f, 1.55f, lerp(15.f, 10.f, ft), lerp(.55f, .25f, ft), m * (z->cheek + .8f * z->mouth)) + weave(o, p, hor, 1.1f, 1.30f, 20, .60f, m * (z->chin + z->nose)) + weave(o, p, hor, 1.8f, 1.70f, 15, .30f, m * rest); o->line = was + .15f * (o->line - was); }   // the net one size up: furrows a phone picture does resolve. relief carries it: coloured, such lines are broken veins
    if (z->lip > .01f) {   // vermilion: plump folds running from the mouth line outward, finer cracks between them
        float c = p.x + .0011f * vnoise(mul(p, 230)), a = 1 - fabsf(vnoise(v3(c * 780, p.z * 85, 3))), b = 1 - fabsf(vnoise(v3(c * 2050, p.z * 260, 9))); a *= a; h -= z->lip * P_LIP * (a * a * a + .42f * b * b * b); o->pit = fmaxf(o->pit, z->lip * .55f * a * a * a);
    }
    return h;
}
static V relief_normal(V p, V n, const Zone *z, Pore *o) {
    V t, b; onb(n, &t, &b); Pore x;
    float u, v;
    if (SKIN_AA > 0 && PX_MM > 0) {   // Neon: pixel-scaled central difference prefilters sub-pixel cliffs (5 taps)
        float e = fmaxf(.00004f, .00045f * PX_MM * SKIN_AA); relief(p, z, o);
        u = (relief(mad(p, t, e), z, &x) - relief(mad(p, t, -e), z, &x)) / (2 * e); v = (relief(mad(p, b, e), z, &x) - relief(mad(p, b, -e), z, &x)) / (2 * e);
    } else {
        const float e = SKIN_FIX > 0 ? lerp(.00004f, .000085f, clampf(SKIN_FIX, 0.f, 1.f)) : .00004f;
        float h0 = relief(p, z, o); u = (relief(mad(p, t, e), z, &x) - h0) / e; v = (relief(mad(p, b, e), z, &x) - h0) / e;
    }
    float k = 1 / sqrtf(1 + (u * u + v * v) / sq(.52f)), gu = u * k, gv = v * k;   // skin has no cliffs: a steep wall would flash white like a flake
    if (EAR_DEPTH > 0 && K_EAR > 0 && fabsf(p.x) > .058f && p.y > -.075f && p.y < -.018f && p.z > 1.548f && p.z < 1.645f) {
        const float ee = .00018f;   // Carbon macro-cartilage bypasses micro limiter; factor 1.0 not 2.2 (ear_height already in relief, avoid double-count)
        float e0 = ear_height(p), du = (ear_height(mad(p, t, ee)) - e0) / ee * EAR_DEPTH, dv = (ear_height(mad(p, b, ee)) - e0) / ee * EAR_DEPTH;
        float ek = 1 / sqrtf(1 + (du * du + dv * dv) / sq(1.65f)); gu += du * ek; gv += dv * ek;
    }
    return norm(sub(n, add(mul(t, gu), mul(b, gv))));
}
static float nostril(V p, V n) {   // 1 inside the nose, where the real passage goes on for centimetres and light does not come back
    V c = v3(p.x > 0 ? .0088f : -.0088f, -.1645f, 1.5805f), d = sub(c, p); float l = len(d); return smooth(-.10f, .35f, dot(d, n) / fmaxf(l, 1e-6f)) * smooth(.0125f, .0065f, l) * smooth(1.5738f, 1.5768f, p.z);   // the lip just below faces it too, and is lit
}
static Tissue tissue_ex(V p, V n, float lip, float scalp, int fine, float rough, float oil_zone, float blood, float stretch_log, float shear_val, float blood_lag, int has_lag) {   // stretch_log: log area ratio from the morph (clip.h); >0 stretched, <0 compressed   // blood: regional redness decided by the caller
    Zone z = zone_at(p, lip); Pore o = {0, 0, 0}; Tissue t = {{1, 1, 1}, n, rough, 1, 1, 0, 0}; float bare = (1 - scalp) * (1 - lip); if (fine) t.n = relief_normal(p, n, &z, &o); t.pit = o.pit; t.line = o.line;
    // haemoglobin and melanin are filters, so they multiply as exponentials (Beer-Lambert), each with its own colour
    float sf = clampf(SKIN_FIX, 0.f, 1.f), ef = clampf(EAR_FIX, 0.f, 1.f);
    float dst = DEFORM * clampf(stretch_log, -.55f, .55f) * bare, sh = DEFORM_SHEAR * clampf(shear_val, 0.f, .80f) * bare;
    blood += has_lag ? DEFORM * clampf(blood_lag, -.60f, .70f) * bare : -.85f * dst;   // stretched skin blanches, compressed/sheared flushes; lagged in clip
    float neck_m = lerp(1.f, .42f, sf * smooth(1.535f, 1.495f, p.z));   // neck blotch is low-frequency mottle, not anatomy
    float flush = .45f + .75f * z.cheek + .75f * z.nose + .45f * z.chin + .25f * z.fore, B = P_BLUSH * blood + P_MOTTLE * bare * flush * neck_m * (.62f * gfbm(mul(p, 95), 3) + .60f * gfbm(mul(p, 310), 3)), M = P_MOTTLE * bare * (neck_m * .70f * gfbm(add(mul(p, 60), v3(8, 2, 5)), 3) + .45f * (1 - .55f * sf * sat(z.cheek)) * gfbm(add(mul(p, 520), v3(3, 1, 4)), 2));   // Neon Medium cheek HF mottle grit
    B += .20f * fmaxf(sf, sat(FORE_TEX)) * z.fore * bare;   // forehead r_g toward photo band; bare masks lips
    if (CHEEK_DEWAX > 0) M += bare * CHEEK_DEWAX * z.cheek * (.12f + .24f * sat(-gnoise(mul(p, 145))));   // Carbon: pigment break in waxy cheek
    float fat = FAT_MAP > 0 ? fat_at(p, &z) : .5f;
    if (FAT_MAP > 0) B += FAT_MAP * bare * ((1 - fat) * .50f - fat * .38f);   // blood shows through thin skin, hides under fat
    if (fine) {
        float pit_c = o.pit, line_c = o.line;
        if (FORE_RELIEF > 0) {   // Helium Medium: decouple height from darkening, soft-clamp pit/line on forehead
            float pc = o.pit / (1 + fabsf(o.pit) / .55f), lc = o.line / (1 + fabsf(o.line) / .65f);
            pit_c = lerp(o.pit, pc, sat(FORE_RELIEF) * z.fore); line_c = lerp(o.line, lc, sat(FORE_RELIEF) * z.fore); }
        B += bare * (.36f * line_c + .22f * o.rim + .32f * pit_c); M += bare * (.24f * line_c + P_PLUG * pit_c * (.12f + .28f * z.nose));   // hollows are redder than the plateaus around them; plugs are tan
        float v = fabsf(gfbm(add(mul(p, 260), v3(.7f * gnoise(mul(p, 700)), 0, .7f * gnoise(mul(p, 640)))), 3)), where = sat(1.3f * egg(v3(fabsf(p.x), p.y, p.z), .0165f, -.150f, 1.578f, .008f, .02f, .010f) + .35f * z.cheek * smooth(.1f, .5f, gnoise(mul(p, 120)))); B += P_MOTTLE * (.9f * smooth(.030f, .0f, v) * where + 1.1f * egg(v3(fabsf(p.x), p.y, p.z), .0180f, -.148f, 1.5835f, .0055f, .02f, .0110f));   // tiny vessels beside the nostril, and the crease they redden
        for (int k = 0; k < 2; k++) {   // freckles: many small and pale, a few larger; edges wander
            float s = k ? .0058f : .0027f, w = k ? .05f : .07f; Net c = net_at(add(mul(p, 1 / s), mul(v3(gnoise(mul(p, 1900)), gnoise(mul(p, 1700)), gnoise(mul(p, 2100))), w))); float r = (k ? .00095f : .00042f) * (.6f + .9f * h3((int)(c.id * 8191), 3, 1)), sun = k ? .30f : .20f + .55f * z.cheek + .55f * z.nose + .25f * z.fore;
            if (c.id < sun) M += P_FRECKLE * bare * (k ? 1.0f : 1.35f) * (.35f + .65f * h3((int)(c.id * 8191), 7, 2)) * smooth(1.25f * r, .45f * r, c.f1 * s);
        }
    }
    for (int i = 0; i < nBLEM; i++) { float g = gauss3(p, BLEM[i].c, BLEM[i].r * 1.5f), halo = gauss3(p, BLEM[i].c, BLEM[i].r * 3.2f), w = 1 + .5f * gnoise(mul(p, 1300)); B += BLEM[i].red * (g * w + .45f * halo); M += BLEM[i].dark * g * w; }
    if (lip > .01f) B += lip * 1.1f + lip * P_MOTTLE * (.55f * fbm(v3(p.x * 420, p.y * 200, p.z * 90), 3) + .5f * vnoise(mul(p, 900)));
    t.tint = mul(v3(expf(-.040f * B - .075f * M), expf(-.215f * B - .150f * M), expf(-.180f * B - .245f * M)), 1 - .94f * nostril(p, n));
    if (FAT_MAP > 0) {   // fat paler yellow-pink; thin redder; periorbital blue-purple shadow
        V fc = v3(1 + .055f * fat - .030f * z.eye, 1 + .018f * fat - .045f * z.eye, 1 - .050f * fat + .025f * z.eye);
        t.tint = had(t.tint, lerp3(v3(1,1,1), fc, sat(FAT_MAP) * bare));
    }
    float ear_cav = 0, ear_mask = smooth(.064f, .074f, fabsf(p.x));
    float canal = ef * ear_mask * expf(-sq((p.y + .055f) / .0045f) - sq((p.z - 1.596f) / .0060f));
    float concha = ef * ear_mask * expf(-sq((p.y + .050f) / .0075f) - sq((p.z - 1.598f) / .0115f));
    if (K_EAR > 0) {   // ear folds read by occlusion, not relief shading, on the shadow side: darken the grooves, keep the ridges
        float eh = ear_height(p) / K_EAR; ear_cav = smooth(-.05f, -.55f, eh) * smooth(.064f, .072f, fabsf(p.x));
        float ao = sat(.40f * ear_cav + .34f * concha + .68f * canal);
        t.tint = mul(t.tint, (1 - ao) * (1 + .05f * smooth(.30f, .75f, eh)));
    }
    // oil: patches on the scale of millimetres, matt inside an opening, shiny on the skin around it
    float dull = fmaxf(z.eye, egg(v3(fabsf(p.x), p.y, p.z), .019f, -.146f, 1.604f, .012f, .03f, .010f)), patch = P_OIL * (.62f * gfbm(mul(p, 130), 2) + .66f * gfbm(add(mul(p, 620), v3(5, 9, 2)), 2)); t.rough = rough * expf(-.45f * patch - .10f * oil_zone) * (1 + .5f * o.pit) * (1 + .30f * dull); t.spec = (1 - sat(.55f * ear_cav + .75f * canal)) * (1 - .55f * dull) * (1 - .45f * smooth(.05f, .65f, scalp)) * expf(.45f * patch)   /* round4: shiny patch under hairline */ * (1 - .80f * o.pit) * (1 + .15f * o.rim) * (1 - .9f * nostril(p, n));
    t.far = 1 + P_FAR * (.30f * z.nose + .25f * lip + .20f * z.eye - .18f * z.fore + .38f * gfbm(mul(p, 170), 2)) - .25f * P_FAR * sat(M); if (OIL_T > 0) { t.rough *= lerp(1, 1.20f - .38f * oil_zone, OIL_T); t.spec *= lerp(1, .58f + .62f * oil_zone, OIL_T); }   // shine belongs to forehead, nose and chin
    if (EAR_WARM > 0) { float ear = smooth(.070f, .080f, fabsf(p.x)) * smooth(1.565f, 1.580f, p.z) * (1 - .85f * sat(ear_cav + .6f * concha)); t.far += EAR_WARM * ear; t.tint = had(t.tint, v3(1 + .05f * ear, 1 - .10f * EAR_WARM * ear, 1 - .08f * EAR_WARM * ear)); }   // thin cartilage lets red light wander further; concha over skull does not
    if (NECK_CLEAN > 0) t.far *= 1 - .30f * sat(NECK_CLEAN) * smooth(1.485f, 1.458f, p.z);
    if (EAR_DEPTH > 0) t.far *= 1 - .58f * sat(EAR_DEPTH) * ear_cav;   // SSS must not wash out concha
    if (FAT_MAP > 0) { t.spec *= expf(FAT_MAP * ((1 - fat) * .22f - fat * .18f) * bare); t.rough *= expf(FAT_MAP * (fat * .14f - (1 - fat) * .10f) * bare); t.far += FAT_MAP * (fat * .32f - (1 - fat) * .08f) * bare; }
    t.rough *= expf(-.22f * dst - .12f * sh); t.spec *= expf(.38f * dst + .18f * sh); t.far += .30f * dst;   // stretched: pores flatten, oil film thins and spreads -> tighter, stronger highlight that migrates with the live normals; compressed: rougher, duller fold. SSS wanders further through stretched (thinner) skin
    t.far = clampf(t.far, .5f, 1.8f) * (1 - .8f * nostril(p, n)); return t;   // the wing of a nose is cartilage: it does not glow like an ear
}
static Tissue tissue(V p, V n, float lip, float scalp, int fine, float rough, float oil_zone, float blood, float stretch_log) {
    return tissue_ex(p, n, lip, scalp, fine, rough, oil_zone, blood, stretch_log, 0.f, 0.f, 0);
}
// --- light on a tilted patch: the room as nine numbers (Ramamoorthi, Hanrahan 2001) and the softboxes seen or hidden
static V ROOM9[9];
static void sh9(V d, float y[9]) { y[0] = .282095f; y[1] = .488603f * d.y; y[2] = .488603f * d.z; y[3] = .488603f * d.x; y[4] = 1.092548f * d.x * d.y; y[5] = 1.092548f * d.y * d.z; y[6] = .315392f * (3 * d.z * d.z - 1); y[7] = 1.092548f * d.x * d.z; y[8] = .546274f * (d.x * d.x - d.y * d.y); }
static void room_load(void) {
    static const float A[9] = {PI, 2.094395f, 2.094395f, 2.094395f, .785398f, .785398f, .785398f, .785398f, .785398f}; enum { W = 256, H = 128 }; float y[9]; memset(ROOM9, 0, sizeof ROOM9);
    for (int j = 0; j < H; j++) for (int i = 0; i < W; i++) { float t = PI * (j + .5f) / H, f = 2 * PI * (i + .5f) / W; V d = v3(sinf(t) * cosf(f), sinf(t) * sinf(f), cosf(t)), L = sky(d); sh9(d, y); for (int k = 0; k < 9; k++) ROOM9[k] = mad(ROOM9[k], L, y[k] * A[k] * sinf(t) * 2 * PI * PI / (W * H)); }
}
static V patch_light(V p, V n, const float *seen) {
    float y[9]; sh9(n, y); V e = {0}; for (int k = 0; k < 9; k++) e = mad(e, ROOM9[k], y[k]); e = v3(fmaxf(e.x, .02f), fmaxf(e.y, .02f), fmaxf(e.z, .02f));
    for (int i = 0; i < nL; i++) { V d = sub(LT[i].c, p); float l2 = dot(d, d), l = sqrtf(l2), c = dot(n, d) / l, a = -dot(d, LT[i].n) / l; if (seen[i] > 0 && c > 0 && a > 0) e = mad(e, LT[i].Le, seen[i] * LT[i].area * a * c / l2); }
    return e;
}
static V relief_light(V p, V bumped, V flat, float pit, float line, const float *seen) {   // red wanders furthest under the skin, so it forgets relief first (Ma et al. 2007). exponents: fine contrast of photographed skin, red .38 and blue 1.2 of green
    V a = patch_light(p, bumped, seen), b = patch_light(p, flat, seen); float k = P_CAVITY * pit, f = P_CAVITY * line;
    float hvis = smooth(-.02f, .28f, dot(bumped, flat)); a = lerp3(b, a, hvis);   // round4: terminator periscope specks
    return v3(powf(clampf(a.x / b.x, .45f, 1.55f), .30f * P_SHADE) * (1 - .24f * k) * (1 - .02f * f), powf(clampf(a.y / b.y, .45f, 1.55f), .80f * P_SHADE) * (1 - .40f * k) * (1 - .06f * f), powf(clampf(a.z / b.z, .45f, 1.55f), .98f * P_SHADE) * (1 - .46f * k) * (1 - .07f * f));
}
