"""Unit tests for software_factory.materials (Wave 2 PBR materials, PNG codec, texture bakers)."""

from __future__ import annotations

import json
import struct
import time
import unittest
import zlib

from software_factory.materials import (
    PBRMaterial,
    bake_eye_texture_set,
    bake_fabric_texture_set,
    bake_hair_card_atlas,
    bake_skin_texture_set,
    chromophore_skin_rgb,
    decode_png_rgba,
    delta_e_2000,
    encode_png_rgba,
    eye_cornea_material,
    eye_iris_material,
    eye_sclera_material,
    fabric_material,
    hair_material,
    hex_to_chromophores,
    hex_to_srgb,
    linear_to_srgb,
    lip_material,
    skin_material,
    srgb_to_hex,
    srgb_to_lab,
    srgb_to_linear,
    teeth_material,
)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _encode_png_with_filter(
    width: int,
    height: int,
    raw_pixels: bytes,
    *,
    color_type: int,
    filter_type: int,
    split_idat: bool = False,
) -> bytes:
    """Test helper that emits a valid PNG with an arbitrary scanline filter (0..4) and RGB/RGBA."""
    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    assert len(raw_pixels) == height * stride

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(payload, zlib.crc32(ctype)) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    filtered = bytearray()
    prev = bytes(stride)
    for y in range(height):
        row = raw_pixels[y * stride : (y + 1) * stride]
        filtered.append(filter_type)
        if filter_type == 0:
            filtered.extend(row)
        elif filter_type == 1:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                filtered.append((row[i] - left) & 0xFF)
        elif filter_type == 2:
            for i in range(stride):
                filtered.append((row[i] - prev[i]) & 0xFF)
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                filtered.append((row[i] - ((left + prev[i]) >> 1)) & 0xFF)
        elif filter_type == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                filtered.append((row[i] - _paeth(left, up, up_left)) & 0xFF)
        prev = row

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    comp = zlib.compress(bytes(filtered))
    chunks = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr), chunk(b"tEXt", b"Software\x00test")]
    if split_idat and len(comp) > 4:
        mid = len(comp) // 2
        chunks.append(chunk(b"IDAT", comp[:mid]))
        chunks.append(chunk(b"IDAT", comp[mid:]))
    else:
        chunks.append(chunk(b"IDAT", comp))
    chunks.append(chunk(b"IEND", b""))
    return b"".join(chunks)


class TestPNGCodec(unittest.TestCase):
    def test_roundtrip_rgba_arbitrary_dimensions(self) -> None:
        for w, h in ((1, 1), (7, 13), (19, 5), (32, 32), (65, 41)):
            rgba = bytearray(w * h * 4)
            for i in range(len(rgba)):
                rgba[i] = (i * 37 + 13) & 0xFF
            raw = bytes(rgba)
            encoded = encode_png_rgba(w, h, raw)
            self.assertTrue(encoded.startswith(b"\x89PNG\r\n\x1a\n"))
            dw, dh, decoded = decode_png_rgba(encoded)
            self.assertEqual((dw, dh), (w, h))
            self.assertEqual(decoded, raw)

    def test_decode_all_five_filters_rgba_and_rgb(self) -> None:
        w, h = 11, 9
        rgba = bytes(((x * 23 + y * 41 + c * 59) & 0xFF) for y in range(h) for x in range(w) for c in range(4))
        rgb = bytes(((x * 19 + y * 31 + c * 67) & 0xFF) for y in range(h) for x in range(w) for c in range(3))
        expected_rgb_as_rgba = bytes(
            v
            for y in range(h)
            for x in range(w)
            for v in (
                rgb[(y * w + x) * 3],
                rgb[(y * w + x) * 3 + 1],
                rgb[(y * w + x) * 3 + 2],
                255,
            )
        )

        for filt in range(5):
            with self.subTest(color_type=6, filter_type=filt):
                png = _encode_png_with_filter(w, h, rgba, color_type=6, filter_type=filt, split_idat=True)
                dw, dh, out = decode_png_rgba(png)
                self.assertEqual((dw, dh), (w, h))
                self.assertEqual(out, rgba)

            with self.subTest(color_type=2, filter_type=filt):
                png = _encode_png_with_filter(w, h, rgb, color_type=2, filter_type=filt, split_idat=(filt % 2 == 0))
                dw, dh, out = decode_png_rgba(png)
                self.assertEqual((dw, dh), (w, h))
                self.assertEqual(out, expected_rgb_as_rgba)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            encode_png_rgba(0, 4, b"")
        with self.assertRaises(ValueError):
            encode_png_rgba(4, 4, b"\x00" * 10)
        with self.assertRaises(ValueError):
            decode_png_rgba(b"not-a-png")
        valid = bytearray(encode_png_rgba(4, 4, b"\x80" * 64))
        valid[-5] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_png_rgba(bytes(valid))


class TestColorScience(unittest.TestCase):
    def test_hex_and_linear_roundtrips(self) -> None:
        self.assertEqual(srgb_to_hex(*hex_to_srgb("#d8a482")), "#D8A482")
        self.assertEqual(srgb_to_hex(*hex_to_srgb("3a5f4b")), "#3A5F4B")
        self.assertEqual(srgb_to_hex(*hex_to_srgb("#abc")), "#AABBCC")
        self.assertEqual(srgb_to_hex(*hex_to_srgb("#11223380")), "#112233")
        with self.assertRaises(ValueError):
            hex_to_srgb("#12345")

        for i in range(0, 256, 5):
            c = i / 255.0
            self.assertAlmostEqual(linear_to_srgb(srgb_to_linear(c)), c, places=6)

    def test_srgb_to_lab_endpoints(self) -> None:
        l_w, a_w, b_w = srgb_to_lab(1.0, 1.0, 1.0)
        self.assertAlmostEqual(l_w, 100.0, places=2)
        self.assertAlmostEqual(a_w, 0.0, places=2)
        self.assertAlmostEqual(b_w, 0.0, places=2)

        l_k, a_k, b_k = srgb_to_lab(0.0, 0.0, 0.0)
        self.assertAlmostEqual(l_k, 0.0, places=4)
        self.assertAlmostEqual(a_k, 0.0, places=4)
        self.assertAlmostEqual(b_k, 0.0, places=4)

    def test_ciede2000_reference_and_sanity(self) -> None:
        skin_a = srgb_to_lab(*hex_to_srgb("#D8A482"))
        skin_b = srgb_to_lab(*hex_to_srgb("#D49E7C"))
        red = srgb_to_lab(1.0, 0.0, 0.0)
        cyan = srgb_to_lab(0.0, 1.0, 1.0)

        self.assertEqual(delta_e_2000(skin_a, skin_a), 0.0)
        self.assertLess(delta_e_2000(skin_a, skin_b), 6.0)
        self.assertGreater(delta_e_2000(red, cyan), 40.0)
        self.assertAlmostEqual(delta_e_2000(skin_a, skin_b), delta_e_2000(skin_b, skin_a), places=10)

        # Sharma, Wu, Dalal (2005) Table 1 reference pairs.
        self.assertAlmostEqual(
            delta_e_2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485)),
            2.0425,
            places=4,
        )
        self.assertAlmostEqual(
            delta_e_2000((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485)),
            2.8615,
            places=4,
        )
        self.assertAlmostEqual(
            delta_e_2000((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485)),
            1.0000,
            places=4,
        )


class TestChromophoreModel(unittest.TestCase):
    def test_fitzpatrick_monotonicity_and_warm_chromaticity(self) -> None:
        melanin_levels = [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]
        luminances: list[float] = []
        for mel in melanin_levels:
            r, g, b = chromophore_skin_rgb(mel)
            self.assertGreater(r, g, f"Expected R > G at melanin={mel}")
            self.assertGreater(g, b, f"Expected G > B at melanin={mel}")
            l_star, a_star, b_star = srgb_to_lab(r, g, b)
            self.assertGreater(a_star, 0.0, f"Expected warm positive a* at melanin={mel}")
            self.assertGreater(b_star, 0.0, f"Expected warm positive b* at melanin={mel}")
            luminances.append(l_star)

        for prev_l, next_l in zip(luminances, luminances[1:]):
            self.assertGreater(prev_l, next_l)
        self.assertGreater(luminances[0] - luminances[-1], 40.0)

    def test_hemoglobin_and_carotenoid_shifts(self) -> None:
        _, a_low_hb, _ = srgb_to_lab(*chromophore_skin_rgb(0.25, hemoglobin=0.08, carotenoid=0.12))
        _, a_high_hb, _ = srgb_to_lab(*chromophore_skin_rgb(0.25, hemoglobin=0.40, carotenoid=0.12))
        self.assertGreater(a_high_hb, a_low_hb)

        _, _, b_low_car = srgb_to_lab(*chromophore_skin_rgb(0.25, hemoglobin=0.22, carotenoid=0.02))
        _, _, b_high_car = srgb_to_lab(*chromophore_skin_rgb(0.25, hemoglobin=0.22, carotenoid=0.28))
        self.assertGreater(b_high_car, b_low_car)

    def test_hex_to_chromophores_roundtrip(self) -> None:
        for mel, hb, car in ((0.08, 0.18, 0.10), (0.28, 0.24, 0.14), (0.55, 0.22, 0.12), (0.82, 0.20, 0.08)):
            src_rgb = chromophore_skin_rgb(mel, hb, car)
            src_hex = srgb_to_hex(*src_rgb)
            inv = hex_to_chromophores(src_hex)
            self.assertTrue(0.02 <= inv["melanin"] <= 0.95)
            self.assertTrue(0.05 <= inv["hemoglobin"] <= 0.45)
            self.assertTrue(0.0 <= inv["carotenoid"] <= 0.30)
            recon_rgb = chromophore_skin_rgb(inv["melanin"], inv["hemoglobin"], inv["carotenoid"])
            de = delta_e_2000(srgb_to_lab(*src_rgb), srgb_to_lab(*recon_rgb))
            self.assertLess(de, 1.5, f"Roundtrip dE too large for {src_hex}: {de}")


class TestPBRMaterialAndPresets(unittest.TestCase):
    def test_gltf_extensions_and_textures(self) -> None:
        mat = PBRMaterial(
            name="full_ext",
            color_hex="#4A6B82",
            roughness=0.35,
            metallic=0.1,
            ior=1.42,
            specular_factor=0.72,
            clearcoat=0.45,
            clearcoat_roughness=0.12,
            sheen_color=(0.3, 0.35, 0.4),
            sheen_roughness=0.5,
            transmission=0.25,
            subsurface_weight=0.4,
            anisotropy=0.75,
            alpha_mode="MASK",
            alpha_cutoff=0.4,
            textures={"albedo": "tex_albedo", "normal": "tex_normal", "orm": "tex_orm"},
        )
        gltf_dict, exts = mat.to_gltf_dict({"tex_albedo": 0, "tex_normal": 1, "tex_orm": 2})

        expected_exts = {
            "KHR_materials_clearcoat",
            "KHR_materials_sheen",
            "KHR_materials_ior",
            "KHR_materials_transmission",
            "KHR_materials_anisotropy",
            "KHR_materials_specular",
        }
        self.assertEqual(exts, expected_exts)
        self.assertEqual(set(gltf_dict["extensions"].keys()), expected_exts)
        self.assertEqual(gltf_dict["pbrMetallicRoughness"]["baseColorTexture"], {"index": 0})
        self.assertEqual(gltf_dict["pbrMetallicRoughness"]["metallicRoughnessTexture"], {"index": 2})
        self.assertEqual(gltf_dict["normalTexture"]["index"], 1)
        self.assertEqual(gltf_dict["occlusionTexture"]["index"], 2)
        self.assertEqual(gltf_dict["alphaMode"], "MASK")
        self.assertAlmostEqual(gltf_dict["alphaCutoff"], 0.4)

        # Compatibility properties & JSON shader dict.
        self.assertEqual(mat.subsurface, 0.4)
        self.assertEqual(mat.specular, 0.72)
        self.assertAlmostEqual(mat.shininess, (1.0 - 0.35) * 180.0)
        self.assertEqual(len(mat.linear_rgba()), 4)
        shader_json = json.dumps(mat.to_shader_dict())
        self.assertIn("full_ext", shader_json)

    def test_material_presets(self) -> None:
        skin = skin_material("#D8A482", age=30.0, textures={"albedo": "skin_albedo"})
        self.assertAlmostEqual(skin.ior, 1.44)
        self.assertAlmostEqual(skin.subsurface_weight, 0.65)
        self.assertAlmostEqual(skin.specular_factor, 0.48)
        self.assertAlmostEqual(skin.roughness, 0.56)

        lips = lip_material("#D8A482")
        self.assertAlmostEqual(lips.clearcoat, 0.12)  # Gemini round 1: dry vermilion, not gloss slab
        self.assertAlmostEqual(lips.clearcoat_roughness, 0.25)
        self.assertAlmostEqual(lips.subsurface_weight, 0.72)

        sclera = eye_sclera_material()
        self.assertEqual(sclera.color_hex, "#E0D6C8")  # warm ivory, less stare
        self.assertNotEqual(sclera.color_hex, "#FFFFFF")
        self.assertAlmostEqual(sclera.subsurface_weight, 0.35)
        self.assertAlmostEqual(sclera.clearcoat, 0.35)

        iris = eye_iris_material("#3A5F4B")
        self.assertEqual(iris.color_hex, "#3A5F4B")

        cornea = eye_cornea_material()
        self.assertAlmostEqual(cornea.ior, 1.376)
        self.assertAlmostEqual(cornea.roughness, 0.02)
        self.assertAlmostEqual(cornea.clearcoat, 1.0)
        self.assertAlmostEqual(cornea.clearcoat_roughness, 0.01)
        self.assertAlmostEqual(cornea.transmission, 0.92)
        self.assertEqual(cornea.alpha_mode, "BLEND")
        _, cornea_exts = cornea.to_gltf_dict()
        self.assertIn("KHR_materials_transmission", cornea_exts)
        self.assertIn("KHR_materials_ior", cornea_exts)
        self.assertIn("KHR_materials_clearcoat", cornea_exts)

        hair_opaque = hair_material("#2B211B")
        self.assertEqual(hair_opaque.alpha_mode, "OPAQUE")
        self.assertAlmostEqual(hair_opaque.anisotropy, 0.82)
        hair_masked = hair_material("#2B211B", textures={"alpha": "hair_alpha"})
        self.assertEqual(hair_masked.alpha_mode, "MASK")
        _, hair_exts = hair_masked.to_gltf_dict()
        self.assertIn("KHR_materials_anisotropy", hair_exts)
        self.assertIn("KHR_materials_sheen", hair_exts)

        teeth = teeth_material()
        self.assertEqual(teeth.color_hex, "#EFEAD8")
        self.assertAlmostEqual(teeth.clearcoat, 0.7)
        self.assertAlmostEqual(teeth.roughness, 0.18)

        for weave in ("twill", "denim", "wool", "knit", "silk", "cotton", "leather"):
            fab = fabric_material("#334E6E", weave=weave)
            self.assertEqual(fab.fabric_pattern, weave)
            if weave == "leather":
                self.assertGreater(fab.clearcoat, 0.0)
            else:
                self.assertTrue(any(c > 0.0 for c in fab.sheen_color))


class TestProceduralTextureBakers(unittest.TestCase):
    def test_skin_baker_valid_and_deterministic(self) -> None:
        tex1 = bake_skin_texture_set("#D8A482", age=35.0, freckles=0.25, resolution=64, seed=42)
        tex2 = bake_skin_texture_set("#D8A482", age=35.0, freckles=0.25, resolution=64, seed=42)
        self.assertEqual(set(tex1.keys()), {"skin_albedo", "skin_normal", "skin_orm", "skin_sss"})
        self.assertEqual(tex1, tex2)

        for name, png in tex1.items():
            w, h, rgba = decode_png_rgba(png)
            self.assertEqual((w, h), (64, 64), name)
            self.assertEqual(len(rgba), 64 * 64 * 4)

        _, _, orm_rgba = decode_png_rgba(tex1["skin_orm"])
        # B channel (metallic) must be 0 across skin.
        self.assertTrue(all(orm_rgba[i] == 0 for i in range(2, len(orm_rgba), 4)))

        _, _, norm_rgba = decode_png_rgba(tex1["skin_normal"])
        # Tangent-space normal Z channel must point outward (> 128).
        avg_z = sum(norm_rgba[i] for i in range(2, len(norm_rgba), 4)) / (64 * 64)
        self.assertGreater(avg_z, 200.0)

        # Age and melanin parameters change output deterministically.
        tex_older = bake_skin_texture_set("#D8A482", age=70.0, freckles=0.25, resolution=64, seed=42)
        self.assertNotEqual(tex1["skin_normal"], tex_older["skin_normal"])
        tex_dark = bake_skin_texture_set("#D8A482", melanin=0.80, resolution=64, seed=42)
        self.assertNotEqual(tex1["skin_albedo"], tex_dark["skin_albedo"])

    def test_eye_baker_valid_and_deterministic(self) -> None:
        tex1 = bake_eye_texture_set("#3A5F4B", pupil_dilation=0.35, resolution=64, seed=42)
        tex2 = bake_eye_texture_set("#3A5F4B", pupil_dilation=0.35, resolution=64, seed=42)
        self.assertEqual(set(tex1.keys()), {"eye_iris", "eye_sclera"})
        self.assertEqual(tex1, tex2)

        w, h, iris_rgba = decode_png_rgba(tex1["eye_iris"])
        self.assertEqual((w, h), (64, 64))
        center_off = (32 * 64 + 32) * 4
        # Center of iris must be dark pupil.
        self.assertLess(iris_rgba[center_off], 20)
        self.assertLess(iris_rgba[center_off + 1], 20)
        self.assertLess(iris_rgba[center_off + 2], 20)

        w, h, sclera_rgba = decode_png_rgba(tex1["eye_sclera"])
        self.assertEqual((w, h), (64, 64))
        # Sclera must never be clipped pure #FFFFFF.
        max_b = max(sclera_rgba[i] for i in range(2, len(sclera_rgba), 4))
        self.assertLess(max_b, 250)

    def test_hair_baker_valid_and_deterministic(self) -> None:
        tex1 = bake_hair_card_atlas("#2B211B", graying=0.0, resolution=64, seed=42)
        tex2 = bake_hair_card_atlas("#2B211B", graying=0.0, resolution=64, seed=42)
        self.assertEqual(set(tex1.keys()), {"hair_albedo", "hair_alpha", "hair_tangent"})
        self.assertEqual(tex1, tex2)

        _, _, alpha_rgba = decode_png_rgba(tex1["hair_alpha"])
        # Bottom row (tips) should have transparent regions, middle should be opaque.
        mid_alpha = alpha_rgba[(32 * 64 + 32) * 4 + 3]
        bottom_min = min(alpha_rgba[(63 * 64 + x) * 4 + 3] for x in range(64))
        self.assertGreater(mid_alpha, 100)
        self.assertEqual(bottom_min, 0)

        _, _, tang_rgba = decode_png_rgba(tex1["hair_tangent"])
        avg_ty = sum(tang_rgba[i] for i in range(1, len(tang_rgba), 4)) / (64 * 64)
        self.assertGreater(avg_ty, 220.0)

        tex_gray = bake_hair_card_atlas("#2B211B", graying=0.65, resolution=64, seed=42)
        _, _, a_dark = decode_png_rgba(tex1["hair_albedo"])
        _, _, a_gray = decode_png_rgba(tex_gray["hair_albedo"])
        avg_dark = sum(a_dark[i] for i in range(0, len(a_dark), 4)) / (64 * 64)
        avg_gray = sum(a_gray[i] for i in range(0, len(a_gray), 4)) / (64 * 64)
        self.assertGreater(avg_gray, avg_dark + 30.0)

    def test_fabric_baker_all_weaves_and_deterministic(self) -> None:
        seen_normals: set[bytes] = set()
        for weave in ("twill", "denim", "wool", "knit", "silk", "cotton", "leather"):
            tex1 = bake_fabric_texture_set("#334E6E", weave=weave, resolution=64, seed=42)
            tex2 = bake_fabric_texture_set("#334E6E", weave=weave, resolution=64, seed=42)
            self.assertEqual(set(tex1.keys()), {"fabric_albedo", "fabric_normal", "fabric_orm"})
            self.assertEqual(tex1, tex2)
            for png in tex1.values():
                w, h, _ = decode_png_rgba(png)
                self.assertEqual((w, h), (64, 64))
            seen_normals.add(tex1["fabric_normal"])
        self.assertEqual(len(seen_normals), 7)

    def test_256x256_baker_performance(self) -> None:
        budgets = [
            ("skin", lambda: bake_skin_texture_set("#D8A482", resolution=256)),
            ("eye", lambda: bake_eye_texture_set("#3A5F4B", resolution=256)),
            ("hair", lambda: bake_hair_card_atlas("#2B211B", resolution=256)),
            ("fabric_twill", lambda: bake_fabric_texture_set("#334E6E", weave="twill", resolution=256)),
            ("fabric_leather", lambda: bake_fabric_texture_set("#5A3B28", weave="leather", resolution=256)),
        ]
        for label, fn in budgets:
            t0 = time.perf_counter()
            result = fn()
            elapsed = time.perf_counter() - t0
            self.assertGreater(len(result), 0)
            self.assertLess(elapsed, 0.30, f"{label} 256x256 bake took {elapsed:.3f}s (limit 0.30s)")


if __name__ == "__main__":
    unittest.main()
