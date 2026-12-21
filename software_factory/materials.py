"""Wave 2 PBR materials, biophysical skin/eye/hair/fabric models, stdlib PNG codec, and procedural texture bakers.

Pure Python 3.11+ standard-library implementation with zero third-party runtime
dependencies. Provides:
- Deterministic RGBA/RGB PNG encoding and decoding (all 5 PNG scanline filters).
- Color science helpers (sRGB/linear conversions, D65 CIE Lab, CIEDE2000).
- Biophysical skin chromophore reflectance model (melanin, hemoglobin, carotenoid)
  and analytical/CIEDE2000 inversion across Fitzpatrick I-VI.
- ``PBRMaterial`` dataclass with glTF 2.0 extension emission and WebGL2 shader
  serialization, plus human/garment material presets.
- Seeded, fast procedural texture bakers for skin, eyes, hair cards, and fabrics.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_DEFAULT_SKIN_HEX = "#D8A482"
_DEFAULT_SKIN_LINEAR = (0.68, 0.37, 0.22, 1.0)

# Biophysical dermal reflectance and Beer-Lambert chromophore absorption coefficients
# calibrated across R (~630nm), G (~540nm), B (~460nm) in linear reflectance space.
_DERMIS_BASE_LINEAR: tuple[float, float, float] = (0.97, 0.91, 0.85)
_K_MELANIN: tuple[float, float, float] = (2.30, 3.15, 4.10)
_K_HEMOGLOBIN: tuple[float, float, float] = (0.16, 1.38, 1.02)
_K_CAROTENOID: tuple[float, float, float] = (0.04, 0.34, 1.60)

_MELANIN_BOUNDS: tuple[float, float] = (0.02, 0.95)
_HEMOGLOBIN_BOUNDS: tuple[float, float] = (0.05, 0.45)
_CAROTENOID_BOUNDS: tuple[float, float] = (0.0, 0.30)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib PNG Codec
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def encode_png_rgba(width: int, height: int, rgba_bytes: bytes) -> bytes:
    """Encode raw 8-bit RGBA pixels into a valid PNG byte stream."""
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive, got {width}x{height}")
    expected = width * height * 4
    if len(rgba_bytes) != expected:
        raise ValueError(
            f"Expected {expected} RGBA bytes for {width}x{height}, got {len(rgba_bytes)}"
        )

    mv = memoryview(rgba_bytes)
    stride = width * 4
    raw = bytearray((stride + 1) * height)
    dst = 0
    src = 0
    for _ in range(height):
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + stride] = mv[src : src + stride]
        dst += stride + 1
        src += stride

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=1)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _unfilter_scanline(
    filt: int,
    scanline: memoryview,
    prev: bytearray,
    stride: int,
    bpp: int,
) -> bytearray:
    recon = bytearray(stride)
    if filt == 0:
        recon[:] = scanline
        return recon
    if filt == 1:
        for i in range(bpp):
            recon[i] = scanline[i]
        for i in range(bpp, stride):
            recon[i] = (scanline[i] + recon[i - bpp]) & 0xFF
        return recon
    if filt == 2:
        for i in range(stride):
            recon[i] = (scanline[i] + prev[i]) & 0xFF
        return recon
    if filt == 3:
        for i in range(bpp):
            recon[i] = (scanline[i] + (prev[i] >> 1)) & 0xFF
        for i in range(bpp, stride):
            recon[i] = (scanline[i] + ((recon[i - bpp] + prev[i]) >> 1)) & 0xFF
        return recon
    if filt == 4:
        for i in range(bpp):
            b = prev[i]
            recon[i] = (scanline[i] + b) & 0xFF
        for i in range(bpp, stride):
            a = recon[i - bpp]
            b = prev[i]
            c = prev[i - bpp]
            p = a + b - c
            pa = p - a
            if pa < 0:
                pa = -pa
            pb = p - b
            if pb < 0:
                pb = -pb
            pc = p - c
            if pc < 0:
                pc = -pc
            if pa <= pb and pa <= pc:
                pr = a
            elif pb <= pc:
                pr = b
            else:
                pr = c
            recon[i] = (scanline[i] + pr) & 0xFF
        return recon
    raise ValueError(f"Unsupported PNG scanline filter type: {filt}")


def decode_png_rgba(data: bytes) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGB or RGBA PNG byte stream into ``(width, height, rgba_bytes)``."""
    if len(data) < 8 or data[:8] != _PNG_SIGNATURE:
        raise ValueError("Invalid PNG signature")

    pos = 8
    total = len(data)
    width = 0
    height = 0
    color_type = -1
    ihdr_seen = False
    iend_seen = False
    idat_parts: list[bytes] = []

    while pos < total:
        if pos + 12 > total:
            raise ValueError("Truncated PNG chunk header")
        chunk_len = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4 : pos + 8]
        payload_start = pos + 8
        payload_end = payload_start + chunk_len
        if payload_end + 4 > total:
            raise ValueError(f"Truncated PNG chunk payload for {chunk_type!r}")
        payload = data[payload_start:payload_end]
        expected_crc = struct.unpack_from(">I", data, payload_end)[0]
        actual_crc = zlib.crc32(payload, zlib.crc32(chunk_type)) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(
                f"CRC mismatch in PNG chunk {chunk_type!r}: "
                f"expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}"
            )
        pos = payload_end + 4

        if chunk_type == b"IHDR":
            if len(payload) != 13:
                raise ValueError(f"Invalid IHDR length: {len(payload)}")
            width, height, bit_depth, color_type, compression, filter_method, interlace = (
                struct.unpack(">IIBBBBB", payload)
            )
            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
            if bit_depth != 8:
                raise ValueError(f"Unsupported PNG bit depth: {bit_depth} (only 8-bit supported)")
            if color_type not in (2, 6):
                raise ValueError(
                    f"Unsupported PNG color type: {color_type} (only 2=RGB and 6=RGBA supported)"
                )
            if compression != 0 or filter_method != 0 or interlace != 0:
                raise ValueError(
                    "Unsupported PNG compression, filter method, or interlacing"
                )
            ihdr_seen = True
        elif chunk_type == b"IDAT":
            if not ihdr_seen:
                raise ValueError("IDAT encountered before IHDR")
            idat_parts.append(payload)
        elif chunk_type == b"IEND":
            iend_seen = True
            break

    if not ihdr_seen or not iend_seen or not idat_parts:
        raise ValueError("Incomplete PNG stream (missing IHDR, IDAT, or IEND)")

    raw = zlib.decompress(b"".join(idat_parts))
    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    expected_raw = height * (stride + 1)
    if len(raw) != expected_raw:
        raise ValueError(
            f"Decompressed PNG data size mismatch: expected {expected_raw}, got {len(raw)}"
        )

    mv = memoryview(raw)
    out = bytearray(width * height * 4)
    prev = bytearray(stride)
    out_stride = width * 4
    alpha_row = bytes([255]) * width if color_type == 2 else b""

    src = 0
    dst = 0
    for _ in range(height):
        filt = raw[src]
        scanline = mv[src + 1 : src + 1 + stride]
        recon = _unfilter_scanline(filt, scanline, prev, stride, bpp)
        if color_type == 6:
            out[dst : dst + out_stride] = recon
        else:
            out[dst : dst + out_stride : 4] = recon[0::3]
            out[dst + 1 : dst + out_stride : 4] = recon[1::3]
            out[dst + 2 : dst + out_stride : 4] = recon[2::3]
            out[dst + 3 : dst + out_stride : 4] = alpha_row
        prev = recon
        src += stride + 1
        dst += out_stride

    return width, height, bytes(out)


# ---------------------------------------------------------------------------
# 2. Color Science & CIEDE2000
# ---------------------------------------------------------------------------


def hex_to_srgb(color_hex: str) -> tuple[float, float, float]:
    """Parse ``#RGB``, ``#RRGGBB``, or ``#RRGGBBAA`` into normalized sRGB floats."""
    cleaned = color_hex.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    elif len(cleaned) == 8:
        cleaned = cleaned[:6]
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color: {color_hex!r}")
    try:
        r = int(cleaned[0:2], 16) / 255.0
        g = int(cleaned[2:4], 16) / 255.0
        b = int(cleaned[4:6], 16) / 255.0
    except ValueError as exc:
        raise ValueError(f"Invalid hex color: {color_hex!r}") from exc
    return (r, g, b)


def srgb_to_hex(r: float, g: float, b: float) -> str:
    """Format normalized sRGB floats into uppercase ``#RRGGBB``."""
    ri = int(round(_clamp(r) * 255.0))
    gi = int(round(_clamp(g) * 255.0))
    bi = int(round(_clamp(b) * 255.0))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def srgb_to_linear(c: float) -> float:
    """Convert a single sRGB channel in ``[0, 1]`` to linear light."""
    v = _clamp(c)
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    """Convert a single linear-light channel in ``[0, 1]`` to sRGB."""
    v = _clamp(c)
    if v <= 0.0031308:
        return 12.92 * v
    return 1.055 * (v ** (1.0 / 2.4)) - 0.055


def _lab_f(t: float) -> float:
    if t > 216.0 / 24389.0:
        return t ** (1.0 / 3.0)
    return (841.0 / 108.0) * t + (4.0 / 29.0)


def srgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert sRGB ``(r, g, b)`` in ``[0, 1]`` to D65 CIE ``(L*, a*, b*)``."""
    rl = srgb_to_linear(r)
    gl = srgb_to_linear(g)
    bl = srgb_to_linear(b)

    x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl

    fx = _lab_f(x / 0.95047)
    fy = _lab_f(y / 1.00000)
    fz = _lab_f(z / 1.08883)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return (l_star, a_star, b_star)


def delta_e_2000(
    lab1: tuple[float, float, float],
    lab2: tuple[float, float, float],
) -> float:
    """Compute perceptual color difference using the CIE DE2000 formula (Sharma et al. 2005)."""
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2

    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    pow25_7 = 25.0 ** 7
    g_factor = 0.5 * (1.0 - math.sqrt(c_bar7 / (c_bar7 + pow25_7)))

    a1p = (1.0 + g_factor) * a1
    a2p = (1.0 + g_factor) * a2
    c1p = math.hypot(a1p, b1)
    c2p = math.hypot(a2p, b2)

    h1p = 0.0 if (b1 == 0.0 and a1p == 0.0) else (math.degrees(math.atan2(b1, a1p)) % 360.0)
    h2p = 0.0 if (b2 == 0.0 and a2p == 0.0) else (math.degrees(math.atan2(b2, a2p)) % 360.0)

    dlp = l2 - l1
    dcp = c2p - c1p

    c_prod = c1p * c2p
    if c_prod == 0.0:
        dhp = 0.0
    else:
        diff = h2p - h1p
        if abs(diff) <= 180.0:
            dhp = diff
        elif diff > 180.0:
            dhp = diff - 360.0
        else:
            dhp = diff + 360.0

    d_big_hp = 2.0 * math.sqrt(c_prod) * math.sin(math.radians(0.5 * dhp))

    lp_bar = 0.5 * (l1 + l2)
    cp_bar = 0.5 * (c1p + c2p)

    if c_prod == 0.0:
        hp_bar = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_bar = 0.5 * (h1p + h2p)
    elif (h1p + h2p) < 360.0:
        hp_bar = 0.5 * (h1p + h2p + 360.0)
    else:
        hp_bar = 0.5 * (h1p + h2p - 360.0)

    t_val = (
        1.0
        - 0.17 * math.cos(math.radians(hp_bar - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_bar))
        + 0.32 * math.cos(math.radians(3.0 * hp_bar + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_bar - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    cp_bar7 = cp_bar ** 7
    r_c = 2.0 * math.sqrt(cp_bar7 / (cp_bar7 + pow25_7))

    lp_m50_sq = (lp_bar - 50.0) ** 2
    s_l = 1.0 + (0.015 * lp_m50_sq) / math.sqrt(20.0 + lp_m50_sq)
    s_c = 1.0 + 0.045 * cp_bar
    s_h = 1.0 + 0.015 * cp_bar * t_val
    r_t = -math.sin(math.radians(2.0 * d_theta)) * r_c

    tl = dlp / s_l
    tc = dcp / s_c
    th = d_big_hp / s_h
    val = tl * tl + tc * tc + th * th + r_t * tc * th
    return math.sqrt(val if val > 0.0 else 0.0)


# ---------------------------------------------------------------------------
# 3. Biophysical Skin Chromophore Model
# ---------------------------------------------------------------------------


def chromophore_skin_rgb(
    melanin: float,
    hemoglobin: float = 0.22,
    carotenoid: float = 0.12,
) -> tuple[float, float, float]:
    """Compute realistic sRGB skin reflectance from melanin, hemoglobin, and carotenoid concentrations."""
    m = _clamp(melanin, _MELANIN_BOUNDS[0], _MELANIN_BOUNDS[1])
    h = _clamp(hemoglobin, _HEMOGLOBIN_BOUNDS[0], _HEMOGLOBIN_BOUNDS[1])
    c = _clamp(carotenoid, _CAROTENOID_BOUNDS[0], _CAROTENOID_BOUNDS[1])

    rl = _DERMIS_BASE_LINEAR[0] * math.exp(
        -(_K_MELANIN[0] * m + _K_HEMOGLOBIN[0] * h + _K_CAROTENOID[0] * c)
    )
    gl = _DERMIS_BASE_LINEAR[1] * math.exp(
        -(_K_MELANIN[1] * m + _K_HEMOGLOBIN[1] * h + _K_CAROTENOID[1] * c)
    )
    bl = _DERMIS_BASE_LINEAR[2] * math.exp(
        -(_K_MELANIN[2] * m + _K_HEMOGLOBIN[2] * h + _K_CAROTENOID[2] * c)
    )
    return (linear_to_srgb(rl), linear_to_srgb(gl), linear_to_srgb(bl))


def _solve_3x3(
    a: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    rhs: tuple[float, float, float],
) -> tuple[float, float, float]:
    (a00, a01, a02), (a10, a11, a12), (a20, a21, a22) = a
    b0, b1, b2 = rhs
    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if abs(det) < 1e-12:
        return (0.25, 0.22, 0.12)
    x0 = (
        b0 * (a11 * a22 - a12 * a21)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a21 - a11 * b2)
    ) / det
    x1 = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * b2 - b1 * a20)
    ) / det
    x2 = (
        a00 * (a11 * b2 - b1 * a21)
        - a01 * (a10 * b2 - b1 * a20)
        + b0 * (a10 * a21 - a11 * a20)
    ) / det
    return (x0, x1, x2)


def hex_to_chromophores(skin_hex: str) -> dict[str, float]:
    """Invert an sRGB skin hex color into bounded ``melanin``, ``hemoglobin``, and ``carotenoid``."""
    r, g, b = hex_to_srgb(skin_hex)
    rl = max(1e-4, srgb_to_linear(r))
    gl = max(1e-4, srgb_to_linear(g))
    bl = max(1e-4, srgb_to_linear(b))

    rhs = (
        -math.log(rl / _DERMIS_BASE_LINEAR[0]),
        -math.log(gl / _DERMIS_BASE_LINEAR[1]),
        -math.log(bl / _DERMIS_BASE_LINEAR[2]),
    )
    mat = (
        (_K_MELANIN[0], _K_HEMOGLOBIN[0], _K_CAROTENOID[0]),
        (_K_MELANIN[1], _K_HEMOGLOBIN[1], _K_CAROTENOID[1]),
        (_K_MELANIN[2], _K_HEMOGLOBIN[2], _K_CAROTENOID[2]),
    )
    m_raw, h_raw, c_raw = _solve_3x3(mat, rhs)
    m = _clamp(m_raw, _MELANIN_BOUNDS[0], _MELANIN_BOUNDS[1])
    h = _clamp(h_raw, _HEMOGLOBIN_BOUNDS[0], _HEMOGLOBIN_BOUNDS[1])
    c = _clamp(c_raw, _CAROTENOID_BOUNDS[0], _CAROTENOID_BOUNDS[1])

    # Refine within biophysical bounds to minimize perceptual CIEDE2000 error when clamped.
    target_lab = srgb_to_lab(r, g, b)
    best_de = delta_e_2000(target_lab, srgb_to_lab(*chromophore_skin_rgb(m, h, c)))
    if best_de > 0.25:
        for step in (0.08, 0.03, 0.01, 0.003):
            for _ in range(3):
                improved = False
                for dm in (-step, step):
                    cand_m = _clamp(m + dm, _MELANIN_BOUNDS[0], _MELANIN_BOUNDS[1])
                    de = delta_e_2000(target_lab, srgb_to_lab(*chromophore_skin_rgb(cand_m, h, c)))
                    if de < best_de:
                        m, best_de, improved = cand_m, de, True
                for dh in (-step, step):
                    cand_h = _clamp(h + dh, _HEMOGLOBIN_BOUNDS[0], _HEMOGLOBIN_BOUNDS[1])
                    de = delta_e_2000(target_lab, srgb_to_lab(*chromophore_skin_rgb(m, cand_h, c)))
                    if de < best_de:
                        h, best_de, improved = cand_h, de, True
                for dc in (-step, step):
                    cand_c = _clamp(c + dc, _CAROTENOID_BOUNDS[0], _CAROTENOID_BOUNDS[1])
                    de = delta_e_2000(target_lab, srgb_to_lab(*chromophore_skin_rgb(m, h, cand_c)))
                    if de < best_de:
                        c, best_de, improved = cand_c, de, True
                if not improved:
                    break

    return {
        "melanin": round(m, 5),
        "hemoglobin": round(h, 5),
        "carotenoid": round(c, 5),
    }


# ---------------------------------------------------------------------------
# 4. PBRMaterial Dataclass
# ---------------------------------------------------------------------------


def _hex_to_linear_rgba(color_hex: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b = hex_to_srgb(color_hex)
    return (
        round(srgb_to_linear(r), 6),
        round(srgb_to_linear(g), 6),
        round(srgb_to_linear(b), 6),
        round(_clamp(alpha), 6),
    )


@dataclass(frozen=True)
class PBRMaterial:
    """Physically based material descriptor with glTF 2.0 extensions and shader export."""

    name: str
    color_hex: str = _DEFAULT_SKIN_HEX
    base_color_linear: tuple[float, float, float, float] = _DEFAULT_SKIN_LINEAR
    roughness: float = 0.5
    metallic: float = 0.0
    ior: float = 1.45
    specular_factor: float = 0.5
    clearcoat: float = 0.0
    clearcoat_roughness: float = 0.05
    sheen_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sheen_roughness: float = 0.5
    transmission: float = 0.0
    subsurface_weight: float = 0.0
    subsurface_radius_mm: tuple[float, float, float] = (1.0, 0.37, 0.23)
    subsurface_color: str = ""
    anisotropy: float = 0.0
    fabric_pattern: str = "solid"
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    uv_repeat: float = 1.0
    bump_strength: float = 0.0
    textures: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.base_color_linear == _DEFAULT_SKIN_LINEAR
            and self.color_hex.strip().upper() != _DEFAULT_SKIN_HEX
        ):
            object.__setattr__(self, "base_color_linear", _hex_to_linear_rgba(self.color_hex))

    def srgb_rgb(self) -> tuple[float, float, float]:
        return hex_to_srgb(self.color_hex)

    def linear_rgba(self) -> list[float]:
        return [float(c) for c in self.base_color_linear]

    def subsurface_rgb(self) -> tuple[float, float, float]:
        if self.subsurface_color:
            return hex_to_srgb(self.subsurface_color)
        r, g, b = self.srgb_rgb()
        return (
            _clamp(r * 1.05 + 0.12),
            _clamp(g * 0.48),
            _clamp(b * 0.30),
        )

    @property
    def subsurface(self) -> float:
        return self.subsurface_weight

    @property
    def specular(self) -> float:
        return self.specular_factor

    @property
    def shininess(self) -> float:
        return max(8.0, (1.0 - self.roughness) * 180.0)

    def to_gltf_dict(
        self,
        texture_indices: dict[str, int] | None = None,
    ) -> tuple[dict[str, Any], set[str]]:
        """Serialize to a glTF 2.0 material object and its required extension names."""
        tex_map = texture_indices or {}

        def _resolve_tex(slot: str) -> int | None:
            tex_name = self.textures.get(slot)
            if tex_name is not None and tex_name in tex_map:
                return int(tex_map[tex_name])
            if slot in tex_map:
                return int(tex_map[slot])
            return None

        pbr_mr: dict[str, Any] = {
            "baseColorFactor": [round(float(c), 6) for c in self.base_color_linear],
            "metallicFactor": round(float(self.metallic), 6),
            "roughnessFactor": round(float(self.roughness), 6),
        }

        albedo_idx = _resolve_tex("albedo")
        if albedo_idx is None:
            albedo_idx = _resolve_tex("baseColor")
        if albedo_idx is not None:
            pbr_mr["baseColorTexture"] = {"index": albedo_idx}

        orm_idx = _resolve_tex("orm")
        if orm_idx is None:
            orm_idx = _resolve_tex("metallicRoughness")
        if orm_idx is not None:
            pbr_mr["metallicRoughnessTexture"] = {"index": orm_idx}

        mat: dict[str, Any] = {
            "name": self.name,
            "pbrMetallicRoughness": pbr_mr,
            "alphaMode": self.alpha_mode,
        }
        if self.alpha_mode == "MASK":
            mat["alphaCutoff"] = round(float(self.alpha_cutoff), 6)

        normal_idx = _resolve_tex("normal")
        if normal_idx is not None:
            mat["normalTexture"] = {"index": normal_idx, "scale": 1.0}

        occ_idx = _resolve_tex("occlusion")
        if occ_idx is None:
            occ_idx = orm_idx
        if occ_idx is not None:
            mat["occlusionTexture"] = {"index": occ_idx, "strength": 1.0}

        extensions: dict[str, Any] = {}
        extensions_used: set[str] = set()

        if self.clearcoat > 0.0:
            extensions["KHR_materials_clearcoat"] = {
                "clearcoatFactor": round(float(self.clearcoat), 6),
                "clearcoatRoughnessFactor": round(float(self.clearcoat_roughness), 6),
            }
            extensions_used.add("KHR_materials_clearcoat")

        if any(c > 0.0 for c in self.sheen_color):
            extensions["KHR_materials_sheen"] = {
                "sheenColorFactor": [round(float(c), 6) for c in self.sheen_color],
                "sheenRoughnessFactor": round(float(self.sheen_roughness), 6),
            }
            extensions_used.add("KHR_materials_sheen")

        if abs(self.ior - 1.5) > 1e-4:
            extensions["KHR_materials_ior"] = {
                "ior": round(float(self.ior), 6),
            }
            extensions_used.add("KHR_materials_ior")

        if self.transmission > 0.0:
            extensions["KHR_materials_transmission"] = {
                "transmissionFactor": round(float(self.transmission), 6),
            }
            extensions_used.add("KHR_materials_transmission")

        if abs(self.anisotropy) > 1e-4:
            extensions["KHR_materials_anisotropy"] = {
                "anisotropyStrength": round(float(_clamp(abs(self.anisotropy))), 6),
                "anisotropyRotation": 0.0,
            }
            extensions_used.add("KHR_materials_anisotropy")

        if abs(self.specular_factor - 0.5) > 1e-4:
            extensions["KHR_materials_specular"] = {
                "specularFactor": round(float(_clamp(self.specular_factor)), 6),
            }
            extensions_used.add("KHR_materials_specular")

        if extensions:
            mat["extensions"] = extensions

        return mat, extensions_used

    def to_shader_dict(self) -> dict[str, Any]:
        """Serialize material parameters for WebGL2 / HTML interactive viewers."""
        sss_rgb = self.subsurface_rgb()
        return {
            "name": self.name,
            "color_hex": self.color_hex,
            "srgb": [round(c, 5) for c in self.srgb_rgb()],
            "base_color_linear": [round(float(c), 5) for c in self.base_color_linear],
            "roughness": round(float(self.roughness), 5),
            "metallic": round(float(self.metallic), 5),
            "ior": round(float(self.ior), 5),
            "specular_factor": round(float(self.specular_factor), 5),
            "shininess": round(float(self.shininess), 5),
            "clearcoat": round(float(self.clearcoat), 5),
            "clearcoat_roughness": round(float(self.clearcoat_roughness), 5),
            "sheen_color": [round(float(c), 5) for c in self.sheen_color],
            "sheen_roughness": round(float(self.sheen_roughness), 5),
            "transmission": round(float(self.transmission), 5),
            "subsurface_weight": round(float(self.subsurface_weight), 5),
            "subsurface_radius_mm": [round(float(c), 5) for c in self.subsurface_radius_mm],
            "subsurface_color": self.subsurface_color or srgb_to_hex(*sss_rgb),
            "subsurface_rgb": [round(float(c), 5) for c in sss_rgb],
            "anisotropy": round(float(self.anisotropy), 5),
            "fabric_pattern": self.fabric_pattern,
            "alpha_mode": self.alpha_mode,
            "alpha_cutoff": round(float(self.alpha_cutoff), 5),
            "textures": dict(self.textures),
        }


# ---------------------------------------------------------------------------
# 5. Material Preset Builders
# ---------------------------------------------------------------------------


def skin_material(
    skin_hex: str = _DEFAULT_SKIN_HEX,
    *,
    name: str = "skin",
    age: float = 30.0,
    textures: dict[str, str] | None = None,
) -> PBRMaterial:
    """Create a physically grounded human skin PBR material."""
    r, g, b = hex_to_srgb(skin_hex)
    norm_hex = srgb_to_hex(r, g, b)
    roughness = round(_clamp(0.56 + (age - 30.0) * 0.0015, 0.50, 0.66), 4)  # matte skin, not plastic
    sebum_coat = round(_clamp(0.06 - max(0.0, age - 30.0) * 0.0008, 0.02, 0.08), 4)
    sss_hex = srgb_to_hex(_clamp(r * 1.05 + 0.14), _clamp(g * 0.44), _clamp(b * 0.28))
    return PBRMaterial(
        name=name,
        color_hex=norm_hex,
        base_color_linear=_hex_to_linear_rgba(norm_hex),
        roughness=roughness,
        metallic=0.0,
        ior=1.44,
        specular_factor=0.48,
        clearcoat=sebum_coat,
        clearcoat_roughness=0.28,
        subsurface_weight=0.65,
        subsurface_radius_mm=(1.0, 0.37, 0.23),
        subsurface_color=sss_hex,
        uv_repeat=6.0,
        textures=dict(textures) if textures else {},
    )


def eyelid_material(
    skin_hex: str = _DEFAULT_SKIN_HEX,
    *,
    name: str = "eyelid",
) -> PBRMaterial:
    """Eyelid skin: slightly darker/rougher than face skin so lid shells
    do not render as pale domes over the globe."""
    r, g, b = hex_to_srgb(skin_hex)
    hex_d = srgb_to_hex(r * 0.90, g * 0.88, b * 0.88)
    return PBRMaterial(
        name=name, color_hex=hex_d,
        base_color_linear=_hex_to_linear_rgba(hex_d),
        roughness=0.62, metallic=0.0, ior=1.44, specular_factor=0.38,
        subsurface_weight=0.45, subsurface_radius_mm=(0.8, 0.3, 0.2),
    )


def lip_material(
    skin_hex: str = _DEFAULT_SKIN_HEX,
    *,
    name: str = "lips",
) -> PBRMaterial:
    """Create a moist, vascular lip material harmonized with the base skin tone."""
    chromo = hex_to_chromophores(skin_hex)
    lip_m = _clamp(chromo["melanin"] * 1.08 + 0.03, _MELANIN_BOUNDS[0], _MELANIN_BOUNDS[1])
    lip_h = _clamp(chromo["hemoglobin"] + 0.19, _HEMOGLOBIN_BOUNDS[0], _HEMOGLOBIN_BOUNDS[1])
    lip_c = _clamp(chromo["carotenoid"] * 0.65, _CAROTENOID_BOUNDS[0], _CAROTENOID_BOUNDS[1])
    lr, lg, lb = chromophore_skin_rgb(lip_m, lip_h, lip_c)
    lr, lg, lb = lr * 0.80, lg * 0.66, lb * 0.66  # vermilion darker than skin, not lipstick-red
    lip_hex = srgb_to_hex(lr, lg, lb)
    sss_hex = srgb_to_hex(_clamp(lr * 1.15 + 0.12), _clamp(lg * 0.38), _clamp(lb * 0.28))
    return PBRMaterial(
        name=name,
        color_hex=lip_hex,
        base_color_linear=_hex_to_linear_rgba(lip_hex),
        roughness=0.42,
        metallic=0.0,
        ior=1.42,
        specular_factor=0.45,
        clearcoat=0.12,
        clearcoat_roughness=0.25,
        subsurface_weight=0.72,
        subsurface_radius_mm=(1.1, 0.32, 0.20),
        subsurface_color=sss_hex,
    )


def eye_sclera_material(
    *,
    name: str = "eye_sclera",
    textures: dict[str, str] | None = None,
) -> PBRMaterial:
    """Create an off-white ocular sclera material with tear-film clearcoat and subsurface scatter."""
    sclera_hex = "#E0D6C8"  # warm ivory; pure white reads cartoon (Neon/Helium)
    return PBRMaterial(
        name=name,
        color_hex=sclera_hex,
        base_color_linear=_hex_to_linear_rgba(sclera_hex),
        roughness=0.22,
        metallic=0.0,
        ior=1.40,
        specular_factor=0.50,
        clearcoat=0.35,
        clearcoat_roughness=0.06,
        subsurface_weight=0.35,
        subsurface_radius_mm=(0.8, 0.35, 0.28),
        subsurface_color="#D99B8C",
        textures=dict(textures) if textures else {},
    )


def eye_iris_material(
    eye_hex: str = "#3A5F4B",
    *,
    name: str = "eye_iris",
    textures: dict[str, str] | None = None,
) -> PBRMaterial:
    """Create a deep fibrous iris material."""
    r, g, b = hex_to_srgb(eye_hex)
    norm_hex = srgb_to_hex(r, g, b)
    return PBRMaterial(
        name=name,
        color_hex=norm_hex,
        base_color_linear=_hex_to_linear_rgba(norm_hex),
        roughness=0.62,
        metallic=0.0,
        ior=1.42,
        specular_factor=0.08,
        subsurface_weight=0.18,
        subsurface_radius_mm=(0.45, 0.35, 0.25),
        anisotropy=0.25,
        textures=dict(textures) if textures else {},
    )


def eye_cornea_material(*, name: str = "eye_cornea") -> PBRMaterial:
    """Create a transparent refractive ocular cornea material."""
    return PBRMaterial(
        name=name,
        color_hex="#FFFFFF",
        base_color_linear=(1.0, 1.0, 1.0, 0.08),
        roughness=0.02,
        metallic=0.0,
        ior=1.376,
        specular_factor=0.90,
        clearcoat=1.0,
        clearcoat_roughness=0.01,
        transmission=0.92,
        alpha_mode="BLEND",
    )


def hair_material(
    hair_hex: str = "#2B211B",
    *,
    name: str = "hair",
    anisotropy: float = 0.82,
    textures: dict[str, str] | None = None,
) -> PBRMaterial:
    """Create an anisotropic keratin hair material with secondary sheen."""
    r, g, b = hex_to_srgb(hair_hex)
    norm_hex = srgb_to_hex(r, g, b)
    tex = dict(textures) if textures else {}
    sheen = (
        round(_clamp(srgb_to_linear(r) * 0.30 + 0.03), 4),
        round(_clamp(srgb_to_linear(g) * 0.30 + 0.025), 4),
        round(_clamp(srgb_to_linear(b) * 0.30 + 0.02), 4),
    )
    has_alpha = "alpha" in tex
    return PBRMaterial(
        name=name,
        color_hex=norm_hex,
        base_color_linear=_hex_to_linear_rgba(norm_hex),
        roughness=0.62,
        metallic=0.0,
        ior=1.55,
        specular_factor=0.28,
        sheen_color=sheen,
        sheen_roughness=0.32,
        anisotropy=round(_clamp(anisotropy, -1.0, 1.0), 4),
        alpha_mode="MASK" if has_alpha else "OPAQUE",
        alpha_cutoff=0.45,
        textures=tex,
    )


def teeth_material(*, name: str = "teeth") -> PBRMaterial:
    """Create a warm tooth enamel material."""
    teeth_hex = "#EFEAD8"
    return PBRMaterial(
        name=name,
        color_hex=teeth_hex,
        base_color_linear=_hex_to_linear_rgba(teeth_hex),
        roughness=0.18,
        metallic=0.0,
        ior=1.62,
        specular_factor=0.65,
        clearcoat=0.70,
        clearcoat_roughness=0.08,
        subsurface_weight=0.25,
        subsurface_radius_mm=(0.70, 0.55, 0.35),
        subsurface_color="#E8D5B7",
    )


_FABRIC_SPECS: dict[str, dict[str, float]] = {
    "twill": {
        "roughness": 0.74,
        "sheen_strength": 0.38,
        "sheen_roughness": 0.58,
        "specular_factor": 0.36,
        "anisotropy": 0.15,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.3,
        "ior": 1.48,
    },
    "denim": {
        "roughness": 0.82,
        "sheen_strength": 0.42,
        "sheen_roughness": 0.66,
        "specular_factor": 0.30,
        "anisotropy": 0.20,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.3,
        "ior": 1.48,
    },
    "wool": {
        "roughness": 0.90,
        "sheen_strength": 0.65,
        "sheen_roughness": 0.78,
        "specular_factor": 0.20,
        "anisotropy": 0.0,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.3,
        "ior": 1.54,
    },
    "knit": {
        "roughness": 0.86,
        "sheen_strength": 0.58,
        "sheen_roughness": 0.72,
        "specular_factor": 0.24,
        "anisotropy": 0.0,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.3,
        "ior": 1.50,
    },
    "silk": {
        "roughness": 0.32,
        "sheen_strength": 0.50,
        "sheen_roughness": 0.26,
        "specular_factor": 0.68,
        "anisotropy": 0.62,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.2,
        "ior": 1.54,
    },
    "cotton": {
        "roughness": 0.84,
        "sheen_strength": 0.48,
        "sheen_roughness": 0.68,
        "specular_factor": 0.28,
        "anisotropy": 0.0,
        "clearcoat": 0.0,
        "clearcoat_roughness": 0.3,
        "ior": 1.50,
    },
    "leather": {
        "roughness": 0.44,
        "sheen_strength": 0.0,
        "sheen_roughness": 0.50,
        "specular_factor": 0.58,
        "anisotropy": 0.0,
        "clearcoat": 0.18,
        "clearcoat_roughness": 0.35,
        "ior": 1.50,
    },
}


def fabric_material(
    color_hex: str = "#334E6E",
    *,
    name: str = "garment",
    weave: str = "twill",
    textures: dict[str, str] | None = None,
) -> PBRMaterial:
    """Create a woven textile or leather PBR material."""
    r, g, b = hex_to_srgb(color_hex)
    norm_hex = srgb_to_hex(r, g, b)
    weave_key = weave.strip().lower()
    spec = _FABRIC_SPECS.get(weave_key, _FABRIC_SPECS["twill"])

    sheen_strength = spec["sheen_strength"]
    if sheen_strength > 0.0:
        rl = srgb_to_linear(r)
        gl = srgb_to_linear(g)
        bl = srgb_to_linear(b)
        sheen_color = (
            round(_clamp((rl * 0.55 + 0.45) * sheen_strength), 4),
            round(_clamp((gl * 0.55 + 0.45) * sheen_strength), 4),
            round(_clamp((bl * 0.55 + 0.45) * sheen_strength), 4),
        )
    else:
        sheen_color = (0.0, 0.0, 0.0)

    return PBRMaterial(
        name=name,
        color_hex=norm_hex,
        base_color_linear=_hex_to_linear_rgba(norm_hex),
        roughness=spec["roughness"],
        metallic=0.0,
        ior=spec["ior"],
        specular_factor=spec["specular_factor"],
        clearcoat=spec["clearcoat"],
        clearcoat_roughness=spec["clearcoat_roughness"],
        sheen_color=sheen_color,
        sheen_roughness=spec["sheen_roughness"],
        anisotropy=spec["anisotropy"],
        fabric_pattern=weave_key,
        uv_repeat=10.0,
        textures=dict(textures) if textures else {},
    )


# ---------------------------------------------------------------------------
# 6. Fast Deterministic Noise & Procedural Texture Bakers
# ---------------------------------------------------------------------------


def _validate_resolution(resolution: int) -> None:
    if resolution < 4:
        raise ValueError(f"Texture resolution must be >= 4, got {resolution}")


def _splitmix32(state: int) -> int:
    x = (state + 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def _make_grid_noise_2d(
    resolution: int,
    grid_n: int,
    seed: int,
    *,
    periodic: bool = True,
) -> list[float]:
    """Generate a smooth bilinear value-noise field in ``[0, 1]`` of length ``resolution^2``."""
    g = max(2, grid_n)
    grid = [0.0] * (g * g)
    inv_max = 1.0 / 4294967295.0
    s = (seed * 747796405 + 2891336453) & 0xFFFFFFFF
    for idx in range(g * g):
        x = (s + idx + 0x9E3779B9) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        s = (x ^ (x >> 16)) & 0xFFFFFFFF
        grid[idx] = s * inv_max

    scale = g / float(resolution)
    x_params: list[tuple[int, int, float, float]] = []
    for x in range(resolution):
        gx = x * scale
        ix = int(gx)
        fx = gx - ix
        fx = fx * fx * (3.0 - 2.0 * fx)
        if periodic:
            ix0 = ix % g
            ix1 = (ix0 + 1) % g
        else:
            ix0 = ix if ix < g - 1 else g - 1
            ix1 = ix0 + 1 if ix0 + 1 < g else g - 1
        x_params.append((ix0, ix1, 1.0 - fx, fx))

    out: list[float] = []
    extend = out.extend
    for y in range(resolution):
        gy = y * scale
        iy = int(gy)
        fy = gy - iy
        fy = fy * fy * (3.0 - 2.0 * fy)
        if periodic:
            iy0 = iy % g
            iy1 = (iy0 + 1) % g
        else:
            iy0 = iy if iy < g - 1 else g - 1
            iy1 = iy0 + 1 if iy0 + 1 < g else g - 1
        r0 = grid[iy0 * g : (iy0 + 1) * g]
        r1 = grid[iy1 * g : (iy1 + 1) * g]
        one_m_fy = 1.0 - fy
        rv = [a * one_m_fy + b * fy for a, b in zip(r0, r1)]
        extend([rv[x0] * w0 + rv[x1] * w1 for x0, x1, w0, w1 in x_params])
    return out


def _upsample_field_2d(field: list[float], src_res: int, dst_res: int, *, periodic: bool = True) -> list[float]:
    """Bilinearly upsample a square scalar field from ``src_res`` to ``dst_res``."""
    if src_res == dst_res:
        return field
    g = src_res
    scale = g / float(dst_res)
    x_params: list[tuple[int, int, float, float]] = []
    for x in range(dst_res):
        gx = x * scale
        ix = int(gx)
        fx = gx - ix
        if periodic:
            ix0 = ix % g
            ix1 = (ix0 + 1) % g
        else:
            ix0 = ix if ix < g - 1 else g - 1
            ix1 = ix0 + 1 if ix0 + 1 < g else g - 1
        x_params.append((ix0, ix1, 1.0 - fx, fx))

    out: list[float] = []
    extend = out.extend
    for y in range(dst_res):
        gy = y * scale
        iy = int(gy)
        fy = gy - iy
        if periodic:
            iy0 = iy % g
            iy1 = (iy0 + 1) % g
        else:
            iy0 = iy if iy < g - 1 else g - 1
            iy1 = iy0 + 1 if iy0 + 1 < g else g - 1
        r0 = field[iy0 * g : (iy0 + 1) * g]
        r1 = field[iy1 * g : (iy1 + 1) * g]
        one_m_fy = 1.0 - fy
        rv = [a * one_m_fy + b * fy for a, b in zip(r0, r1)]
        extend([rv[x0] * w0 + rv[x1] * w1 for x0, x1, w0, w1 in x_params])
    return out


def _heightfield_to_normal_png(
    height: list[float],
    resolution: int,
    strength: float,
    *,
    periodic: bool = True,
) -> bytes:
    """Convert a scalar heightfield into a tangent-space normal map PNG."""
    res = resolution
    res_m1 = res - 1
    n_pix = res * res
    rgba = bytearray(n_pix * 4)
    rgba[3::4] = b"\xff" * n_pix
    _sqrt = math.sqrt
    half_255 = 127.5
    st = strength

    r_vals: list[int] = []
    g_vals: list[int] = []
    b_vals: list[int] = []
    r_app = r_vals.append
    g_app = g_vals.append
    b_app = b_vals.append

    for y in range(res):
        if periodic:
            ym = (y - 1) % res
            yp = (y + 1) % res
        else:
            ym = y - 1 if y > 0 else 0
            yp = y + 1 if y < res_m1 else res_m1
        row = y * res
        rc = height[row : row + res]
        rm = height[ym * res : ym * res + res]
        rp = height[yp * res : yp * res + res]
        if periodic:
            r_left = [rc[-1]] + rc[:-1]
            r_right = rc[1:] + [rc[0]]
        else:
            r_left = [rc[0]] + rc[:-1]
            r_right = rc[1:] + [rc[-1]]

        for hl, hr, hu, hd in zip(r_left, r_right, rm, rp):
            nx = (hl - hr) * st
            ny = (hu - hd) * st
            inv_len = half_255 / _sqrt(nx * nx + ny * ny + 1.0)
            r = int(nx * inv_len + half_255)
            g = int(ny * inv_len + half_255)
            b = int(inv_len + half_255)
            r_app(0 if r < 0 else (255 if r > 255 else r))
            g_app(0 if g < 0 else (255 if g > 255 else g))
            b_app(0 if b < 0 else (255 if b > 255 else b))

    rgba[0::4] = bytes(r_vals)
    rgba[1::4] = bytes(g_vals)
    rgba[2::4] = bytes(b_vals)
    return encode_png_rgba(res, res, bytes(rgba))


def _worley_pore_field(res: int, cells: int, seed: int) -> list[float]:
    """Periodic Worley F1 pore-pit field in [0, 1] (1 at pore centre).

    Adapted from the Gemini round-1 Carbon/Neon cellular-pore code:
    deterministic integer hash per cell, 3x3 neighbourhood, cell indices
    wrapped modulo ``cells`` so the baked tile remains seamless. Cell
    points are precomputed once; the per-pixel loop is plain distance
    checks (the bake has a 0.30 s budget at 256x256).
    """
    pts: list[list[tuple[float, float]]] = []
    for cy in range(cells):
        row_pts = []
        for cx in range(cells):
            h = (cx * 374761393 + cy * 668265263 + seed * 974634211) & 0xFFFFFFFF
            h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
            row_pts.append(((h & 0xFFFF) / 65535.0,
                            ((h >> 16) & 0xFFFF) / 65535.0))
        pts.append(row_pts)
    field = [0.0] * (res * res)
    scale = cells / float(res)
    sqrt = math.sqrt
    for y in range(res):
        fy = (y + 0.5) * scale
        iy = int(fy)
        rows = [(iy + dy, pts[(iy + dy) % cells]) for dy in (-1, 0, 1)]
        base = y * res
        for x in range(res):
            fx = (x + 0.5) * scale
            ix = int(fx)
            best = 9.0
            for cy_abs, row_pts in rows:
                for dx in (-1, 0, 1):
                    cx_abs = ix + dx
                    ox, oy = row_pts[cx_abs % cells]
                    ddx = fx - (cx_abs + ox)
                    ddy = fy - (cy_abs + oy)
                    d = ddx * ddx + ddy * ddy
                    if d < best:
                        best = d
            pit = 1.0 - sqrt(best) * 2.35
            if pit > 0.0:
                field[base + x] = pit * pit
    return field


def bake_skin_texture_set(
    skin_hex: str,
    *,
    age: float = 30.0,
    freckles: float = 0.1,
    melanin: float | None = None,
    hemoglobin: float = 0.22,
    resolution: int = 128,
    seed: int = 42,
) -> dict[str, bytes]:
    """Bake procedural skin albedo, tangent normal, ORM, and subsurface mask PNGs."""
    _validate_resolution(resolution)
    res = resolution

    chromo = hex_to_chromophores(skin_hex)
    if melanin is not None:
        base_r, base_g, base_b = chromophore_skin_rgb(
            melanin, hemoglobin, chromo["carotenoid"]
        )
    else:
        base_r, base_g, base_b = hex_to_srgb(skin_hex)

    hb_bias = _clamp(hemoglobin, _HEMOGLOBIN_BOUNDS[0], _HEMOGLOBIN_BOUNDS[1]) - 0.22
    hb_pos = hb_bias if hb_bias > 0.0 else 0.0
    age_norm = _clamp((age - 22.0) / 55.0, 0.0, 1.0)
    freckle_amt = _clamp(freckles, 0.0, 1.0)
    freckle_thresh = 1.0 - 0.34 * freckle_amt
    inv_fk_span = (0.32 * freckle_amt) / max(0.05, 1.0 - freckle_thresh) if freckle_amt > 0.0 else 0.0

    low_n = _make_grid_noise_2d(res, 10, seed + 11, periodic=True)
    mid_n = _make_grid_noise_2d(res, 24, seed + 37, periodic=True)
    pore_n = _make_grid_noise_2d(res, min(64, max(16, res // 3)), seed + 97, periodic=True)
    pore_cells = max(16, res // 3)
    # Pore field at reduced resolution, nearest-upsampled: pores span
    # several texels, and the 256 bake budget is 0.30 s.
    half = max(32, res // 8) if res >= 256 else max(32, res // 2)
    wa_half = _worley_pore_field(
        half, max(8, round(pore_cells * half / res)), seed + 97)
    wb_half = _worley_pore_field(
        half, max(16, round(pore_cells * 2 * half / res)), seed + 131)
    worley = [0.0] * (res * res)
    for yy in range(res):
        src = (yy * half // res) * half
        dst = yy * res
        if res % half == 0:
            rep_n = res // half
            worley[dst:dst + res] = [
                wa_half[src + i] + 0.35 * wb_half[src + i]
                for i in range(half) for _ in range(rep_n)]
        else:
            for xx in range(res):
                si = src + (xx * half // res)
                worley[dst + xx] = wa_half[si] + 0.35 * wb_half[si]

    n_pix = res * res
    opaque_alpha = b"\xff" * n_pix
    albedo = bytearray(n_pix * 4)
    orm = bytearray(n_pix * 4)
    sss = bytearray(n_pix * 4)
    albedo[3::4] = opaque_alpha
    orm[3::4] = opaque_alpha
    sss[3::4] = opaque_alpha

    inv_res = 1.0 / float(res)
    two_pi = 2.0 * math.pi
    _sin = math.sin
    _exp = math.exp

    u_arr = [(x + 0.5) * inv_res for x in range(res)]
    tzone_x = [_exp(-(((u - 0.5) / 0.18) ** 2)) for u in u_arr]
    cheek_x = [_exp(-(((abs(u - 0.5) - 0.24) / 0.14) ** 2)) for u in u_arr]
    wrinkle_phase_x = [0.3 * _sin(u * two_pi * 2.0) for u in u_arr]
    wrinkle_mod_x = [0.65 + 0.35 * _sin(u * two_pi * 3.0) for u in u_arr]

    base_r_255 = base_r * 255.0
    base_g_255 = base_g * 255.0
    base_b_255 = base_b * 255.0
    ck_hb_coeff = 0.032 + 0.08 * hb_pos
    hb_const = hb_bias * 0.18
    rough_age = 0.45 + 0.05 * age_norm
    sss_age = 0.55 - 0.12 * age_norm
    max_fk = 0.32 * freckle_amt
    has_freckles = freckle_amt > 0.0

    alb_r: list[int] = []
    alb_g: list[int] = []
    alb_b: list[int] = []
    orm_r: list[int] = []
    orm_g: list[int] = []
    sss_r_list: list[int] = []
    sss_g_list: list[int] = []
    sss_b_list: list[int] = []
    height: list[float] = []

    alb_r_a = alb_r.append
    alb_g_a = alb_g.append
    alb_b_a = alb_b.append
    orm_r_a = orm_r.append
    orm_g_a = orm_g.append
    sss_r_a = sss_r_list.append
    sss_g_a = sss_g_list.append
    sss_b_a = sss_b_list.append
    h_a = height.append

    for y in range(res):
        v = (y + 0.5) * inv_res
        tzone_y = _exp(-(((v - 0.42) / 0.26) ** 2))
        cheek_y = _exp(-(((v - 0.56) / 0.18) ** 2))
        fk_band = 0.65 + 0.35 * _exp(-(((v - 0.50) / 0.24) ** 2))
        langer_base = _sin(v * two_pi * 14.0)
        wrinkle_band = _exp(-(((v - 0.24) / 0.12) ** 2)) + 0.7 * _exp(
            -(((v - 0.62) / 0.14) ** 2)
        )
        wrinkle_row = 0.18 * _sin(v * two_pi * 9.0) * wrinkle_band * age_norm
        # Anatomical zones (Neon-Medium/Helium-Medium): forehead slightly
        # warmer/shinier, jaw/neck cooler and less saturated.
        forehead_zone = _exp(-(((v - 0.18) / 0.16) ** 2))
        jaw_zone = _exp(-(((v - 0.82) / 0.14) ** 2))

        row = y * res
        end = row + res
        fk_shift = ((y + res // 3) % res) * res

        for xi, (ln, mn, fk_raw, tzx, ckx, wpx, wmx) in enumerate(zip(
            low_n[row:end],
            mid_n[row:end],
            pore_n[fk_shift : fk_shift + res],
            tzone_x,
            cheek_x,
            wrinkle_phase_x,
            wrinkle_mod_x,
        )):
            tz = tzx * tzone_y
            ck = ckx * cheek_y

            pore_depth = worley[row + xi] * (0.16 + 0.14 * tz + 0.06 * ck)

            wrinkle = wrinkle_row * wmx
            h_a(0.55 + 0.08 * mn - pore_depth + 0.045 * (langer_base + wpx) * (0.5 + 0.5 * mn) - wrinkle)

            m_var = (ln - 0.5) * 0.045 + (mn - 0.5) * 0.022
            hb_var = (mn - 0.5) * 0.028 + ck * ck_hb_coeff + hb_const

            if has_freckles:
                fv = (fk_raw * 0.65 + mn * 0.35) * fk_band
                if fv > freckle_thresh:
                    fk_dark = (fv - freckle_thresh) * inv_fk_span
                    if fk_dark > max_fk:
                        fk_dark = max_fk
                else:
                    fk_dark = 0.0
            else:
                fk_dark = 0.0

            cavity = pore_depth * 0.35 + (wrinkle * 0.45 if wrinkle > 0.0 else 0.0)
            if cavity > 0.28:
                cavity = 0.28

            ri = int(base_r_255 * (1.0 - m_var * 0.65 + hb_var * 0.42 - fk_dark * 0.72 - cavity * 0.40 + 0.020 * forehead_zone - 0.012 * jaw_zone))
            gi = int(base_g_255 * (1.0 - m_var * 0.90 - hb_var * 0.55 - fk_dark * 1.05 - cavity * 0.48 + 0.006 * forehead_zone - 0.004 * jaw_zone))
            bi = int(base_b_255 * (1.0 - m_var * 1.15 - hb_var * 0.38 - fk_dark * 1.25 - cavity * 0.55 - 0.010 * forehead_zone + 0.014 * jaw_zone))
            alb_r_a(0 if ri < 0 else (255 if ri > 255 else ri))
            alb_g_a(0 if gi < 0 else (255 if gi > 255 else gi))
            alb_b_a(0 if bi < 0 else (255 if bi > 255 else bi))

            ao_i = int((1.0 - cavity * 0.85) * 255.0)
            rough_i = int((rough_age - 0.10 * tz + 0.06 * ck - 0.05 * forehead_zone + 0.04 * jaw_zone + (mn - 0.5) * 0.06 + cavity * 0.12) * 255.0)
            orm_r_a(0 if ao_i < 0 else (255 if ao_i > 255 else ao_i))
            orm_g_a(40 if rough_i < 40 else (235 if rough_i > 235 else rough_i))

            sss_w = sss_age + 0.25 * ck + 0.15 * tz + 0.08 * ln
            sr = int(sss_w * 255.0)
            sg = int(sss_w * 114.75)
            sb = int(sss_w * 76.5)
            sss_r_a(0 if sr < 0 else (255 if sr > 255 else sr))
            sss_g_a(0 if sg < 0 else (255 if sg > 255 else sg))
            sss_b_a(0 if sb < 0 else (255 if sb > 255 else sb))

    albedo[0::4] = bytes(alb_r)
    albedo[1::4] = bytes(alb_g)
    albedo[2::4] = bytes(alb_b)
    orm[0::4] = bytes(orm_r)
    orm[1::4] = bytes(orm_g)
    sss[0::4] = bytes(sss_r_list)
    sss[1::4] = bytes(sss_g_list)
    sss[2::4] = bytes(sss_b_list)

    return {
        "skin_albedo": encode_png_rgba(res, res, bytes(albedo)),
        "skin_normal": _heightfield_to_normal_png(height, res, strength=4.6, periodic=True),
        "skin_orm": encode_png_rgba(res, res, bytes(orm)),
        "skin_sss": encode_png_rgba(res, res, bytes(sss)),
    }


def bake_eye_texture_set(
    eye_hex: str,
    *,
    pupil_dilation: float = 0.35,
    resolution: int = 128,
    seed: int = 42,
) -> dict[str, bytes]:
    """Bake procedural iris and sclera PNG textures."""
    _validate_resolution(resolution)
    res = resolution

    ir0, ig0, ib0 = hex_to_srgb(eye_hex)
    pupil_r = _clamp(0.14 + _clamp(pupil_dilation) * 0.36, 0.14, 0.52)
    collarette_r = pupil_r + (1.0 - pupil_r) * 0.32

    ang_n = 512
    fiber_lut = [0.0] * ang_n
    crypt_lut = [0.0] * ang_n
    collar_lut = [0.0] * ang_n
    two_pi = 2.0 * math.pi
    _sin = math.sin
    _cos = math.cos
    _hypot = math.hypot
    _atan2 = math.atan2

    s = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF
    phases = []
    for k in range(8):
        s = _splitmix32(s + k * 17)
        phases.append((s / 4294967295.0) * two_pi)

    for i in range(ang_n):
        ang = (i / float(ang_n)) * two_pi
        fiber_lut[i] = (
            0.38 * _sin(ang * 29.0 + phases[0])
            + 0.28 * _sin(ang * 53.0 + phases[1])
            + 0.20 * _sin(ang * 89.0 + phases[2])
            + 0.14 * _sin(ang * 137.0 + phases[3])
        )
        crypt_lut[i] = 0.55 * _sin(ang * 17.0 + phases[4]) + 0.45 * _cos(ang * 31.0 + phases[5])
        collar_lut[i] = 0.032 * _sin(ang * 7.0 + phases[6]) + 0.018 * _sin(ang * 13.0 + phases[7])

    fleck_n = _make_grid_noise_2d(res, max(16, res // 4), seed + 211, periodic=False)
    n_pix = res * res
    opaque_alpha = bytes([255]) * n_pix
    iris_rgba = bytearray(n_pix * 4)
    iris_rgba[3::4] = opaque_alpha

    inv_half = 2.0 / float(res)
    ang_scale = ang_n / two_pi
    ang_mask = ang_n - 1
    edge_soft = max(0.015, 2.0 / float(res))
    pupil_inner = pupil_r - edge_soft
    pupil_outer = pupil_r + edge_soft
    inv_pupil_band = 1.0 / (2.0 * edge_soft)

    warm_r = _clamp(ir0 * 0.90 + 0.10)
    warm_g = _clamp(ig0 * 0.88 + 0.05)
    warm_b = _clamp(ib0 * 0.65 + 0.04)

    limb_r = ir0 * 0.22
    limb_g = ig0 * 0.22
    limb_b = ib0 * 0.26

    sclera_r, sclera_g, sclera_b = hex_to_srgb("#E0D6C8")
    sr_byte = int(sclera_r * 255.0)
    sg_byte = int(sclera_g * 255.0)
    sb_byte = int(sclera_b * 255.0)

    dx_arr = [(x + 0.5) * inv_half - 1.0 for x in range(res)]
    dst = 0
    for y in range(res):
        dy = (y + 0.5) * inv_half - 1.0
        fk_row = fleck_n[y * res : (y + 1) * res]
        for x in range(res):
            dx = dx_arr[x]
            rad = _hypot(dx, dy)

            if rad <= pupil_inner:
                iris_rgba[dst] = 6
                iris_rgba[dst + 1] = 6
                iris_rgba[dst + 2] = 8
                dst += 4
                continue

            if rad >= 0.995:
                iris_rgba[dst] = sr_byte
                iris_rgba[dst + 1] = sg_byte
                iris_rgba[dst + 2] = sb_byte
                dst += 4
                continue

            ang = _atan2(dy, dx)
            if ang < 0.0:
                ang += two_pi
            ai = int(ang * ang_scale) & ang_mask
            fib = fiber_lut[ai]
            col_r = collarette_r + collar_lut[ai]

            fiber_mod = 1.0 + 0.26 * fib + 0.10 * _sin((rad * 18.0 + fib * 1.4) * 1.8) + 0.08 * crypt_lut[ai]

            if rad < col_r:
                span = col_r - pupil_r
                t_col = (rad - pupil_r) / (span if span > 0.02 else 0.02)
                t_warm = 0.65 * (1.0 - t_col * 0.45)
            else:
                span = 0.88 - col_r
                dist_col = (rad - col_r) / (span if span > 0.02 else 0.02)
                t_warm = 0.35 * (1.0 - dist_col * 1.8)
                if t_warm < 0.0:
                    t_warm = 0.0

            one_m_tw = 1.0 - t_warm
            rr = (ir0 * one_m_tw + warm_r * t_warm) * fiber_mod
            gg = (ig0 * one_m_tw + warm_g * t_warm) * fiber_mod
            bb = (ib0 * one_m_tw + warm_b * t_warm) * fiber_mod

            d_ridge = rad - col_r
            if d_ridge < 0.0:
                d_ridge = -d_ridge
            if d_ridge < 0.045:
                ridge = (1.0 - d_ridge / 0.045) * 0.07
                rr += ridge * 0.95
                gg += ridge * 0.80
                bb += ridge * 0.55

            fn = fk_row[x]
            if fn > 0.78 and pupil_r + 0.04 < rad < 0.84:
                fk = (fn - 0.78) * 2.2
                rr = rr * (1.0 - fk * 0.45) + 0.24 * fk * 0.45
                gg = gg * (1.0 - fk * 0.58) + 0.14 * fk * 0.58
                bb = bb * (1.0 - fk * 0.68) + 0.07 * fk * 0.68

            if rad > 0.80:
                t_limb = (rad - 0.80) / 0.16
                if t_limb > 1.0:
                    t_limb = 1.0
                t_limb *= t_limb
                one_m_tl = 1.0 - t_limb
                rr = rr * one_m_tl + limb_r * t_limb
                gg = gg * one_m_tl + limb_g * t_limb
                bb = bb * one_m_tl + limb_b * t_limb

            if rad < pupil_outer:
                t_p = (rad - pupil_inner) * inv_pupil_band
                if t_p < 0.0:
                    t_p = 0.0
                elif t_p > 1.0:
                    t_p = 1.0
                one_m_tp = 1.0 - t_p
                rr = 0.024 * one_m_tp + rr * t_p
                gg = 0.024 * one_m_tp + gg * t_p
                bb = 0.031 * one_m_tp + bb * t_p

            if rad > 0.955:
                t_s = (rad - 0.955) * 25.0
                if t_s > 1.0:
                    t_s = 1.0
                one_m_ts = 1.0 - t_s
                rr = rr * one_m_ts + sclera_r * t_s
                gg = gg * one_m_ts + sclera_g * t_s
                bb = bb * one_m_ts + sclera_b * t_s

            ri = int(rr * 255.0)
            gi = int(gg * 255.0)
            bi = int(bb * 255.0)
            iris_rgba[dst] = 0 if ri < 0 else (255 if ri > 255 else ri)
            iris_rgba[dst + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
            iris_rgba[dst + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)
            dst += 4

    # Sclera texture: warm ivory #E0D6C8, faint peripheral capillaries, upper-lid shadow gradient.
    vein_buf = [0.0] * n_pix
    vs = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
    for v_idx in range(14):
        vs = _splitmix32(vs + v_idx * 31)
        side = -1.0 if (v_idx & 1) == 0 else 1.0
        start_y = 0.18 + ((vs & 0xFFFF) / 65535.0) * 0.64
        start_x = 0.02 if side < 0 else 0.98
        vs = _splitmix32(vs + 7)
        angle = (0.0 if side < 0 else math.pi) + (((vs & 0xFFFF) / 65535.0) - 0.5) * 0.75
        length = 0.18 + (((vs >> 16) & 0xFFFF) / 65535.0) * 0.24

        branches = [(start_x, start_y, angle, length, 0.55)]
        steps = max(18, res // 2)
        for bx, by, bang, blen, bstrength in branches:
            cx, cy, cang = bx, by, bang
            step_len = blen / float(steps)
            for st in range(steps):
                t = st / float(steps)
                vs = _splitmix32(vs + st * 13)
                cang += (((vs & 0xFFFF) / 65535.0) - 0.5) * 0.22
                cx += _cos(cang) * step_len
                cy += _sin(cang) * step_len
                px = int(cx * res)
                py = int(cy * res)
                if 0 <= px < res and 0 <= py < res:
                    fade = bstrength * (1.0 - t)
                    p_idx = py * res + px
                    if fade > vein_buf[p_idx]:
                        vein_buf[p_idx] = fade
                    if px + 1 < res and fade * 0.45 > vein_buf[p_idx + 1]:
                        vein_buf[p_idx + 1] = fade * 0.45
                if st == steps // 2 and len(branches) == 1:
                    fork_ang = cang + (0.45 if (vs & 1) else -0.45)
                    branches.append((cx, cy, fork_ang, blen * 0.48, bstrength * 0.65))

    sclera_noise = _make_grid_noise_2d(res, 12, seed + 307, periodic=False)
    sclera_rgba = bytearray(n_pix * 4)
    sclera_rgba[3::4] = opaque_alpha
    inv_res = 1.0 / float(res)
    sr0 = sclera_r * 255.0
    sg0 = sclera_g * 255.0
    sb0 = sclera_b * 255.0
    periph_arr = [max(0.0, abs((x + 0.5) * inv_res - 0.5) * 2.0 - 0.45) * 0.18 for x in range(res)]

    dst = 0
    for y in range(res):
        v = (y + 0.5) * inv_res
        lid_ao = 1.0 - 0.16 * (((0.26 - v) / 0.26) ** 1.6) if v < 0.26 else 1.0
        sr_l = sr0 * lid_ao
        sg_l = sg0 * lid_ao
        sb_l = sb0 * lid_ao
        row = y * res
        end = row + res
        for pp, sn, vb in zip(periph_arr, sclera_noise[row:end], vein_buf[row:end]):
            grain = (sn - 0.5) * 0.03
            cap = vb * 0.34
            ri = int(sr_l * (1.0 + grain + pp * 0.12) + cap * 18.0)
            gi = int(sg_l * (1.0 + grain - pp * 0.35 - cap * 0.42))
            bi = int(sb_l * (1.0 + grain - pp * 0.32 - cap * 0.36))
            sclera_rgba[dst] = 0 if ri < 0 else (245 if ri > 245 else ri)
            sclera_rgba[dst + 1] = 0 if gi < 0 else (242 if gi > 242 else gi)
            sclera_rgba[dst + 2] = 0 if bi < 0 else (238 if bi > 238 else bi)
            dst += 4

    return {
        "eye_iris": encode_png_rgba(res, res, bytes(iris_rgba)),
        "eye_sclera": encode_png_rgba(res, res, bytes(sclera_rgba)),
    }


def bake_hair_card_atlas(
    hair_hex: str,
    *,
    graying: float = 0.0,
    resolution: int = 128,
    seed: int = 42,
) -> dict[str, bytes]:
    """Bake procedural hair card albedo, tapered strand alpha, and flow tangent PNGs."""
    _validate_resolution(resolution)
    res = resolution

    hr0, hg0, hb0 = hex_to_srgb(hair_hex)
    gray_amt = _clamp(graying, 0.0, 1.0)
    gray_r, gray_g, gray_b = (0.83, 0.82, 0.80)

    num_strands = max(32, res)
    strand_tint = [1.0] * num_strands
    strand_warm = [0.0] * num_strands
    strand_gray = [False] * num_strands
    strand_tip = [0.9] * num_strands
    strand_cos_p = [1.0] * num_strands
    strand_sin_p = [0.0] * num_strands
    strand_amp = [0.0] * num_strands
    strand_gap = [1.0] * num_strands

    s = (seed * 747796405 + 1442695041) & 0xFFFFFFFF
    inv_u32 = 1.0 / 4294967295.0
    two_pi = 2.0 * math.pi
    _sin = math.sin
    _cos = math.cos
    _sqrt = math.sqrt

    for i in range(num_strands):
        s = _splitmix32(s + i * 19 + 1)
        r1 = s * inv_u32
        s = _splitmix32(s + 3)
        r2 = s * inv_u32
        s = _splitmix32(s + 5)
        r3 = s * inv_u32
        s = _splitmix32(s + 7)
        r4 = s * inv_u32

        strand_tint[i] = 0.80 + 0.40 * r1
        strand_warm[i] = (r2 - 0.5) * 0.08
        strand_gray[i] = r3 < gray_amt
        edge_pos = abs((i + 0.5) / float(num_strands) - 0.5) * 2.0
        strand_tip[i] = _clamp(0.97 - 0.20 * (edge_pos * edge_pos) - 0.14 * r4, 0.58, 0.99)
        ph = r2 * two_pi
        strand_cos_p[i] = _cos(ph)
        strand_sin_p[i] = _sin(ph)
        strand_amp[i] = (0.008 + 0.012 * r1) * 3.0
        strand_gap[i] = 0.30 if (i % 7 == 0 and r4 > 0.35) else 1.0

    n_pix = res * res
    albedo = bytearray(n_pix * 4)
    alpha_img = bytearray(n_pix * 4)
    tangent = bytearray(n_pix * 4)
    tangent[3::4] = bytes([255]) * n_pix

    # 256-entry lookup table for sin(frac * pi) strand cylindrical cross-section.
    prof_lut = [_sin((k / 255.0) * math.pi) for k in range(256)]
    inv_res = 1.0 / float(res)
    u_arr = [(x + 0.5) * inv_res for x in range(res)]
    edge_arr = [1.0 if min(u, 1.0 - u) >= 0.08 else (min(u, 1.0 - u) / 0.08) for u in u_arr]

    freq_v = two_pi * 1.5
    max_si = num_strands - 1
    hr_255 = hr0 * 255.0
    hg_255 = hg0 * 255.0
    hb_255 = hb0 * 255.0
    gr_255 = gray_r * 255.0
    gg_255 = gray_g * 255.0
    gb_255 = gray_b * 255.0

    dst = 0
    for y in range(res):
        v = (y + 0.5) * inv_res
        root_tip = 0.78 + 0.34 * (v ** 0.75)
        root_alpha = 1.0 if v >= 0.06 else (v / 0.06)
        wave_shift = 0.014 * _sin(v * freq_v) * v
        tx_base = 0.014 * freq_v * _cos(v * freq_v) * v
        cv2 = _cos(v * two_pi * 2.0)
        sv2 = _sin(v * two_pi * 2.0)
        gap_t = 0.0 if v <= 0.35 else (1.0 if v >= 0.80 else (v - 0.35) / 0.45)

        for x in range(res):
            sf = (u_arr[x] + wave_shift) * num_strands
            si = int(sf)
            frac = sf - si
            if si < 0:
                si = 0
                frac = 0.0
            elif si > max_si:
                si = max_si
                frac = 0.999

            sp = prof_lut[int(frac * 255.0)]
            tip_v = strand_tip[si]
            if v >= tip_v:
                ai = 0
            else:
                tip_taper = (tip_v - v) * 6.25
                if tip_taper > 1.0:
                    tip_taper = 1.0
                gap_mod = strand_gap[si]
                if gap_mod < 1.0 and gap_t > 0.0:
                    gap_mod = 1.0 - (1.0 - gap_mod) * gap_t
                a_val = root_alpha * edge_arr[x] * tip_taper * gap_mod * (0.35 + 0.65 * sp)
                ai = int(a_val * 255.0)
                if ai < 0:
                    ai = 0
                elif ai > 255:
                    ai = 255

            if strand_gray[si]:
                mul = 0.90 + 0.15 * sp
                ri = int(gr_255 * mul)
                gi = int(gg_255 * mul)
                bi = int(gb_255 * mul)
            else:
                tint = strand_tint[si] * root_tip * (0.86 + 0.22 * sp)
                warm = strand_warm[si]
                ri = int(hr_255 * tint + warm * 102.0)
                gi = int(hg_255 * tint + warm * 38.25)
                bi = int(hb_255 * tint - warm * 63.75)

            albedo[dst] = 0 if ri < 0 else (255 if ri > 255 else ri)
            albedo[dst + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
            albedo[dst + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)
            albedo[dst + 3] = ai

            alpha_img[dst] = ai
            alpha_img[dst + 1] = ai
            alpha_img[dst + 2] = ai
            alpha_img[dst + 3] = ai

            tx = tx_base + strand_amp[si] * (cv2 * strand_cos_p[si] - sv2 * strand_sin_p[si])
            tz = (frac - 0.5) * 0.24
            inv_len = 127.5 / _sqrt(tx * tx + 1.0 + tz * tz)
            tr = int(tx * inv_len + 127.5)
            tg = int(inv_len + 127.5)
            tb = int(tz * inv_len + 127.5)
            tangent[dst] = 0 if tr < 0 else (255 if tr > 255 else tr)
            tangent[dst + 1] = 0 if tg < 0 else (255 if tg > 255 else tg)
            tangent[dst + 2] = 0 if tb < 0 else (255 if tb > 255 else tb)

            dst += 4

    return {
        "hair_albedo": encode_png_rgba(res, res, bytes(albedo)),
        "hair_alpha": encode_png_rgba(res, res, bytes(alpha_img)),
        "hair_tangent": encode_png_rgba(res, res, bytes(tangent)),
    }


def _make_pebble_field(resolution: int, cells: int, seed: int) -> list[float]:
    """Generate a fast periodic cellular pebble heightfield for leather grain."""
    work_res = resolution if resolution <= 96 else 96
    c = max(4, cells)
    pts_x = [0.0] * (c * c)
    pts_y = [0.0] * (c * c)
    s = (seed * 1597334677 + 3812015801) & 0xFFFFFFFF
    inv_u32 = 1.0 / 4294967295.0
    for idx in range(c * c):
        s = _splitmix32(s + idx * 11)
        pts_x[idx] = 0.15 + 0.70 * (s * inv_u32)
        s = _splitmix32(s + 17)
        pts_y[idx] = 0.15 + 0.70 * (s * inv_u32)

    out = [0.0] * (work_res * work_res)
    scale = c / float(work_res)
    _sqrt = math.sqrt
    for y in range(work_res):
        gy = y * scale
        cy = int(gy)
        fy = gy - cy
        row = y * work_res
        ny_rows = [((cy + oy) % c) * c for oy in (-1, 0, 1)]
        for x in range(work_res):
            gx = x * scale
            cx = int(gx)
            fx = gx - cx
            d1 = 10.0
            d2 = 10.0
            nx_vals = ((cx - 1) % c, cx % c, (cx + 1) % c)
            for oy, ny_row in zip((-1, 0, 1), ny_rows):
                for ox, nx in zip((-1, 0, 1), nx_vals):
                    pidx = ny_row + nx
                    dx = ox + pts_x[pidx] - fx
                    dy = oy + pts_y[pidx] - fy
                    d = dx * dx + dy * dy
                    if d < d1:
                        d2 = d1
                        d1 = d
                    elif d < d2:
                        d2 = d
            edge = (_sqrt(d2) - _sqrt(d1)) * 2.2
            out[row + x] = 0.0 if edge < 0.0 else (1.0 if edge > 1.0 else edge)
    return _upsample_field_2d(out, work_res, resolution, periodic=True)


def bake_fabric_texture_set(
    color_hex: str,
    *,
    weave: str = "twill",
    resolution: int = 128,
    seed: int = 42,
) -> dict[str, bytes]:
    """Bake seamlessly tileable procedural fabric albedo, normal, and ORM PNGs."""
    _validate_resolution(resolution)
    res = resolution
    weave_key = weave.strip().lower()
    spec = _FABRIC_SPECS.get(weave_key, _FABRIC_SPECS["twill"])
    base_rough = spec["roughness"]

    r0, g0, b0 = hex_to_srgb(color_hex)
    r0_255 = r0 * 255.0
    g0_255 = g0 * 255.0
    b0_255 = b0 * 255.0
    ecru_r, ecru_g, ecru_b = (218.0, 214.0, 206.0)

    slub_n = _make_grid_noise_2d(res, max(8, res // 8), seed + 53, periodic=True)
    fine_n = _make_grid_noise_2d(res, max(16, res // 3), seed + 127, periodic=True)

    n_pix = res * res
    opaque_alpha = bytes([255]) * n_pix
    albedo = bytearray(n_pix * 4)
    orm = bytearray(n_pix * 4)
    albedo[3::4] = opaque_alpha
    orm[3::4] = opaque_alpha
    height = [0.0] * n_pix

    two_pi = 2.0 * math.pi
    inv_res = 1.0 / float(res)
    _sin = math.sin
    _cos = math.cos

    twill_cycles = max(8, res // 4)
    u_arr = [x * inv_res for x in range(res)]

    normal_strength = 2.8
    weft_field: list[float] | None = None

    # Compute weave heightfield via precomputed 1D trig tables to avoid inner-loop trig calls.
    if weave_key == "denim":
        weft_field = [0.0] * n_pix
        th_u = [0.5 + 0.5 * _sin(u * two_pi * twill_cycles) for u in u_arr]
        u_diag = [u * 2.0 * twill_cycles for u in u_arr]
        for y in range(res):
            vd = y * inv_res * twill_cycles
            row = y * res
            for x in range(res):
                idx = row + x
                diag = u_diag[x] + vd
                phase = diag - int(diag)
                if phase < 0.72:
                    height[idx] = 0.75 + 0.16 * th_u[x] + 0.09 * (slub_n[idx] - 0.5)
                    weft_field[idx] = 0.04
                else:
                    height[idx] = 0.30 + 0.16 * th_u[x] + 0.09 * (slub_n[idx] - 0.5)
                    weft_field[idx] = 0.42
    elif weave_key == "knit":
        normal_strength = 4.2
        knit_cols = max(8, res // 8)
        knit_rows = max(10, res // 6)
        k_vshift_sin = []
        k_vshift_cos = []
        k_loop_u = []
        for u in u_arr:
            ku = u * knit_cols
            ku_f = ku - int(ku)
            vs_ang = abs(ku_f - 0.5) * 1.4 * two_pi
            k_vshift_sin.append(_sin(vs_ang))
            k_vshift_cos.append(_cos(vs_ang))
            k_loop_u.append(_cos((ku_f - 0.5) * two_pi))
        for y in range(res):
            vang = y * inv_res * knit_rows * two_pi
            sv = _sin(vang)
            cv = _cos(vang)
            row = y * res
            for x in range(res):
                idx = row + x
                lu = k_loop_u[x]
                lv = sv * k_vshift_cos[x] + cv * k_vshift_sin[x]
                height[idx] = 0.50 + 0.28 * lv * (0.45 + 0.55 * lu) + 0.10 * lu + 0.08 * (fine_n[idx] - 0.5)
    elif weave_key == "wool":
        freq = two_pi * (twill_cycles * 0.75)
        wx_arr = [_sin(u * freq) for u in u_arr]
        for y in range(res):
            wy = 0.18 * _sin(y * inv_res * freq)
            row = y * res
            for x in range(res):
                idx = row + x
                height[idx] = 0.50 + wx_arr[x] * wy + 0.22 * (fine_n[idx] - 0.5) + 0.14 * (slub_n[idx] - 0.5)
    elif weave_key == "silk":
        normal_strength = 1.3
        silk_threads = max(24, res // 2)
        sx_arr = [0.09 * _sin(u * two_pi * silk_threads) for u in u_arr]
        su2 = [_sin(u * two_pi * 2.0) for u in u_arr]
        cu2 = [_cos(u * two_pi * 2.0) for u in u_arr]
        for y in range(res):
            va = y * inv_res * two_pi * (silk_threads * 0.5)
            sv = _sin(va)
            cv = _cos(va)
            row = y * res
            for x in range(res):
                idx = row + x
                sy = 0.06 * (sv * cu2[x] + cv * su2[x])
                height[idx] = 0.55 + sx_arr[x] + sy + 0.04 * (slub_n[idx] - 0.5)
    elif weave_key == "cotton":
        cotton_threads = max(12, res // 4)
        cx_i = [int(u * cotton_threads) & 1 for u in u_arr]
        fx_arr = [0.35 + 0.50 * _sin((u * cotton_threads - int(u * cotton_threads)) * math.pi) for u in u_arr]
        for y in range(res):
            cy = y * inv_res * cotton_threads
            cy_i = int(cy) & 1
            fy_val = 0.35 + 0.50 * _sin((cy - int(cy)) * math.pi)
            row = y * res
            for x in range(res):
                idx = row + x
                h0 = fx_arr[x] if (cx_i[x] ^ cy_i) == 0 else fy_val
                height[idx] = h0 + 0.08 * (fine_n[idx] - 0.5)
    elif weave_key == "leather":
        normal_strength = 3.6
        pebble = _make_pebble_field(res, max(8, res // 8), seed + 241)
        height = [0.25 + 0.65 * p + 0.10 * (f - 0.5) for p, f in zip(pebble, fine_n)]
    else:
        freq = two_pi * twill_cycles
        su = [_sin(u * freq) for u in u_arr]
        cu = [_cos(u * freq) for u in u_arr]
        for y in range(res):
            va = y * inv_res * freq
            sv = _sin(va)
            cv = _cos(va)
            row = y * res
            for x in range(res):
                idx = row + x
                s_u = su[x]
                c_u = cu[x]
                tw = s_u * cv + c_u * sv
                cr = s_u * cv - c_u * sv
                height[idx] = 0.50 + 0.28 * tw + 0.10 * cr + 0.08 * (slub_n[idx] - 0.5)

    dst = 0
    if weft_field is None:
        for h_val, slub, fine in zip(height, slub_n, fine_n):
            ao = 0.74 + 0.34 * h_val
            if ao < 0.55:
                ao = 0.55
            elif ao > 1.0:
                ao = 1.0
            mul = ao * (1.0 + (slub - 0.5) * 0.10 + (fine - 0.5) * 0.05)
            ri = int(r0_255 * mul)
            gi = int(g0_255 * mul)
            bi = int(b0_255 * mul)
            albedo[dst] = 0 if ri < 0 else (255 if ri > 255 else ri)
            albedo[dst + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
            albedo[dst + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)

            ao_i = int(ao * 255.0)
            rough_i = int((base_rough + (0.55 - h_val) * 0.14 + (fine - 0.5) * 0.06) * 255.0)
            orm[dst] = ao_i
            orm[dst + 1] = 31 if rough_i < 31 else (250 if rough_i > 250 else rough_i)
            dst += 4
    else:
        for h_val, slub, fine, wm in zip(height, slub_n, fine_n, weft_field):
            ao = 0.74 + 0.34 * h_val
            if ao < 0.55:
                ao = 0.55
            elif ao > 1.0:
                ao = 1.0
            mul = ao * (1.0 + (slub - 0.5) * 0.10 + (fine - 0.5) * 0.05)
            omw = 1.0 - wm
            ri = int((r0_255 * omw + ecru_r * wm) * mul)
            gi = int((g0_255 * omw + ecru_g * wm) * mul)
            bi = int((b0_255 * omw + ecru_b * wm) * mul)
            albedo[dst] = 0 if ri < 0 else (255 if ri > 255 else ri)
            albedo[dst + 1] = 0 if gi < 0 else (255 if gi > 255 else gi)
            albedo[dst + 2] = 0 if bi < 0 else (255 if bi > 255 else bi)

            ao_i = int(ao * 255.0)
            rough_i = int((base_rough + (0.55 - h_val) * 0.14 + (fine - 0.5) * 0.06) * 255.0)
            orm[dst] = ao_i
            orm[dst + 1] = 31 if rough_i < 31 else (250 if rough_i > 250 else rough_i)
            dst += 4

    return {
        "fabric_albedo": encode_png_rgba(res, res, bytes(albedo)),
        "fabric_normal": _heightfield_to_normal_png(height, res, strength=normal_strength, periodic=True),
        "fabric_orm": encode_png_rgba(res, res, bytes(orm)),
    }


__all__ = [
    "PBRMaterial",
    "bake_eye_texture_set",
    "bake_fabric_texture_set",
    "bake_hair_card_atlas",
    "bake_skin_texture_set",
    "chromophore_skin_rgb",
    "decode_png_rgba",
    "delta_e_2000",
    "encode_png_rgba",
    "eye_cornea_material",
    "eye_iris_material",
    "eye_sclera_material",
    "fabric_material",
    "hair_material",
    "hex_to_chromophores",
    "hex_to_srgb",
    "linear_to_srgb",
    "lip_material",
    "skin_material",
    "srgb_to_hex",
    "srgb_to_lab",
    "srgb_to_linear",
    "teeth_material",
]
