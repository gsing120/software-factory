"""Intel Open Image Denoise for our own traced light, called with ctypes.

The tracer writes three pictures per frame: noisy linear light, and the two it
costs nothing to know, surface colour and surface direction. OIDN (Apache-2.0,
Intel, prebuilt CPU library) reads all three. It is a filter on light we traced:
it adds no face, no texture and no motion of its own.

Not found is not an error: ``find()`` returns None, and the caller keeps the
filters of ``rattle_pt``. ``Oidn.about`` names the library that really ran.
"""
from __future__ import annotations

import array
import ctypes as c
import hashlib
import os
import time
from pathlib import Path
from typing import Any

HOME = "https://github.com/RenderKit/oidn"
ARCHIVE = {
    "url": HOME + "/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz",
    "sha256": "743c3e2aff8c220d5d70fe6cb970fb3d"
              "36f2702d2693c61d1d148e404cf37cd6"}
FLOAT3 = 3
CPU = 1
AOV = 8                 # floats per pixel: colour 3, direction 3, depth, kind


def find() -> Path | None:
    """The library: ``RATTLE_OIDN`` (a folder, or ``off``), else the newest
    release unpacked in ``tools/oidn`` beside the repository."""
    said = os.environ.get("RATTLE_OIDN")
    if said == "off":
        return None
    roots = [Path(said)] if said else sorted(
        (Path(__file__).resolve().parents[2] / "tools/oidn").glob("v*"),
        key=lambda p: [int(n) for n in p.name[1:].split(".") if n.isdigit()],
        reverse=True)
    for root in roots:
        lib = root / "lib/libOpenImageDenoise.so.2"
        if lib.is_file():
            return lib
    return None


class Oidn:
    """One CPU device, used for every frame of a clip."""

    def __init__(self, lib: Path, threads: int = 2):
        self.path = lib.resolve()
        d = self.dll = c.CDLL(str(lib))
        ptr, text, size = c.c_void_p, c.c_char_p, c.c_size_t
        for name, back, args in (
                ("oidnNewDevice", ptr, [c.c_int]),
                ("oidnSetDeviceInt", None, [ptr, text, c.c_int]),
                ("oidnGetDeviceInt", c.c_int, [ptr, text]),
                ("oidnCommitDevice", None, [ptr]),
                ("oidnGetDeviceError", c.c_int, [ptr, c.POINTER(text)]),
                ("oidnNewFilter", ptr, [ptr, text]),
                ("oidnSetSharedFilterImage", None,
                 [ptr, text, ptr, c.c_int] + [size] * 5),
                ("oidnSetFilterBool", None, [ptr, text, c.c_bool]),
                ("oidnCommitFilter", None, [ptr]),
                ("oidnExecuteFilter", None, [ptr]),
                ("oidnReleaseFilter", None, [ptr]),
                ("oidnReleaseDevice", None, [ptr])):
            f = getattr(d, name)
            f.restype, f.argtypes = back, args
        self.device = d.oidnNewDevice(CPU)
        d.oidnSetDeviceInt(self.device, b"numThreads", threads)
        d.oidnCommitDevice(self.device)
        self._check()
        n = d.oidnGetDeviceInt(self.device, b"version")
        self.about: dict[str, Any] = {
            "path": "oidn", "version": f"{n // 10000}.{n // 100 % 100}."
                                       f"{n % 100}",
            "library": self.path.name,
            "library_sha256": hashlib.sha256(
                self.path.read_bytes()).hexdigest(),
            "archive": ARCHIVE, "licence": "Apache-2.0, Intel Corporation",
            "device": "cpu", "threads": threads}

    def _check(self) -> None:
        why = c.c_char_p()
        if self.dll.oidnGetDeviceError(self.device, c.byref(why)):
            raise RuntimeError("oidn: " + (why.value or b"?").decode())

    def run(self, light: array.array, w: int, h: int,
            aov: array.array | None = None) -> array.array:
        """Linear RGB floats in, the same out. ``aov``: ``AOV`` floats a
        pixel as the kernel writes them; None filters on colour alone."""
        if len(light) != w * h * 3 or (aov is not None
                                       and len(aov) != w * h * AOV):
            raise ValueError(f"buffers do not hold {w} x {h} pixels")
        d, out = self.dll, array.array("f", bytes(len(light) * 4))
        hold = [(c.c_float * len(b)).from_buffer(b)
                for b in (light, out) + ((aov,) if aov is not None else ())]
        f = d.oidnNewFilter(self.device, b"RT")
        images = [(b"color", hold[0], 0, 12), (b"output", hold[1], 0, 12)]
        if aov is not None:
            images += [(b"albedo", hold[2], 0, 4 * AOV),
                       (b"normal", hold[2], 12, 4 * AOV)]
        for name, buf, skip, step in images:
            d.oidnSetSharedFilterImage(f, name, c.addressof(buf), FLOAT3, w,
                                       h, skip, step, step * w)
        d.oidnSetFilterBool(f, b"hdr", True)
        d.oidnCommitFilter(f)
        d.oidnExecuteFilter(f)
        d.oidnReleaseFilter(f)
        self._check()
        return out

    def close(self) -> None:
        if self.device:
            self.dll.oidnReleaseDevice(self.device)
            self.device = None


def floats(path: Path) -> array.array:
    a = array.array("f")
    a.frombytes(path.read_bytes())
    return a


# the one surface colour the tracer writes for every strand (rattle_pt.c, trace)
HAIR_COLOUR = (0.30, 0.20, 0.15)
STRAY, SOLID = 0.10, 0.45   # hair in 5x5 pixels: below, stray hits; above, hair


def _spread(v: array.array, w: int, h: int, r: int = 2) -> array.array:
    """Mean over (2 r + 1) squared pixels, by running sums, clamped edges."""
    def rows(a, wide, high):
        out = array.array("f", bytes(4 * len(a)))
        n = 2 * r + 1
        for y in range(high):
            row = a[y * wide:(y + 1) * wide]
            if not any(row):
                continue
            row = [row[0]] * (r + 1) + list(row) + [row[-1]] * r
            s = sum(row[1:n])
            for x in range(wide):
                s += row[x + n] - (row[x] if x else 0.0)
                out[y * wide + x] = max(0.0, s / n)
        return out

    def turned(a, wide, high):
        out = array.array("f", bytes(4 * len(a)))
        for x in range(wide):
            out[x * high:(x + 1) * high] = a[x::wide]
        return out
    return turned(rows(turned(rows(v, w, h), w, h), h, w), h, w)


def settle(aov: array.array, w: int, h: int) -> array.array:
    """Take stray strand hits out of the surface pictures; returns the hair
    share of each pixel as its neighbourhood has it.

    One hit in eight samples darkens one pixel of the surface colour. OIDN
    trusts that picture, keeps the pixel, and a clean forehead gets dots. The
    colour of a strand is one constant, so the skin under it can be worked out
    exactly and given the hair its surroundings have. Where hair is solid
    nothing changes."""
    share = aov[7::AOV]
    near = _spread(share, w, h)
    for i, s in enumerate(share):
        if not 0.0 < s < 0.98 or near[i] >= SOLID:
            continue
        k, a = min(s, near[i]), i * AOV
        for c in range(3):
            skin = max(0.0, (aov[a + c] - s * HAIR_COLOUR[c]) / (1 - s))
            aov[a + c] = skin + k * (HAIR_COLOUR[c] - skin)
        for j in (i - 1 if i % w else -1, i + 1 if (i + 1) % w else -1,
                  i - w, i + w):                    # its direction is skin's
            if 0 <= j < len(share) and share[j] == 0.0:
                aov[a + 3:a + 6] = aov[j * AOV + 3:j * AOV + 6]
                break
    return near


def clean(oidn: Oidn, folder: Path, names: list[str], w: int, h: int,
          out: Path, *, hair: float = 1.0, grain: float = 0.0,
          aux: bool = True, stray: bool = False) -> dict[str, Any]:
    """Filter ``folder/NAME.raw`` into ``out/NAME.hdr``.

    OIDN turns strands a pixel wide into paint, so where the tracer met hair
    its own picture ``NAME.hdr`` stays, in proportion to the hair it met times
    ``hair``. ``grain``: the share of that picture that stays elsewhere.
    ``stray``: single strand hits on skin count as skin (``settle``)."""
    out.mkdir(exist_ok=True)
    took = []
    for name in names:
        t = time.perf_counter()
        aov = floats(folder / f"{name}.aov")
        own = floats(folder / f"{name}.hdr")
        shares = aov[7::AOV]
        if stray:
            near = settle(aov, w, h)
            shares = [s if q >= SOLID else min(s, q) * max(
                0.0, (q - STRAY) / (SOLID - STRAY)) if s else 0.0
                for s, q in zip(shares, near)]
        got = oidn.run(floats(folder / f"{name}.raw"), w, h,
                       aov if aux else None)
        if hair > 0 or grain > 0:
            k = [grain + (1 - grain) * min(1.0, hair * s) for s in shares]
            for ch in range(3):
                got[ch::3] = array.array("f", [
                    a + q * (b - a) for a, b, q in
                    zip(got[ch::3], own[ch::3], k)])
        (out / f"{name}.hdr").write_bytes(got.tobytes())
        took.append(time.perf_counter() - t)
    return {**oidn.about, "aov": ["albedo", "normal"] if aux else [],
            "own_filter_kept": {"hair": hair, "elsewhere": grain},
            "stray_hits_settled": stray,
            "frames": len(names),
            "seconds_per_frame": round(sorted(took)[len(took) // 2], 3)}
