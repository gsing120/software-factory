"""Rattle Rune-UI lane: headless declarative UI an agent can inspect.

Independent MIT implementation, Python 3.11+ standard library only.
Inspired by Anomaly/OpenCode's Rune (MIT, (c) Anomaly; github.com/anomalyco/rune):
a native GPU Rust UI framework where every app can run headless so an agent can
render to PNG, dump the element tree, and drive scripted input. No Rune code is
copied; this is a clean-room CPU-raster equivalent of that *workflow*:

- declarative component tree (``row``/``col``/``grid``/``text``/``button``/...),
  ``view(state) -> Element`` like Rune's ``fn view(s, cx) -> El``;
- flex + grid layout engine with intrinsic measurement, grow, wrap, justify/align;
- styles and materials (flat/glass/metal/neon/paper), gradients, radius, shadow;
- headless render to PNG (pure-stdlib PNG writer *and* reader) and to SVG;
- element inspection tree with bounds, roles, and hit-testing;
- synthetic mouse/keyboard/text/wheel input on a deterministic virtual clock,
  with focus traversal, text editing, checkbox/slider/button behaviour;
- screenshot diff + visual gate (overflow, contrast, target size, duplicates);
- physics springs (stiffness/damping/mass) and easings for animation.

GPU-optional path detection (:mod:`software_factory.gpu`) probes for GPU
hardware/drivers and honestly falls back to the CPU raster path -- no GPU
renderer ships in this lane yet, and a detected GPU is reported, never
claimed as used. Honest limits are enumerated by
:func:`completeness_inventory`: no real text shaping (a built-in 3x5 bitmap
font), no IME, and no OS window.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import struct
import time
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

from .gpu import detect_gpu, select_render_backend
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

RUNE_UI_SCHEMA_VERSION = "1.0"

# --------------------------------------------------------------------------
# Colour
# --------------------------------------------------------------------------

RGBA = tuple[int, int, int, int]


def parse_color(value: Any) -> RGBA:
    """Parse '#rgb', '#rrggbb', '#rrggbbaa', 'rgb(r,g,b)', name, or tuple."""
    if isinstance(value, (tuple, list)):
        vals = [int(v) for v in value]
        if len(vals) == 3:
            vals.append(255)
        if len(vals) != 4 or any(not 0 <= v <= 255 for v in vals):
            raise ValueError(f"bad colour tuple: {value!r}")
        return (vals[0], vals[1], vals[2], vals[3])
    if not isinstance(value, str):
        raise ValueError(f"bad colour: {value!r}")
    s = value.strip().lower()
    names = {"black": (0, 0, 0, 255), "white": (255, 255, 255, 255),
             "transparent": (0, 0, 0, 0), "red": (220, 38, 38, 255),
             "green": (22, 163, 74, 255), "blue": (37, 99, 235, 255),
             "gray": (128, 128, 128, 255), "grey": (128, 128, 128, 255)}
    if s in names:
        return names[s]
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h) + "ff"
        elif len(h) == 6:
            h += "ff"
        elif len(h) != 8:
            raise ValueError(f"bad hex colour: {value!r}")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4, 6))  # type: ignore[return-value]
    if s.startswith(("rgb(", "rgba(")) and s.endswith(")"):
        parts = [p.strip() for p in s[s.index("(") + 1:-1].split(",")]
        if len(parts) not in (3, 4):
            raise ValueError(f"bad rgb colour: {value!r}")
        rgb = [max(0, min(255, int(float(p)))) for p in parts[:3]]
        a = 255 if len(parts) == 3 else max(0, min(255, round(float(parts[3]) * (255 if float(parts[3]) <= 1 else 1))))
        return (rgb[0], rgb[1], rgb[2], a)
    raise ValueError(f"unknown colour: {value!r}")


def color_hex(c: RGBA) -> str:
    return "#%02x%02x%02x" % (c[0], c[1], c[2]) + ("" if c[3] == 255 else "%02x" % c[3])


def blend(dst: RGBA, src: RGBA) -> RGBA:
    """Alpha-composite src over dst."""
    sa, da = src[3] / 255.0, dst[3] / 255.0
    out_a = sa + da * (1 - sa)
    if out_a <= 0:
        return (0, 0, 0, 0)
    return tuple(  # type: ignore[return-value]
        round((src[i] * sa + dst[i] * da * (1 - sa)) / out_a) for i in range(3)
    ) + (round(out_a * 255),)


def lerp_color(a: RGBA, b: RGBA, t: float) -> RGBA:
    t = max(0.0, min(1.0, t))
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(4))  # type: ignore[return-value]


def _luminance(c: RGBA) -> float:
    def f(v: int) -> float:
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2])


def contrast_ratio(a: Any, b: Any) -> float:
    la, lb = _luminance(parse_color(a)), _luminance(parse_color(b))
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# --------------------------------------------------------------------------
# Style / materials / element tree
# --------------------------------------------------------------------------

MATERIALS = ("flat", "glass", "metal", "neon", "paper", "matte")


@dataclass(frozen=True)
class Style:
    bg: Optional[Any] = None
    fg: Any = "#111827"
    border: Optional[Any] = None
    border_width: float = 0.0
    radius: float = 0.0
    padding: float = 0.0            # uniform; or (t, r, b, l) via pad4
    pad4: Optional[tuple[float, float, float, float]] = None
    gap: float = 0.0
    opacity: float = 1.0
    font_size: float = 14.0
    font_weight: int = 400
    shadow: float = 0.0             # blur/offset magnitude, 0 = none
    gradient: Optional[tuple[Any, Any]] = None   # (from, to), vertical
    gradient_dir: str = "vertical"  # or "horizontal"
    material: str = "flat"
    align: str = "stretch"          # cross-axis: start|center|end|stretch
    justify: str = "start"          # main-axis: start|center|end|space-between|space-around
    wrap: bool = False

    def pads(self) -> tuple[float, float, float, float]:
        if self.pad4 is not None:
            return self.pad4
        p = float(self.padding)
        return (p, p, p, p)

    def with_(self, **kw: Any) -> "Style":
        return replace(self, **kw)


def material_style(material: str, base: Any = "#3b82f6", fg: Any = "#ffffff") -> Style:
    """Preset style for a named material (deterministic, no assets)."""
    if material not in MATERIALS:
        raise ValueError(f"unknown material {material!r}; choose from {MATERIALS}")
    c = parse_color(base)
    if material == "flat":
        return Style(bg=c, fg=fg, radius=6)
    if material == "matte":
        return Style(bg=lerp_color(c, (0, 0, 0, 255), 0.12), fg=fg, radius=4)
    if material == "glass":
        return Style(bg=(c[0], c[1], c[2], 90), fg=fg, radius=12,
                     border=(255, 255, 255, 140), border_width=1,
                     gradient=((255, 255, 255, 70), (255, 255, 255, 0)))
    if material == "metal":
        return Style(bg=c, fg=fg, radius=6, gradient=(lerp_color(c, (255, 255, 255, 255), 0.45),
                                                      lerp_color(c, (0, 0, 0, 255), 0.35)))
    if material == "neon":
        return Style(bg=lerp_color(c, (0, 0, 0, 255), 0.72), fg=c, radius=8,
                     border=c, border_width=2, shadow=10)
    return Style(bg="#faf7f0", fg="#292524", radius=2, border="#d6d3d1", border_width=1)  # paper


KINDS = ("box", "row", "col", "grid", "text", "button", "input", "checkbox",
         "slider", "divider", "spacer", "image", "scroll", "switch", "progress")
_FOCUSABLE = {"button", "input", "checkbox", "slider", "switch"}
_ROLES = {"button": "button", "input": "textbox", "checkbox": "checkbox",
          "switch": "switch", "slider": "slider", "text": "text",
          "image": "img", "progress": "progressbar", "divider": "separator"}


@dataclass
class Element:
    kind: str
    key: str = ""
    text: str = ""
    children: list["Element"] = field(default_factory=list)
    style: Style = field(default_factory=Style)
    width: Optional[float] = None
    height: Optional[float] = None
    min_width: float = 0.0
    min_height: float = 0.0
    max_width: Optional[float] = None
    max_height: Optional[float] = None
    flex_grow: float = 0.0
    cols: Any = None                # grid: int count or list of fr weights
    on: dict[str, Callable] = field(default_factory=dict)
    props: dict[str, Any] = field(default_factory=dict)
    disabled: bool = False
    visible: bool = True
    label: str = ""                 # accessibility label; defaults to text/key

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown element kind {self.kind!r}; choose from {KINDS}")
        if not self.key:
            self.key = self.kind

    @property
    def role(self) -> str:
        return self.props.get("role", _ROLES.get(self.kind, "group"))

    @property
    def focusable(self) -> bool:
        return bool(self.props.get("focusable", self.kind in _FOCUSABLE)) and not self.disabled and self.visible

    def walk(self) -> Iterator["Element"]:
        yield self
        for c in self.children:
            yield from c.walk()

    def find(self, key: str) -> Optional["Element"]:
        for e in self.walk():
            if e.key == key:
                return e
        return None


def _el(kind: str, children: Sequence[Element] = (), **kw: Any) -> Element:
    on = kw.pop("on", None) or {}
    for ev in ("click", "press", "change", "input", "keydown", "hover", "wheel"):
        fn = kw.pop(f"on_{ev}", None)
        if fn is not None:
            on[ev] = fn
    props = kw.pop("props", None) or {}
    for p in ("value", "checked", "placeholder", "src", "alt", "min", "max", "step"):
        if p in kw:
            props[p] = kw.pop(p)
    style = kw.pop("style", None)
    style_kw = {k: kw.pop(k) for k in list(kw) if k in Style.__dataclass_fields__}
    if style is None:
        style = Style(**style_kw)
    elif style_kw:
        style = style.with_(**style_kw)
    return Element(kind=kind, children=list(children), style=style, on=on, props=props, **kw)


def box(*children: Element, **kw: Any) -> Element:
    return _el("box", children, **kw)


def row(*children: Element, **kw: Any) -> Element:
    return _el("row", children, **kw)


def col(*children: Element, **kw: Any) -> Element:
    return _el("col", children, **kw)


def grid(*children: Element, cols: Any = 2, **kw: Any) -> Element:
    return _el("grid", children, cols=cols, **kw)


def text(content: str, **kw: Any) -> Element:
    return _el("text", (), text=str(content), **kw)


def button(label: str, **kw: Any) -> Element:
    kw.setdefault("style", material_style("flat", "#2563eb"))
    kw["style"] = kw["style"].with_(padding=kw["style"].padding or 8) \
        if isinstance(kw["style"], Style) else kw["style"]
    return _el("button", (), text=label, **kw)


def input_field(value: str = "", placeholder: str = "", **kw: Any) -> Element:
    kw.setdefault("style", Style(bg="#ffffff", fg="#111827", border="#9ca3af",
                                 border_width=1, radius=6, padding=8))
    return _el("input", (), props={"value": value, "placeholder": placeholder,
                                   "cursor": len(value)}, **kw)


def checkbox(label: str = "", checked: bool = False, **kw: Any) -> Element:
    return _el("checkbox", (), text=label, props={"checked": bool(checked)}, **kw)


def switch(label: str = "", checked: bool = False, **kw: Any) -> Element:
    return _el("switch", (), text=label, props={"checked": bool(checked)}, **kw)


def slider(value: float = 0.0, min: float = 0.0, max: float = 100.0, **kw: Any) -> Element:  # noqa: A002
    return _el("slider", (), props={"value": float(value), "min": float(min), "max": float(max)}, **kw)


def progress(value: float = 0.0, **kw: Any) -> Element:
    return _el("progress", (), props={"value": max(0.0, min(1.0, float(value)))}, **kw)


def divider(**kw: Any) -> Element:
    kw.setdefault("height", 1)
    kw.setdefault("style", Style(bg="#d1d5db"))
    return _el("divider", (), **kw)


def spacer(flex_grow: float = 1.0, **kw: Any) -> Element:
    return _el("spacer", (), flex_grow=flex_grow, **kw)


def image(src: str = "", alt: str = "", width: float = 96, height: float = 96, **kw: Any) -> Element:
    return _el("image", (), width=width, height=height,
               props={"src": src, "alt": alt}, label=alt, **kw)


def scroll(*children: Element, **kw: Any) -> Element:
    return _el("scroll", children, **kw)


# --------------------------------------------------------------------------
# Layout engine (flex + grid, intrinsic measurement with memoisation)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Bounds:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.right and self.y <= py < self.bottom

    def intersects(self, o: "Bounds") -> bool:
        return self.x < o.right and o.x < self.right and self.y < o.bottom and o.y < self.bottom

    def as_dict(self) -> dict[str, float]:
        return {"x": round(self.x, 2), "y": round(self.y, 2),
                "w": round(self.w, 2), "h": round(self.h, 2)}


def measure_text(s: str, font_size: float) -> tuple[float, float]:
    """Intrinsic text size for the built-in bitmap font metrics."""
    if not s:
        return (0.0, font_size * 1.25)
    lines = s.split("\n")
    char_w = font_size * 0.62
    return (max(len(ln) for ln in lines) * char_w, len(lines) * font_size * 1.25)


class _Measurer:
    """Intrinsic-size measurement; memoised unless ``naive`` (bench baseline)."""

    def __init__(self, naive: bool = False) -> None:
        self.naive = naive
        self.cache: dict[int, tuple[float, float]] = {}
        self.calls = 0

    def measure(self, e: Element) -> tuple[float, float]:
        self.calls += 1
        if not self.naive and id(e) in self.cache:
            return self.cache[id(e)]
        result = self._measure(e)
        if not self.naive:
            self.cache[id(e)] = result
        return result

    def _measure(self, e: Element) -> tuple[float, float]:
        pt, pr, pb, pl = e.style.pads()
        gap = e.style.gap
        kids = [c for c in e.children if c.visible]
        if e.kind in ("text",):
            w, h = measure_text(e.text, e.style.font_size)
        elif e.kind == "button":
            w, h = measure_text(e.text, e.style.font_size)
            w += 16
        elif e.kind == "input":
            w, h = 180.0, e.style.font_size * 1.25
        elif e.kind in ("checkbox", "switch"):
            w = 22 + (measure_text(e.text, e.style.font_size)[0] + 6 if e.text else 0)
            h = max(24.0, e.style.font_size * 1.25)
        elif e.kind == "slider":
            w, h = 160.0, 24.0
        elif e.kind == "progress":
            w, h = 160.0, 10.0
        elif e.kind == "divider":
            w, h = 0.0, 1.0
        elif e.kind == "spacer":
            w, h = 0.0, 0.0
        elif e.kind == "image":
            w, h = 96.0, 96.0
        elif e.kind in ("row", "scroll"):
            sizes = [self.measure(c) for c in kids]
            w = sum(s[0] for s in sizes) + gap * max(0, len(kids) - 1)
            h = max((s[1] for s in sizes), default=0.0)
            if e.kind == "scroll":
                w = max((s[0] for s in sizes), default=0.0)
                h = sum(s[1] for s in sizes) + gap * max(0, len(kids) - 1)
        elif e.kind == "grid":
            cols = _grid_cols(e)
            sizes = [self.measure(c) for c in kids]
            col_w = [0.0] * len(cols)
            row_h: list[float] = []
            for i, s in enumerate(sizes):
                col_w[i % len(cols)] = max(col_w[i % len(cols)], s[0])
                r = i // len(cols)
                while len(row_h) <= r:
                    row_h.append(0.0)
                row_h[r] = max(row_h[r], s[1])
            w = sum(col_w) + gap * (len(cols) - 1)
            h = sum(row_h) + gap * max(0, len(row_h) - 1)
        else:  # box / col
            sizes = [self.measure(c) for c in kids]
            w = max((s[0] for s in sizes), default=0.0)
            h = sum(s[1] for s in sizes) + gap * max(0, len(kids) - 1)
        w += pl + pr
        h += pt + pb
        if e.width is not None:
            w = float(e.width)
        if e.height is not None:
            h = float(e.height)
        w = max(e.min_width, w)
        h = max(e.min_height, h)
        if e.max_width is not None:
            w = min(w, e.max_width)
        if e.max_height is not None:
            h = min(h, e.max_height)
        return (w, h)


def _grid_cols(e: Element) -> list[float]:
    if isinstance(e.cols, (list, tuple)):
        cols = [float(c) for c in e.cols]
    else:
        cols = [1.0] * max(1, int(e.cols or 1))
    return cols or [1.0]


@dataclass
class LayoutNode:
    element: Element
    bounds: Bounds
    children: list["LayoutNode"] = field(default_factory=list)
    parent: Optional["LayoutNode"] = None

    def walk(self) -> Iterator["LayoutNode"]:
        yield self
        for c in self.children:
            yield from c.walk()

    def find(self, key: str) -> Optional["LayoutNode"]:
        for n in self.walk():
            if n.element.key == key:
                return n
        return None

    def hit_test(self, px: float, py: float) -> Optional["LayoutNode"]:
        """Deepest visible node containing the point (later siblings on top)."""
        if not self.element.visible or not self.bounds.contains(px, py):
            return None
        for c in reversed(self.children):
            hit = c.hit_test(px, py)
            if hit is not None:
                return hit
        return self

    def path_to(self) -> list["LayoutNode"]:
        path, node = [], self  # type: ignore[var-annotated]
        while node is not None:
            path.append(node)
            node = node.parent
        return list(reversed(path))


def layout(root: Element, width: float, height: float, *, naive: bool = False) -> LayoutNode:
    """Lay out ``root`` in a ``width`` x ``height`` viewport (deterministic)."""
    if width <= 0 or height <= 0:
        raise ValueError("viewport must be positive")
    return _layout(root, Bounds(0, 0, float(width), float(height)), _Measurer(naive), None)


def _clamp_size(e: Element, w: float, h: float) -> tuple[float, float]:
    w = max(e.min_width, w)
    h = max(e.min_height, h)
    if e.max_width is not None:
        w = min(w, e.max_width)
    if e.max_height is not None:
        h = min(h, e.max_height)
    return (max(0.0, w), max(0.0, h))


def _layout(e: Element, bounds: Bounds, m: _Measurer, parent: Optional[LayoutNode]) -> LayoutNode:
    node = LayoutNode(e, bounds, parent=parent)
    kids = [c for c in e.children if c.visible]
    if not kids:
        return node
    pt, pr, pb, pl = e.style.pads()
    inner = Bounds(bounds.x + pl, bounds.y + pt,
                   max(0.0, bounds.w - pl - pr), max(0.0, bounds.h - pt - pb))
    gap = e.style.gap
    if e.kind == "grid":
        cols = _grid_cols(e)
        total_fr = sum(cols) or 1.0
        avail = inner.w - gap * (len(cols) - 1)
        col_w = [avail * c / total_fr for c in cols]
        sizes = [m.measure(c) for c in kids]
        rows = math.ceil(len(kids) / len(cols))
        row_h = []
        for r in range(rows):
            row_h.append(max((sizes[r * len(cols) + i][1] for i in range(len(cols))
                              if r * len(cols) + i < len(kids)), default=0.0))
        # Grow rows to fill height proportionally when children flex.
        extra = inner.h - (sum(row_h) + gap * max(0, rows - 1))
        if extra > 0 and any(c.flex_grow > 0 for c in kids):
            row_h = [h + extra / rows for h in row_h]
        y = inner.y
        for r in range(rows):
            x = inner.x
            for ci in range(len(cols)):
                idx = r * len(cols) + ci
                if idx >= len(kids):
                    break
                c = kids[idx]
                w = float(c.width) if c.width is not None else col_w[ci]
                h = float(c.height) if c.height is not None else row_h[r]
                w, h = _clamp_size(c, w, h)
                node.children.append(_layout(c, Bounds(x, y, w, h), m, node))
                x += col_w[ci] + gap
            y += row_h[r] + gap
        return node

    horizontal = e.kind == "row"
    sizes = [m.measure(c) for c in kids]
    main_avail = (inner.w if horizontal else inner.h) - gap * max(0, len(kids) - 1)
    main_sizes = [(float(c.width) if horizontal and c.width is not None else
                   float(c.height) if not horizontal and c.height is not None else
                   s[0] if horizontal else s[1]) for c, s in zip(kids, sizes)]
    total_grow = sum(c.flex_grow for c in kids)
    leftover = main_avail - sum(main_sizes)
    if leftover > 0 and total_grow > 0:
        main_sizes = [ms + leftover * c.flex_grow / total_grow
                      for ms, c in zip(main_sizes, kids)]
        leftover = 0.0
    # Justify: distribute remaining free space.
    offset, extra_gap = 0.0, 0.0
    if leftover > 0:
        j = e.style.justify
        if j == "center":
            offset = leftover / 2
        elif j == "end":
            offset = leftover
        elif j == "space-between" and len(kids) > 1:
            extra_gap = leftover / (len(kids) - 1)
        elif j == "space-around" and kids:
            extra_gap = leftover / len(kids)
            offset = extra_gap / 2
    scroll_y = float(e.props.get("scroll_y", 0.0)) if e.kind == "scroll" else 0.0
    cursor = (inner.x if horizontal else inner.y) + offset - (scroll_y if not horizontal else 0.0)
    for c, s, ms in zip(kids, sizes, main_sizes):
        cross_avail = inner.h if horizontal else inner.w
        cross_explicit = c.height if horizontal else c.width
        if cross_explicit is not None:
            cross = float(cross_explicit)
        elif e.style.align == "stretch" and c.kind not in ("text", "divider"):
            cross = cross_avail
        else:
            cross = s[1] if horizontal else s[0]
            if c.kind == "divider" and not horizontal:
                cross = cross_avail
        cross_off = 0.0
        if e.style.align == "center":
            cross_off = (cross_avail - cross) / 2
        elif e.style.align == "end":
            cross_off = cross_avail - cross
        if horizontal:
            w, h = _clamp_size(c, ms, cross)
            b = Bounds(cursor, inner.y + cross_off, w, h)
        else:
            w, h = _clamp_size(c, cross, ms)
            b = Bounds(inner.x + cross_off, cursor, w, h)
        node.children.append(_layout(c, b, m, node))
        cursor += ms + gap + extra_gap
    return node

# --------------------------------------------------------------------------
# Raster framebuffer, bitmap font, PNG writer/reader
# --------------------------------------------------------------------------

# 3x5 micro font, rows top-to-bottom, '#' = ink. Uppercase + digits + punct.
_FONT: dict[str, tuple[str, ...]] = {
    "A": (".#.", "#.#", "###", "#.#", "#.#"), "B": ("##.", "#.#", "##.", "#.#", "##."),
    "C": (".##", "#..", "#..", "#..", ".##"), "D": ("##.", "#.#", "#.#", "#.#", "##."),
    "E": ("###", "#..", "##.", "#..", "###"), "F": ("###", "#..", "##.", "#..", "#.."),
    "G": (".##", "#..", "#.#", "#.#", ".#."), "H": ("#.#", "#.#", "###", "#.#", "#.#"),
    "I": ("###", ".#.", ".#.", ".#.", "###"), "J": ("..#", "..#", "..#", "#.#", ".#."),
    "K": ("#.#", "#.#", "##.", "#.#", "#.#"), "L": ("#..", "#..", "#..", "#..", "###"),
    "M": ("#.#", "###", "###", "#.#", "#.#"), "N": ("#.#", "###", "###", "###", "#.#"),
    "O": (".#.", "#.#", "#.#", "#.#", ".#."), "P": ("##.", "#.#", "##.", "#..", "#.."),
    "Q": (".#.", "#.#", "#.#", "##.", ".##"), "R": ("##.", "#.#", "##.", "#.#", "#.#"),
    "S": (".##", "#..", ".#.", "..#", "##."), "T": ("###", ".#.", ".#.", ".#.", ".#."),
    "U": ("#.#", "#.#", "#.#", "#.#", "###"), "V": ("#.#", "#.#", "#.#", "#.#", ".#."),
    "W": ("#.#", "#.#", "###", "###", "#.#"), "X": ("#.#", "#.#", ".#.", "#.#", "#.#"),
    "Y": ("#.#", "#.#", ".#.", ".#.", ".#."), "Z": ("###", "..#", ".#.", "#..", "###"),
    "0": ("###", "#.#", "#.#", "#.#", "###"), "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("##.", "..#", ".#.", "#..", "###"), "3": ("##.", "..#", ".#.", "..#", "##."),
    "4": ("#.#", "#.#", "###", "..#", "..#"), "5": ("###", "#..", "##.", "..#", "##."),
    "6": (".##", "#..", "##.", "#.#", ".#."), "7": ("###", "..#", ".#.", ".#.", ".#."),
    "8": (".#.", "#.#", ".#.", "#.#", ".#."), "9": (".#.", "#.#", ".##", "..#", "##."),
    " ": ("...", "...", "...", "...", "..."), ".": ("...", "...", "...", "...", ".#."),
    ",": ("...", "...", "...", ".#.", "#.."), "-": ("...", "...", "###", "...", "..."),
    "_": ("...", "...", "...", "...", "###"), ":": ("...", ".#.", "...", ".#.", "..."),
    "/": ("..#", "..#", ".#.", "#..", "#.."), "(": (".##", "#..", "#..", "#..", ".##"),
    ")": ("##.", "..#", "..#", "..#", "##."), "!": (".#.", ".#.", ".#.", "...", ".#."),
    "?": ("##.", "..#", ".#.", "...", ".#."), "+": ("...", ".#.", "###", ".#.", "..."),
    "=": ("...", "###", "...", "###", "..."), "%": ("#.#", "..#", ".#.", "#..", "#.#"),
    "'": (".#.", ".#.", "...", "...", "..."), '"': ("#.#", "#.#", "...", "...", "..."),
    "<": ("..#", ".#.", "#..", ".#.", "..#"), ">": ("#..", ".#.", "..#", ".#.", "#.."),
    "[": (".##", "#..", "#..", "#..", ".##"), "]": ("##.", "..#", "..#", "..#", "##."),
    "*": ("#.#", ".#.", "#.#", "...", "..."), "#": ("#.#", "###", "#.#", "###", "#.#"),
    "@": (".#.", "#.#", "#.#", "#..", ".##"), "&": (".#.", "#.#", ".#.", "#.#", ".##"),
    "$": (".##", "##.", ".#.", "..#", "##."), "|": (".#.", ".#.", ".#.", ".#.", ".#."),
}


class Framebuffer:
    """RGBA pixel buffer with span fills (fast path) and point access."""

    def __init__(self, width: int, height: int, bg: Any = "#ffffff") -> None:
        if width <= 0 or height <= 0 or width * height > 64_000_000:
            raise ValueError("bad framebuffer size")
        self.width, self.height = int(width), int(height)
        c = parse_color(bg)
        self.pixels = bytearray(bytes(c) * (self.width * self.height))

    def get(self, x: int, y: int) -> RGBA:
        i = (y * self.width + x) * 4
        return tuple(self.pixels[i:i + 4])  # type: ignore[return-value]

    def set(self, x: int, y: int, color: RGBA) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 4
            if color[3] == 255:
                self.pixels[i:i + 4] = bytes(color)
            elif color[3] > 0:
                self.pixels[i:i + 4] = bytes(blend(self.get(x, y), color))

    def fill_rect(self, x: float, y: float, w: float, h: float, color: Any,
                  radius: float = 0.0) -> None:
        c = parse_color(color)
        if c[3] == 0 or w <= 0 or h <= 0:
            return
        x0, y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
        x1, y1 = min(self.width, int(math.ceil(x + w))), min(self.height, int(math.ceil(y + h)))
        r = min(float(radius), w / 2, h / 2)
        row_bytes = bytes(c)
        for yy in range(y0, y1):
            if r > 0:
                # Rounded corners: shrink span near top/bottom edges.
                dy = min(yy + 0.5 - y, y + h - yy - 0.5)
                inset = 0.0
                if dy < r:
                    inset = r - math.sqrt(max(0.0, r * r - (r - dy) ** 2))
                sx0, sx1 = max(x0, int(math.ceil(x + inset))), min(x1, int(math.floor(x + w - inset)))
            else:
                sx0, sx1 = x0, x1
            if sx1 <= sx0:
                continue
            i = (yy * self.width + sx0) * 4
            if c[3] == 255:
                self.pixels[i:i + (sx1 - sx0) * 4] = row_bytes * (sx1 - sx0)
            else:
                for xx in range(sx0, sx1):
                    self.set(xx, yy, c)

    def fill_circle(self, cx: float, cy: float, r: float, color: Any) -> None:
        c = parse_color(color)
        for yy in range(max(0, int(cy - r)), min(self.height, int(cy + r) + 1)):
            dx = math.sqrt(max(0.0, r * r - (yy + 0.5 - cy) ** 2))
            self.fill_rect(cx - dx, yy, dx * 2, 1, c)

    def draw_text(self, x: float, y: float, s: str, color: Any, font_size: float = 14.0) -> None:
        c = parse_color(color)
        scale = max(1, int(round(font_size / 7.0)))
        cx, cy = x, y
        for ch in s:
            if ch == "\n":
                cx, cy = x, cy + font_size * 1.25
                continue
            glyph = _FONT.get(ch.upper(), _FONT["?"])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "#":
                        self.fill_rect(cx + gx * scale, cy + gy * scale, scale, scale, c)
            cx += 4 * scale + max(0.0, font_size * 0.62 - 4 * scale)

    def sha256(self) -> str:
        return hashlib.sha256(bytes(self.pixels)).hexdigest()

    def to_png(self) -> bytes:
        raw = bytearray()
        stride = self.width * 4
        for yy in range(self.height):
            raw.append(0)  # filter: none
            raw += self.pixels[yy * stride:(yy + 1) * stride]
        def chunk(kind: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + kind + data
                    + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def decode_png(data: bytes) -> Framebuffer:
    """Decode 8-bit PNG (gray/RGB/RGBA, all filter types) with stdlib only."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, w, h, bit_depth, color_type = 8, bytearray(), 0, 0, 8, 6
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError("truncated PNG")
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if zlib.crc32(kind + body) & 0xFFFFFFFF != struct.unpack(
                ">I", data[pos + 8 + length:pos + 12 + length])[0]:
            raise ValueError("PNG CRC mismatch")
        if kind == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + length
    if bit_depth != 8 or color_type not in (0, 2, 6):
        raise ValueError(f"unsupported PNG depth={bit_depth} type={color_type}")
    channels = {0: 1, 2: 3, 6: 4}[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = w * channels
    fb = Framebuffer(w, h, (0, 0, 0, 0))
    prev = bytearray(stride)
    p = 0
    for yy in range(h):
        filt = raw[p]; p += 1
        line = bytearray(raw[p:p + stride]); p += stride
        for i in range(stride):
            a = line[i - channels] if i >= channels else 0
            b = prev[i]
            c_ = prev[i - channels] if i >= channels else 0
            if filt == 1:
                line[i] = (line[i] + a) & 0xFF
            elif filt == 2:
                line[i] = (line[i] + b) & 0xFF
            elif filt == 3:
                line[i] = (line[i] + (a + b) // 2) & 0xFF
            elif filt == 4:
                pa, pb, pc = abs(b - c_), abs(a - c_), abs(a + b - 2 * c_)
                pred = a if (pa <= pb and pa <= pc) else b if pb <= pc else c_
                line[i] = (line[i] + pred) & 0xFF
            elif filt != 0:
                raise ValueError(f"bad PNG filter {filt}")
        prev = line
        for xx in range(w):
            i = xx * channels
            if channels == 1:
                px = (line[i], line[i], line[i], 255)
            elif channels == 3:
                px = (line[i], line[i + 1], line[i + 2], 255)
            else:
                px = tuple(line[i:i + 4])  # type: ignore[assignment]
            j = (yy * w + xx) * 4
            fb.pixels[j:j + 4] = bytes(px)  # type: ignore[arg-type]
    return fb


# --------------------------------------------------------------------------
# Rendering (raster + SVG) and inspection
# --------------------------------------------------------------------------

def _effective_bg(e: Element) -> Optional[RGBA]:
    if e.style.bg is not None:
        return parse_color(e.style.bg)
    if e.kind == "button":
        return parse_color("#2563eb")
    if e.kind == "input":
        return parse_color("#ffffff")
    return None


def render_framebuffer(node: LayoutNode, width: int, height: int,
                       bg: Any = "#ffffff", state: Optional[dict] = None) -> Framebuffer:
    fb = Framebuffer(width, height, bg)
    state = state or {}
    for n in node.walk():
        e, b = n.element, n.bounds
        if not e.visible or b.w <= 0 or b.h <= 0:
            continue
        st = e.style
        alpha = max(0.0, min(1.0, st.opacity)) * (0.45 if e.disabled else 1.0)
        def tint(c: Any) -> RGBA:
            cc = parse_color(c)
            return (cc[0], cc[1], cc[2], round(cc[3] * alpha))
        if st.shadow > 0:
            for i in range(int(st.shadow), 0, -2):
                fb.fill_rect(b.x - i / 2, b.y + i / 3, b.w + i, b.h + i / 2,
                             (0, 0, 0, max(4, int(36 * alpha / max(1, i / 2)))), st.radius + i / 2)
        base = _effective_bg(e)
        if e.kind == "switch":
            track = "#22c55e" if e.props.get("checked") else "#d1d5db"
            fb.fill_rect(b.x, b.y + b.h / 2 - 10, 40, 20, tint(track), 10)
            knob_x = b.x + (22 if e.props.get("checked") else 2)
            fb.fill_circle(knob_x + 8, b.y + b.h / 2, 8, tint("#ffffff"))
        elif e.kind == "checkbox":
            fb.fill_rect(b.x, b.y + b.h / 2 - 9, 18, 18, tint("#ffffff"), 4)
            fb.fill_rect(b.x, b.y + b.h / 2 - 9, 18, 2, tint("#6b7280"))
            fb.fill_rect(b.x, b.y + b.h / 2 + 7, 18, 2, tint("#6b7280"))
            if e.props.get("checked"):
                fb.draw_text(b.x + 3, b.y + b.h / 2 - 7, "X", tint("#2563eb"), 14)
        elif e.kind == "slider":
            lo, hi, val = e.props.get("min", 0.0), e.props.get("max", 100.0), e.props.get("value", 0.0)
            frac = 0.0 if hi == lo else max(0.0, min(1.0, (val - lo) / (hi - lo)))
            fb.fill_rect(b.x, b.y + b.h / 2 - 3, b.w, 6, tint("#d1d5db"), 3)
            fb.fill_rect(b.x, b.y + b.h / 2 - 3, b.w * frac, 6, tint("#2563eb"), 3)
            fb.fill_circle(b.x + b.w * frac, b.y + b.h / 2, 9, tint("#ffffff"))
            fb.fill_circle(b.x + b.w * frac, b.y + b.h / 2, 5, tint("#2563eb"))
        elif e.kind == "progress":
            fb.fill_rect(b.x, b.y, b.w, b.h, tint("#e5e7eb"), b.h / 2)
            fb.fill_rect(b.x, b.y, b.w * float(e.props.get("value", 0)), b.h,
                         tint("#2563eb"), b.h / 2)
        elif e.kind == "image":
            fb.fill_rect(b.x, b.y, b.w, b.h, tint(base or "#e0e7ff"), st.radius)
            fb.draw_text(b.x + 6, b.y + 6, (e.props.get("alt") or "IMG")[:18],
                         tint(st.fg), max(10.0, st.font_size - 2))
        elif base is not None:
            if st.gradient:
                g0, g1 = parse_color(st.gradient[0]), parse_color(st.gradient[1])
                steps = int(b.h) if st.gradient_dir == "vertical" else int(b.w)
                for i in range(max(1, steps)):
                    t = i / max(1, steps - 1)
                    c = tint(lerp_color(g0, g1, t))
                    if st.gradient_dir == "vertical":
                        fb.fill_rect(b.x, b.y + i, b.w, 1, c, st.radius if i < st.radius or i > steps - st.radius else 0)
                    else:
                        fb.fill_rect(b.x + i, b.y, 1, b.h, c)
                if base[3] < 255:  # glass: gradient over translucent base already drawn below
                    pass
            else:
                hover = state.get("hover") == e.key
                pressed = state.get("pressed") == e.key
                c = tint(base)
                if pressed:
                    c = tint(lerp_color(base, (0, 0, 0, 255), 0.18))
                elif hover and e.kind == "button":
                    c = tint(lerp_color(base, (255, 255, 255, 255), 0.12))
                fb.fill_rect(b.x, b.y, b.w, b.h, c, st.radius)
        if st.border is not None and st.border_width > 0 and e.kind not in ("checkbox",):
            bw, bc = st.border_width, tint(st.border)
            fb.fill_rect(b.x, b.y, b.w, bw, bc)
            fb.fill_rect(b.x, b.bottom - bw, b.w, bw, bc)
            fb.fill_rect(b.x, b.y, bw, b.h, bc)
            fb.fill_rect(b.right - bw, b.y, bw, b.h, bc)
        if state.get("focus") == e.key and e.focusable:
            fb.fill_rect(b.x - 2, b.y - 2, b.w + 4, 2, (37, 99, 235, 255))
            fb.fill_rect(b.x - 2, b.bottom, b.w + 4, 2, (37, 99, 235, 255))
        # Text content
        pt, pr, pb, pl = st.pads()
        if e.kind in ("text", "button"):
            tw, th = measure_text(e.text, st.font_size)
            tx = b.x + (b.w - tw) / 2 if e.kind == "button" else b.x + pl
            ty = b.y + (b.h - st.font_size) / 2 if e.kind == "button" else b.y + pt
            fb.draw_text(tx, ty, e.text, tint(st.fg), st.font_size)
        elif e.kind in ("checkbox", "switch") and e.text:
            fb.draw_text(b.x + 48 if e.kind == "switch" else b.x + 26,
                         b.y + (b.h - st.font_size) / 2, e.text, tint(st.fg), st.font_size)
        elif e.kind == "input":
            val = str(e.props.get("value", ""))
            shown = val or str(e.props.get("placeholder", ""))
            colr = st.fg if val else "#9ca3af"
            fb.draw_text(b.x + pl, b.y + (b.h - st.font_size) / 2, shown, tint(colr), st.font_size)
            if state.get("focus") == e.key:
                cursor = int(e.props.get("cursor", len(val)))
                cx = b.x + pl + measure_text(val[:cursor], st.font_size)[0]
                fb.fill_rect(cx, b.y + 4, 2, b.h - 8, (17, 24, 39, 255))
    return fb


def render_png(root: Element, width: int = 800, height: int = 600,
               bg: Any = "#ffffff", state: Optional[dict] = None) -> bytes:
    return render_framebuffer(layout(root, width, height), width, height, bg, state).to_png()


def render_png_with_backend(root: Element, width: int = 800, height: int = 600,
                            bg: Any = "#ffffff", state: Optional[dict] = None,
                            *, backend: str = "auto") -> tuple[bytes, dict[str, Any]]:
    """GPU-optional render: detect, honestly fall back to CPU raster, report.

    Returns ``(png_bytes, backend_report)`` where the report names the
    requested backend, the backend that actually ran (always the CPU
    stdlib raster today), whether a GPU was used (False), and why.
    """
    selection = select_render_backend(backend, cpu_backend="cpu-stdlib-raster")
    png = render_png(root, width, height, bg, state)
    selection["png_sha256"] = hashlib.sha256(png).hexdigest()
    selection["png_bytes"] = len(png)
    return png, selection


def render_svg(root: Element, width: int = 800, height: int = 600,
               bg: Any = "#ffffff", state: Optional[dict] = None) -> str:
    node = layout(root, width, height)
    state = state or {}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'width="{width}" height="{height}">',
             f'<rect width="{width}" height="{height}" fill="{color_hex(parse_color(bg))}"/>']
    defs: list[str] = []
    for idx, n in enumerate(node.walk()):
        e, b = n.element, n.bounds
        if not e.visible:
            continue
        st = e.style
        base = _effective_bg(e)
        fill = None
        if st.gradient:
            gid = f"g{idx}"
            x2, y2 = (0, 1) if st.gradient_dir == "vertical" else (1, 0)
            defs.append(f'<linearGradient id="{gid}" x1="0" y1="0" x2="{x2}" y2="{y2}">'
                        f'<stop offset="0" stop-color="{color_hex(parse_color(st.gradient[0]))}"/>'
                        f'<stop offset="1" stop-color="{color_hex(parse_color(st.gradient[1]))}"/>'
                        f'</linearGradient>')
            fill = f"url(#{gid})"
        elif base is not None:
            fill = color_hex(base)
        if fill and e.kind not in ("slider", "progress", "checkbox", "switch"):
            stroke = (f' stroke="{color_hex(parse_color(st.border))}" '
                      f'stroke-width="{st.border_width}"') if st.border and st.border_width else ""
            parts.append(f'<rect x="{b.x:.1f}" y="{b.y:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" '
                         f'rx="{st.radius}" fill="{fill}" opacity="{st.opacity}"{stroke} '
                         f'data-key="{html.escape(e.key, quote=True)}"/>')
        if e.kind == "progress":
            parts.append(f'<rect x="{b.x:.1f}" y="{b.y:.1f}" width="{b.w:.1f}" height="{b.h:.1f}" rx="{b.h/2}" fill="#e5e7eb"/>')
            parts.append(f'<rect x="{b.x:.1f}" y="{b.y:.1f}" width="{b.w*float(e.props.get("value",0)):.1f}" height="{b.h:.1f}" rx="{b.h/2}" fill="#2563eb"/>')
        label = e.text or (str(e.props.get("value", "")) if e.kind == "input" else "")
        if label and e.kind in ("text", "button", "input", "checkbox", "switch"):
            tx = b.center[0] if e.kind == "button" else b.x + (26 if e.kind == "checkbox" else st.pads()[3])
            anchor = ' text-anchor="middle"' if e.kind == "button" else ""
            parts.append(f'<text x="{tx:.1f}" y="{b.center[1] + st.font_size*0.35:.1f}" '
                         f'font-size="{st.font_size}" font-weight="{st.font_weight}" '
                         f'fill="{color_hex(parse_color(st.fg))}"{anchor}>'
                         f'{html.escape(label)}</text>')
    if defs:
        parts.insert(1, "<defs>" + "".join(defs) + "</defs>")
    parts.append("</svg>")
    return "\n".join(parts)


def inspect_tree(node: LayoutNode) -> dict[str, Any]:
    """JSON-able element tree with bounds/role/state (agent inspection dump)."""
    e = node.element
    return {
        "key": e.key, "kind": e.kind, "role": e.role,
        "label": e.label or e.text or e.key, "text": e.text,
        "bounds": node.bounds.as_dict(), "visible": e.visible,
        "disabled": e.disabled, "focusable": e.focusable,
        "props": {k: v for k, v in e.props.items() if isinstance(v, (str, int, float, bool))},
        "children": [inspect_tree(c) for c in node.children],
    }


def inspect_text(node: LayoutNode, _depth: int = 0) -> str:
    e, b = node.element, node.bounds
    line = (f"{'  ' * _depth}{e.kind}#{e.key} role={e.role} "
            f"[{b.x:.0f},{b.y:.0f} {b.w:.0f}x{b.h:.0f}]"
            + (f' "{e.text}"' if e.text else ""))
    return "\n".join([line] + [inspect_text(c, _depth + 1) for c in node.children])

# --------------------------------------------------------------------------
# Springs + easing (animation never re-runs view code per frame)
# --------------------------------------------------------------------------

def ease_linear(t: float) -> float: return t
def ease_in_out(t: float) -> float: return t * t * (3 - 2 * t)
def ease_out_cubic(t: float) -> float: return 1 - (1 - t) ** 3
def ease_out_back(t: float) -> float:
    c = 1.70158
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


@dataclass
class Spring:
    """Damped harmonic oscillator integrated with substeps (stable, deterministic)."""
    value: float = 0.0
    target: float = 0.0
    velocity: float = 0.0
    stiffness: float = 170.0
    damping: float = 26.0
    mass: float = 1.0

    @property
    def settled(self) -> bool:
        return abs(self.value - self.target) < 1e-3 and abs(self.velocity) < 1e-3

    def set_target(self, target: float) -> None:
        self.target = float(target)

    def snap(self, value: float) -> None:
        self.value = self.target = float(value)
        self.velocity = 0.0

    def step(self, dt: float) -> float:
        if dt <= 0:
            return self.value
        sub = max(1, int(math.ceil(dt / (1 / 480))))
        h = dt / sub
        for _ in range(sub):
            force = -self.stiffness * (self.value - self.target) - self.damping * self.velocity
            self.velocity += (force / self.mass) * h
            self.value += self.velocity * h
        if self.settled:
            self.value, self.velocity = self.target, 0.0
        return self.value


@dataclass
class Tween:
    start: float
    end: float
    duration: float = 0.3
    elapsed: float = 0.0
    easing: Callable[[float], float] = ease_in_out

    @property
    def value(self) -> float:
        t = 1.0 if self.duration <= 0 else max(0.0, min(1.0, self.elapsed / self.duration))
        return self.start + (self.end - self.start) * self.easing(t)

    @property
    def done(self) -> bool:
        return self.elapsed >= self.duration

    def step(self, dt: float) -> float:
        self.elapsed += dt
        return self.value


# --------------------------------------------------------------------------
# Synthetic input + headless App (virtual clock)
# --------------------------------------------------------------------------

@dataclass
class Event:
    type: str                       # click|mousedown|mouseup|mousemove|dblclick|
                                    # wheel|keydown|keyup|text|paste|focus|blur
    x: float = 0.0
    y: float = 0.0
    key: str = ""
    text: str = ""
    delta_y: float = 0.0
    modifiers: frozenset = frozenset()
    target_key: str = ""
    handled: bool = False


class HeadlessApp:
    """State + view fn, driven entirely by synthetic events and a virtual clock.

    ``view(state) -> Element`` is re-run after events (not per animation frame);
    springs advance via :meth:`tick`. This mirrors Rune's headless agent loop:
    render PNG, dump tree, script input, diff, repeat.
    """

    def __init__(self, view: Callable[[Any], Element], state: Any = None,
                 width: int = 800, height: int = 600, bg: Any = "#ffffff") -> None:
        self.view, self.state = view, state
        self.width, self.height, self.bg = width, height, bg
        self.clock = 0.0
        self.focus_key: Optional[str] = None
        self.hover_key: Optional[str] = None
        self.pressed_key: Optional[str] = None
        self.springs: dict[str, Spring] = {}
        self.log: list[dict[str, Any]] = []
        self.root = view(state)
        self.node = layout(self.root, width, height)

    def _refresh(self) -> None:
        # Preserve input values/cursor across view rebuilds by key.
        old = {e.key: dict(e.props) for e in self.root.walk() if e.kind == "input"}
        self.root = self.view(self.state)
        for e in self.root.walk():
            if e.kind == "input" and e.key in old and "value" in old[e.key]:
                e.props.setdefault("value", old[e.key]["value"])
                if e.props.get("value") == old[e.key]["value"]:
                    e.props["cursor"] = old[e.key].get("cursor", len(str(e.props["value"])))
        self.node = layout(self.root, self.width, self.height)

    def _ui_state(self) -> dict[str, Any]:
        return {"focus": self.focus_key, "hover": self.hover_key, "pressed": self.pressed_key}

    def screenshot_png(self) -> bytes:
        return render_framebuffer(self.node, self.width, self.height, self.bg, self._ui_state()).to_png()

    def screenshot_svg(self) -> str:
        return render_svg(self.root, self.width, self.height, self.bg, self._ui_state())

    def inspect(self) -> dict[str, Any]:
        return inspect_tree(self.node)

    def tick(self, dt: float = 1 / 60) -> float:
        self.clock += dt
        for s in self.springs.values():
            s.step(dt)
        return self.clock

    def spring(self, name: str, **kw: Any) -> Spring:
        if name not in self.springs:
            self.springs[name] = Spring(**kw)
        return self.springs[name]

    # -- event dispatch ----------------------------------------------------
    def dispatch(self, ev: Event) -> Event:
        handler = getattr(self, f"_on_{ev.type}", None)
        if handler is None:
            raise ValueError(f"unknown event type {ev.type!r}")
        handler(ev)
        self.log.append({"t": round(self.clock, 4), "type": ev.type,
                         "target": ev.target_key, "key": ev.key, "text": ev.text})
        self._refresh()
        return ev

    def _bubble(self, node: Optional[LayoutNode], ev: Event, name: str) -> None:
        if node is None:
            return
        ev.target_key = node.element.key
        for n in reversed(node.path_to()):
            fn = n.element.on.get(name)
            if fn is not None and not n.element.disabled:
                fn(self, ev, n.element)
                ev.handled = True
                if ev.type in ("click",):
                    break

    def _activate(self, node: LayoutNode, ev: Event) -> None:
        e = node.element
        if e.disabled:
            return
        if e.kind in ("checkbox", "switch"):
            e.props["checked"] = not bool(e.props.get("checked"))
            self._bubble(node, ev, "change")
        self._bubble(node, ev, "click")

    def _on_mousemove(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        self.hover_key = hit.element.key if hit else None
        if self.pressed_key:
            pressed = self.node.find(self.pressed_key)
            if pressed is not None and pressed.element.kind == "slider":
                self._slider_to(pressed, ev.x, ev)
        if hit:
            self._bubble(hit, ev, "hover")

    def _on_mousedown(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        if hit is None:
            self.focus_key = None
            return
        self.pressed_key = hit.element.key
        if hit.element.focusable:
            self.focus_key = hit.element.key
        if hit.element.kind == "slider":
            self._slider_to(hit, ev.x, ev)
        self._bubble(hit, ev, "press")

    def _on_mouseup(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        if hit is not None and hit.element.key == self.pressed_key:
            self._activate(hit, ev)
        self.pressed_key = None

    def _on_click(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        if hit is None:
            return
        if hit.element.focusable:
            self.focus_key = hit.element.key
        if hit.element.kind == "slider":
            self._slider_to(hit, ev.x, ev)
        self._activate(hit, ev)

    def _on_dblclick(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        if hit:
            self._bubble(hit, ev, "dblclick")
            self._activate(hit, ev)

    def _on_wheel(self, ev: Event) -> None:
        hit = self.node.hit_test(ev.x, ev.y)
        node = hit
        while node is not None and node.element.kind != "scroll":
            node = node.parent
        if node is not None:
            content = sum(c.bounds.h for c in node.children)
            max_scroll = max(0.0, content - node.bounds.h)
            cur = float(node.element.props.get("scroll_y", 0.0))
            node.element.props["scroll_y"] = max(0.0, min(max_scroll, cur + ev.delta_y))
            ev.target_key = node.element.key
            ev.handled = True
        elif hit:
            self._bubble(hit, ev, "wheel")

    def _slider_to(self, node: LayoutNode, x: float, ev: Event) -> None:
        e, b = node.element, node.bounds
        lo, hi = float(e.props.get("min", 0.0)), float(e.props.get("max", 100.0))
        frac = 0.0 if b.w == 0 else max(0.0, min(1.0, (x - b.x) / b.w))
        step = float(e.props.get("step", 0) or 0)
        val = lo + frac * (hi - lo)
        if step > 0:
            val = round(val / step) * step
        e.props["value"] = max(lo, min(hi, val))
        ev.target_key = e.key
        self._bubble(node, ev, "change")

    def _focused(self) -> Optional[LayoutNode]:
        return self.node.find(self.focus_key) if self.focus_key else None

    def _focusables(self) -> list[LayoutNode]:
        return [n for n in self.node.walk() if n.element.focusable]

    def _on_keydown(self, ev: Event) -> None:
        if ev.key == "Tab":
            items = self._focusables()
            if not items:
                return
            keys = [n.element.key for n in items]
            idx = keys.index(self.focus_key) if self.focus_key in keys else -1
            idx = (idx - 1) % len(items) if "shift" in ev.modifiers else (idx + 1) % len(items)
            self.focus_key = keys[idx]
            ev.target_key, ev.handled = self.focus_key, True
            return
        node = self._focused()
        if node is None:
            return
        e = node.element
        ev.target_key = e.key
        if ev.key in ("Enter", " ") and e.kind in ("button", "checkbox", "switch"):
            self._activate(node, ev)
            return
        if e.kind == "slider" and ev.key in ("ArrowLeft", "ArrowRight", "Home", "End"):
            lo, hi = float(e.props.get("min", 0.0)), float(e.props.get("max", 100.0))
            step = float(e.props.get("step", 0) or (hi - lo) / 20)
            val = float(e.props.get("value", lo))
            val = {"ArrowLeft": val - step, "ArrowRight": val + step,
                   "Home": lo, "End": hi}[ev.key]
            e.props["value"] = max(lo, min(hi, val))
            self._bubble(node, ev, "change")
            return
        if e.kind == "input":
            val = str(e.props.get("value", ""))
            cur = int(e.props.get("cursor", len(val)))
            if ev.key == "Backspace" and cur > 0:
                val, cur = val[:cur - 1] + val[cur:], cur - 1
            elif ev.key == "Delete" and cur < len(val):
                val = val[:cur] + val[cur + 1:]
            elif ev.key == "ArrowLeft":
                cur = max(0, cur - 1)
            elif ev.key == "ArrowRight":
                cur = min(len(val), cur + 1)
            elif ev.key == "Home":
                cur = 0
            elif ev.key == "End":
                cur = len(val)
            elif len(ev.key) == 1 and "ctrl" not in ev.modifiers and "meta" not in ev.modifiers:
                val, cur = val[:cur] + ev.key + val[cur:], cur + 1
            else:
                self._bubble(node, ev, "keydown")
                return
            e.props["value"], e.props["cursor"] = val, cur
            ev.handled = True
            self._bubble(node, ev, "input")
            return
        self._bubble(node, ev, "keydown")

    def _on_keyup(self, ev: Event) -> None:
        node = self._focused()
        if node:
            self._bubble(node, ev, "keyup")

    def _on_text(self, ev: Event) -> None:
        for ch in ev.text:
            self._on_keydown(Event("keydown", key=ch))
        ev.target_key = self.focus_key or ""
        ev.handled = True

    def _on_paste(self, ev: Event) -> None:
        node = self._focused()
        if node is not None and node.element.kind == "input":
            e = node.element
            val = str(e.props.get("value", ""))
            cur = int(e.props.get("cursor", len(val)))
            e.props["value"] = val[:cur] + ev.text + val[cur:]
            e.props["cursor"] = cur + len(ev.text)
            ev.target_key, ev.handled = e.key, True
            self._bubble(node, ev, "input")

    def _on_focus(self, ev: Event) -> None:
        self.focus_key = ev.target_key or self.focus_key

    def _on_blur(self, ev: Event) -> None:
        self.focus_key = None

    # -- scripted-input conveniences (what an agent actually calls) --------
    def click_key(self, key: str) -> Event:
        node = self.node.find(key)
        if node is None:
            raise KeyError(f"no element with key {key!r}")
        cx, cy = node.bounds.center
        return self.dispatch(Event("click", x=cx, y=cy))

    def type_text(self, s: str) -> Event:
        return self.dispatch(Event("text", text=s))

    def press(self, key: str, modifiers: Iterable[str] = ()) -> Event:
        return self.dispatch(Event("keydown", key=key, modifiers=frozenset(modifiers)))

    def run_script(self, script: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run [{'click': key}, {'type': s}, {'key': k}, {'tick': dt}, {'wheel': [x,y,dy]}]."""
        for step in script:
            if "click" in step:
                self.click_key(step["click"])
            elif "type" in step:
                self.type_text(step["type"])
            elif "key" in step:
                self.press(step["key"], step.get("modifiers", ()))
            elif "tick" in step:
                self.tick(float(step["tick"]))
            elif "wheel" in step:
                x, y, dy = step["wheel"]
                self.dispatch(Event("wheel", x=x, y=y, delta_y=dy))
            elif "focus" in step:
                self.dispatch(Event("focus", target_key=step["focus"]))
            else:
                raise ValueError(f"unknown script step {step!r}")
        return self.log


# --------------------------------------------------------------------------
# Screenshot diff + visual gate
# --------------------------------------------------------------------------

def diff_framebuffers(a: Framebuffer, b: Framebuffer, tolerance: int = 0) -> dict[str, Any]:
    if (a.width, a.height) != (b.width, b.height):
        return {"same_size": False, "identical": False,
                "a_size": [a.width, a.height], "b_size": [b.width, b.height],
                "diff_pixels": None, "diff_pct": 100.0, "bbox": None,
                "max_delta": 255, "mean_abs_delta": 255.0}
    diff = 0
    max_delta = 0
    total = 0
    min_x, min_y, max_x, max_y = a.width, a.height, -1, -1
    pa, pb = a.pixels, b.pixels
    for yy in range(a.height):
        row = yy * a.width * 4
        for xx in range(a.width):
            i = row + xx * 4
            d = max(abs(pa[i] - pb[i]), abs(pa[i + 1] - pb[i + 1]),
                    abs(pa[i + 2] - pb[i + 2]), abs(pa[i + 3] - pb[i + 3]))
            total += d
            if d > max_delta:
                max_delta = d
            if d > tolerance:
                diff += 1
                min_x, max_x = min(min_x, xx), max(max_x, xx)
                min_y, max_y = min(min_y, yy), max(max_y, yy)
    n = a.width * a.height
    return {"same_size": True, "identical": diff == 0, "diff_pixels": diff,
            "diff_pct": round(100.0 * diff / n, 4),
            "bbox": None if diff == 0 else {"x": min_x, "y": min_y,
                                            "w": max_x - min_x + 1, "h": max_y - min_y + 1},
            "max_delta": max_delta, "mean_abs_delta": round(total / n, 4)}


def diff_pngs(a_png: bytes, b_png: bytes, tolerance: int = 0) -> dict[str, Any]:
    return diff_framebuffers(decode_png(a_png), decode_png(b_png), tolerance)


def diff_image_png(a: Framebuffer, b: Framebuffer) -> bytes:
    """Highlight differing pixels in magenta over a dimmed copy of ``a``."""
    out = Framebuffer(a.width, a.height, "#000000")
    for yy in range(a.height):
        for xx in range(a.width):
            pa, pb = a.get(xx, yy), b.get(xx, yy) if (xx < b.width and yy < b.height) else (0, 0, 0, 0)
            if pa != pb:
                out.set(xx, yy, (255, 0, 255, 255))
            else:
                out.set(xx, yy, (pa[0] // 3, pa[1] // 3, pa[2] // 3, 255))
    return out.to_png()


def rune_ui_is_win(*, rendered: bool, inspected: bool, overflow_count: int,
                   contrast_failures: int, duplicate_keys: int,
                   diff_pct: float, diff_budget_pct: float) -> bool:
    """Verdict core; mirrored by rattle-rune-ui/src/lib.rt ``rune_ui_is_win``."""
    return bool(rendered and inspected and overflow_count == 0
                and contrast_failures == 0 and duplicate_keys == 0
                and diff_pct <= diff_budget_pct)


def visual_gate(root: Element, width: int = 800, height: int = 600,
                *, baseline_png: Optional[bytes] = None,
                diff_budget_pct: float = 0.0, min_target: float = 24.0,
                min_contrast: float = 4.5) -> dict[str, Any]:
    """Agent visual gate: overflow / contrast / target size / keys / screenshot diff."""
    node = layout(root, width, height)
    findings: list[dict[str, Any]] = []
    keys: dict[str, int] = {}
    for n in node.walk():
        e, b = n.element, n.bounds
        keys[e.key] = keys.get(e.key, 0) + 1
        if not e.visible:
            continue
        if b.x < -0.5 or b.y < -0.5 or b.right > width + 0.5 or b.bottom > height + 0.5:
            if not (n.parent is not None and n.parent.element.kind == "scroll"):
                findings.append({"kind": "overflow", "key": e.key, "bounds": b.as_dict()})
        if e.focusable and (b.w < min_target or b.h < min_target):
            findings.append({"kind": "small_target", "key": e.key, "bounds": b.as_dict(),
                             "min_target": min_target})
        if e.kind in ("text", "button") and e.text:
            bg = _effective_bg(e)
            if bg is None:  # inherit nearest painted ancestor
                anc = n.parent
                while anc is not None and bg is None:
                    bg = _effective_bg(anc.element)
                    anc = anc.parent
            ratio = contrast_ratio(e.style.fg, bg or "#ffffff")
            large = e.style.font_size >= 24 or (e.style.font_size >= 18.66 and e.style.font_weight >= 700)
            need = 3.0 if large else min_contrast
            if ratio < need:
                findings.append({"kind": "contrast", "key": e.key,
                                 "ratio": round(ratio, 2), "required": need})
        if e.kind == "button" and not (e.text or e.label):
            findings.append({"kind": "unlabelled", "key": e.key})
    duplicates = sorted(k for k, v in keys.items() if v > 1 and k not in ("text", "box", "row", "col"))
    for k in duplicates:
        findings.append({"kind": "duplicate_key", "key": k})
    fb = render_framebuffer(node, width, height)
    diff_pct = 0.0
    diff = None
    if baseline_png is not None:
        diff = diff_pngs(baseline_png, fb.to_png())
        diff_pct = float(diff["diff_pct"])
        if diff_pct > diff_budget_pct:
            findings.append({"kind": "screenshot_diff", "diff_pct": diff_pct,
                             "budget_pct": diff_budget_pct, "bbox": diff["bbox"]})
    overflow = sum(1 for f in findings if f["kind"] == "overflow")
    contrast_fails = sum(1 for f in findings if f["kind"] == "contrast")
    win = rune_ui_is_win(rendered=True, inspected=True, overflow_count=overflow,
                         contrast_failures=contrast_fails, duplicate_keys=len(duplicates),
                         diff_pct=diff_pct, diff_budget_pct=diff_budget_pct) \
        and not any(f["kind"] in ("small_target", "unlabelled") for f in findings)
    return {"verdict": "win" if win else "reject", "findings": findings,
            "elements": sum(1 for _ in node.walk()), "diff": diff,
            "png_sha256": fb.sha256(), "inspection": inspect_text(node)}


# --------------------------------------------------------------------------
# Completeness inventory, bench, contract/scaffold, demo
# --------------------------------------------------------------------------

def completeness_inventory() -> dict[str, Any]:
    """Honest feature inventory vs a native GPU UI framework (Rune-class)."""
    items = [
        ("declarative component tree + view(state)", "implemented"),
        ("flex layout (grow/justify/align/gap/padding)", "implemented"),
        ("grid layout (fr columns)", "implemented"),
        ("flex wrap", "partial"),  # honoured as overflow finding, no line breaking
        ("styles/materials/gradients/radius/shadow", "implemented"),
        ("headless PNG render (stdlib writer+reader)", "implemented"),
        ("headless SVG render", "implemented"),
        ("element inspection tree with bounds/roles", "implemented"),
        ("synthetic mouse/keyboard/text/paste/wheel", "implemented"),
        ("focus traversal + text editing + slider/checkbox", "implemented"),
        ("virtual clock + physics springs + tweens", "implemented"),
        ("screenshot diff + visual gate", "implemented"),
        ("scroll container (offset + wheel)", "partial"),  # no clipping/momentum
        ("accessibility tree", "partial"),  # roles/labels only, no OS bridge
        ("GPU renderer (wgpu/Metal/Vulkan)", "missing"),  # detection + CPU fallback only
        ("GPU-optional detection + honest CPU fallback", "implemented"),
        ("real text shaping / font loading / IME", "missing"),  # 3x5 bitmap font
        ("OS windows / native packaging / hot reload", "missing"),
        ("image decoding (png/jpeg in <image>)", "missing"),  # placeholder plate
        ("video recording of headless runs", "missing"),
    ]
    counts = {"implemented": 0, "partial": 0, "missing": 0}
    for _, status in items:
        counts[status] += 1
    score = (counts["implemented"] + 0.5 * counts["partial"]) / len(items)
    return {"items": [{"feature": f, "status": s} for f, s in items],
            "counts": counts, "score": round(score, 3)}


def _bench_tree(n: int, nested: bool = False) -> Element:
    rows = []
    per = 10
    for r in range(max(1, n // per)):
        cells = []
        for i in range(per):
            leaf = box(key=f"c{r}-{i}", width=40, height=24,
                       style=Style(bg="#%02x%02x%02x" % (30 + i * 20, 80, 160), radius=0))
            if nested:  # deep chain: naive re-measurement is quadratic in depth
                for depth in range(10):
                    leaf = col(leaf, key=f"cell{r}-{i}-{depth}")
            cells.append(leaf)
        rows.append(row(*cells, key=f"row{r}", gap=4))
    return col(*rows, key="root", gap=4, padding=8)


def bench_rune_ui(n: int = 200, width: int = 520, height: int = 400) -> dict[str, Any]:
    """Fast (memoised measure + span painter) vs naive, identical output required.

    Layout bench uses a nested tree (naive re-measures subtrees per query);
    render bench uses flat rects (naive scans every element per pixel).
    """
    tree = _bench_tree(n, nested=True)
    t0 = time.perf_counter()
    fast_node = layout(tree, width, height)
    fast_layout_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    naive_node = layout(tree, width, height, naive=True)
    naive_layout_s = time.perf_counter() - t0
    fast_bounds = [nd.bounds.as_dict() for nd in fast_node.walk()]
    naive_bounds = [nd.bounds.as_dict() for nd in naive_node.walk()]

    flat = layout(_bench_tree(100), 300, 300)
    t0 = time.perf_counter()
    fast_fb = render_framebuffer(flat, 300, 300)
    fast_render_s = time.perf_counter() - t0
    painted = [(nd.bounds, _effective_bg(nd.element)) for nd in flat.walk()
               if _effective_bg(nd.element) is not None]
    t0 = time.perf_counter()
    naive_fb = Framebuffer(300, 300, "#ffffff")
    for yy in range(300):
        for xx in range(300):
            for b, c in reversed(painted):
                if b.contains(xx + 0.5, yy + 0.5):
                    naive_fb.set(xx, yy, c)  # type: ignore[arg-type]
                    break
    naive_render_s = time.perf_counter() - t0
    return {
        "elements": len(fast_bounds),
        "layout_identical": fast_bounds == naive_bounds,
        "render_identical": fast_fb.pixels == naive_fb.pixels,
        "fast_layout_s": round(fast_layout_s, 6), "naive_layout_s": round(naive_layout_s, 6),
        "layout_speedup": round(naive_layout_s / max(fast_layout_s, 1e-9), 2),
        "fast_render_s": round(fast_render_s, 6), "naive_render_s": round(naive_render_s, 6),
        "render_speedup": round(naive_render_s / max(fast_render_s, 1e-9), 2),
        "png_bytes": len(fast_fb.to_png()), "png_sha256": fast_fb.sha256(),
        "gpu": detect_gpu(),
    }


def rattle_rune_ui_contract_text() -> str:
    return """# Contract: rattle-rune-ui headless declarative UI

## Requires
- effects: none
- A declarative element tree built with row/col/grid/text/button/input/checkbox/slider builders, laid out in a positive viewport.
- Rendering runs on the Python 3.11+ standard library; GPU-optional detection probes hardware/drivers/env and honestly falls back to the CPU raster path (no GPU renderer ships yet, a detected GPU is reported, never claimed as used); no window, network, or third-party dependency is required.

## Ensures
- Layout is deterministic: flex grow, justify, align, gap, padding, and grid fr columns produce identical bounds on every run for the same tree and viewport.
- Headless render produces a valid PNG (stdlib writer, CRC-checked reader) and well-formed SVG with escaped text for the same tree.
- The inspection tree reports every element key, kind, role, label, and bounds, and hit-testing returns the deepest visible element at a point.
- Synthetic mouse, keyboard, text, paste, and wheel events drive focus traversal, text editing, checkbox/switch toggling, slider values, and scroll offsets on a virtual clock.
- Springs integrate stiffness, damping, and mass with substeps and settle exactly on target; animation never re-runs view code per frame.
- The visual gate rejects overflow, contrast failures, duplicate keys, small targets, and screenshot diffs beyond budget; the verdict core is specified in Rattle (rattle-rune-ui/src/lib.rt) and mirrored by the harness.
- Bench output is identical between the memoised/span path and the naive re-measure/per-pixel path before any speedup is reported.

## Failure modes
- Non-positive viewport, unknown element kind, unknown material, or unknown colour: reject with ValueError before rendering.
- Corrupt or unsupported PNG input to the diff: reject with ValueError on CRC, filter, depth, or colour-type checks.
- Overflow, contrast, duplicate-key, or over-budget screenshot diff: verdict rejected, UI cannot ship.

## Assumptions
- CPU rasterisation with a built-in bitmap font stands in for a GPU renderer and real text shaping; GPU detection is probe-only until a real GPU backend lands; completeness_inventory enumerates the gaps honestly.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_rune_ui_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Rune-UI verdict core, written in Rattle (.rt).
// A headless UI ships only when it rendered, was inspected, has no overflow,
// no contrast failures, no duplicate keys, and its screenshot diff is in budget.

#[total]
pub fn rune_ui_is_win(
    rendered: bool,
    inspected: bool,
    overflow_count: u32,
    contrast_failures: u32,
    duplicate_keys: u32,
    diff_pct_x100: u32,
    diff_budget_pct_x100: u32,
) -> bool
    ensures win {
        result ≡ true →
            rendered ≡ true ∧ inspected ≡ true ∧
            overflow_count ≡ 0 ∧ contrast_failures ≡ 0 ∧ duplicate_keys ≡ 0 ∧
            diff_pct_x100 ≤ diff_budget_pct_x100
    }
    ensures deny_overflow {
        overflow_count > 0 → result ≡ false
    }
    ensures deny_uninspected {
        inspected ≡ false → result ≡ false
    }
{
    rendered
        && inspected
        && overflow_count == 0
        && contrast_failures == 0
        && duplicate_keys == 0
        && diff_pct_x100 <= diff_budget_pct_x100
}
'''


def scaffold_rune_ui(root: str | Path) -> list[str]:
    root = Path(root)
    files = {root / "contracts" / "rattle-rune-ui.md": rattle_rune_ui_contract_text(),
             root / "rattle-rune-ui" / "src" / "lib.rt": rattle_rune_ui_source_text()}
    written = []
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(str(path))
    return written


def demo_app() -> HeadlessApp:
    """Counter + form demo an agent can drive headlessly end to end."""
    state: dict[str, Any] = {"count": 0, "name": "", "notify": True, "volume": 40.0}

    def view(s: dict[str, Any]) -> Element:
        return col(
            text("RATTLE RUNE UI", key="title", style=Style(font_size=22, font_weight=700)),
            text(f"Count: {s['count']}", key="count-label"),
            row(
                button("Increment", key="inc",
                       on_click=lambda app, ev, e: s.__setitem__("count", s["count"] + 1)),
                button("Reset", key="reset",
                       on_click=lambda app, ev, e: s.__setitem__("count", 0)),
                gap=8, key="actions"),
            input_field(s["name"], placeholder="Your name", key="name",
                        on_input=lambda app, ev, e: s.__setitem__("name", e.props["value"])),
            checkbox("Notify me", checked=s["notify"], key="notify",
                     on_change=lambda app, ev, e: s.__setitem__("notify", e.props["checked"])),
            slider(s["volume"], key="volume",
                   on_change=lambda app, ev, e: s.__setitem__("volume", e.props["value"])),
            progress(min(1.0, s["count"] / 10), key="progress"),
            key="root", gap=12, padding=20, style=Style(bg="#f8fafc", gap=12, padding=20))

    return HeadlessApp(view, state, width=480, height=420)


def demo_rune_ui() -> dict[str, Any]:
    app = demo_app()
    before = app.screenshot_png()
    app.run_script([{"click": "inc"}, {"click": "inc"}, {"focus": "name"},
                    {"type": "Ada"}, {"click": "notify"}, {"tick": 0.5}])
    after = app.screenshot_png()
    gate = visual_gate(app.root, app.width, app.height)
    return {"state": dict(app.state), "clock": app.clock, "log": app.log,
            "diff": diff_pngs(before, after), "gate_verdict": gate["verdict"],
            "inspection": inspect_text(app.node),
            "gpu": detect_gpu(),
            "completeness": completeness_inventory()["counts"]}
