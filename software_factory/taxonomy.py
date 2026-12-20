"""Rattle Taxonomy lane: connect images by the techniques behind them.

Independent MIT implementation, Python 3.11+ standard library only.
Inspired by Jason Murray's (@jason_swet) "taxonomy of visuals" / Iris by
Modern Art Direction -- a proprietary beta tool (waitlist/course access, no
open licence found) that connects images through the techniques and ideas
behind them across operation/domain/technique/execution levels. Nothing of
theirs is copied: the seed knowledge base below is original writing built on
public-domain Gestalt psychology (1912-) and standard design vocabulary.

What this lane does, deterministically and offline:

- a technique graph: operation/domain/technique/effect/idea/image/style
  nodes with typed edges, BFS paths, components, PageRank, betweenness;
- image classification from metadata, palette (hue/value/saturation math),
  and composition features -- every hit carries human-readable evidence;
- connecting images by shared techniques (Jaccard/cosine over technique
  vectors), with explanations and cluster/bridge analysis;
- a deliberate-choice recommender: given a communication goal it ranks
  techniques with rationale and trade-offs, and enforces restraint
  (two or three standout moves, not twelve);
- a style knowledge base and style matching;
- completeness inventory stating plainly what heuristics cannot do
  (no CLIP/ML vision, no image library, no learned embeddings).
"""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

TAXONOMY_SCHEMA_VERSION = "1.0"

OPERATIONS = {
    "differentiate": "What is different here? Make one thing stand apart from the rest.",
    "group": "What belongs together? Bind separate elements into one reading.",
    "sequence": "Where do I look next? Order attention through the frame.",
    "infer": "What does this mean beyond what I see? Invite a conclusion.",
}
DOMAINS = {
    "color": "Hue, value, saturation relationships.",
    "space": "Placement, scale, emptiness, framing.",
    "form": "Shape, repetition, geometry, figure and ground.",
    "type": "Letterforms as image and as language.",
    "light": "Illumination, shadow, glow, atmosphere.",
    "material": "Texture, medium, surface, process traces.",
    "subject": "What is depicted and what it stands for.",
    "time": "Motion, sequence, before/after, duration.",
}

# (id, name, domain, operation, description, cues, effects, deliberate guidance)
_TECHNIQUES: list[tuple] = [
    ("saturation-accent", "Saturation accent", "color", "differentiate",
     "One element carries far more chroma than everything around it.",
     ("vivid", "pop of color", "saturated", "neon accent"), ("attention", "energy"),
     "Use when exactly one claim must be unmissable; mute everything else first."),
    ("complementary-pairing", "Complementary pairing", "color", "differentiate",
     "Opposite hues placed together vibrate and intensify each other.",
     ("complementary", "orange and blue", "red and green", "opposite hues"), ("tension", "vibrancy"),
     "Strongest at unequal areas: a field of one, a strike of the other."),
    ("value-accent", "Value accent", "color", "differentiate",
     "A light shape on a dark field, or the reverse, reads before hue does.",
     ("spotlight", "dark background", "bright subject", "chiaroscuro"), ("focus", "drama"),
     "Check it in grayscale; if it survives, the hierarchy is real."),
    ("tone-on-tone", "Tone on tone", "color", "group",
     "Elements share a narrow hue/value band so they read as one family.",
     ("monochrome", "tonal", "single hue", "muted palette"), ("calm", "unity", "premium"),
     "Restraint reads as confidence; add one deliberate break or it goes flat."),
    ("analogous-harmony", "Analogous harmony", "color", "group",
     "Neighbouring hues blend into a continuous, natural-feeling field.",
     ("analogous", "gradient sky", "warm palette", "cool palette"), ("harmony", "calm"),
     "Let temperature do the grouping; keep saturation steps small."),
    ("color-blocking", "Color blocking", "color", "group",
     "Flat fields of distinct colour partition the frame into territories.",
     ("color block", "flat color", "bold blocks", "split background"), ("structure", "boldness"),
     "Blocks are architecture: align their edges with the composition grid."),
    ("simultaneous-contrast", "Simultaneous contrast", "color", "infer",
     "The same colour looks different on different grounds, proving context rules perception.",
     ("optical illusion", "same color", "context effect"), ("wit", "surprise"),
     "A demonstration technique; the viewer must be able to verify the trick."),
    ("negative-space", "Negative space", "space", "differentiate",
     "Emptiness around a subject isolates it and raises its status.",
     ("negative space", "minimal", "lots of empty", "isolated subject"), ("premium", "focus", "calm"),
     "Empty is not unfinished; protect the margin from late additions."),
    ("halo-framing", "Halo framing", "space", "differentiate",
     "A ring, arch, or clear zone crowns the subject like a halo.",
     ("halo", "arch frame", "circle behind", "framed subject"), ("reverence", "focus"),
     "Works when the frame echoes the subject's silhouette."),
    ("scale-contrast", "Scale contrast", "space", "differentiate",
     "An element at the wrong size forces a second look and a story.",
     ("giant", "tiny figure", "oversized", "miniature", "scale"), ("surprise", "humour", "awe"),
     "One wrong size is a statement; three is a mess."),
    ("rule-of-thirds", "Rule of thirds", "space", "sequence",
     "Focal points sit on third-lines, leaving room for gaze and motion.",
     ("rule of thirds", "off-center", "off centre"), ("balance", "movement"),
     "Give the subject somewhere to look or go; do not centre by default."),
    ("leading-lines", "Leading lines", "space", "sequence",
     "Edges, roads, arms, or light rays conduct the eye to the subject.",
     ("leading lines", "perspective lines", "road to", "converging"), ("direction", "depth"),
     "Lines must land on the subject, not merely point vaguely inward."),
    ("crop-tension", "Crop tension", "space", "infer",
     "Cutting a subject at the frame edge implies a larger world beyond it.",
     ("cropped", "cut off", "bleeds off edge", "partial subject"), ("energy", "immediacy"),
     "Crop decisively at a joint-free point; a near-miss looks accidental."),
    ("symmetry", "Symmetry", "form", "group",
     "Mirrored halves signal order, ritual, and inevitability.",
     ("symmetrical", "symmetry", "mirrored", "centered composition"), ("order", "formality", "calm"),
     "Break it once, deliberately, or accept full ceremonial stillness."),
    ("repetition", "Repetition", "form", "group",
     "Repeated units form a pattern the eye reads as one texture or crowd.",
     ("repeated", "pattern", "rows of", "grid of", "many identical"), ("rhythm", "abundance"),
     "Vary one unit to create the story; uniform repetition is wallpaper."),
    ("similarity", "Similarity", "form", "group",
     "Like shapes/colours/sizes are read as a set even when scattered.",
     ("matching", "same shape", "uniform", "series"), ("unity", "clarity"),
     "Similarity is a promise; do not make unlike things look alike."),
    ("proximity-clustering", "Proximity clustering", "form", "group",
     "Things near each other are read as related before any line connects them.",
     ("clustered", "grouped together", "close together"), ("clarity", "structure"),
     "Whitespace between groups must exceed whitespace inside groups."),
    ("common-region", "Common region", "form", "group",
     "A shared boundary or background binds contents into one unit.",
     ("boxed", "card", "panel", "enclosed", "badge"), ("structure", "clarity"),
     "The container is a claim: everything inside is one thought."),
    ("figure-ground-reversal", "Figure-ground reversal", "form", "infer",
     "Background and subject swap roles; two readings alternate.",
     ("figure ground", "negative space illusion", "reversible", "hidden shape"), ("wit", "surprise"),
     "Both readings must be fully drawn; a half-formed second image fails."),
    ("closure", "Closure", "form", "infer",
     "Incomplete contours are completed by the viewer, who becomes co-author.",
     ("incomplete", "implied shape", "broken outline", "suggested form"), ("participation", "elegance"),
     "Remove the minimum; the viewer should complete it instantly, not solve it."),
    ("good-continuation", "Good continuation", "form", "sequence",
     "Aligned edges are read as one flowing line across interruptions.",
     ("flowing line", "continuous curve", "swoosh", "ribbon"), ("flow", "elegance"),
     "Interruptions are fine if direction and curvature agree."),
    ("type-as-image", "Type as image", "type", "differentiate",
     "Letterforms are scaled/cropped until they function as picture, not text.",
     ("huge type", "giant letters", "typography poster", "cropped letters"), ("boldness", "identity"),
     "Legibility can be sacrificed once, for one word, on purpose."),
    ("type-anchorage", "Type anchorage", "type", "infer",
     "A caption or headline fixes which of an image's meanings is intended.",
     ("headline", "caption", "slogan", "tagline"), ("clarity", "meaning"),
     "Words should narrow meaning, not repeat what the picture already says."),
    ("handwritten-trace", "Handwritten trace", "type", "infer",
     "Hand lettering signals a human was here; intimacy and process.",
     ("handwritten", "hand drawn text", "marker", "scribble"), ("intimacy", "authenticity"),
     "One hand, one pen weight; mixing scripts breaks the spell."),
    ("glow", "Glow", "light", "differentiate",
     "A luminous halo separates the subject and implies energy or sanctity.",
     ("glow", "glowing", "radiant", "backlit halo"), ("energy", "reverence"),
     "Glow needs a darker surround to read against."),
    ("hard-shadow", "Hard shadow", "light", "differentiate",
     "Crisp cast shadows add graphic structure and time-of-day evidence.",
     ("hard shadow", "sharp shadow", "midday sun", "cast shadow"), ("structure", "heat", "realism"),
     "Shadow direction must agree across every object."),
    ("silhouette", "Silhouette", "light", "infer",
     "A subject reduced to its outline trades detail for emblem.",
     ("silhouette", "backlit", "shadow figure", "outline only"), ("mystery", "iconic"),
     "The outline alone must be recognisable; test at thumbnail size."),
    ("atmospheric-depth", "Atmospheric depth", "light", "sequence",
     "Haze and value steps stack planes from foreground to horizon.",
     ("fog", "haze", "misty layers", "aerial perspective"), ("depth", "calm"),
     "Each plane lighter and cooler than the one before it."),
    ("texture-contrast", "Texture contrast", "material", "differentiate",
     "Rough against smooth makes both surfaces more themselves.",
     ("rough and smooth", "texture", "grain", "tactile"), ("tactility", "richness"),
     "Light must rake across the rough surface or the texture vanishes."),
    ("material-honesty", "Material honesty", "material", "infer",
     "The medium shows its making: grain, brushstroke, pixel, paper edge.",
     ("raw material", "visible brushstrokes", "film grain", "paper texture"), ("authenticity", "craft"),
     "Process traces must be real or convincingly consistent, never decorative noise."),
    ("collage-layering", "Collage layering", "material", "group",
     "Cut fragments from different sources share one plane and one argument.",
     ("collage", "cut out", "mixed media", "scrapbook"), ("energy", "play"),
     "Unify with one constant: palette, edge treatment, or scale logic."),
    ("semantic-contrast", "Semantic contrast", "subject", "infer",
     "Two meanings that should not coexist are forced into one frame.",
     ("contrast of ideas", "juxtaposition", "irony", "unexpected pairing"), ("wit", "tension", "meaning"),
     "The friction is the message; do not explain it away in copy."),
    ("semantic-compounding", "Semantic compounding", "subject", "infer",
     "One subject is built out of another, fusing both meanings into a single form.",
     ("made of", "formed by", "shape made from", "composed of stamps"), ("wit", "meaning", "memorability"),
     "Both readings must be instant; if one needs a caption, simplify."),
    ("metaphor-substitution", "Metaphor substitution", "subject", "infer",
     "An object stands in for an abstract idea it resembles in behaviour.",
     ("metaphor", "stands for", "symbolizes", "symbolises"), ("meaning", "memorability"),
     "Choose metaphors whose behaviour matches, not just whose shape rhymes."),
    ("implied-presence", "Implied presence", "subject", "infer",
     "Traces of an absent subject (shadow, footprint, empty chair) imply the story.",
     ("empty chair", "footprints", "absence", "trace of"), ("mystery", "emotion"),
     "One clear trace beats three vague ones."),
    ("face-schema", "Face schema", "subject", "differentiate",
     "Two dots and a curve trigger face detection; attention is involuntary.",
     ("face", "eyes looking", "portrait", "gaze"), ("attention", "emotion"),
     "Gaze direction steers the viewer; aim it at the message or the camera."),
    ("direct-gaze", "Direct gaze", "subject", "sequence",
     "Eyes into the lens stop the scroll and start a confrontation or a bond.",
     ("looking at camera", "eye contact", "staring"), ("attention", "intimacy", "confrontation"),
     "Use when the viewer must feel addressed, not when they should observe."),
    ("before-after", "Before / after", "time", "sequence",
     "Two states side by side make change itself the subject.",
     ("before and after", "before/after", "transformation"), ("proof", "clarity"),
     "Same angle, same light; any difference must be the claimed change."),
    ("motion-blur", "Motion blur", "time", "differentiate",
     "Blurred movement against a still subject separates speed from rest.",
     ("motion blur", "blurred background", "panning", "speed"), ("energy", "speed"),
     "Blur direction must match travel direction."),
    ("frozen-moment", "Frozen moment", "time", "infer",
     "An instant too fast for the eye is held still for inspection.",
     ("frozen", "splash", "mid-air", "high speed"), ("awe", "surprise"),
     "The moment must be unrepeatable-looking, not merely sharp."),
    ("progressive-reveal", "Progressive reveal", "time", "sequence",
     "Information is disclosed in stages across frames or scroll.",
     ("reveal", "step by step", "sequence of frames", "stages"), ("curiosity", "clarity"),
     "Each stage must reward and withhold at the same time."),
    ("density-emergence", "Density emergence", "form", "group",
     "Many small marks accumulate into a larger shape or field.",
     ("dots form", "particles", "swarm", "pointillism", "halftone"), ("wonder", "scale"),
     "Read at two distances: marks up close, image from afar."),
    ("frame-within-frame", "Frame within frame", "space", "sequence",
     "A doorway, window, or mirror inside the picture stages the subject.",
     ("through doorway", "window frame", "mirror", "archway"), ("depth", "voyeurism", "focus"),
     "The inner frame should crop with intent, not just surround."),
    ("diagonal-dynamics", "Diagonal dynamics", "space", "sequence",
     "Diagonal axes inject movement into an otherwise stable frame.",
     ("diagonal", "tilted", "dutch angle", "slanted"), ("energy", "unease"),
     "One dominant diagonal; competing diagonals cancel out."),
    ("grid-breaking", "Grid breaking", "space", "differentiate",
     "One element violates an established grid and inherits all the attention.",
     ("breaking the grid", "off grid", "overlaps margin", "rule break"), ("rebellion", "attention"),
     "The grid must be visible first; you cannot break what was never built."),
    ("annotation", "Annotation", "type", "sequence",
     "Labels, arrows, and leader lines turn looking into reading.",
     ("labeled diagram", "labelled diagram", "arrows pointing", "callouts"), ("clarity", "authority"),
     "Annotate decisions, not everything; three callouts is a diagram, thirty is noise."),
    ("data-encoding", "Data encoding", "form", "infer",
     "Size, position, or colour encodes quantity so pattern becomes argument.",
     ("chart", "graph", "data visualization", "data visualisation"), ("authority", "clarity"),
     "The encoding must be decodable without the legend for the main claim."),
]

# technique id -> (synergises_with, conflicts_with)
_RELATIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "saturation-accent": (("negative-space", "tone-on-tone"), ("complementary-pairing",)),
    "negative-space": (("value-accent", "halo-framing", "type-as-image"), ("density-emergence", "collage-layering")),
    "symmetry": (("halo-framing", "tone-on-tone"), ("diagonal-dynamics", "crop-tension")),
    "semantic-compounding": (("closure", "negative-space"), ("annotation",)),
    "semantic-contrast": (("scale-contrast", "color-blocking"), ("analogous-harmony",)),
    "repetition": (("density-emergence", "similarity"), ("negative-space",)),
    "glow": (("value-accent", "silhouette"), ("hard-shadow",)),
    "grid-breaking": (("type-as-image", "color-blocking"), ("symmetry",)),
    "direct-gaze": (("face-schema", "negative-space"), ("implied-presence",)),
    "motion-blur": (("diagonal-dynamics", "leading-lines"), ("frozen-moment",)),
    "collage-layering": (("handwritten-trace", "semantic-contrast"), ("tone-on-tone", "negative-space")),
    "before-after": (("annotation", "data-encoding"), ("figure-ground-reversal",)),
}

_STYLES: list[dict[str, Any]] = [
    {"id": "swiss-editorial", "name": "Swiss editorial", "techniques": ["grid-breaking", "type-as-image", "negative-space", "proximity-clustering"],
     "palette": "near-monochrome with one accent", "type": "neo-grotesque, left-aligned", "avoid": ["centered hero", "decorative gradients"]},
    {"id": "bauhaus", "name": "Bauhaus", "techniques": ["color-blocking", "similarity", "diagonal-dynamics", "type-as-image"],
     "palette": "primary red/yellow/blue on warm white", "type": "geometric sans", "avoid": ["photographic texture"]},
    {"id": "brutalist", "name": "Brutalist", "techniques": ["type-as-image", "hard-shadow", "material-honesty", "crop-tension"],
     "palette": "raw black/white, one harsh accent", "type": "monospace or grotesque at extreme sizes", "avoid": ["soft shadows", "rounded friendliness"]},
    {"id": "minimal-luxury", "name": "Minimal luxury", "techniques": ["negative-space", "tone-on-tone", "halo-framing", "material-honesty"],
     "palette": "warm neutrals, deep single hue", "type": "high-contrast serif or light sans, wide tracking", "avoid": ["saturation accents", "badges"]},
    {"id": "maximalist-collage", "name": "Maximalist collage", "techniques": ["collage-layering", "semantic-contrast", "repetition", "handwritten-trace"],
     "palette": "clashing saturated fields", "type": "mixed display faces", "avoid": ["negative space", "restraint"]},
    {"id": "art-deco", "name": "Art deco", "techniques": ["symmetry", "repetition", "halo-framing", "glow"],
     "palette": "gold/black/deep jewel tones", "type": "geometric display caps", "avoid": ["organic asymmetry"]},
    {"id": "documentary", "name": "Documentary", "techniques": ["direct-gaze", "material-honesty", "crop-tension", "implied-presence"],
     "palette": "available-light natural colour", "type": "quiet caption sans", "avoid": ["studio glow", "staging"]},
    {"id": "surreal", "name": "Surreal", "techniques": ["scale-contrast", "semantic-compounding", "atmospheric-depth", "implied-presence"],
     "palette": "dreamlike analogous with one wrong note", "type": "minimal or none", "avoid": ["explanation"]},
    {"id": "pop", "name": "Pop", "techniques": ["complementary-pairing", "color-blocking", "density-emergence", "type-as-image"],
     "palette": "flat saturated complements", "type": "bold condensed caps", "avoid": ["muted tonal fields"]},
    {"id": "technical-diagram", "name": "Technical diagram", "techniques": ["annotation", "data-encoding", "common-region", "good-continuation"],
     "palette": "ink on paper, one signal colour", "type": "monospace labels", "avoid": ["atmospheric effects"]},
    {"id": "noir", "name": "Noir", "techniques": ["silhouette", "value-accent", "hard-shadow", "frame-within-frame"],
     "palette": "black/white with crushed shadows", "type": "condensed caps, letterspaced", "avoid": ["bright flat colour"]},
    {"id": "pastoral", "name": "Pastoral", "techniques": ["analogous-harmony", "atmospheric-depth", "leading-lines", "texture-contrast"],
     "palette": "earth and sky analogous bands", "type": "humanist serif", "avoid": ["neon accents", "hard geometry"]},
    {"id": "vaporwave", "name": "Vaporwave", "techniques": ["glow", "collage-layering", "repetition", "semantic-contrast"],
     "palette": "pink/cyan gradients, chrome", "type": "italic serif mixed with katakana-like marks", "avoid": ["material honesty"]},
    {"id": "editorial-photo", "name": "Editorial photo essay", "techniques": ["rule-of-thirds", "leading-lines", "type-anchorage", "direct-gaze"],
     "palette": "graded natural colour", "type": "serif display + sans captions", "avoid": ["stock-photo centring"]},
]


@dataclass(frozen=True)
class Technique:
    id: str
    name: str
    domain: str
    operation: str
    description: str
    cues: tuple[str, ...]
    effects: tuple[str, ...]
    guidance: str

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "domain": self.domain,
                "operation": self.operation, "description": self.description,
                "cues": list(self.cues), "effects": list(self.effects),
                "guidance": self.guidance}


_KB_CACHE: Optional[dict[str, Technique]] = None


def technique_kb() -> dict[str, Technique]:
    global _KB_CACHE
    if _KB_CACHE is None:
        _KB_CACHE = {t[0]: Technique(t[0], t[1], t[2], t[3], t[4], tuple(t[5]),
                                     tuple(t[6]), t[7]) for t in _TECHNIQUES}
    return _KB_CACHE


def style_kb() -> list[dict[str, Any]]:
    return [dict(s, techniques=list(s["techniques"]), avoid=list(s["avoid"])) for s in _STYLES]


# --------------------------------------------------------------------------
# Technique graph
# --------------------------------------------------------------------------

@dataclass
class Node:
    id: str
    kind: str          # operation|domain|technique|effect|idea|image|style
    label: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    src: str
    dst: str
    relation: str      # belongs_to|performs|evokes|synergises|conflicts|uses|exemplifies|matches
    weight: float = 1.0


class TechniqueGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._adj: dict[str, list[Edge]] = defaultdict(list)

    def add_node(self, node_id: str, kind: str, label: str = "", **attrs: Any) -> Node:
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(node_id, kind, label or node_id, attrs)
        return self.nodes[node_id]

    def add_edge(self, src: str, dst: str, relation: str, weight: float = 1.0,
                 bidirectional: bool = False) -> Edge:
        for nid in (src, dst):
            if nid not in self.nodes:
                raise KeyError(f"unknown node {nid!r}; add it before connecting")
        e = Edge(src, dst, relation, float(weight))
        self.edges.append(e)
        self._adj[src].append(e)
        if bidirectional:
            rev = Edge(dst, src, relation, float(weight))
            self.edges.append(rev)
            self._adj[dst].append(rev)
        return e

    def neighbors(self, node_id: str, relation: Optional[str] = None) -> list[str]:
        return [e.dst for e in self._adj.get(node_id, [])
                if relation is None or e.relation == relation]

    def shortest_path(self, src: str, dst: str) -> Optional[list[str]]:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError("unknown node in path query")
        prev: dict[str, Optional[str]] = {src: None}
        queue = deque([src])
        while queue:
            cur = queue.popleft()
            if cur == dst:
                break
            for nxt in self.neighbors(cur):
                if nxt not in prev:
                    prev[nxt] = cur
                    queue.append(nxt)
        if dst not in prev:
            return None
        path, cur = [], dst  # type: ignore[var-annotated]
        while cur is not None:
            path.append(cur)
            cur = prev[cur]  # type: ignore[assignment]
        return list(reversed(path))

    def components(self) -> list[list[str]]:
        seen: set[str] = set()
        comps = []
        undirected: dict[str, set[str]] = defaultdict(set)
        for e in self.edges:
            undirected[e.src].add(e.dst)
            undirected[e.dst].add(e.src)
        for nid in self.nodes:
            if nid in seen:
                continue
            comp, stack = [], [nid]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                comp.append(cur)
                stack.extend(undirected[cur] - seen)
            comps.append(sorted(comp))
        return sorted(comps, key=len, reverse=True)

    def pagerank(self, damping: float = 0.85, iterations: int = 60) -> dict[str, float]:
        n = len(self.nodes)
        if n == 0:
            return {}
        rank = {nid: 1.0 / n for nid in self.nodes}
        out = {nid: self.neighbors(nid) for nid in self.nodes}
        for _ in range(iterations):
            new = {nid: (1 - damping) / n for nid in self.nodes}
            dangling = sum(rank[nid] for nid in self.nodes if not out[nid])
            for nid in self.nodes:
                new[nid] += damping * dangling / n
                for dst in out[nid]:
                    new[dst] += damping * rank[nid] / len(out[nid])
            rank = new
        return rank

    def betweenness(self) -> dict[str, float]:
        """Exact Brandes betweenness (fine for KB-scale graphs)."""
        cb = {nid: 0.0 for nid in self.nodes}
        for s in self.nodes:
            stack: list[str] = []
            pred: dict[str, list[str]] = defaultdict(list)
            sigma = dict.fromkeys(self.nodes, 0.0)
            sigma[s] = 1.0
            dist = dict.fromkeys(self.nodes, -1)
            dist[s] = 0
            queue = deque([s])
            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in self.neighbors(v):
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta = dict.fromkeys(self.nodes, 0.0)
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    if sigma[w]:
                        delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
                if w != s:
                    cb[w] += delta[w]
        return cb

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [{"id": n.id, "kind": n.kind, "label": n.label}
                          for n in self.nodes.values()],
                "edges": [{"src": e.src, "dst": e.dst, "relation": e.relation,
                           "weight": e.weight} for e in self.edges]}


def seed_graph() -> TechniqueGraph:
    """Graph of operations/domains/techniques/effects/styles from the seed KB."""
    g = TechniqueGraph()
    for op, desc in OPERATIONS.items():
        g.add_node(f"op:{op}", "operation", op, description=desc)
    for dom, desc in DOMAINS.items():
        g.add_node(f"domain:{dom}", "domain", dom, description=desc)
    kb = technique_kb()
    for t in kb.values():
        g.add_node(f"tech:{t.id}", "technique", t.name)
        g.add_edge(f"tech:{t.id}", f"domain:{t.domain}", "belongs_to")
        g.add_edge(f"tech:{t.id}", f"op:{t.operation}", "performs")
        for eff in t.effects:
            g.add_node(f"effect:{eff}", "effect", eff)
            g.add_edge(f"tech:{t.id}", f"effect:{eff}", "evokes")
    for tid, (syn, conf) in _RELATIONS.items():
        for other in syn:
            if other in kb:
                g.add_edge(f"tech:{tid}", f"tech:{other}", "synergises", bidirectional=True)
        for other in conf:
            if other in kb:
                g.add_edge(f"tech:{tid}", f"tech:{other}", "conflicts", bidirectional=True)
    for style in _STYLES:
        g.add_node(f"style:{style['id']}", "style", style["name"])
        for tid in style["techniques"]:
            if tid in kb:
                g.add_edge(f"style:{style['id']}", f"tech:{tid}", "uses")
    return g


# --------------------------------------------------------------------------
# Image records + heuristic classification (palette / composition / metadata)
# --------------------------------------------------------------------------

@dataclass
class ImageRecord:
    id: str
    title: str = ""
    tags: tuple[str, ...] = ()
    description: str = ""
    palette: tuple[str, ...] = ()          # hex colours, dominant first
    width: int = 0
    height: int = 0
    # composition features in [0,1] unless noted: symmetry, negative_space,
    # subject_count (int), focal_x, focal_y, contrast, edge_density,
    # text_ratio, horizon_y, repetition (periodicity score)
    composition: dict[str, float] = field(default_factory=dict)
    techniques: tuple[str, ...] = ()       # explicitly asserted technique ids

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0


def _hsv(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"bad palette colour {hex_color!r}")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hsv(r, g, b)


def palette_analysis(palette: Sequence[str]) -> dict[str, Any]:
    if not palette:
        return {"count": 0}
    hsv = [_hsv(c) for c in palette]
    hues = sorted(h for h, s, v in hsv if s > 0.15 and v > 0.08)
    sats = [s for _, s, _ in hsv]
    vals = [v for _, _, v in hsv]
    hue_spread = 0.0
    if len(hues) >= 2:
        gaps = [hues[i + 1] - hues[i] for i in range(len(hues) - 1)]
        gaps.append(hues[0] + 1 - hues[-1])
        hue_spread = 1 - max(gaps)
    complementary = any(abs(abs(h1 - h2) - 0.5) < 0.06
                        for i, h1 in enumerate(hues) for h2 in hues[i + 1:])
    return {"count": len(palette), "hue_spread": round(hue_spread, 3),
            "mean_saturation": round(sum(sats) / len(sats), 3),
            "max_saturation": round(max(sats), 3),
            "saturation_range": round(max(sats) - min(sats), 3),
            "value_range": round(max(vals) - min(vals), 3),
            "mean_value": round(sum(vals) / len(vals), 3),
            "complementary": complementary,
            "monochrome": hue_spread < 0.08 and len(hues) >= 1}


@dataclass
class TechniqueHit:
    technique: str
    score: float
    evidence: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"technique": self.technique, "score": round(self.score, 3),
                "evidence": list(self.evidence)}


def classify_image(record: ImageRecord, *, min_score: float = 0.25) -> list[TechniqueHit]:
    """Score techniques from explicit tags, metadata cues, palette, composition.

    Every hit carries evidence strings so a human/agent can audit *why* --
    the deliberate-choice point of a taxonomy is inspectable reasoning.
    """
    kb = technique_kb()
    hits: dict[str, TechniqueHit] = {}

    def add(tid: str, score: float, evidence: str) -> None:
        if tid not in kb:
            return
        hit = hits.setdefault(tid, TechniqueHit(tid, 0.0))
        hit.score = min(1.0, hit.score + score)
        if evidence not in hit.evidence:
            hit.evidence.append(evidence)

    for tid in record.techniques:
        if tid not in kb:
            raise ValueError(f"unknown technique id {tid!r}")
        add(tid, 1.0, "explicitly asserted")
    haystack = " ".join([record.title, record.description, *record.tags]).lower()
    for t in kb.values():
        for cue in t.cues:
            if cue in haystack:
                add(t.id, 0.55, f"metadata cue {cue!r}")
        if t.name.lower() in haystack:
            add(t.id, 0.6, f"named in metadata: {t.name}")

    pal = palette_analysis(record.palette)
    if pal.get("count"):
        if pal["complementary"]:
            add("complementary-pairing", 0.7, "palette hues ~180 degrees apart")
        if pal["monochrome"] and pal["count"] >= 2:
            add("tone-on-tone", 0.65, f"hue spread {pal['hue_spread']} (near-monochrome)")
        elif 0.08 <= pal["hue_spread"] <= 0.25:
            add("analogous-harmony", 0.55, f"hue spread {pal['hue_spread']} (neighbouring hues)")
        if pal["saturation_range"] > 0.55 and pal["max_saturation"] > 0.75:
            add("saturation-accent", 0.6,
                f"saturation range {pal['saturation_range']} with max {pal['max_saturation']}")
        if pal["value_range"] > 0.7:
            add("value-accent", 0.55, f"value range {pal['value_range']}")
        if pal["mean_value"] < 0.3 and pal["value_range"] > 0.5:
            add("glow", 0.35, "dark field with bright accents")
            add("silhouette", 0.3, "dark dominant value")

    c = record.composition
    def feat(name: str) -> Optional[float]:
        v = c.get(name)
        return float(v) if v is not None else None

    if (v := feat("symmetry")) is not None and v > 0.8:
        add("symmetry", 0.7, f"symmetry {v:.2f}")
    if (v := feat("negative_space")) is not None and v > 0.55:
        add("negative-space", 0.65, f"negative space {v:.2f}")
    if (v := feat("subject_count")) is not None and v >= 8:
        add("repetition", 0.6, f"{int(v)} subjects")
        if v >= 40:
            add("density-emergence", 0.45, f"{int(v)} small units")
    if (v := feat("repetition")) is not None and v > 0.7:
        add("repetition", 0.55, f"periodicity {v:.2f}")
    fx, fy = feat("focal_x"), feat("focal_y")
    if fx is not None and fy is not None:
        thirds = min(abs(fx - 1 / 3), abs(fx - 2 / 3)) + min(abs(fy - 1 / 3), abs(fy - 2 / 3))
        if thirds < 0.12:
            add("rule-of-thirds", 0.55, f"focal point ({fx:.2f},{fy:.2f}) near thirds")
        if abs(fx - 0.5) < 0.05 and abs(fy - 0.5) < 0.05:
            add("halo-framing", 0.3, "centred focal point")
    if (v := feat("text_ratio")) is not None and v > 0.35:
        add("type-as-image", 0.6, f"text covers {v:.0%} of frame")
    elif (v := feat("text_ratio")) is not None and v > 0.08:
        add("type-anchorage", 0.4, f"text ratio {v:.2f}")
    if (v := feat("contrast")) is not None and v > 0.8:
        add("value-accent", 0.4, f"contrast {v:.2f}")
    if (v := feat("edge_density")) is not None and v > 0.75:
        add("texture-contrast", 0.35, f"edge density {v:.2f}")
    if (v := feat("scale_ratio")) is not None and v > 6:
        add("scale-contrast", 0.65, f"largest/smallest subject ratio {v:.1f}")

    return sorted((h for h in hits.values() if h.score >= min_score),
                  key=lambda h: (-h.score, h.technique))


def technique_vector(record: ImageRecord) -> dict[str, float]:
    return {h.technique: h.score for h in classify_image(record, min_score=0.0)}


# --------------------------------------------------------------------------
# Connecting images by shared techniques
# --------------------------------------------------------------------------

def _jaccard(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    return sum(min(a.get(k, 0), b.get(k, 0)) for k in keys) / \
        sum(max(a.get(k, 0), b.get(k, 0)) for k in keys)


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(a.get(k, 0) * b.get(k, 0) for k in set(a) & set(b))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def connect_images(records: Sequence[ImageRecord], *, threshold: float = 0.15,
                   metric: str = "jaccard") -> dict[str, Any]:
    """Pairwise image connections via shared techniques, with explanations.

    Uses an inverted technique->images index so pairs sharing nothing are
    never scored (the bench compares this against the naive all-pairs path).
    """
    if metric not in ("jaccard", "cosine"):
        raise ValueError("metric must be 'jaccard' or 'cosine'")
    vectors = {r.id: technique_vector(r) for r in records}
    index: dict[str, list[str]] = defaultdict(list)
    for rid, vec in vectors.items():
        for tid in vec:
            index[tid].append(rid)
    candidate_pairs: set[tuple[str, str]] = set()
    for ids in index.values():
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                candidate_pairs.add((min(a, b), max(a, b)))
    score_fn = _jaccard if metric == "jaccard" else _cosine
    edges = []
    for a, b in sorted(candidate_pairs):
        score = score_fn(vectors[a], vectors[b])
        if score >= threshold:
            shared = sorted(set(vectors[a]) & set(vectors[b]),
                            key=lambda t: -min(vectors[a][t], vectors[b][t]))
            edges.append({"a": a, "b": b, "score": round(score, 4),
                          "shared_techniques": shared,
                          "explanation": f"{a} and {b} connect through "
                                         + ", ".join(shared[:4])})
    edges.sort(key=lambda e: (-e["score"], e["a"], e["b"]))
    # Clusters = connected components over accepted edges.
    parent = {r.id: r.id for r in records}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        parent[find(e["a"])] = find(e["b"])
    clusters: dict[str, list[str]] = defaultdict(list)
    for rid in parent:
        clusters[find(rid)].append(rid)
    # Bridge techniques: used by images in more than one cluster.
    bridges = []
    for tid, ids in sorted(index.items()):
        roots = {find(i) for i in ids}
        if len(ids) >= 2 and len(roots) > 1:
            bridges.append({"technique": tid, "images": sorted(ids),
                            "clusters_spanned": len(roots)})
    return {"metric": metric, "threshold": threshold, "edges": edges,
            "clusters": sorted((sorted(v) for v in clusters.values()),
                               key=len, reverse=True),
            "bridge_techniques": bridges,
            "vectors": {k: {t: round(s, 3) for t, s in sorted(v.items())}
                        for k, v in vectors.items()}}


def nearest_images(record: ImageRecord, records: Sequence[ImageRecord],
                   k: int = 5) -> list[dict[str, Any]]:
    vec = technique_vector(record)
    scored = []
    for other in records:
        if other.id == record.id:
            continue
        ovec = technique_vector(other)
        scored.append({"id": other.id, "score": round(_jaccard(vec, ovec), 4),
                       "shared_techniques": sorted(set(vec) & set(ovec))})
    return sorted(scored, key=lambda s: (-s["score"], s["id"]))[:k]


def explain_connection(a: ImageRecord, b: ImageRecord) -> dict[str, Any]:
    va, vb = technique_vector(a), technique_vector(b)
    shared = sorted(set(va) & set(vb))
    graph = seed_graph()
    paths = {}
    for tid in shared:
        paths[tid] = graph.shortest_path(f"tech:{tid}", f"op:{technique_kb()[tid].operation}")
    return {"a": a.id, "b": b.id, "jaccard": round(_jaccard(va, vb), 4),
            "cosine": round(_cosine(va, vb), 4), "shared_techniques": shared,
            "only_a": sorted(set(va) - set(vb)), "only_b": sorted(set(vb) - set(va)),
            "technique_paths": paths}


# --------------------------------------------------------------------------
# Deliberate-choice recommender + style matching
# --------------------------------------------------------------------------

def recommend_techniques(*, operation: Optional[str] = None,
                         effects: Sequence[str] = (),
                         domain: Optional[str] = None,
                         existing: Sequence[str] = (),
                         avoid: Sequence[str] = (),
                         goal: str = "", k: int = 5) -> dict[str, Any]:
    """Rank techniques for a communication goal, with rationale + restraint.

    Scoring: operation match, desired effects, goal keywords vs cues,
    synergy with techniques already chosen, conflict penalties. The output
    deliberately separates the 2-3 standout moves from supporting options --
    a taxonomy's value is deliberate choice, not maximal tagging.
    """
    kb = technique_kb()
    for tid in list(existing) + list(avoid):
        if tid not in kb:
            raise ValueError(f"unknown technique id {tid!r}")
    if operation is not None and operation not in OPERATIONS:
        raise ValueError(f"unknown operation {operation!r}; choose from {sorted(OPERATIONS)}")
    goal_l = goal.lower()
    scored = []
    for t in kb.values():
        if t.id in existing or t.id in avoid:
            continue
        score, reasons = 0.0, []
        if operation and t.operation == operation:
            score += 2.0
            reasons.append(f"performs '{operation}': {OPERATIONS[operation]}")
        if domain and t.domain == domain:
            score += 1.0
            reasons.append(f"works through the {domain} domain")
        matched_effects = [e for e in effects if e in t.effects]
        if matched_effects:
            score += 1.5 * len(matched_effects)
            reasons.append("evokes " + ", ".join(matched_effects))
        cue_hits = [c for c in t.cues if c in goal_l]
        if cue_hits:
            score += 0.8 * len(cue_hits)
            reasons.append("goal mentions " + ", ".join(repr(c) for c in cue_hits))
        if any(w in goal_l for w in t.name.lower().split()):
            score += 0.3
        for chosen in existing:
            syn, conf = _RELATIONS.get(chosen, ((), ()))
            if t.id in syn:
                score += 1.0
                reasons.append(f"synergises with chosen {chosen}")
            if t.id in conf:
                score -= 2.0
                reasons.append(f"CONFLICTS with chosen {chosen}")
            syn2, conf2 = _RELATIONS.get(t.id, ((), ()))
            if chosen in syn2 and t.id not in syn:
                score += 1.0
                reasons.append(f"synergises with chosen {chosen}")
            if chosen in conf2 and t.id not in conf:
                score -= 2.0
                reasons.append(f"CONFLICTS with chosen {chosen}")
        if score > 0:
            scored.append({"technique": t.id, "name": t.name, "domain": t.domain,
                           "operation": t.operation, "score": round(score, 2),
                           "reasons": reasons, "guidance": t.guidance,
                           "description": t.description})
    scored.sort(key=lambda s: (-s["score"], s["technique"]))
    # Standouts: top picks across distinct domains (restraint + variety).
    standouts, seen_domains = [], set()
    for s in scored:
        if s["domain"] not in seen_domains and len(standouts) < 3:
            standouts.append(s)
            seen_domains.add(s["domain"])
    warnings = []
    if len(existing) + len(standouts) > 3:
        warnings.append("More than three standout techniques dilutes each one; "
                        "choose two or three and let the rest support quietly.")
    if not scored:
        warnings.append("No technique matched; name an operation (differentiate/group/"
                        "sequence/infer) or desired effects to get a ranking.")
    return {"standouts": standouts, "ranked": scored[:k], "warnings": warnings,
            "operation": operation, "effects": list(effects)}


def match_styles(record: ImageRecord, k: int = 3) -> list[dict[str, Any]]:
    vec = technique_vector(record)
    out = []
    for style in _STYLES:
        techs = style["techniques"]
        score = sum(vec.get(t, 0.0) for t in techs) / max(1, len(techs))
        out.append({"style": style["id"], "name": style["name"],
                    "score": round(score, 4),
                    "matched_techniques": [t for t in techs if t in vec],
                    "palette": style["palette"], "type": style["type"],
                    "avoid": list(style["avoid"])})
    return sorted(out, key=lambda s: (-s["score"], s["style"]))[:k]


def style_distance(a_id: str, b_id: str) -> float:
    styles = {s["id"]: s for s in _STYLES}
    for sid in (a_id, b_id):
        if sid not in styles:
            raise KeyError(f"unknown style {sid!r}")
    a, b = set(styles[a_id]["techniques"]), set(styles[b_id]["techniques"])
    return round(1 - len(a & b) / len(a | b), 4) if a | b else 0.0


# --------------------------------------------------------------------------
# Search (inverted index) + bench vs naive
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class TaxonomyIndex:
    """Inverted index over technique + image documents."""

    def __init__(self, records: Sequence[ImageRecord] = ()) -> None:
        self.docs: dict[str, str] = {}
        self.index: dict[str, set[str]] = defaultdict(set)
        for t in technique_kb().values():
            self._add(f"tech:{t.id}", " ".join([t.name, t.domain, t.operation,
                                                t.description, *t.cues, *t.effects]))
        for style in _STYLES:
            self._add(f"style:{style['id']}", " ".join([style["name"], style["palette"],
                                                        style["type"], *style["techniques"]]))
        for r in records:
            self._add(f"image:{r.id}", " ".join([r.title, r.description, *r.tags,
                                                 *technique_vector(r).keys()]))

    def _add(self, doc_id: str, text: str) -> None:
        self.docs[doc_id] = text.lower()
        for tok in set(_tokens(text)):
            self.index[tok].add(doc_id)

    def search(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        terms = _tokens(query)
        if not terms:
            return []
        candidates: Counter = Counter()
        for term in terms:
            for doc_id in self.index.get(term, ()):
                candidates[doc_id] += 1
        ranked = sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))
        return [{"id": d, "matched_terms": c} for d, c in ranked[:k]]

    def search_naive(self, query: str, k: int = 10) -> list[dict[str, Any]]:
        terms = _tokens(query)
        if not terms:
            return []
        scored = []
        for doc_id, text in self.docs.items():
            doc_tokens = set(_tokens(text))
            c = sum(1 for t in terms if t in doc_tokens)
            if c:
                scored.append((doc_id, c))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return [{"id": d, "matched_terms": c} for d, c in scored[:k]]


def _bench_records(n: int) -> list[ImageRecord]:
    """Sparse corpus: each record asserts a rotating technique pair, so the
    inverted index has far fewer candidate pairs than all-pairs. (On a dense
    corpus where everything shares techniques, indexing does not help and
    the bench would honestly report ~1x.)"""
    tech_ids = sorted(technique_kb())
    records = []
    for i in range(n):
        pair = (tech_ids[i % len(tech_ids)], tech_ids[(i * 7 + 13) % len(tech_ids)])
        records.append(ImageRecord(
            id=f"img-{i:04d}", title=f"Reference {i}", tags=(f"batch-{i % 25}",),
            palette=("#808080",), width=800, height=1000, techniques=pair))
    return records


def bench_taxonomy(n: int = 300, query: str = "negative space minimal portrait") -> dict[str, Any]:
    """Indexed search + indexed connect vs naive equivalents, identical output."""
    records = _bench_records(n)
    index = TaxonomyIndex(records)
    t0 = time.perf_counter()
    fast_search = index.search(query, k=20)
    fast_search_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    naive_search = index.search_naive(query, k=20)
    naive_search_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast = connect_images(records, threshold=0.3)
    fast_connect_s = time.perf_counter() - t0
    # Naive connect: classify + score every pair, no inverted index.
    t0 = time.perf_counter()
    vectors = {r.id: technique_vector(r) for r in records}
    naive_edges = []
    ids = [r.id for r in records]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            score = _jaccard(vectors[a], vectors[b])
            if score >= 0.3:
                shared = sorted(set(vectors[a]) & set(vectors[b]),
                                key=lambda t: -min(vectors[a][t], vectors[b][t]))
                naive_edges.append((min(a, b), max(a, b), round(score, 4),
                                    tuple(shared),
                                    f"{min(a,b)} and {max(a,b)} connect through "
                                    + ", ".join(shared[:4])))
    naive_connect_s = time.perf_counter() - t0
    fast_edges = sorted((e["a"], e["b"], e["score"], tuple(e["shared_techniques"]), e["explanation"]) for e in fast["edges"])
    return {
        "records": n, "documents": len(index.docs),
        "search_identical": fast_search == naive_search,
        "connect_identical": fast_edges == sorted(naive_edges),
        "edges": len(fast_edges), "clusters": len(fast["clusters"]),
        "fast_search_s": round(fast_search_s, 6), "naive_search_s": round(naive_search_s, 6),
        "search_speedup": round(naive_search_s / max(fast_search_s, 1e-9), 2),
        "fast_connect_s": round(fast_connect_s, 6), "naive_connect_s": round(naive_connect_s, 6),
        "connect_speedup": round(naive_connect_s / max(fast_connect_s, 1e-9), 2),
    }


# --------------------------------------------------------------------------
# Verdict, completeness, contract/scaffold, demo
# --------------------------------------------------------------------------

def taxonomy_is_win(*, classified: int, total: int, evidence_hits: int,
                    connections: int, orphan_techniques: int) -> bool:
    """Verdict core; mirrored by rattle-taxonomy/src/lib.rt ``taxonomy_is_win``."""
    return bool(total > 0 and classified == total and evidence_hits > 0
                and connections > 0 and orphan_techniques == 0)


def completeness_inventory() -> dict[str, Any]:
    items = [
        ("operation/domain/technique/effect graph with typed edges", "implemented"),
        ("seed technique KB with cues/effects/guidance", "implemented"),
        ("palette heuristics (hue/value/saturation)", "implemented"),
        ("composition heuristics (symmetry/space/focal/count)", "implemented"),
        ("metadata cue classification with evidence", "implemented"),
        ("image connection by shared techniques + explanation", "implemented"),
        ("clusters + bridge techniques", "implemented"),
        ("deliberate-choice recommender with restraint", "implemented"),
        ("style KB + style matching/distance", "implemented"),
        ("inverted-index search over techniques/styles/images", "implemented"),
        ("graph analytics (BFS/PageRank/betweenness/components)", "implemented"),
        ("pixel-level feature extraction from image files", "partial"),  # caller supplies features
        ("learned vision (CLIP/embeddings/auto-tagging)", "missing"),
        ("curated reference image library", "missing"),
        ("execution-level examples per technique", "missing"),
        ("collaborative curation / accounts / web UI", "missing"),
    ]
    counts = {"implemented": 0, "partial": 0, "missing": 0}
    for _, status in items:
        counts[status] += 1
    score = (counts["implemented"] + 0.5 * counts["partial"]) / len(items)
    kb = technique_kb()
    return {"items": [{"feature": f, "status": s} for f, s in items],
            "counts": counts, "score": round(score, 3),
            "techniques": len(kb), "styles": len(_STYLES),
            "operations": sorted(OPERATIONS), "domains": sorted(DOMAINS)}


def audit_taxonomy(records: Sequence[ImageRecord]) -> dict[str, Any]:
    kb = technique_kb()
    classified = 0
    evidence_hits = 0
    used: set[str] = set()
    for r in records:
        hits = classify_image(r)
        if hits:
            classified += 1
        evidence_hits += sum(1 for h in hits if h.evidence)
        used.update(h.technique for h in hits)
    connections = connect_images(records)["edges"] if len(records) > 1 else []
    orphans = sorted(set(kb) - used) if records else []
    # Orphan check for the verdict is about KB integrity, not corpus coverage:
    graph = seed_graph()
    kb_orphans = [t for t in kb if not graph.neighbors(f"tech:{t}")]
    win = taxonomy_is_win(classified=classified, total=len(records),
                          evidence_hits=evidence_hits, connections=len(connections),
                          orphan_techniques=len(kb_orphans))
    return {"verdict": "win" if win else "reject", "classified": classified,
            "total": len(records), "evidence_hits": evidence_hits,
            "connections": len(connections), "unused_techniques": orphans,
            "kb_orphans": kb_orphans}


def rattle_taxonomy_contract_text() -> str:
    return """# Contract: rattle-taxonomy visual technique taxonomy

## Requires
- effects: none
- Image records with metadata, palette hex colours, and composition features supplied by the caller; no image files, network, or ML models are required.
- Technique identifiers must come from the seed knowledge base; unknown identifiers are rejected.

## Ensures
- The technique graph connects every technique to its domain, operation, and effects, with synergy and conflict edges; no technique is an orphan.
- Classification is deterministic and every technique hit carries evidence from metadata cues, palette analysis, composition features, or explicit assertion.
- Images connect only through shared techniques, scored by weighted Jaccard or cosine, and every connection explains which techniques link the pair.
- The recommender ranks by operation, desired effects, goal cues, and synergy with already-chosen techniques, penalises conflicts, and separates two or three standout moves from supporting options.
- Indexed search and indexed connection produce output identical to the naive linear-scan and all-pairs paths before any speedup is reported.
- The verdict core is specified in Rattle (rattle-taxonomy/src/lib.rt) and mirrored by the harness.

## Failure modes
- Unknown technique, operation, style, or palette colour: reject with ValueError or KeyError before scoring.
- A corpus where an image classifies to nothing, hits carry no evidence, no images connect, or a KB technique is orphaned: verdict rejected.

## Assumptions
- Heuristics over caller-supplied features stand in for learned vision; completeness_inventory enumerates the gaps honestly.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_taxonomy_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Taxonomy verdict core, written in Rattle (.rt).
// A taxonomy run ships only when every image classified, hits carry
// evidence, images actually connect, and no KB technique is orphaned.

#[total]
pub fn taxonomy_is_win(
    classified: u32,
    total: u32,
    evidence_hits: u32,
    connections: u32,
    orphan_techniques: u32,
) -> bool
    ensures win {
        result ≡ true →
            total > 0 ∧ classified ≡ total ∧ evidence_hits > 0 ∧
            connections > 0 ∧ orphan_techniques ≡ 0
    }
    ensures deny_orphans {
        orphan_techniques > 0 → result ≡ false
    }
    ensures deny_unclassified {
        classified < total → result ≡ false
    }
{
    total > 0
        && classified == total
        && evidence_hits > 0
        && connections > 0
        && orphan_techniques == 0
}
'''


def scaffold_taxonomy(root: str | Path) -> list[str]:
    root = Path(root)
    files = {root / "contracts" / "rattle-taxonomy.md": rattle_taxonomy_contract_text(),
             root / "rattle-taxonomy" / "src" / "lib.rt": rattle_taxonomy_source_text()}
    written = []
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(str(path))
    return written


def demo_records() -> list[ImageRecord]:
    return [
        ImageRecord("poster-swiss", "Swiss concert poster", ("huge type", "minimal"),
                    palette=("#fafafa", "#111111", "#e11d48"), width=800, height=1130,
                    composition={"negative_space": 0.7, "text_ratio": 0.45, "focal_x": 0.33, "focal_y": 0.33}),
        ImageRecord("ad-car-stamps", "Car formed by passport stamps",
                    ("shape made from stamps", "made of stamps"),
                    palette=("#f5f0e6", "#1d4ed8", "#b45309"), width=1200, height=800,
                    composition={"negative_space": 0.6, "focal_x": 0.5, "focal_y": 0.5}),
        ImageRecord("portrait-gaze", "Editorial portrait", ("looking at camera", "portrait"),
                    palette=("#111827", "#fbbf24", "#374151"), width=800, height=1000,
                    composition={"focal_x": 0.66, "focal_y": 0.33, "contrast": 0.85}),
        ImageRecord("pattern-tiles", "Tile pattern study", ("repeated", "pattern"),
                    palette=("#0ea5e9", "#f97316", "#f8fafc"), width=1000, height=1000,
                    composition={"subject_count": 64, "repetition": 0.9, "symmetry": 0.85}),
        ImageRecord("luxury-watch", "Watch on empty stone", ("minimal", "isolated subject"),
                    palette=("#292524", "#d6d3d1", "#a8a29e"), width=1200, height=900,
                    composition={"negative_space": 0.8, "focal_x": 0.5, "focal_y": 0.5, "contrast": 0.7}),
        ImageRecord("collage-zine", "Zine collage spread", ("collage", "mixed media", "handwritten"),
                    palette=("#ec4899", "#22d3ee", "#facc15"), width=1100, height=850,
                    composition={"edge_density": 0.85, "subject_count": 18}),
    ]


def demo_taxonomy() -> dict[str, Any]:
    records = demo_records()
    connected = connect_images(records)
    return {
        "classifications": {r.id: [h.as_dict() for h in classify_image(r)] for r in records},
        "edges": connected["edges"], "clusters": connected["clusters"],
        "bridges": connected["bridge_techniques"],
        "recommendation": recommend_techniques(
            operation="infer", effects=("meaning", "memorability"),
            goal="one image that makes travel feel built into the product",
            existing=("negative-space",)),
        "styles": {r.id: match_styles(r, k=1) for r in records},
        "audit": audit_taxonomy(records),
        "completeness": completeness_inventory()["counts"],
    }
