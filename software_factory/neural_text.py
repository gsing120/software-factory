"""Neural expansion experiments for the Recall, Decay and Taxonomy lanes.

A small real MLP (backprop + Adam, stdlib only, deterministic seed, trained
from scratch in this file) is measured against each lane's current rule:

1. Recall reranker -- features are the existing ``RecallIndex`` scoring
   signals (BM25, TF-IDF/trigram cosine, exact-hit ratio, source multiplier,
   document length, term-stuffing density, ...).  Synthetic repo-like corpus
   with graded relevance labels; topics are split train/val/test so test
   queries are about topics never seen in training.  Metric: nDCG@10 and
   precision@10 over the baseline's own top-50 candidate set (both rankers
   see identical candidates).
2. Decay retention predictor -- entries are simulated access histories
   (hot / cooling / periodic / dead / bursty / rare-pinned).  The label is
   ground truth from the simulation: accessed again within the next
   ``HORIZON`` turns.  Baseline is the current rule
   (``AttentionLedger.is_stale`` at the default eviction threshold).
   Metric: accuracy and F1 (positive = keep).
3. Taxonomy style classifier -- synthetic ``ImageRecord``\\ s generated per
   style in ``style_kb()`` from hand-set palette/composition distributions
   derived from each style's published palette/technique description (no
   title/tags/techniques text, so the heuristic classifier only gets
   palette + composition, exactly what the MLP gets).  Baseline is
   ``match_styles(record, k=1)``.  Metric: top-1 accuracy.

Honesty rules, enforced by construction:

- Hyper-parameter / stopping choices use the validation split only
  (early stopping on a validation metric, best snapshot restored).
  The test split is evaluated once, after training.
- Every bench returns baseline vs neural metrics on validation *and* test,
  sample counts, and a ``verdict`` computed from the measured test delta.
  If the MLP does not beat the baseline, the verdict says so; nothing here
  tunes on the held-out split or inflates a gain.
- All labels are synthetic/simulated (there is no labelled production data
  for these lanes), so a win is a win *on the stated generative process*,
  not a claim about real corpora, real sessions, or real images.  Each
  bench dict carries a ``generation`` note saying exactly what was sampled.

This module is an experiment lane: it does not modify recall.py, decay.py
or taxonomy.py, and nothing in production ranking/eviction/classification
calls it yet.
"""

from __future__ import annotations

import colorsys
import math
import random
from collections import Counter
from operator import mul
from typing import Any, Callable, Sequence

from . import recall as _recall
from .decay import DEFAULT_EVICTION_THRESHOLD, AttentionEntry, AttentionLedger
from .recall import RecallIndex
from .taxonomy import ImageRecord, match_styles, palette_analysis, style_kb

NEURAL_TEXT_SCHEMA_VERSION = "1.0"

Vector = list[float]
Matrix = list[list[float]]


# --------------------------------------------------------------------------
# Small MLP: full-batch backprop + Adam, column-major batches.
#
# Activations are stored as columns (one list per unit, over the batch) so
# the inner products are sum(map(mul, ...)) and the axpy updates are list
# comprehensions -- both C-speed loops, which keeps pure-Python training
# of a few thousand samples in the seconds range.
# --------------------------------------------------------------------------


class MLP:
    """Feed-forward MLP with tanh hidden layers and softmax cross-entropy.

    ``sizes`` is [input, hidden..., output]; output >= 2 (binary problems
    use 2 outputs and read P(class 1)).  Deterministic given ``seed``:
    Xavier-uniform init from ``random.Random(seed)``, full-batch training
    (no shuffling), Adam updates.
    """

    def __init__(
        self,
        sizes: Sequence[int],
        *,
        seed: int = 0,
        lr: float = 0.02,
        l2: float = 1e-4,
    ) -> None:
        if len(sizes) < 2 or any(int(s) < 1 for s in sizes):
            raise ValueError(f"sizes must be >=2 positive ints, got {list(sizes)!r}")
        if sizes[-1] < 2:
            raise ValueError("output layer must have >= 2 units (softmax)")
        self.sizes = [int(s) for s in sizes]
        self.lr = float(lr)
        self.l2 = float(l2)
        rng = random.Random(seed)
        self.weights: list[Matrix] = []
        self.biases: list[Vector] = []
        for fan_in, fan_out in zip(self.sizes, self.sizes[1:]):
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(
                [[rng.uniform(-limit, limit) for _ in range(fan_in)]
                 for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)
        self._adam_m_w: list[Matrix] = [
            [[0.0] * len(row) for row in layer] for layer in self.weights
        ]
        self._adam_v_w: list[Matrix] = [
            [[0.0] * len(row) for row in layer] for layer in self.weights
        ]
        self._adam_m_b: list[Vector] = [[0.0] * len(b) for b in self.biases]
        self._adam_v_b: list[Vector] = [[0.0] * len(b) for b in self.biases]
        self._adam_t = 0
        self.history: dict[str, list[float]] = {"loss": [], "val_score": []}
        self.best_epoch = 0

    @property
    def param_count(self) -> int:
        return sum(len(row) for layer in self.weights for row in layer) + sum(
            len(b) for b in self.biases
        )

    # -- forward -----------------------------------------------------------
    def _forward_cols(self, x_cols: list[Vector]) -> list[list[Vector]]:
        """Activations per layer (input first), each a list of unit columns."""
        acts: list[list[Vector]] = [x_cols]
        current = x_cols
        last = len(self.weights) - 1
        for layer_idx, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            out_cols: list[Vector] = []
            for row, bias in zip(weights, biases):
                pre = [bias] * len(current[0])
                for w, col in zip(row, current):
                    if w != 0.0:
                        pre = [p + w * c for p, c in zip(pre, col)]
                out_cols.append(pre)
            if layer_idx == last:
                # Softmax over units, per sample (columns are units).
                n = len(current[0])
                maxima = [max(col[i] for col in out_cols) for i in range(n)]
                exps = [
                    [math.exp(v - maxima[i]) for i, v in enumerate(col)]
                    for col in out_cols
                ]
                totals = [sum(col[i] for col in exps) for i in range(n)]
                current = [
                    [v / totals[i] for i, v in enumerate(col)] for col in exps
                ]
            else:
                current = [[math.tanh(v) for v in col] for col in out_cols]
            acts.append(current)
        return acts

    def predict_proba(self, x: Sequence[Sequence[float]]) -> list[Vector]:
        if not x:
            return []
        if len(x[0]) != self.sizes[0]:
            raise ValueError(
                f"expected {self.sizes[0]} features, got {len(x[0])}"
            )
        x_cols = [[float(row[i]) for row in x] for i in range(self.sizes[0])]
        prob_cols = self._forward_cols(x_cols)[-1]
        return [[col[i] for col in prob_cols] for i in range(len(x))]

    def predict(self, x: Sequence[Sequence[float]]) -> list[int]:
        return [
            max(range(len(row)), key=lambda j: row[j])
            for row in self.predict_proba(x)
        ]

    # -- training ----------------------------------------------------------
    def _snapshot(self) -> tuple[list[Matrix], list[Vector]]:
        return (
            [[row[:] for row in layer] for layer in self.weights],
            [b[:] for b in self.biases],
        )

    def _restore(self, snap: tuple[list[Matrix], list[Vector]]) -> None:
        self.weights = [[row[:] for row in layer] for layer in snap[0]]
        self.biases = [b[:] for b in snap[1]]

    def fit(
        self,
        x: Sequence[Sequence[float]],
        y: Sequence[int],
        *,
        epochs: int = 60,
        x_val: Sequence[Sequence[float]] | None = None,
        y_val: Sequence[int] | None = None,
        val_scorer: Callable[["MLP"], float] | None = None,
        eval_every: int = 5,
    ) -> dict[str, Any]:
        """Full-batch Adam training; early-stops on the validation metric.

        ``val_scorer(model) -> float`` (higher is better) is evaluated every
        ``eval_every`` epochs and at the final epoch; the best-scoring
        snapshot is restored.  Without validation data the final weights
        are kept.  The test split is never seen here.
        """
        if not x or len(x) != len(y):
            raise ValueError("x and y must be non-empty and the same length")
        if len(x[0]) != self.sizes[0]:
            raise ValueError(f"expected {self.sizes[0]} features, got {len(x[0])}")
        n = len(x)
        x_cols = [[float(row[i]) for row in x] for i in range(self.sizes[0])]
        scorer = val_scorer
        if scorer is None and x_val is not None and y_val is not None:
            val_x, val_y = x_val, list(y_val)
            scorer = lambda m: _accuracy(m.predict(val_x), val_y)  # noqa: E731

        best_score = -math.inf
        best_snap: tuple[list[Matrix], list[Vector]] | None = None
        self.history = {"loss": [], "val_score": []}
        for epoch in range(1, epochs + 1):
            loss = self._train_epoch(x_cols, list(y))
            self.history["loss"].append(loss)
            if scorer is not None and (epoch % eval_every == 0 or epoch == epochs):
                score = scorer(self)
                self.history["val_score"].append(score)
                if score > best_score:
                    best_score = score
                    best_snap = self._snapshot()
                    self.best_epoch = epoch
        if best_snap is not None:
            self._restore(best_snap)
        return {
            "epochs_run": epochs,
            "best_epoch": self.best_epoch if best_snap is not None else epochs,
            "best_val_score": None if best_snap is None else round(best_score, 6),
            "final_train_loss": round(self.history["loss"][-1], 6),
            "first_train_loss": round(self.history["loss"][0], 6),
        }

    def _train_epoch(self, x_cols: list[Vector], y: list[int]) -> float:
        n = len(y)
        acts = self._forward_cols(x_cols)
        prob_cols = acts[-1]
        loss = -sum(
            math.log(max(prob_cols[y[i]][i], 1e-12)) for i in range(n)
        ) / n
        # dL/dlogits for softmax cross-entropy, averaged over the batch.
        delta: list[Vector] = [col[:] for col in prob_cols]
        for i, label in enumerate(y):
            delta[label][i] -= 1.0
        inv_n = 1.0 / n
        delta = [[v * inv_n for v in col] for col in delta]

        for layer_idx in range(len(self.weights) - 1, -1, -1):
            weights = self.weights[layer_idx]
            prev_acts = acts[layer_idx]
            grad_w: Matrix = [
                [
                    sum(map(mul, delta[j], prev_acts[i])) + self.l2 * weights[j][i]
                    for i in range(len(prev_acts))
                ]
                for j in range(len(weights))
            ]
            grad_b: Vector = [sum(col) for col in delta]
            if layer_idx > 0:
                # Propagate through the *current* weights before updating.
                prev_delta: list[Vector] = []
                for i in range(len(prev_acts)):
                    col = [0.0] * n
                    for j in range(len(weights)):
                        w = weights[j][i]
                        if w != 0.0:
                            col = [c + w * d for c, d in zip(col, delta[j])]
                    act = prev_acts[i]
                    prev_delta.append(
                        [c * (1.0 - a * a) for c, a in zip(col, act)]
                    )
                delta = prev_delta
            self._adam_step(layer_idx, grad_w, grad_b)
        return loss

    def _adam_step(self, layer_idx: int, grad_w: Matrix, grad_b: Vector) -> None:
        # One Adam step counter per layer update; bias correction uses the
        # shared counter, incremented once per epoch in the last layer call
        # order -- simpler: increment here and accept the tiny per-layer
        # offset (identical for every run, so still deterministic).
        self._adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        corr1 = 1.0 - beta1 ** self._adam_t
        corr2 = 1.0 - beta2 ** self._adam_t
        weights = self.weights[layer_idx]
        m_w, v_w = self._adam_m_w[layer_idx], self._adam_v_w[layer_idx]
        for j, row in enumerate(weights):
            for i in range(len(row)):
                g = grad_w[j][i]
                m_w[j][i] = beta1 * m_w[j][i] + (1 - beta1) * g
                v_w[j][i] = beta2 * v_w[j][i] + (1 - beta2) * g * g
                row[i] -= self.lr * (m_w[j][i] / corr1) / (
                    math.sqrt(v_w[j][i] / corr2) + eps
                )
        biases = self.biases[layer_idx]
        m_b, v_b = self._adam_m_b[layer_idx], self._adam_v_b[layer_idx]
        for j in range(len(biases)):
            g = grad_b[j]
            m_b[j] = beta1 * m_b[j] + (1 - beta1) * g
            v_b[j] = beta2 * v_b[j] + (1 - beta2) * g * g
            biases[j] -= self.lr * (m_b[j] / corr1) / (
                math.sqrt(v_b[j] / corr2) + eps
            )


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _standardize(
    train: list[Vector], *others: list[Vector]
) -> tuple[list[Vector], ...]:
    """Z-score using train statistics only (no val/test leakage)."""
    if not train:
        raise ValueError("cannot standardize an empty training set")
    dims = len(train[0])
    means = [sum(row[i] for row in train) / len(train) for i in range(dims)]
    stds = []
    for i in range(dims):
        var = sum((row[i] - means[i]) ** 2 for row in train) / len(train)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

    def apply(rows: list[Vector]) -> list[Vector]:
        return [
            [(row[i] - means[i]) / stds[i] for i in range(dims)] for row in rows
        ]

    return tuple(apply(rows) for rows in (train, *others))


def _accuracy(pred: Sequence[int], truth: Sequence[int]) -> float:
    if not truth:
        return 0.0
    return sum(1 for p, t in zip(pred, truth) if p == t) / len(truth)


def _f1_binary(pred: Sequence[int], truth: Sequence[int]) -> float:
    tp = sum(1 for p, t in zip(pred, truth) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(pred, truth) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(pred, truth) if p == 0 and t == 1)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def _ndcg_at_k(ranked_grades: Sequence[int], k: int) -> float:
    def dcg(grades: Sequence[int]) -> float:
        return sum(
            (2 ** g - 1) / math.log2(rank + 2)
            for rank, g in enumerate(grades[:k])
        )

    ideal = dcg(sorted(ranked_grades, reverse=True))
    return dcg(ranked_grades) / ideal if ideal > 0 else 0.0


def _precision_at_k(ranked_grades: Sequence[int], k: int, *, min_grade: int = 2) -> float:
    top = ranked_grades[:k]
    if not top:
        return 0.0
    return sum(1 for g in top if g >= min_grade) / len(top)


def _verdict(baseline: float, neural: float) -> tuple[str, float]:
    delta = neural - baseline
    if delta > 1e-9:
        return "neural_wins", delta
    if delta < -1e-9:
        return "baseline_wins", delta
    return "tie", delta


def _split_indices(
    n: int, *, seed: int, fractions: tuple[float, float, float]
) -> tuple[list[int], list[int], list[int]]:
    order = list(range(n))
    random.Random(seed).shuffle(order)
    n_train = int(round(n * fractions[0]))
    n_val = int(round(n * fractions[1]))
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


# --------------------------------------------------------------------------
# 1. Recall reranker
# --------------------------------------------------------------------------

# (slug, core query terms, paraphrase terms).  Core/paraphrase vocab is
# topic-specific; generic repo words are shared across topics so cross-topic
# documents become (weak) candidates, as in a real repo corpus.
_RECALL_TOPICS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("mesh-repair", ("mesh", "watertight", "manifold", "repair"),
     ("solid", "closed", "healing", "geometry")),
    ("receipt-proof", ("receipt", "proof", "signature", "verify"),
     ("attestation", "hash", "bundle", "audit")),
    ("decay-ledger", ("decay", "attention", "ledger", "evict"),
     ("stale", "half-life", "pinned", "pollution")),
    ("sandbox-isolation", ("sandbox", "isolation", "rlimits", "worktree"),
     ("contained", "effects", "boundary", "escape")),
    ("router-models", ("router", "model", "routing", "escalation"),
     ("dispatch", "tier", "fallback", "quota")),
    ("bench-harness", ("bench", "benchmark", "latency", "throughput"),
     ("timing", "median", "speedup", "regression")),
    ("taxonomy-styles", ("taxonomy", "technique", "palette", "composition"),
     ("visual", "style", "hue", "layout")),
    ("loops-forge", ("loop", "maker", "checker", "iteration"),
     ("cycle", "feedback", "packet", "retry")),
    ("fastlane-cache", ("cache", "fastlane", "incremental", "rebuild"),
     ("reuse", "fingerprint", "invalidate", "warm")),
    ("trace-observability", ("trace", "span", "correlation", "telemetry"),
     ("event", "timeline", "probe", "signal")),
    ("gates-contracts", ("gate", "contract", "invariant", "assertion"),
     ("clause", "ensures", "requires", "spec")),
    ("context-budget", ("context", "budget", "tokens", "packing"),
     ("window", "truncate", "compress", "allowance")),
    ("human-morph", ("morph", "skeleton", "joint", "pose"),
     ("bone", "rig", "limb", "articulation")),
    ("render-pipeline", ("render", "shader", "raster", "frame"),
     ("pixel", "viewport", "draw", "buffer")),
    ("learning-lessons", ("lesson", "correction", "promote", "memory"),
     ("feedback", "graduation", "rule", "recall")),
    ("anything-migration", ("migration", "differential", "record", "replay"),
     ("port", "behaviour", "contract", "piecewise")),
)

_RECALL_GENERIC = (
    "module function returns value checks input output handles error case "
    "test validation report result state update build run config option "
    "default path file data list item count total order step phase"
).split()

# kind -> (source template, relevance grade for its own topic's queries)
_RECALL_KINDS: tuple[tuple[str, str, int], ...] = (
    ("contract", "contracts/{slug}-{i}.md", 3),
    ("implementation", "software_factory/{slug}_{i}.py", 2),
    ("test", "tests/test_{slug}_{i}.py", 1),
    ("changelog", "docs/changelog-{slug}-{i}.md", 1),
    ("generic", "notes/misc-{slug}-{i}.md", 0),
)
_RECALL_PER_KIND = {"contract": 3, "implementation": 4, "test": 3,
                    "changelog": 3, "generic": 3}

RECALL_FEATURE_NAMES = (
    "baseline_score", "bm25", "cosine", "exact_ratio", "source_multiplier",
    "is_contract", "is_docs", "is_test", "is_implementation",
    "doc_len_ratio", "stuffing_density",
    "unique_token_ratio", "query_coverage", "expansion_hit_ratio",
)


def _recall_doc_text(
    rng: random.Random, kind: str, core: tuple[str, ...], para: tuple[str, ...],
    quality: int = 0,
) -> str:
    """Repo-like text per kind.  Contracts state the idea in paraphrase
    terms with core terms sparse; tests keyword-stuff the core terms;
    changelogs mention one core term in passing; generic docs share only
    generic vocabulary.  ``quality`` (-1/0/+1) shifts both the grade and
    the textual density together (a downgraded contract is sparser, an
    upgraded test reads like a spec), so relevance is not a deterministic
    function of source kind.  Kept under one chunk (<700 chars)."""
    words: list[str] = []
    if kind == "contract":
        words += list(para) * (1 if quality < 0 else 2)
        words += list(core[:1 if quality < 0 else 2])
        words += [rng.choice(_RECALL_GENERIC)
                  for _ in range(rng.randint(55, 75) + (15 if quality < 0 else 0))]
    elif kind == "implementation":
        words += list(core) * (1 if quality < 0 else 3 if quality > 0 else 2)
        words += list(para[:2])
        words += [rng.choice(_RECALL_GENERIC)
                  for _ in range(rng.randint(45, 65) + (15 if quality < 0 else 0))]
    elif kind == "test":
        # Upgraded tests stuff less and explain more (spec-like).
        repeats = 8 if quality < 0 else 3 if quality > 0 else 6
        for term in core:
            words += [term] * rng.randint(max(1, repeats - 1), repeats + 1)
        if quality > 0:
            words += list(para) * 2
        words += ["assert", "expected", "fixture"] * 3
        words += [rng.choice(_RECALL_GENERIC) for _ in range(rng.randint(8, 16))]
    elif kind == "changelog":
        if quality > 0:
            words += list(core[:3]) + list(para[:2])
        elif quality < 0:
            words += [para[0]]
        else:
            words += [core[0], para[0]]
        words += [rng.choice(_RECALL_GENERIC) for _ in range(rng.randint(60, 80))]
    else:  # generic
        if quality > 0:
            words += [core[0], para[0]]
        words += [rng.choice(_RECALL_GENERIC) for _ in range(rng.randint(50, 70))]
    rng.shuffle(words)
    return " ".join(words)


def _build_recall_corpus(seed: int) -> tuple[RecallIndex, dict[str, tuple[str, int]]]:
    """Returns (index, doc_id -> (topic_slug, grade_for_own_topic))."""
    index = RecallIndex()
    grades: dict[str, tuple[str, int]] = {}
    for t_idx, (slug, core, para) in enumerate(_RECALL_TOPICS):
        for kind_idx, (kind, template, grade) in enumerate(_RECALL_KINDS):
            for i in range(_RECALL_PER_KIND[kind]):
                rng = random.Random(
                    seed * 100003 + t_idx * 1009 + kind_idx * 101 + i
                )
                source = template.format(slug=slug.replace("-", "_"), i=i)
                doc_id = source
                roll = rng.random()
                quality = -1 if roll < 0.20 else 1 if roll > 0.80 else 0
                text = _recall_doc_text(rng, kind, core, para, quality)
                added = index.add(
                    source, text, doc_id=doc_id,
                    metadata={"topic": slug, "kind": kind},
                )
                if added != 1:
                    raise RuntimeError(f"expected one chunk for {doc_id}, got {added}")
                grades[doc_id] = (slug, min(3, max(0, grade + quality)))
    index.build()
    return index, grades


def _recall_queries() -> list[tuple[str, str]]:
    """(topic_slug, query_text); three phrasings per topic."""
    generics = ("validation", "report", "result")
    queries: list[tuple[str, str]] = []
    for idx, (slug, core, para) in enumerate(_RECALL_TOPICS):
        queries.append((slug, " ".join(core[:3])))
        queries.append((slug, " ".join([core[0], core[3], generics[idx % 3]])))
        queries.append((slug, " ".join([para[0], para[1], core[1]])))
    return queries


def _recall_features(
    index: RecallIndex, query_text: str, chunk_idx: int
) -> Vector:
    """Existing RecallIndex scoring signals for one (query, chunk) pair.

    Mirrors the formula in ``RecallIndex.query`` (in-package experiment, so
    it reads the index internals that query() itself uses):
    score = ((1-alpha)*bm25 + alpha*cosine + exact_weight*exact_hits)
            * source_multiplier.
    """
    query_tokens = _recall._tokens(query_text)
    expanded = list(query_tokens)
    for token in query_tokens:
        expanded.extend(_recall._SYNONYMS.get(token, ()))
        stem = _recall._stem(token)
        if stem != token:
            expanded.extend(_recall._SYNONYMS.get(stem, ()))
    query_stems = list(dict.fromkeys(_recall._stemmed_tokens(expanded)))
    qfeats = _recall._features(expanded)
    qvector = {f: (1 + math.log(c)) * index._idf.get(f, 0.5)
               for f, c in qfeats.items()}
    qnorm = math.sqrt(sum(v * v for v in qvector.values())) or 1.0
    vector = index._vectors[chunk_idx]
    cosine = sum((v / qnorm) * vector.get(f, 0.0) for f, v in qvector.items())
    bm25 = index._bm25_score(chunk_idx, query_stems)
    token_set = index._token_sets[chunk_idx]
    exact_hits = sum(
        1 for t in query_tokens
        if t in token_set or _recall._stem(t) in token_set
    )
    exact_ratio = exact_hits / max(len(query_tokens), 1)
    multiplier = index._source_multipliers[chunk_idx]
    baseline = (
        (1.0 - index.alpha) * bm25 + index.alpha * cosine
        + (0.35 / max(len(query_tokens), 1)) * exact_hits
    ) * multiplier
    chunk = index.chunks[chunk_idx]
    tokens = chunk["tokens"]
    counts = Counter(tokens)
    stuffing = max((counts.get(t, 0) for t in query_tokens), default=0) / max(len(tokens), 1)
    query_stem_set = {_recall._stem(t) for t in query_tokens}
    doc_stems = {_recall._stem(t) for t in tokens}
    coverage = len(query_stem_set & doc_stems) / max(len(query_stem_set), 1)
    expansion = {_recall._stem(t) for t in expanded} - query_stem_set
    expansion_ratio = (
        len(expansion & doc_stems) / len(expansion) if expansion else 0.0
    )
    source = chunk["source"]
    return [
        baseline,
        bm25,
        cosine,
        exact_ratio,
        multiplier,
        1.0 if source.startswith("contracts/") else 0.0,
        1.0 if source.startswith("docs/") else 0.0,
        1.0 if source.startswith("tests/") or "/test_" in source else 0.0,
        1.0 if source.startswith("software_factory/") else 0.0,
        len(tokens) / index._avgdl,
        stuffing,
        len(counts) / max(len(tokens), 1),
        coverage,
        expansion_ratio,
    ]


def _recall_query_rows(
    index: RecallIndex,
    grades: dict[str, tuple[str, int]],
    topic: str,
    query_text: str,
    *,
    top_k: int = 50,
) -> list[dict[str, Any]]:
    """Baseline top-k candidates with features and graded labels."""
    hits = index.query(query_text, top_k=top_k)["hits"]
    doc_to_idx = {c["doc_id"]: i for i, c in enumerate(index.chunks)}
    rows = []
    for rank, hit in enumerate(hits):
        doc_topic, own_grade = grades[hit["doc_id"]]
        rows.append({
            "doc_id": hit["doc_id"],
            "baseline_rank": rank,
            "baseline_score": hit["score"],
            "grade": own_grade if doc_topic == topic else 0,
            "features": _recall_features(index, query_text, doc_to_idx[hit["doc_id"]]),
        })
    return rows


def bench_recall_neural(*, seed: int = 7, epochs: int = 50, hidden: int = 20) -> dict[str, Any]:
    """MLP reranker vs current RecallIndex hybrid scoring (nDCG@10)."""
    index, grades = _build_recall_corpus(seed)
    queries = _recall_queries()
    # Split by topic: test queries concern topics absent from training.
    topic_order = [slug for slug, _, _ in _RECALL_TOPICS]
    rng = random.Random(seed)
    shuffled = topic_order[:]
    rng.shuffle(shuffled)
    train_topics = set(shuffled[:9])
    val_topics = set(shuffled[9:12])
    test_topics = set(shuffled[12:])
    splits: dict[str, list[list[dict[str, Any]]]] = {"train": [], "val": [], "test": []}
    for topic, query_text in queries:
        rows = _recall_query_rows(index, grades, topic, query_text)
        key = "train" if topic in train_topics else "val" if topic in val_topics else "test"
        splits[key].append(rows)

    def flatten(query_rows: list[list[dict[str, Any]]]) -> tuple[list[Vector], list[int]]:
        x = [row["features"] for rows in query_rows for row in rows]
        # Graded target (0..3): nDCG rewards grade 3 above grade 2, so a
        # binary relevant/not objective would throw away exactly the
        # distinction the metric measures.  Score = expected grade.
        y = [row["grade"] for rows in query_rows for row in rows]
        return x, y

    x_train, y_train = flatten(splits["train"])
    x_val, _ = flatten(splits["val"])
    x_test, _ = flatten(splits["test"])
    x_train_s, x_val_s, x_test_s = _standardize(x_train, x_val, x_test)
    # Re-attach standardized features in query order for scoring.
    for split_name, flat in (("train", x_train_s), ("val", x_val_s), ("test", x_test_s)):
        pos = 0
        for rows in splits[split_name]:
            for row in rows:
                row["features_std"] = flat[pos]
                pos += 1

    def ranking_metrics(
        query_rows: list[list[dict[str, Any]]], scorer: Callable[[dict[str, Any]], float]
    ) -> dict[str, float]:
        ndcgs, precs = [], []
        for rows in query_rows:
            ranked = sorted(rows, key=lambda r: (-scorer(r), r["baseline_rank"]))
            ranked_grades = [r["grade"] for r in ranked]
            # Ideal DCG is over the candidate set both rankers share.
            ndcgs.append(_ndcg_at_k(ranked_grades, 10))
            precs.append(_precision_at_k(ranked_grades, 10))
        return {
            "ndcg_at_10": round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0,
            "precision_at_10": round(sum(precs) / len(precs), 4) if precs else 0.0,
        }

    model = MLP([len(RECALL_FEATURE_NAMES), hidden, 4], seed=seed, lr=0.02)

    def val_ndcg(m: MLP) -> float:
        probs: dict[int, float] = {}
        flat_rows = [row for rows in splits["val"] for row in rows]
        for row, prob in zip(flat_rows, m.predict_proba([r["features_std"] for r in flat_rows])):
            probs[id(row)] = sum(g * p for g, p in enumerate(prob))
        return ranking_metrics(splits["val"], lambda r: probs[id(r)])["ndcg_at_10"]

    train_info = model.fit(
        x_train_s, y_train, epochs=epochs, val_scorer=val_ndcg, eval_every=5
    )

    def neural_metrics(split: str) -> dict[str, float]:
        flat_rows = [row for rows in splits[split] for row in rows]
        probs = {
            id(row): sum(g * p for g, p in enumerate(prob))
            for row, prob in zip(
                flat_rows, model.predict_proba([r["features_std"] for r in flat_rows])
            )
        }
        return ranking_metrics(splits[split], lambda r: probs[id(r)])

    baseline_val = ranking_metrics(splits["val"], lambda r: r["baseline_score"])
    baseline_test = ranking_metrics(splits["test"], lambda r: r["baseline_score"])
    neural_val = neural_metrics("val")
    neural_test = neural_metrics("test")
    verdict, delta = _verdict(baseline_test["ndcg_at_10"], neural_test["ndcg_at_10"])
    # Candidate recall: relevant (grade>=2) docs the baseline top-50 missed
    # entirely -- neither ranker can recover those; reported, not hidden.
    total_relevant = sum(
        1 for topic, _ in queries if topic in test_topics
        for slug, grade in grades.values() if slug == topic and grade >= 2
    )
    in_candidates = sum(
        1 for rows in splits["test"] for row in rows if row["grade"] >= 2
    )
    return {
        "lane": "recall",
        "schema_version": NEURAL_TEXT_SCHEMA_VERSION,
        "seed": seed,
        "primary_metric": "ndcg_at_10",
        "n_train_queries": len(splits["train"]),
        "n_val_queries": len(splits["val"]),
        "n_test_queries": len(splits["test"]),
        "n_train_pairs": len(x_train),
        "n_val_pairs": len(x_val),
        "n_test_pairs": len(x_test),
        "corpus_docs": len(grades),
        "corpus_chunks": len(index.chunks),
        "candidate_top_k": 50,
        "test_candidate_recall_grade_ge_2": (
            round(in_candidates / total_relevant, 4) if total_relevant else 0.0
        ),
        "baseline": baseline_test,
        "neural": neural_test,
        "val_baseline": baseline_val,
        "val_neural": neural_val,
        "delta_primary": round(delta, 4),
        "verdict": verdict,
        "feature_names": list(RECALL_FEATURE_NAMES),
        "model": {"hidden": hidden, "params": model.param_count, **train_info},
        "split": "by topic (9 train / 3 val / 4 test topics, 3 queries each)",
        "generation": (
            "Synthetic repo-like corpus, 16 topics x 16 docs. Grades: "
            "contract=3 (paraphrase terms, core sparse), implementation=2, "
            "keyword-stuffed test=1, changelog mention=1, generic/other-topic=0, "
            "with a per-doc quality tier (20% downgraded, 20% upgraded) that "
            "shifts grade and textual density together. "
            "MLP trained on graded labels (score = expected grade) over "
            "baseline top-50 candidates; early stopping on validation nDCG@10."
        ),
    }


# --------------------------------------------------------------------------
# 2. Decay retention predictor
# --------------------------------------------------------------------------

DECAY_FEATURE_NAMES = (
    "log_access_count", "age_since_last", "lifetime", "access_rate",
    "mean_gap", "gap_cv", "age_over_mean_gap", "recent_10", "recent_30",
    "base_weight", "pinned", "half_life", "activation_boost", "decay_score",
)
_DECAY_NOW = 100
_DECAY_HORIZON = 15


def _simulate_decay_entry(
    rng: random.Random, kind: str
) -> tuple[list[int], list[int], bool]:
    """Access turns up to now, future turns, pinned flag.

    The future is generated by the same process and used only as the label
    (accessed again within the horizon); features never see it.
    """
    now, horizon = _DECAY_NOW, _DECAY_HORIZON
    turns: list[int] = []
    pinned = False
    if kind == "hot":
        rate = rng.uniform(0.15, 0.40)
        turns = [t for t in range(now + horizon + 1) if rng.random() < rate]
    elif kind == "cooling":
        r0, tau = rng.uniform(0.25, 0.5), rng.uniform(12, 35)
        turns = [
            t for t in range(now + horizon + 1)
            if rng.random() < r0 * math.exp(-t / tau)
        ]
    elif kind == "periodic":
        period = rng.choice([7, 10, 14, 20, 28])
        t = rng.randint(0, period - 1)
        while t <= now + horizon:
            turns.append(t)
            t += max(2, period + rng.randint(-1, 1))
    elif kind == "dead":
        stop = rng.randint(10, 70)
        rate = rng.uniform(0.12, 0.35)
        turns = [t for t in range(stop + 1) if rng.random() < rate]
    elif kind == "bursty":
        t = rng.randint(0, 10)
        while t <= now + horizon:
            turns.extend(t + rng.randint(0, 2) for _ in range(rng.randint(3, 6)))
            t += rng.randint(18, 32)
        turns = sorted(set(turns))
    elif kind == "rare_pinned":
        pinned = True
        turns = [t for t in range(now + horizon + 1) if rng.random() < 0.03]
    else:  # pragma: no cover - guarded by caller
        raise ValueError(f"unknown decay kind {kind!r}")
    past = [t for t in turns if t <= now]
    future = [t for t in turns if now < t <= now + horizon]
    return past, future, pinned


def _decay_dataset(seed: int, n: int = 2400) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    kinds = (
        ["hot"] * 25 + ["cooling"] * 20 + ["periodic"] * 20
        + ["dead"] * 20 + ["bursty"] * 10 + ["rare_pinned"] * 5
    )
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < n and attempts < n * 20:
        attempts += 1
        kind = kinds[rng.randrange(len(kinds))]
        past, future, pinned = _simulate_decay_entry(rng, kind)
        if not past:
            continue  # never entered the ledger
        if rng.random() < 0.02:
            pinned = True
        base_weight = rng.uniform(0.6, 1.6)
        half_life = rng.choice([4.0, 6.0, 6.0, 9.0, 14.0])
        activation = rng.uniform(0.0, 0.5) if rng.random() < 0.25 else 0.0
        key = f"entry-{len(rows)}"
        ledger = AttentionLedger(
            current_turn=_DECAY_NOW,
            entries={key: AttentionEntry(
                key=key,
                access_count=len(past),
                last_turn=past[-1],
                created_turn=past[0],
                base_weight=base_weight,
                pinned=pinned,
                half_life=half_life,
                activation_boost=activation,
            )},
        )
        score = ledger.score(key, current_turn=_DECAY_NOW)
        baseline_keep = 0 if ledger.is_stale(
            key, current_turn=_DECAY_NOW, threshold=DEFAULT_EVICTION_THRESHOLD
        ) else 1
        gaps = [b - a for a, b in zip(past, past[1:])]
        mean_gap = sum(gaps) / len(gaps) if gaps else float(_DECAY_NOW)
        gap_cv = 0.0
        if len(gaps) >= 2 and mean_gap > 0:
            var = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
            gap_cv = math.sqrt(var) / mean_gap
        age = _DECAY_NOW - past[-1]
        lifetime = _DECAY_NOW - past[0]
        rows.append({
            "kind": kind,
            "label_keep": 1 if future else 0,
            "baseline_keep": baseline_keep,
            "features": [
                math.log1p(len(past)),
                float(age),
                float(lifetime),
                len(past) / (lifetime + 1.0),
                mean_gap,
                gap_cv,
                age / (mean_gap + 1.0),
                float(sum(1 for t in past if t > _DECAY_NOW - 10)),
                float(sum(1 for t in past if t > _DECAY_NOW - 30)),
                base_weight,
                1.0 if pinned else 0.0,
                half_life,
                activation,
                score,
            ],
        })
    return rows


def bench_decay_neural(
    *, seed: int = 11, epochs: int = 80, hidden: int = 16, n: int = 1800
) -> dict[str, Any]:
    """MLP keep/evict predictor vs current decay eviction rule (F1)."""
    rows = _decay_dataset(seed, n)
    train_idx, val_idx, test_idx = _split_indices(
        len(rows), seed=seed, fractions=(0.5, 0.25, 0.25)
    )
    splits = {
        "train": [rows[i] for i in train_idx],
        "val": [rows[i] for i in val_idx],
        "test": [rows[i] for i in test_idx],
    }
    x_train = [r["features"] for r in splits["train"]]
    y_train = [r["label_keep"] for r in splits["train"]]
    x_val = [r["features"] for r in splits["val"]]
    x_test = [r["features"] for r in splits["test"]]
    x_train_s, x_val_s, x_test_s = _standardize(x_train, x_val, x_test)

    def metrics(pred: list[int], split_rows: list[dict[str, Any]]) -> dict[str, float]:
        truth = [r["label_keep"] for r in split_rows]
        return {
            "accuracy": round(_accuracy(pred, truth), 4),
            "f1_keep": round(_f1_binary(pred, truth), 4),
            "keep_rate_pred": round(sum(pred) / len(pred), 4) if pred else 0.0,
            "keep_rate_true": round(sum(truth) / len(truth), 4) if truth else 0.0,
        }

    model = MLP([len(DECAY_FEATURE_NAMES), hidden, 2], seed=seed, lr=0.02)

    def val_f1(m: MLP) -> float:
        pred = [1 if p[1] >= 0.5 else 0 for p in m.predict_proba(x_val_s)]
        return _f1_binary(pred, [r["label_keep"] for r in splits["val"]])

    train_info = model.fit(x_train_s, y_train, epochs=epochs, val_scorer=val_f1,
                           eval_every=5)
    baseline_val = metrics([r["baseline_keep"] for r in splits["val"]], splits["val"])
    baseline_test = metrics([r["baseline_keep"] for r in splits["test"]], splits["test"])
    neural_val = metrics(
        [1 if p[1] >= 0.5 else 0 for p in model.predict_proba(x_val_s)], splits["val"]
    )
    neural_test = metrics(
        [1 if p[1] >= 0.5 else 0 for p in model.predict_proba(x_test_s)], splits["test"]
    )
    verdict, delta = _verdict(baseline_test["f1_keep"], neural_test["f1_keep"])
    return {
        "lane": "decay",
        "schema_version": NEURAL_TEXT_SCHEMA_VERSION,
        "seed": seed,
        "primary_metric": "f1_keep",
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "now_turn": _DECAY_NOW,
        "horizon_turns": _DECAY_HORIZON,
        "baseline_threshold": DEFAULT_EVICTION_THRESHOLD,
        "baseline": baseline_test,
        "neural": neural_test,
        "val_baseline": baseline_val,
        "val_neural": neural_val,
        "delta_primary": round(delta, 4),
        "verdict": verdict,
        "feature_names": list(DECAY_FEATURE_NAMES),
        "model": {"hidden": hidden, "params": model.param_count, **train_info},
        "split": "random 50/25/25, deterministic seed",
        "generation": (
            "Simulated access histories to turn 100 (hot 25%, cooling 20%, "
            "periodic 20%, dead 20%, bursty 10%, rare-pinned 5%); label = "
            "accessed again in turns 101-115. Baseline = AttentionLedger."
            "is_stale at the default 0.20 threshold. MLP threshold fixed at "
            "0.5; early stopping on validation F1."
        ),
    }


# --------------------------------------------------------------------------
# 3. Taxonomy style classifier
# --------------------------------------------------------------------------

TAXONOMY_FEATURE_NAMES = (
    "palette_count", "hue_spread", "mean_saturation", "max_saturation",
    "saturation_range", "value_range", "mean_value", "complementary",
    "monochrome", "hue_sin", "hue_cos",
    "symmetry", "negative_space", "log_subject_count", "focal_x", "focal_y",
    "contrast", "edge_density", "text_ratio", "repetition",
    "log_scale_ratio",
)

# Per-style generative parameters, hand-set from each style's palette /
# technique description in taxonomy.style_kb().  This is the ground-truth
# process being measured against -- synthetic records, not real images.
# hue_modes: palette hues are drawn around these centres (empty = uniform).
# comp: means for composition features (sd 0.21 unless noted; palette
# sds are scaled up in _taxonomy_record so styles genuinely overlap).
_STYLE_PARAMS: dict[str, dict[str, Any]] = {
    "swiss-editorial": {"hue_modes": (0.0,), "hue_sd": 0.03, "sat": (0.30, 0.35),
                        "val": (0.78, 0.25), "n": 3,
                        "comp": {"symmetry": 0.35, "negative_space": 0.65,
                                 "subject_count": 3, "focal_x": 0.33, "focal_y": 0.33,
                                 "contrast": 0.70, "edge_density": 0.30,
                                 "text_ratio": 0.45, "repetition": 0.30,
                                 "scale_ratio": 2.0}},
    "bauhaus": {"hue_modes": (0.0, 0.16, 0.66), "hue_sd": 0.02, "sat": (0.85, 0.12),
                "val": (0.80, 0.15), "n": 4,
                "comp": {"symmetry": 0.40, "negative_space": 0.35,
                         "subject_count": 6, "focal_x": 0.40, "focal_y": 0.40,
                         "contrast": 0.70, "edge_density": 0.45,
                         "text_ratio": 0.25, "repetition": 0.50,
                         "scale_ratio": 3.0}},
    "brutalist": {"hue_modes": (0.0,), "hue_sd": 0.05, "sat": (0.15, 0.20),
                  "val": (0.48, 0.38), "n": 3,
                  "comp": {"symmetry": 0.30, "negative_space": 0.30,
                           "subject_count": 4, "focal_x": 0.45, "focal_y": 0.45,
                           "contrast": 0.95, "edge_density": 0.60,
                           "text_ratio": 0.55, "repetition": 0.25,
                           "scale_ratio": 4.0}},
    "minimal-luxury": {"hue_modes": (0.08,), "hue_sd": 0.03, "sat": (0.25, 0.12),
                       "val": (0.72, 0.18), "n": 3,
                       "comp": {"symmetry": 0.70, "negative_space": 0.80,
                                "subject_count": 1.5, "focal_x": 0.50, "focal_y": 0.50,
                                "contrast": 0.55, "edge_density": 0.20,
                                "text_ratio": 0.10, "repetition": 0.15,
                                "scale_ratio": 1.5}},
    "maximalist-collage": {"hue_modes": (), "hue_sd": 0.0, "sat": (0.85, 0.12),
                           "val": (0.75, 0.15), "n": 6,
                           "comp": {"symmetry": 0.25, "negative_space": 0.10,
                                    "subject_count": 20, "focal_x": 0.50, "focal_y": 0.50,
                                    "contrast": 0.80, "edge_density": 0.90,
                                    "text_ratio": 0.30, "repetition": 0.60,
                                    "scale_ratio": 5.0}},
    "art-deco": {"hue_modes": (0.12,), "hue_sd": 0.03, "sat": (0.60, 0.20),
                 "val": (0.48, 0.25), "n": 4,
                 "comp": {"symmetry": 0.90, "negative_space": 0.35,
                          "subject_count": 8, "focal_x": 0.50, "focal_y": 0.45,
                          "contrast": 0.80, "edge_density": 0.50,
                          "text_ratio": 0.20, "repetition": 0.80,
                          "scale_ratio": 2.5}},
    "documentary": {"hue_modes": (0.07,), "hue_sd": 0.06, "sat": (0.35, 0.15),
                    "val": (0.55, 0.18), "n": 5,
                    "comp": {"symmetry": 0.35, "negative_space": 0.30,
                             "subject_count": 3, "focal_x": 0.42, "focal_y": 0.45,
                             "contrast": 0.60, "edge_density": 0.55,
                             "text_ratio": 0.05, "repetition": 0.20,
                             "scale_ratio": 2.0}},
    "surreal": {"hue_modes": (0.62,), "hue_sd": 0.06, "sat": (0.45, 0.18),
                "val": (0.65, 0.18), "n": 4,
                "comp": {"symmetry": 0.45, "negative_space": 0.60,
                         "subject_count": 2, "focal_x": 0.50, "focal_y": 0.55,
                         "contrast": 0.50, "edge_density": 0.35,
                         "text_ratio": 0.02, "repetition": 0.15,
                         "scale_ratio": 9.0}},
    "pop": {"hue_modes": (0.0, 0.52), "hue_sd": 0.02, "sat": (0.90, 0.08),
            "val": (0.85, 0.10), "n": 4,
            "comp": {"symmetry": 0.50, "negative_space": 0.25,
                     "subject_count": 10, "focal_x": 0.50, "focal_y": 0.45,
                     "contrast": 0.85, "edge_density": 0.50,
                     "text_ratio": 0.40, "repetition": 0.70,
                     "scale_ratio": 3.0}},
    "technical-diagram": {"hue_modes": (0.60,), "hue_sd": 0.04, "sat": (0.20, 0.20),
                          "val": (0.85, 0.15), "n": 3,
                          "comp": {"symmetry": 0.60, "negative_space": 0.50,
                                   "subject_count": 12, "focal_x": 0.50, "focal_y": 0.50,
                                   "contrast": 0.65, "edge_density": 0.70,
                                   "text_ratio": 0.35, "repetition": 0.60,
                                   "scale_ratio": 2.0}},
    "noir": {"hue_modes": (0.65,), "hue_sd": 0.05, "sat": (0.06, 0.06),
             "val": (0.26, 0.22), "n": 3,
             "comp": {"symmetry": 0.50, "negative_space": 0.45,
                      "subject_count": 2, "focal_x": 0.45, "focal_y": 0.45,
                      "contrast": 0.95, "edge_density": 0.40,
                      "text_ratio": 0.15, "repetition": 0.15,
                      "scale_ratio": 2.5}},
    "pastoral": {"hue_modes": (0.08, 0.25, 0.58), "hue_sd": 0.04, "sat": (0.45, 0.15),
                 "val": (0.60, 0.18), "n": 5,
                 "comp": {"symmetry": 0.40, "negative_space": 0.35,
                          "subject_count": 5, "focal_x": 0.50, "focal_y": 0.62,
                          "contrast": 0.45, "edge_density": 0.50,
                          "text_ratio": 0.02, "repetition": 0.30,
                          "scale_ratio": 3.5}},
    "vaporwave": {"hue_modes": (0.90, 0.52), "hue_sd": 0.03, "sat": (0.70, 0.15),
                  "val": (0.72, 0.15), "n": 5,
                  "comp": {"symmetry": 0.55, "negative_space": 0.30,
                           "subject_count": 8, "focal_x": 0.50, "focal_y": 0.50,
                           "contrast": 0.70, "edge_density": 0.65,
                           "text_ratio": 0.25, "repetition": 0.65,
                           "scale_ratio": 3.0}},
    "editorial-photo": {"hue_modes": (0.06,), "hue_sd": 0.05, "sat": (0.40, 0.15),
                        "val": (0.60, 0.18), "n": 5,
                        "comp": {"symmetry": 0.30, "negative_space": 0.40,
                                 "subject_count": 3, "focal_x": 0.66, "focal_y": 0.33,
                                 "contrast": 0.65, "edge_density": 0.50,
                                 "text_ratio": 0.20, "repetition": 0.20,
                                 "scale_ratio": 2.5}},
}


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def _taxonomy_record(rng: random.Random, style_id: str, idx: int) -> ImageRecord:
    params = _STYLE_PARAMS[style_id]
    palette: list[str] = []
    for _ in range(params["n"]):
        if params["hue_modes"]:
            hue = (rng.choice(params["hue_modes"])
                   + rng.gauss(0.0, params["hue_sd"] * 2.4)) % 1.0
        else:
            hue = rng.random()
        sat = _clip01(rng.gauss(params["sat"][0], params["sat"][1] * 1.7))
        val = _clip01(rng.gauss(params["val"][0], params["val"][1] * 1.7))
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        palette.append("#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255)))
    comp: dict[str, float] = {}
    for key, mean in params["comp"].items():
        if key in ("subject_count", "scale_ratio"):
            comp[key] = max(1.0, math.exp(rng.gauss(math.log(mean), 0.65)))
        else:
            comp[key] = _clip01(rng.gauss(mean, 0.21))
    # No title/tags/techniques: baseline and MLP both see palette+composition.
    return ImageRecord(
        id=f"{style_id}-{idx}", palette=tuple(palette),
        width=1000, height=1000, composition=comp,
    )


def _taxonomy_features(record: ImageRecord) -> Vector:
    pal = palette_analysis(record.palette)
    # Saturation-weighted circular hue mean (palette_analysis omits direction).
    sin_sum = cos_sum = weight_sum = 0.0
    for hex_color in record.palette:
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        hue, sat, _val = colorsys.rgb_to_hsv(r, g, b)
        sin_sum += sat * math.sin(2 * math.pi * hue)
        cos_sum += sat * math.cos(2 * math.pi * hue)
        weight_sum += sat
    if weight_sum > 1e-9:
        hue_sin, hue_cos = sin_sum / weight_sum, cos_sum / weight_sum
    else:
        hue_sin = hue_cos = 0.0
    c = record.composition
    return [
        float(pal.get("count", 0)),
        float(pal.get("hue_spread", 0.0)),
        float(pal.get("mean_saturation", 0.0)),
        float(pal.get("max_saturation", 0.0)),
        float(pal.get("saturation_range", 0.0)),
        float(pal.get("value_range", 0.0)),
        float(pal.get("mean_value", 0.0)),
        1.0 if pal.get("complementary") else 0.0,
        1.0 if pal.get("monochrome") else 0.0,
        hue_sin,
        hue_cos,
        float(c.get("symmetry", 0.0)),
        float(c.get("negative_space", 0.0)),
        math.log1p(float(c.get("subject_count", 0.0))),
        float(c.get("focal_x", 0.5)),
        float(c.get("focal_y", 0.5)),
        float(c.get("contrast", 0.0)),
        float(c.get("edge_density", 0.0)),
        float(c.get("text_ratio", 0.0)),
        float(c.get("repetition", 0.0)),
        math.log(max(1.0, float(c.get("scale_ratio", 1.0)))),
    ]


def bench_taxonomy_neural(
    *, seed: int = 13, epochs: int = 70, hidden: int = 20,
    per_class: tuple[int, int, int] = (45, 20, 20),
) -> dict[str, Any]:
    """MLP style classifier vs match_styles heuristic (top-1 accuracy)."""
    styles = [s["id"] for s in style_kb()]
    missing = [s for s in styles if s not in _STYLE_PARAMS]
    if missing:
        raise RuntimeError(f"no generative params for styles {missing!r}")
    rng = random.Random(seed)
    splits: dict[str, list[tuple[ImageRecord, int]]] = {"train": [], "val": [], "test": []}
    for label, style_id in enumerate(styles):
        for split_name, count in zip(("train", "val", "test"), per_class):
            for i in range(count):
                splits[split_name].append((_taxonomy_record(rng, style_id, i), label))
    for split_rows in splits.values():
        rng.shuffle(split_rows)

    def xy(rows: list[tuple[ImageRecord, int]]) -> tuple[list[Vector], list[int]]:
        return [_taxonomy_features(r) for r, _ in rows], [label for _, label in rows]

    x_train, y_train = xy(splits["train"])
    x_val, y_val = xy(splits["val"])
    x_test, y_test = xy(splits["test"])
    x_train_s, x_val_s, x_test_s = _standardize(x_train, x_val, x_test)

    def baseline_accuracy(rows: list[tuple[ImageRecord, int]]) -> float:
        pred = []
        for record, _label in rows:
            top = match_styles(record, k=1)
            pred.append(styles.index(top[0]["style"]) if top else -1)
        return _accuracy(pred, [label for _, label in rows])

    model = MLP(
        [len(TAXONOMY_FEATURE_NAMES), hidden, len(styles)], seed=seed, lr=0.02
    )
    train_info = model.fit(
        x_train_s, y_train, epochs=epochs,
        x_val=x_val_s, y_val=y_val, eval_every=5,
    )
    baseline_val = {"accuracy": round(baseline_accuracy(splits["val"]), 4)}
    baseline_test = {"accuracy": round(baseline_accuracy(splits["test"]), 4)}
    neural_val = {"accuracy": round(_accuracy(model.predict(x_val_s), y_val), 4)}
    neural_test = {"accuracy": round(_accuracy(model.predict(x_test_s), y_test), 4)}
    verdict, delta = _verdict(baseline_test["accuracy"], neural_test["accuracy"])
    return {
        "lane": "taxonomy",
        "schema_version": NEURAL_TEXT_SCHEMA_VERSION,
        "seed": seed,
        "primary_metric": "accuracy",
        "classes": styles,
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "per_class": {"train": per_class[0], "val": per_class[1], "test": per_class[2]},
        "chance_accuracy": round(1.0 / len(styles), 4),
        "baseline": baseline_test,
        "neural": neural_test,
        "val_baseline": baseline_val,
        "val_neural": neural_val,
        "delta_primary": round(delta, 4),
        "verdict": verdict,
        "feature_names": list(TAXONOMY_FEATURE_NAMES),
        "model": {"hidden": hidden, "params": model.param_count, **train_info},
        "split": "stratified by style, disjoint generated records",
        "generation": (
            "Synthetic ImageRecords per style_kb() style from hand-set "
            "palette HSV + composition distributions derived from each "
            "style's description; no title/tags/techniques, so baseline "
            "match_styles and the MLP both see palette+composition only. "
            "Early stopping on validation accuracy."
        ),
    }


def bench_neural_text(*, seed: int = 7) -> dict[str, Any]:
    """Run all three lane benches; verdicts are measured, never assumed."""
    recall = bench_recall_neural(seed=seed)
    decay = bench_decay_neural(seed=seed + 4)
    taxonomy = bench_taxonomy_neural(seed=seed + 6)
    lanes = {"recall": recall, "decay": decay, "taxonomy": taxonomy}
    return {
        "schema_version": NEURAL_TEXT_SCHEMA_VERSION,
        "seed": seed,
        "lanes": lanes,
        "neural_wins": sum(1 for r in lanes.values() if r["verdict"] == "neural_wins"),
        "baseline_wins": sum(
            1 for r in lanes.values() if r["verdict"] == "baseline_wins"
        ),
        "ties": sum(1 for r in lanes.values() if r["verdict"] == "tie"),
        "note": (
            "Synthetic/simulated labels only (see each lane's generation "
            "note); test splits were not used for training or choices."
        ),
    }
