"""Neural expansion for the Fastlane and Shield lanes.

A small, real MLP (one tanh hidden layer, binary cross-entropy, Adam,
backprop from scratch, Python stdlib only, deterministic seed) applied to
two static-code classification problems:

1. Fastlane hotspot prediction -- predict which functions are hotspots
   worth optimizing from static features (loop nesting, calls, size, ...)
   extracted with :mod:`ast` from deterministically generated, labelled
   code samples.  Baseline: the simple loop-count rule (hotspot iff the
   function contains >= 2 loops), in the spirit of
   :func:`software_factory.fastlane.scan_repo`'s nested-loop heuristic.

2. Shield false-positive filter -- classify findings produced by the real
   :func:`software_factory.shield.scan_text` as true vs false positive
   from context features (sanitizer on the sink argument, constant
   argument, allowlist/auth guard, weak sanitizer, ...), on
   deterministically generated vulnerable vs sanitized snippets.
   Baseline: the shield rule alone, i.e. keep every finding.

Honesty contract: both datasets are synthetic (generated in this module
with fixed seeds; train and held-out sets come from different RNG
streams).  Hyperparameters and the 0.5 decision threshold are fixed a
priori -- nothing is tuned on the held-out set.  If the neural model
does not beat its baseline on held-out F1, the bench dict says so in
``verdict``; gains are never faked.  Synthetic-benchmark wins do not
establish accuracy on real codebases.
"""

from __future__ import annotations

import ast
import math
import random
import re
from operator import mul
from typing import Any, Sequence

from software_factory.shield import scan_text

__all__ = [
    "MLP",
    "Standardizer",
    "classification_metrics",
    "FASTLANE_FEATURES",
    "SHIELD_FEATURES",
    "extract_fastlane_features",
    "extract_shield_features",
    "generate_fastlane_dataset",
    "generate_shield_dataset",
    "bench_fastlane_hotspots",
    "bench_shield_fp_filter",
    "run_all_benches",
]

# ---------------------------------------------------------------------------
# Generic MLP: input -> tanh hidden -> sigmoid output, BCE loss, Adam.
# ---------------------------------------------------------------------------


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class MLP:
    """One-hidden-layer perceptron trained from scratch with Adam.

    Deterministic given ``seed``: Xavier-style Gaussian init from a
    private ``random.Random`` and full/mini-batch order derived from the
    same stream.  No global RNG state is touched.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 20,
        *,
        seed: int = 0,
        learning_rate: float = 0.02,
        weight_decay: float = 1e-4,
    ) -> None:
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / (input_dim + hidden_dim))
        s2 = math.sqrt(2.0 / (hidden_dim + 1))
        self.W1: list[list[float]] = [
            [rng.gauss(0.0, s1) for _ in range(input_dim)] for _ in range(hidden_dim)
        ]
        self.b1: list[float] = [0.0] * hidden_dim
        self.W2: list[float] = [rng.gauss(0.0, s2) for _ in range(hidden_dim)]
        self.b2: float = 0.0
        # Adam state.
        self._mW1 = [[0.0] * input_dim for _ in range(hidden_dim)]
        self._vW1 = [[0.0] * input_dim for _ in range(hidden_dim)]
        self._mb1 = [0.0] * hidden_dim
        self._vb1 = [0.0] * hidden_dim
        self._mW2 = [0.0] * hidden_dim
        self._vW2 = [0.0] * hidden_dim
        self._mb2 = 0.0
        self._vb2 = 0.0
        self._adam_t = 0
        self.loss_history: list[float] = []

    # -- forward ---------------------------------------------------------
    def _forward(self, x: Sequence[float]) -> tuple[list[float], float]:
        hidden = [
            math.tanh(b + sum(map(mul, w, x))) for w, b in zip(self.W1, self.b1)
        ]
        logit = self.b2 + sum(map(mul, self.W2, hidden))
        return hidden, _sigmoid(logit)

    def predict_proba_one(self, x: Sequence[float]) -> float:
        if len(x) != self.input_dim:
            raise ValueError(f"expected {self.input_dim} features, got {len(x)}")
        return self._forward(x)[1]

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict_proba_one(x) for x in X]

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    # -- loss + gradients (one batch; exposed for gradient checking) -----
    def loss_and_grads(
        self, X: Sequence[Sequence[float]], y: Sequence[int]
    ) -> tuple[float, dict[str, Any]]:
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equally long")
        gW1 = [[0.0] * self.input_dim for _ in range(self.hidden_dim)]
        gb1 = [0.0] * self.hidden_dim
        gW2 = [0.0] * self.hidden_dim
        gb2 = 0.0
        loss = 0.0
        for x, target in zip(X, y):
            hidden, p = self._forward(x)
            p_clip = min(max(p, 1e-12), 1.0 - 1e-12)
            loss -= target * math.log(p_clip) + (1 - target) * math.log(1.0 - p_clip)
            d_logit = (p - target) / n
            gb2 += d_logit
            for j in range(self.hidden_dim):
                gW2[j] += d_logit * hidden[j]
                d_h = d_logit * self.W2[j] * (1.0 - hidden[j] * hidden[j])
                gb1[j] += d_h
                row = gW1[j]
                gW1[j] = [g + d_h * xi for g, xi in zip(row, x)]
        loss /= n
        wd = self.weight_decay
        if wd:
            loss += 0.5 * wd * (
                sum(v * v for row in self.W1 for v in row)
                + sum(v * v for v in self.W2)
            )
            gW1 = [
                [g + wd * w for g, w in zip(grow, wrow)]
                for grow, wrow in zip(gW1, self.W1)
            ]
            gW2 = [g + wd * w for g, w in zip(gW2, self.W2)]
        return loss, {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}

    def loss(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> float:
        return self.loss_and_grads(X, y)[0]

    # -- Adam ------------------------------------------------------------
    def _adam_step(self, grads: dict[str, Any]) -> None:
        self._adam_t += 1
        t = self._adam_t
        lr, b1, b2, eps = self.learning_rate, 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t

        def upd(param: float, grad: float, m: float, v: float) -> tuple[float, float, float]:
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * grad * grad
            step = lr * (m / bc1) / (math.sqrt(v / bc2) + eps)
            return param - step, m, v

        for j in range(self.hidden_dim):
            for i in range(self.input_dim):
                self.W1[j][i], self._mW1[j][i], self._vW1[j][i] = upd(
                    self.W1[j][i], grads["W1"][j][i], self._mW1[j][i], self._vW1[j][i]
                )
            self.b1[j], self._mb1[j], self._vb1[j] = upd(
                self.b1[j], grads["b1"][j], self._mb1[j], self._vb1[j]
            )
            self.W2[j], self._mW2[j], self._vW2[j] = upd(
                self.W2[j], grads["W2"][j], self._mW2[j], self._vW2[j]
            )
        self.b2, self._mb2, self._vb2 = upd(self.b2, grads["b2"], self._mb2, self._vb2)

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        *,
        epochs: int = 90,
        batch_size: int = 32,
    ) -> "MLP":
        n = len(X)
        if n == 0 or n != len(y):
            raise ValueError("X and y must be non-empty and equally long")
        rng = random.Random(self.seed + 7919)
        order = list(range(n))
        for _ in range(epochs):
            rng.shuffle(order)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                loss, grads = self.loss_and_grads([X[i] for i in idx], [y[i] for i in idx])
                self._adam_step(grads)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            self.loss_history.append(epoch_loss / seen)
        return self


class Standardizer:
    """Per-feature z-scoring fitted on the training split only."""

    def __init__(self) -> None:
        self.mean: list[float] = []
        self.std: list[float] = []

    def fit(self, X: Sequence[Sequence[float]]) -> "Standardizer":
        if not X:
            raise ValueError("cannot fit Standardizer on empty data")
        d = len(X[0])
        self.mean = [sum(row[j] for row in X) / len(X) for j in range(d)]
        self.std = []
        for j in range(d):
            var = sum((row[j] - self.mean[j]) ** 2 for row in X) / len(X)
            self.std.append(math.sqrt(var) if var > 1e-12 else 1.0)
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            [(row[j] - self.mean[j]) / self.std[j] for j in range(len(row))]
            for row in X
        ]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    total = tp + fp + fn + tn
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _verdict(neural_f1: float, baseline_f1: float) -> str:
    if neural_f1 > baseline_f1 + 1e-9:
        return "neural_beats_baseline"
    if neural_f1 < baseline_f1 - 1e-9:
        return "neural_does_not_beat_baseline"
    return "tie_with_baseline"


def _train_and_evaluate(
    X_train: list[list[float]],
    y_train: list[int],
    X_test: list[list[float]],
    y_test: list[int],
    baseline_pred: list[int],
    *,
    seed: int,
    hidden_dim: int,
    epochs: int,
) -> tuple[dict[str, Any], dict[str, Any], MLP]:
    scaler = Standardizer()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    model = MLP(len(X_train[0]), hidden_dim, seed=seed)
    model.fit(Xtr, y_train, epochs=epochs)
    neural = classification_metrics(y_test, model.predict(Xte))
    baseline = classification_metrics(y_test, baseline_pred)
    return baseline, neural, model


# ---------------------------------------------------------------------------
# 1. Fastlane hotspot prediction
# ---------------------------------------------------------------------------

FASTLANE_FEATURES: tuple[str, ...] = (
    "loc",
    "n_args",
    "loop_count",
    "max_loop_depth",
    "while_count",
    "branch_count",
    "call_count",
    "calls_in_loop",
    "io_in_loop",
    "sort_in_loop",
    "regex_in_loop",
    "membership_in_loop",
    "append_in_loop",
    "concat_in_loop",
    "comprehension_count",
    "recursion",
    "log10_max_range",
    "log10_range_product",
    "len_loop_count",
    "arith_ops_in_loop",
)

_IO_TOKENS = ("fetch", "execute", "query", "urlopen", "request", "read", "open")
_SORT_TOKENS = ("sort", "sorted")
_REGEX_TOKENS = ("compile", "search", "match", "findall")


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def extract_fastlane_features(source: str) -> list[float]:
    """Static features of the first function in ``source`` (AST-based)."""
    tree = ast.parse(source)
    fn = next(
        (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    lines = [ln for ln in source.splitlines() if ln.strip()]
    counts = dict.fromkeys(FASTLANE_FEATURES, 0.0)
    counts["loc"] = float(len(lines))
    if fn is None:
        return [counts[name] for name in FASTLANE_FEATURES]
    counts["n_args"] = float(len(fn.args.args) + len(fn.args.kwonlyargs))
    range_logs: list[float] = []

    def visit(node: ast.AST, loop_depth: int) -> None:
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            counts["loop_count"] += 1
            counts["max_loop_depth"] = max(counts["max_loop_depth"], loop_depth + 1)
            if isinstance(node, ast.While):
                counts["while_count"] += 1
            if isinstance(node, (ast.For, ast.AsyncFor)):
                it = node.iter
                if isinstance(it, ast.Call) and _call_name(it) == "range" and it.args:
                    arg = it.args[-1]
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)):
                        range_logs.append(math.log10(max(1.0, float(arg.value))))
                    else:
                        counts["len_loop_count"] += 1
                elif isinstance(it, (ast.Name, ast.Attribute, ast.Subscript)):
                    counts["len_loop_count"] += 1
            for child in ast.iter_child_nodes(node):
                visit(child, loop_depth + 1)
            return
        if isinstance(node, ast.If):
            counts["branch_count"] += 1
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            counts["comprehension_count"] += 1
            counts["loop_count"] += len(node.generators)
            counts["max_loop_depth"] = max(
                counts["max_loop_depth"], loop_depth + len(node.generators)
            )
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            counts["call_count"] += 1
            if name == fn.name:
                counts["recursion"] = 1.0
            if loop_depth > 0:
                counts["calls_in_loop"] += 1
                low = name.lower()
                if any(tok in low for tok in _IO_TOKENS):
                    counts["io_in_loop"] += 1
                if any(tok in low for tok in _SORT_TOKENS):
                    counts["sort_in_loop"] += 1
                if any(tok in low for tok in _REGEX_TOKENS):
                    counts["regex_in_loop"] += 1
                if low in ("append", "extend", "push", "add"):
                    counts["append_in_loop"] += 1
        elif isinstance(node, ast.Compare) and loop_depth > 0:
            if any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
                counts["membership_in_loop"] += 1
        elif isinstance(node, ast.AugAssign) and loop_depth > 0:
            counts["concat_in_loop"] += 1
        elif isinstance(node, ast.BinOp) and loop_depth > 0:
            counts["arith_ops_in_loop"] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, loop_depth)

    for stmt in fn.body:
        visit(stmt, 0)
    if range_logs:
        counts["log10_max_range"] = max(range_logs)
        counts["log10_range_product"] = min(12.0, sum(range_logs))
    # Cap count features so one huge function cannot dominate scaling.
    for name in FASTLANE_FEATURES:
        if name not in ("log10_max_range", "log10_range_product"):
            counts[name] = min(counts[name], 20.0)
    return [counts[name] for name in FASTLANE_FEATURES]


_BODY_OPS: tuple[tuple[str, float, str], ...] = (
    # (name, latent per-iteration cost, code template using {v} loop var)
    ("cheap", 1.0, "total += {v} * 2 + 1"),
    ("append", 2.0, "out.append({v} * 2)"),
    ("membership", 30.0, "total += 1 if {v} in seen_list else 0"),
    ("regex", 50.0, "pat = re.compile(pattern)"),
    ("sort", 200.0, "vals.sort()"),
    ("io", 500.0, "total += fetch_row({v})"),
)
_BODY_WEIGHTS = (0.35, 0.15, 0.15, 0.10, 0.10, 0.15)
_FN_NAMES = ("process", "scan_items", "aggregate", "transform", "rollup", "index_rows", "merge_all", "tally")


def _gen_fastlane_sample(rng: random.Random) -> tuple[str, int]:
    """One generated function + latent-cost hotspot label.

    Label rule (ground truth simulation, not visible to the model):
    hotspot iff log10(iterations * per-iteration body cost + overhead)
    exceeds 5.0 plus Gaussian label noise (sigma 0.35).  Loop sizes are
    sometimes ``range(len(data))`` / ``for x in data`` so the true size
    is not statically visible -- irreducible uncertainty, as in real code.
    """
    structure = rng.choices(
        ("none", "single", "nested2", "nested3", "sequential"),
        weights=(0.12, 0.38, 0.32, 0.08, 0.10),
    )[0]
    body_name, body_cost, body_tpl = rng.choices(_BODY_OPS, weights=_BODY_WEIGHTS)[0]
    concat = rng.random() < 0.15
    recursive = rng.random() < 0.08
    fname = rng.choice(_FN_NAMES)
    var = rng.choice(("i", "idx", "row", "item", "n"))

    def loop_size(lo: float, hi: float) -> int:
        return max(2, int(10 ** rng.uniform(lo, hi)))

    def loop_header(size: int, v: str) -> str:
        r = rng.random()
        if r < 0.65:
            return f"for {v} in range({size}):"
        if r < 0.85:
            return f"for {v} in range(len(data)):"
        return f"for {v} in data:"

    lines = ["import re", "", f"def {fname}(data, pattern='x+'):"]
    lines.append("    total = 0")
    lines.append("    out = []")
    lines.append("    vals = list(data)")
    lines.append("    seen_list = list(data)")
    lines.append("    s = ''")
    for _ in range(rng.randint(0, 3)):
        lines.append(f"    total += normalize_{rng.randint(0, 9)}(data)")
    if rng.random() < 0.4:
        lines.append("    if data:")
        lines.append("        total += 1")

    iterations = 1.0
    body_lines = [body_tpl.format(v=var)]
    if concat:
        body_lines.append(f"s += str({var})")
    if rng.random() < 0.3:
        body_lines.append(f"if {var}:")
        body_lines.append("    total += 1")

    if structure == "none":
        lines += [f"    {ln}" for ln in body_lines]
        iterations = 1.0
    elif structure == "single":
        size = loop_size(0.7, 5.3)
        iterations = float(size)
        if rng.random() < 0.15:
            lines.append(f"    {var} = 0")
            lines.append(f"    while {var} < {size}:")
            lines += [f"        {ln}" for ln in body_lines]
            lines.append(f"        {var} += 1")
        else:
            lines.append(f"    {loop_header(size, var)}")
            lines += [f"        {ln}" for ln in body_lines]
    elif structure in ("nested2", "nested3"):
        depth = 2 if structure == "nested2" else 3
        lo, hi = (0.5, 3.2) if depth == 2 else (0.3, 2.2)
        sizes = [loop_size(lo, hi) for _ in range(depth)]
        iterations = float(math.prod(sizes))
        vars_ = [var, "j", "k"][:depth]
        for d, (size, v) in enumerate(zip(sizes, vars_)):
            lines.append("    " * (d + 1) + loop_header(size, v))
        inner = body_tpl.format(v=vars_[-1])
        lines.append("    " * (depth + 1) + inner)
        if concat:
            lines.append("    " * (depth + 1) + f"s += str({vars_[-1]})")
    else:  # sequential: two independent loops, costs add
        size_a, size_b = loop_size(0.7, 4.5), loop_size(0.7, 4.5)
        iterations = float(size_a + size_b)
        lines.append(f"    {loop_header(size_a, var)}")
        lines += [f"        {ln}" for ln in body_lines]
        lines.append(f"    for j in range({size_b}):")
        lines.append("        total += j")

    if recursive:
        lines.append("    if len(data) > 1:")
        lines.append(f"        total += {fname}(data[1:])")
    lines.append("    return total")
    source = "\n".join(lines) + "\n"

    cost = iterations * body_cost
    if concat:
        cost *= 3.0
    if recursive:
        cost *= 20.0
    cost += 10.0  # constant term keeps lone io/sort calls below hotspot scale
    label = 1 if math.log10(cost) > 5.0 + rng.gauss(0.0, 0.35) else 0
    return source, label


def generate_fastlane_dataset(
    n: int, *, seed: int
) -> tuple[list[list[float]], list[int], list[str]]:
    """Deterministic (features, labels, sources) for hotspot prediction."""
    rng = random.Random(seed)
    X, y, sources = [], [], []
    for _ in range(n):
        source, label = _gen_fastlane_sample(rng)
        X.append(extract_fastlane_features(source))
        y.append(label)
        sources.append(source)
    return X, y, sources


def bench_fastlane_hotspots(
    *,
    seed: int = 20261220,
    n_train: int = 640,
    n_test: int = 400,
    hidden_dim: int = 20,
    epochs: int = 90,
) -> dict[str, Any]:
    """Held-out hotspot prediction: MLP vs loop-count heuristic baseline."""
    X_train, y_train, _ = generate_fastlane_dataset(n_train, seed=seed)
    X_test, y_test, _ = generate_fastlane_dataset(n_test, seed=seed + 100003)
    loop_idx = FASTLANE_FEATURES.index("loop_count")
    baseline_pred = [1 if row[loop_idx] >= 2 else 0 for row in X_test]
    baseline, neural, model = _train_and_evaluate(
        X_train, y_train, X_test, y_test, baseline_pred,
        seed=seed, hidden_dim=hidden_dim, epochs=epochs,
    )
    return {
        "task": "fastlane_hotspot_prediction",
        "dataset": "synthetic generated functions, latent-cost labels (see module docstring)",
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "test_positives": sum(y_test),
        "test_prevalence": sum(y_test) / len(y_test) if y_test else 0.0,
        "feature_names": list(FASTLANE_FEATURES),
        "model": {"type": "mlp_tanh_adam", "hidden_dim": hidden_dim, "epochs": epochs,
                  "train_loss_first": model.loss_history[0],
                  "train_loss_last": model.loss_history[-1]},
        "baseline_rule": "hotspot iff loop_count >= 2",
        "baseline": baseline,
        "neural": neural,
        "delta_f1": neural["f1"] - baseline["f1"],
        "verdict": _verdict(neural["f1"], baseline["f1"]),
    }


# ---------------------------------------------------------------------------
# 2. Shield false-positive filter
# ---------------------------------------------------------------------------

SHIELD_FEATURES: tuple[str, ...] = (
    "rule_eval",
    "rule_sql",
    "rule_shell",
    "rule_deser",
    "rule_innerhtml",
    "severity_score",
    "has_strong_sanitizer",
    "sanitizer_on_sink_arg",
    "sanitizer_elsewhere",
    "has_weak_sanitizer",
    "constant_sink_arg",
    "int_coercion",
    "allowlist_guard",
    "auth_guard",
    "user_input_marker",
    "test_marker",
    "concat_or_fstring",
    "loc",
    "call_count",
)

_STRONG_TOKENS = (
    "escape", "sanitize", "dompurify", "shlex.quote", "secure_filename",
    "bleach", "markupsafe", "quote(", "int(", "float(", "clean_html",
    "sanitize_input", "validate_",
)
_WEAK_TOKENS = (".replace(", ".strip(", ".lower(", ".title(", "len(")
_USER_TOKENS = ("request.", "input(", "sys.argv", "params", "user_input", "payload")
_SEVERITY_SCORE = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.5}


def extract_shield_features(snippet: str, finding: dict[str, Any]) -> list[float]:
    """Context features for one shield finding inside ``snippet``."""
    low = snippet.lower()
    lines = snippet.splitlines()
    line_no = int(finding.get("line", 1))
    sink_line = lines[line_no - 1] if 1 <= line_no <= len(lines) else ""
    sink_low = sink_line.lower()
    rule_id = str(finding.get("rule_id", ""))

    has_strong = any(tok in low for tok in _STRONG_TOKENS)
    # Sanitizer protects the sink if it wraps the sink argument inline, or
    # a variable assigned from a sanitizer is what reaches the sink line.
    on_sink = any(tok in sink_low for tok in _STRONG_TOKENS)
    if not on_sink:
        for m in re.finditer(r"(\w+)\s*=\s*[^\n]*?(?:" + "|".join(
            re.escape(t) for t in _STRONG_TOKENS) + r")", low):
            if re.search(r"\b" + re.escape(m.group(1)) + r"\b", sink_low):
                on_sink = True
                break
    allowlist = bool(re.search(r"if\s+\w+\s+(?:not\s+)?in\s*\{", low))
    auth_guard = "compare_digest" in low
    # Constant sink argument: sink line carries a quoted literal and no
    # bare variable concatenation / interpolation feeding it.
    constant = bool(re.search(r"['\"][^'\"]*['\"]", sink_line)) and not re.search(
        r"\+\s*\w|f['\"]|\{\w+\}|=\s*\w+\s*;?\s*$", sink_line
    )
    if "dumps(" in low and "loads(" in sink_low:
        constant = True  # deserializing our own just-serialized object
    feats = {
        "rule_eval": 1.0 if rule_id == "SHIELD-XSS-004" else 0.0,
        "rule_sql": 1.0 if "SQLI" in rule_id else 0.0,
        "rule_shell": 1.0 if "CMDI" in rule_id else 0.0,
        "rule_deser": 1.0 if "DESER" in rule_id else 0.0,
        "rule_innerhtml": 1.0 if rule_id == "SHIELD-XSS-001" else 0.0,
        "severity_score": _SEVERITY_SCORE.get(str(finding.get("severity", "")), 1.0),
        "has_strong_sanitizer": 1.0 if has_strong else 0.0,
        "sanitizer_on_sink_arg": 1.0 if on_sink else 0.0,
        "sanitizer_elsewhere": 1.0 if has_strong and not on_sink else 0.0,
        "has_weak_sanitizer": 1.0 if any(tok in low for tok in _WEAK_TOKENS) else 0.0,
        "constant_sink_arg": 1.0 if constant else 0.0,
        "int_coercion": 1.0 if ("int(" in low or "float(" in low) else 0.0,
        "allowlist_guard": 1.0 if allowlist else 0.0,
        "auth_guard": 1.0 if auth_guard else 0.0,
        "user_input_marker": 1.0 if any(tok in low for tok in _USER_TOKENS) else 0.0,
        "test_marker": 1.0 if re.search(r"\b(test|example|fixture|demo)\b", low) else 0.0,
        "concat_or_fstring": 1.0 if ("+" in sink_line or re.search(r"\bf['\"]", sink_line)) else 0.0,
        "loc": float(len([ln for ln in lines if ln.strip()])),
        "call_count": float(min(20, len(re.findall(r"\w+\(", snippet)))),
    }
    return [feats[name] for name in SHIELD_FEATURES]


# Each family: (filename, true-positive templates, false-positive templates).
# Templates use {v} for the tainted variable name.  Every template was
# verified to be flagged by shield.scan_text (including the sanitized /
# constant variants -- that gap is exactly what the filter learns).
# Weak-sanitizer and sanitizer-on-the-wrong-variable variants are labelled
# true positive: they look defended but are not.
_SHIELD_FAMILIES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "app.py",
        (
            "def handler({v}):\n    return eval({v})\n",
            "def handler({v}):\n    return eval({v}.replace(';', ''))\n",
            "def handler({v}, other):\n    safe = str(int(other))\n    return eval({v})\n",
            "def handler(request):\n    {v} = request.args.get('expr')\n    return eval({v})\n",
            # Hard TP: wrong-context sanitizer / guard then tainted suffix.
            "def handler({v}):\n    safe = escape_html({v})\n    return eval(safe)\n",
            "def handler({v}, suffix):\n    if {v} not in {{'1+2'}}:\n        raise ValueError\n    return eval({v} + suffix)\n",
        ),
        (
            "def handler({v}):\n    return eval(str(int({v})))\n",
            "def handler({v}):\n    return eval(str(float({v})))\n",
            "def handler():\n    return eval('1 + 2')\n",
            "def handler({v}):\n    if {v} not in {{'1+2', '3*4'}}:\n        raise ValueError\n    return eval({v})\n",
            # Hard FP: project helper / regex guard / reassigned constant,
            # none of which the feature extractor recognises as sanitizing.
            "def handler({v}):\n    return eval(cleanse_value({v}))\n",
            "import re\ndef handler({v}):\n    if not re.fullmatch(r'[0-9+ ]+', {v}):\n        raise ValueError\n    return eval({v})\n",
            "def handler({v}):\n    {v} = '2 + 3'\n    return eval({v})\n",
        ),
    ),
    (
        "db.py",
        (
            "def find({v}):\n    cur.execute('SELECT * FROM t WHERE x = ' + {v})\n",
            "def find({v}):\n    cur.execute(f'SELECT * FROM t WHERE x = {{{v}}}')\n",
            "def find({v}):\n    cur.execute(\"SELECT * FROM t WHERE x = '\" + {v}.replace(\"'\", '') + \"'\")\n",
            "def find({v}, other):\n    safe = str(int(other))\n    cur.execute('SELECT * FROM t WHERE x = ' + {v})\n",
            "def find({v}):\n    cur.execute('SELECT * FROM t WHERE x = ' + escape_html({v}))\n",
            "def find({v}, suffix):\n    if {v} not in {{'users'}}:\n        raise ValueError\n    cur.execute('SELECT * FROM ' + {v} + suffix)\n",
        ),
        (
            "def find({v}):\n    cur.execute('SELECT * FROM t WHERE x = ' + str(int({v})))\n",
            "def find({v}):\n    cur.execute(f'SELECT * FROM t WHERE x = {{int({v})}}')\n",
            "def find():\n    cur.execute('SELECT * FROM t WHERE x = ' + '5')\n",
            "def find({v}):\n    if {v} not in {{'users', 'orders'}}:\n        raise ValueError\n    cur.execute('SELECT * FROM ' + {v})\n",
            "def find({v}):\n    cur.execute('SELECT * FROM t WHERE x = ' + cleanse_value({v}))\n",
            "import re\ndef find({v}):\n    if not re.fullmatch(r'[a-z_]+', {v}):\n        raise ValueError\n    cur.execute('SELECT * FROM ' + {v})\n",
        ),
    ),
    (
        "runner.py",
        (
            "import os\ndef run({v}):\n    os.system('ls ' + {v})\n",
            "import subprocess\ndef run({v}):\n    subprocess.run('ls ' + {v}, shell=True)\n",
            "import os\ndef run({v}):\n    os.system('ls ' + {v}.replace(';', ''))\n",
            "import subprocess, shlex\ndef run({v}, other):\n    safe = shlex.quote(other)\n    subprocess.run('ls ' + {v}, shell=True)\n",
            "import os\ndef run({v}):\n    os.system('ls ' + escape_html({v}))\n",
        ),
        (
            "import os, shlex\ndef run({v}):\n    os.system('ls ' + shlex.quote({v}))\n",
            "import subprocess, shlex\ndef run({v}):\n    subprocess.run('ls ' + shlex.quote({v}), shell=True)\n",
            "import os\ndef run({v}):\n    os.system('ping -c ' + str(int({v})))\n",
            "import subprocess\ndef run({v}):\n    if {v} not in {{'ls -la', 'pwd'}}:\n        raise ValueError\n    subprocess.run({v}, shell=True)\n",
            "import os\ndef run({v}):\n    os.system('ls ' + cleanse_value({v}))\n",
            "import os, re\ndef run({v}):\n    if not re.fullmatch(r'[a-z0-9_.-]+', {v}):\n        raise ValueError\n    os.system('ls ' + {v})\n",
        ),
    ),
    (
        "loader.py",
        (
            "import pickle\ndef load({v}):\n    return pickle.loads({v})\n",
            "import pickle\ndef load(request):\n    {v} = request.data\n    return pickle.loads({v})\n",
            "import pickle\ndef load({v}):\n    if len({v}) > 1000:\n        raise ValueError\n    return pickle.loads({v})\n",
            "import yaml\ndef load({v}):\n    return yaml.load({v}, Loader=yaml.Loader)\n",
            # Hard TP: signature compared but result never enforced.
            "import pickle, hmac\ndef load({v}, sig, expected):\n    hmac.compare_digest(sig, expected)\n    return pickle.loads({v})\n",
        ),
        (
            "import pickle\ndef load(obj):\n    return pickle.loads(pickle.dumps(obj))\n",
            "import pickle, hmac\ndef load({v}, sig, expected):\n    if not hmac.compare_digest(sig, expected):\n        raise ValueError\n    return pickle.loads({v})\n",
            "import pickle\ndef load():\n    return pickle.loads(pickle.dumps({{'a': 1}}))\n",
            "import pickle\ndef load({v}, sig):\n    verify_signature({v}, sig)\n    return pickle.loads({v})\n",
            "import pickle\ndef load({v}):\n    return pickle.loads(decode_signed({v}))\n",
        ),
    ),
    (
        "page.js",
        (
            "function render({v}) {{\n  el.innerHTML = {v};\n}}\n",
            "function render({v}) {{\n  el.innerHTML = {v}.replace('<', '');\n}}\n",
            "function render({v}, other) {{\n  const clean = escapeHtml(other);\n  el.innerHTML = {v};\n}}\n",
            "function render(user_input) {{\n  el.innerHTML = user_input;\n}}\n",
            "function render({v}) {{\n  el.innerHTML = escapeSql({v});\n}}\n",
            "function render({v}) {{\n  const clean = escapeHtml({v});\n  el.innerHTML = clean + {v};\n}}\n",
        ),
        (
            "function render({v}) {{\n  el.innerHTML = escapeHtml({v});\n}}\n",
            "function render({v}) {{\n  el.innerHTML = DOMPurify.sanitize({v});\n}}\n",
            "function render({v}) {{\n  const clean = escapeHtml({v});\n  el.innerHTML = clean;\n}}\n",
            "function render() {{\n  el.innerHTML = '<b>hi</b>';\n}}\n",
            "function render({v}) {{\n  el.innerHTML = cleanseValue({v});\n}}\n",
            "function render({v}) {{\n  {v} = '<b>ok</b>';\n  el.innerHTML = {v};\n}}\n",
        ),
    ),
)

_SHIELD_VARS = ("value", "name", "q", "data", "expr", "bio", "payload", "user_input", "raw", "item")
_SHIELD_FILLER = (
    "# handler for the profile page\n",
    "# TODO: revisit later\n",
    "import logging\n",
    "# example usage in docs\n",
    "# test fixture below\n",
    "",
)


def _gen_shield_sample(rng: random.Random) -> tuple[str, str, int]:
    """One (snippet, filename, label); label 1 = true positive finding."""
    label = rng.randint(0, 1)
    filename, tp_templates, fp_templates = rng.choice(_SHIELD_FAMILIES)
    template = rng.choice(tp_templates if label else fp_templates)
    snippet = template.format(v=rng.choice(_SHIELD_VARS))
    if rng.random() < 0.35:  # filler independent of label
        snippet = rng.choice(_SHIELD_FILLER) + snippet
    return snippet, filename, label


def generate_shield_dataset(
    n: int, *, seed: int
) -> tuple[list[list[float]], list[int], list[dict[str, Any]]]:
    """Deterministic (features, labels, records) over real shield findings.

    Each generated snippet is run through ``shield.scan_text``; only
    snippets that actually produce a finding enter the dataset (the
    first finding, in shield's deterministic order, is the unit).
    ``records`` carries snippet/filename/finding for inspection, plus a
    trailing ``{"excluded_no_finding": k}`` count record is *not* added;
    exclusion is reported by the bench via dataset size vs requested n.
    """
    rng = random.Random(seed)
    X, y, records = [], [], []
    attempts = 0
    while len(X) < n and attempts < n * 20:
        attempts += 1
        snippet, filename, label = _gen_shield_sample(rng)
        findings = scan_text(snippet, filename=filename)
        if not findings:
            continue
        finding = findings[0]
        X.append(extract_shield_features(snippet, finding))
        y.append(label)
        records.append({"snippet": snippet, "filename": filename, "finding": finding})
    return X, y, records


def bench_shield_fp_filter(
    *,
    seed: int = 20261220,
    n_train: int = 640,
    n_test: int = 400,
    hidden_dim: int = 20,
    epochs: int = 90,
) -> dict[str, Any]:
    """Held-out shield FP filter: MLP vs shield-rule-alone baseline.

    Baseline predicts every shield finding is a true positive (keep all),
    so its recall is 1.0 and its precision is the true-positive rate.
    """
    X_train, y_train, _ = generate_shield_dataset(n_train, seed=seed)
    X_test, y_test, _ = generate_shield_dataset(n_test, seed=seed + 100003)
    baseline_pred = [1] * len(y_test)
    baseline, neural, model = _train_and_evaluate(
        X_train, y_train, X_test, y_test, baseline_pred,
        seed=seed, hidden_dim=hidden_dim, epochs=epochs,
    )
    return {
        "task": "shield_false_positive_filter",
        "dataset": "synthetic vulnerable vs sanitized snippets, findings from real shield.scan_text",
        "seed": seed,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "test_positives": sum(y_test),
        "test_prevalence": sum(y_test) / len(y_test) if y_test else 0.0,
        "feature_names": list(SHIELD_FEATURES),
        "model": {"type": "mlp_tanh_adam", "hidden_dim": hidden_dim, "epochs": epochs,
                  "train_loss_first": model.loss_history[0],
                  "train_loss_last": model.loss_history[-1]},
        "baseline_rule": "shield rule alone: keep every finding (predict true positive)",
        "baseline": baseline,
        "neural": neural,
        "delta_f1": neural["f1"] - baseline["f1"],
        "verdict": _verdict(neural["f1"], baseline["f1"]),
    }


def run_all_benches(**kwargs: Any) -> dict[str, Any]:
    """Both benches with shared seed/size kwargs."""
    return {
        "fastlane": bench_fastlane_hotspots(**kwargs),
        "shield": bench_shield_fp_filter(**kwargs),
    }
