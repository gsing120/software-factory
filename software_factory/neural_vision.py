"""Neural expansion: MLP render denoising and human morph fitting.

Pure Python 3.11+ standard library, deterministic, zero third-party deps.
Nothing here imports ``rattle_render`` / ``head_morph`` (those modules are
edited concurrently by other lanes); the interfaces below mirror their
concepts instead:

* Render denoising mirrors ``rattle_render.denoise_atrous`` (a guided
  a-trous bilateral denoiser for Monte-Carlo path-tracing variance) and
  ``rattle_render.compare_rgba_metrics`` (PSNR in dB, peak 1.0 here instead
  of 255).  The baseline required for this lane is a plain box blur, which
  is weaker than the guided a-trous filter -- beating box blur therefore
  does *not* claim a win over ``denoise_atrous``.
* Morph fitting mirrors ``head_morph.HeadMorphSliders`` identity sliders
  (sigma units, clamped to [-3, 3]; the first coefficients below reuse the
  first identity slider names), ``head_morph.LinearMorphModel``
  (template + basis @ coefficients) and
  ``head_morph.regularized_least_squares`` / ``project_on_basis`` (the
  ridge / Tikhonov least-squares baseline, reimplemented here so this
  module stays import-independent).

Methodology (both tasks): three disjoint deterministic splits.
Hyperparameters are fixed in the function signatures, the MLP checkpoint is
selected on the *validation* split (best validation MSE, epoch 0 included),
baseline variants (box size, ridge gamma) are also selected on validation,
and the held-out split is evaluated once at the end.  Nothing is tuned on
held-out data.  If the MLP does not beat the baseline on held-out data the
``verdict`` field says so plainly.

Note on the morph task: coefficients are drawn ~N(0, 1) (clamped at the
slider bound +/-3, which affects ~0.3% of draws) and landmarks are a linear
basis plus Gaussian noise.  For a linear-Gaussian model the Bayes-optimal
estimator is linear (ridge with the right gamma), so an MLP is not expected
to beat a validation-tuned ridge there; matching it closely is the honest
success criterion, and the verdict field reports whichever happens.

The MLP is implemented from scratch: tanh (default) or leaky-ReLU hidden
layers, linear (or scaled-tanh) output, full backpropagation, mini-batch Adam with decoupled
weight decay and a cosine learning-rate schedule.
"""

from __future__ import annotations

import math
import random
import time
from operator import mul
from collections.abc import Mapping
from typing import Any, Sequence

__all__ = [
    "MLP",
    "train_mlp",
    "psnr_from_rmse",
    "generate_denoise_dataset",
    "box_blur_center",
    "denoise_benchmark",
    "MORPH_COEFFICIENT_NAMES",
    "make_morph_basis",
    "generate_morph_dataset",
    "ridge_fit",
    "ridge_predict",
    "morph_benchmark",
    "neural_vision_benchmark",
]

Vector = list[float]
Matrix = list[list[float]]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b))


def _check_matrix(name: str, x: Sequence[Sequence[float]], width: int) -> None:
    for row in x:
        if len(row) != width:
            raise ValueError(f"{name} row width {len(row)} != expected {width}")
        if not all(math.isfinite(v) for v in row):
            raise ValueError(f"{name} contains non-finite values")


# ---------------------------------------------------------------------------
# MLP with backprop + Adam, from scratch
# ---------------------------------------------------------------------------


class MLP:
    """Small fully-connected regressor: tanh/leaky-ReLU hidden, linear/tanh out.

    ``sizes`` is ``(input_dim, hidden..., output_dim)`` with at least one
    hidden layer allowed to be omitted (a single linear layer).  Weights are
    stored as ``weights[layer][out][in]``.  Initialisation is He-style for
    hidden layers and smaller for the output layer, drawn from
    ``random.Random(seed)`` so construction is deterministic.
    """

    def __init__(
        self,
        sizes: Sequence[int],
        *,
        seed: int = 0,
        activation: str = "tanh",
        leaky_alpha: float = 0.1,
        output_activation: str = "linear",
        output_scale: float = 1.0,
    ) -> None:
        sizes = tuple(int(s) for s in sizes)
        if len(sizes) < 2 or any(s <= 0 for s in sizes):
            raise ValueError(f"sizes must be >=2 positive dims, got {sizes!r}")
        if activation not in ("tanh", "leaky_relu"):
            raise ValueError(f"activation must be 'tanh' or 'leaky_relu', got {activation!r}")
        if not 0.0 <= leaky_alpha < 1.0:
            raise ValueError(f"leaky_alpha must be in [0, 1), got {leaky_alpha!r}")
        if output_activation not in ("linear", "tanh"):
            raise ValueError(f"output_activation must be 'linear' or 'tanh', got {output_activation!r}")
        if output_scale <= 0.0 or not math.isfinite(output_scale):
            raise ValueError(f"output_scale must be positive finite, got {output_scale!r}")
        self.sizes = sizes
        self.activation = activation
        self.leaky_alpha = float(leaky_alpha)
        self.output_activation = output_activation
        self.output_scale = float(output_scale)
        rng = random.Random(int(seed) ^ 0x4E455552414C)  # "NEURAL"
        self.weights: list[Matrix] = []
        self.biases: list[Vector] = []
        last = len(sizes) - 2
        for layer in range(len(sizes) - 1):
            fan_in, fan_out = sizes[layer], sizes[layer + 1]
            if layer == last:
                scale = math.sqrt(1.0 / fan_in)
            elif activation == "tanh":  # Xavier/Glorot
                scale = math.sqrt(2.0 / (fan_in + fan_out))
            else:  # He, adjusted for leaky slope
                scale = math.sqrt(2.0 / ((1.0 + leaky_alpha**2) * fan_in))
            self.weights.append(
                [[rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)
        # Adam state, same shapes as parameters.
        self._adam_m_w: list[Matrix] = [[[0.0] * len(r) for r in w] for w in self.weights]
        self._adam_v_w: list[Matrix] = [[[0.0] * len(r) for r in w] for w in self.weights]
        self._adam_m_b: list[Vector] = [[0.0] * len(b) for b in self.biases]
        self._adam_v_b: list[Vector] = [[0.0] * len(b) for b in self.biases]
        self._adam_t = 0

    @property
    def input_dim(self) -> int:
        return self.sizes[0]

    @property
    def output_dim(self) -> int:
        return self.sizes[-1]

    @property
    def parameter_count(self) -> int:
        return sum(len(r) for w in self.weights for r in w) + sum(len(b) for b in self.biases)

    # -- forward -----------------------------------------------------------
    def _forward_batch(self, x_batch: Sequence[Sequence[float]]) -> list[list[Vector]]:
        """Return activations per layer, input layer first.

        Dot products are inlined as ``sum(map(mul, ...))`` (C-level loop);
        a helper call per dot measurably slows training in pure Python.
        """
        alpha = self.leaky_alpha
        tanh = math.tanh
        acts: list[list[Vector]] = [[list(x) for x in x_batch]]
        last = len(self.weights) - 1
        for layer, (w, b) in enumerate(zip(self.weights, self.biases)):
            prev = acts[-1]
            if layer == last:
                if self.output_activation == "tanh":
                    scale = self.output_scale
                    acts.append(
                        [
                            [scale * tanh(sum(map(mul, row, x)) + bias) for row, bias in zip(w, b)]
                            for x in prev
                        ]
                    )
                else:
                    acts.append(
                        [[sum(map(mul, row, x)) + bias for row, bias in zip(w, b)] for x in prev]
                    )
            elif self.activation == "tanh":
                acts.append(
                    [
                        [tanh(sum(map(mul, row, x)) + bias) for row, bias in zip(w, b)]
                        for x in prev
                    ]
                )
            else:
                acts.append(
                    [
                        [
                            (v if v >= 0.0 else alpha * v)
                            for row, bias in zip(w, b)
                            for v in (sum(map(mul, row, x)) + bias,)
                        ]
                        for x in prev
                    ]
                )
        return acts

    def predict(self, x_batch: Sequence[Sequence[float]]) -> list[Vector]:
        if not x_batch:
            return []
        _check_matrix("x_batch", x_batch, self.input_dim)
        return self._forward_batch(x_batch)[-1]

    def predict_one(self, x: Sequence[float]) -> Vector:
        return self.predict([x])[0]

    def loss_mse(self, x_batch: Sequence[Sequence[float]], y_batch: Sequence[Sequence[float]]) -> float:
        """Mean squared error over samples *and* output dimensions."""
        if len(x_batch) != len(y_batch) or not x_batch:
            raise ValueError("x_batch/y_batch must be non-empty and equal length")
        _check_matrix("y_batch", y_batch, self.output_dim)
        pred = self.predict(x_batch)
        total = 0.0
        for p_row, y_row in zip(pred, y_batch):
            for p, y in zip(p_row, y_row):
                d = p - y
                total += d * d
        return total / (len(x_batch) * self.output_dim)

    # -- backward ----------------------------------------------------------
    def gradients(
        self, x_batch: Sequence[Sequence[float]], y_batch: Sequence[Sequence[float]]
    ) -> tuple[float, list[Matrix], list[Vector]]:
        """Return (MSE loss, dLoss/dWeights, dLoss/dBiases) for one batch."""
        if len(x_batch) != len(y_batch) or not x_batch:
            raise ValueError("x_batch/y_batch must be non-empty and equal length")
        _check_matrix("x_batch", x_batch, self.input_dim)
        _check_matrix("y_batch", y_batch, self.output_dim)
        return self._gradients_unchecked(x_batch, y_batch)

    def _gradients_unchecked(
        self, x_batch: Sequence[Sequence[float]], y_batch: Sequence[Sequence[float]]
    ) -> tuple[float, list[Matrix], list[Vector]]:
        # Hot path: caller (train_mlp / train_batch) has validated shapes.
        # Full finite checks per mini-batch would dominate training time.
        acts = self._forward_batch(x_batch)
        pred = acts[-1]
        n = len(x_batch)
        out_dim = self.output_dim
        norm = 2.0 / (n * out_dim)
        loss = 0.0
        if self.output_activation == "tanh":
            scale = self.output_scale
            delta: list[Vector] = []
            for p_row, y_row in zip(pred, y_batch):
                d_row = []
                for p, y in zip(p_row, y_row):
                    diff = p - y
                    loss += diff * diff
                    # d/dp [scale*tanh(z)] = scale * (1 - (p/scale)^2)
                    d_row.append(norm * diff * scale * (1.0 - (p / scale) ** 2))
                delta.append(d_row)
        else:
            delta = []
            for p_row, y_row in zip(pred, y_batch):
                d_row = []
                for p, y in zip(p_row, y_row):
                    diff = p - y
                    loss += diff * diff
                    d_row.append(norm * diff)
                delta.append(d_row)
        loss /= n * out_dim

        grad_w: list[Matrix] = [[] for _ in self.weights]
        grad_b: list[Vector] = [[] for _ in self.biases]
        alpha = self.leaky_alpha
        for layer in range(len(self.weights) - 1, -1, -1):
            prev = acts[layer]
            delta_cols = list(zip(*delta))
            prev_cols = list(zip(*prev))
            grad_w[layer] = [[sum(map(mul, dc, pc)) for pc in prev_cols] for dc in delta_cols]
            grad_b[layer] = [sum(dc) for dc in delta_cols]
            if layer == 0:
                break
            # delta_prev[b][i] = sum_j delta[b][j] * W[layer][j][i],
            # accumulated over j (cheaper than B*in short dot products).
            in_dim = self.sizes[layer]
            acc: list[Vector] = [[0.0] * in_dim for _ in range(n)]
            for j, w_row in enumerate(self.weights[layer]):
                for b_idx in range(n):
                    d = delta[b_idx][j]
                    if d != 0.0:
                        acc[b_idx] = [r + d * w for r, w in zip(acc[b_idx], w_row)]
            if self.activation == "tanh":
                delta = [
                    [r * (1.0 - a * a) for r, a in zip(acc_row, prev_row)]
                    for acc_row, prev_row in zip(acc, prev)
                ]
            else:
                delta = [
                    [r if a >= 0.0 else alpha * r for r, a in zip(acc_row, prev_row)]
                    for acc_row, prev_row in zip(acc, prev)
                ]
        return loss, grad_w, grad_b

    def train_batch(
        self,
        x_batch: Sequence[Sequence[float]],
        y_batch: Sequence[Sequence[float]],
        *,
        lr: float,
        weight_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> float:
        """One Adam step on a mini-batch; returns pre-update MSE loss.

        Weight decay is decoupled (AdamW-style): ``w *= 1 - lr*weight_decay``
        for weight matrices only, not biases.
        """
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive finite, got {lr!r}")
        if len(x_batch) != len(y_batch) or not x_batch:
            raise ValueError("x_batch/y_batch must be non-empty and equal length")
        if len(x_batch[0]) != self.input_dim or len(y_batch[0]) != self.output_dim:
            raise ValueError("batch row width does not match MLP input/output dim")
        loss, grad_w, grad_b = self._gradients_unchecked(x_batch, y_batch)
        self._adam_t += 1
        t = self._adam_t
        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        decay = 1.0 - lr * weight_decay
        sqrt = math.sqrt
        for layer in range(len(self.weights)):
            new_w: Matrix = []
            new_m: Matrix = []
            new_v: Matrix = []
            for w_row, g_row, m_row, v_row in zip(
                self.weights[layer], grad_w[layer], self._adam_m_w[layer], self._adam_v_w[layer]
            ):
                m_new = [beta1 * m + (1.0 - beta1) * g for m, g in zip(m_row, g_row)]
                v_new = [beta2 * v + (1.0 - beta2) * g * g for v, g in zip(v_row, g_row)]
                new_w.append(
                    [
                        w * decay - lr * (m / bc1) / (sqrt(v / bc2) + eps)
                        for w, m, v in zip(w_row, m_new, v_new)
                    ]
                )
                new_m.append(m_new)
                new_v.append(v_new)
            self.weights[layer] = new_w
            self._adam_m_w[layer] = new_m
            self._adam_v_w[layer] = new_v

            m_new_b = [
                beta1 * m + (1.0 - beta1) * g
                for m, g in zip(self._adam_m_b[layer], grad_b[layer])
            ]
            v_new_b = [
                beta2 * v + (1.0 - beta2) * g * g
                for v, g in zip(self._adam_v_b[layer], grad_b[layer])
            ]
            self.biases[layer] = [
                b - lr * (m / bc1) / (sqrt(v / bc2) + eps)
                for b, m, v in zip(self.biases[layer], m_new_b, v_new_b)
            ]
            self._adam_m_b[layer] = m_new_b
            self._adam_v_b[layer] = v_new_b
        return loss

    # -- checkpointing -----------------------------------------------------
    def snapshot(self) -> tuple[list[Matrix], list[Vector]]:
        return (
            [[list(row) for row in w] for w in self.weights],
            [list(b) for b in self.biases],
        )

    def restore(self, snap: tuple[list[Matrix], list[Vector]]) -> None:
        weights, biases = snap
        if len(weights) != len(self.weights) or len(biases) != len(self.biases):
            raise ValueError("snapshot shape does not match this MLP")
        self.weights = [[list(row) for row in w] for w in weights]
        self.biases = [list(b) for b in biases]


def train_mlp(
    model: MLP,
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[Sequence[float]],
    x_val: Sequence[Sequence[float]],
    y_val: Sequence[Sequence[float]],
    *,
    epochs: int = 24,
    batch_size: int = 32,
    lr: float = 0.005,
    weight_decay: float = 0.002,
    seed: int = 0,
) -> dict[str, Any]:
    """Mini-batch Adam training with cosine LR decay and val checkpointing.

    The weights restored at the end are those with the lowest validation
    MSE seen (epoch 0, i.e. before any update, is a candidate).  Shuffling
    is deterministic given ``seed``.  Returns a history dict.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")
    if not x_train or len(x_train) != len(y_train):
        raise ValueError("training split must be non-empty and matched")
    if not x_val or len(x_val) != len(y_val):
        raise ValueError("validation split must be non-empty and matched")
    # Validate once here; per-batch checks are shape-only (see train_batch).
    _check_matrix("x_train", x_train, model.input_dim)
    _check_matrix("y_train", y_train, model.output_dim)
    _check_matrix("x_val", x_val, model.input_dim)
    _check_matrix("y_val", y_val, model.output_dim)
    rng = random.Random(int(seed) ^ 0x53485546464C45)  # "SHUFFLE"
    n = len(x_train)
    indices = list(range(n))
    initial_val = model.loss_mse(x_val, y_val)
    best_val = initial_val
    best_epoch = 0
    best_snap = model.snapshot()
    first_train_loss: float | None = None
    last_train_loss = math.nan
    for epoch in range(1, epochs + 1):
        # Cosine decay from lr to 10% of lr over the run.
        frac = (epoch - 1) / max(epochs - 1, 1)
        lr_epoch = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        rng.shuffle(indices)
        epoch_loss = 0.0
        seen = 0
        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = [x_train[i] for i in batch_idx]
            yb = [y_train[i] for i in batch_idx]
            epoch_loss += model.train_batch(xb, yb, lr=lr_epoch, weight_decay=weight_decay) * len(batch_idx)
            seen += len(batch_idx)
        last_train_loss = epoch_loss / seen
        if first_train_loss is None:
            first_train_loss = last_train_loss
        val = model.loss_mse(x_val, y_val)
        if val < best_val:
            best_val = val
            best_epoch = epoch
            best_snap = model.snapshot()
    model.restore(best_snap)
    return {
        "epochs_run": epochs,
        "batch_size": batch_size,
        "initial_val_mse": initial_val,
        "best_val_mse": best_val,
        "best_epoch": best_epoch,
        "first_epoch_train_mse": first_train_loss,
        "last_epoch_train_mse": last_train_loss,
    }


def psnr_from_rmse(rmse: float, peak: float = 1.0) -> float:
    if rmse <= 0.0:
        return 99.0
    return 20.0 * math.log10(peak / rmse)


def _rmse_of_pairs(pred: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> float:
    total = 0.0
    count = 0
    for p_row, y_row in zip(pred, target):
        for p, y in zip(p_row, y_row):
            d = p - y
            total += d * d
            count += 1
    return math.sqrt(total / max(count, 1))


# ---------------------------------------------------------------------------
# 1. Render denoising: MLP patch denoiser vs box blur
# ---------------------------------------------------------------------------


def generate_denoise_dataset(
    n: int,
    *,
    seed: int,
    patch_size: int = 5,
    noise_sigma: float = 0.08,
) -> tuple[list[Vector], list[Vector]]:
    """Deterministic noisy/clean patch pairs.

    Clean patches are a fixed mixture of parametric families that mimic
    render content at patch scale: smooth plane gradients (25%), sharp
    straight step edges over a gradient (40%), sinusoids (20%) and Gaussian
    blobs over a gradient (15%), clipped to [0, 1].  Gaussian noise with
    ``noise_sigma`` is added (noisy values are *not* clipped, as in a linear
    HDR render buffer).  Returns ``(noisy_patches_flat, [[clean_center]])``.
    """
    if n < 1 or patch_size < 3 or patch_size % 2 == 0:
        raise ValueError("n >= 1 and patch_size must be odd and >= 3")
    if noise_sigma < 0.0:
        raise ValueError("noise_sigma must be >= 0")
    rng = random.Random(int(seed) ^ 0x44454E4F495345)  # "DENOISE"
    half = patch_size // 2
    coords = [(dx, dy) for dy in range(-half, half + 1) for dx in range(-half, half + 1)]
    x_out: list[Vector] = []
    y_out: list[Vector] = []
    for _ in range(n):
        base = rng.uniform(0.25, 0.75)
        gx = rng.gauss(0.0, 0.05)
        gy = rng.gauss(0.0, 0.05)
        kind = rng.random()
        clean: list[float] = []
        if kind < 0.25:  # plane gradient (+ slight quadratic)
            q = rng.gauss(0.0, 0.008)
            for dx, dy in coords:
                clean.append(base + gx * dx + gy * dy + q * (dx * dx - dy * dy))
        elif kind < 0.65:  # sharp step edge over a gradient
            theta = rng.uniform(0.0, math.pi)
            ct, st = math.cos(theta), math.sin(theta)
            offset = rng.uniform(-1.5, 1.5)
            amp = rng.uniform(0.18, 0.45) * (1.0 if rng.random() < 0.5 else -1.0)
            for dx, dy in coords:
                side = 0.5 if (ct * dx + st * dy) > offset else -0.5
                clean.append(base + gx * dx + gy * dy + amp * side)
        elif kind < 0.85:  # sinusoid
            theta = rng.uniform(0.0, 2.0 * math.pi)
            freq = rng.uniform(0.5, 1.4)
            kx, ky = freq * math.cos(theta), freq * math.sin(theta)
            amp = rng.uniform(0.12, 0.28)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            for dx, dy in coords:
                clean.append(
                    base + 0.5 * (gx * dx + gy * dy) + amp * math.sin(kx * dx + ky * dy + phase)
                )
        else:  # Gaussian blob over a gradient
            cx = rng.uniform(-1.5, 1.5)
            cy = rng.uniform(-1.5, 1.5)
            sigma = rng.uniform(1.0, 2.2)
            amp = rng.uniform(0.15, 0.35) * (1.0 if rng.random() < 0.5 else -1.0)
            inv = 1.0 / (2.0 * sigma * sigma)
            for dx, dy in coords:
                r2 = (dx - cx) ** 2 + (dy - cy) ** 2
                clean.append(base + gx * dx + gy * dy + amp * math.exp(-r2 * inv))
        clean = [min(1.0, max(0.0, v)) for v in clean]
        center = clean[len(clean) // 2]
        noisy = [v + rng.gauss(0.0, noise_sigma) for v in clean]
        x_out.append(noisy)
        y_out.append([center])
    return x_out, y_out


def box_blur_center(patch: Sequence[float], patch_size: int, box_size: int) -> float:
    """Mean of the centred ``box_size`` x ``box_size`` window of a flat patch."""
    if box_size < 1 or box_size % 2 == 0 or box_size > patch_size:
        raise ValueError("box_size must be odd, >= 1 and <= patch_size")
    if len(patch) != patch_size * patch_size:
        raise ValueError("patch length does not match patch_size")
    half_p = patch_size // 2
    half_b = box_size // 2
    total = 0.0
    for dy in range(-half_b, half_b + 1):
        row = (half_p + dy) * patch_size + half_p
        for dx in range(-half_b, half_b + 1):
            total += patch[row + dx]
    return total / (box_size * box_size)


def denoise_benchmark(
    *,
    seed: int = 20261220,
    train_n: int = 2560,
    val_n: int = 512,
    test_n: int = 1024,
    patch_size: int = 5,
    noise_sigma: float = 0.08,
    hidden_units: int = 24,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.006,
    weight_decay: float = 0.002,
) -> dict[str, Any]:
    """Train an MLP patch denoiser; held-out PSNR/RMSE vs box blur and noisy.

    The MLP sees the whole noisy patch (centred by -0.5) and predicts the
    clean centre pixel (centred, clipped to [0, 1] after un-centring).
    Box sizes 3 and ``patch_size`` are compared on validation; the
    validation-best box is the baseline for the verdict, and both are
    reported on held-out data so the baseline cannot be cherry-picked weak.
    """
    t0 = time.perf_counter()
    x_train, y_train = generate_denoise_dataset(
        train_n, seed=seed ^ 0xA1, patch_size=patch_size, noise_sigma=noise_sigma
    )
    x_val, y_val = generate_denoise_dataset(
        val_n, seed=seed ^ 0xB2, patch_size=patch_size, noise_sigma=noise_sigma
    )
    x_test, y_test = generate_denoise_dataset(
        test_n, seed=seed ^ 0xC3, patch_size=patch_size, noise_sigma=noise_sigma
    )

    def centre_x(xs: list[Vector]) -> list[Vector]:
        return [[v - 0.5 for v in row] for row in xs]

    def centre_y(ys: list[Vector]) -> list[Vector]:
        return [[row[0] - 0.5] for row in ys]

    model = MLP((patch_size * patch_size, hidden_units, 1), seed=seed)
    history = train_mlp(
        model,
        centre_x(x_train),
        centre_y(y_train),
        centre_x(x_val),
        centre_y(y_val),
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
    )

    def mlp_predict(xs: list[Vector]) -> list[Vector]:
        return [[min(1.0, max(0.0, row[0] + 0.5))] for row in model.predict(centre_x(xs))]

    box_sizes = sorted({3, patch_size})
    val_box_rmse = {
        bs: _rmse_of_pairs([[box_blur_center(p, patch_size, bs)] for p in x_val], y_val)
        for bs in box_sizes
    }
    best_box = min(box_sizes, key=lambda bs: val_box_rmse[bs])

    centre_idx = (patch_size * patch_size) // 2
    held: dict[str, Any] = {}
    held["noisy"] = _rmse_of_pairs([[p[centre_idx]] for p in x_test], y_test)
    for bs in box_sizes:
        held[f"box_blur_{bs}x{bs}"] = _rmse_of_pairs(
            [[box_blur_center(p, patch_size, bs)] for p in x_test], y_test
        )
    held["mlp"] = _rmse_of_pairs(mlp_predict(x_test), y_test)
    best_box_rmse = held[f"box_blur_{best_box}x{best_box}"]

    def block(rmse: float) -> dict[str, float]:
        return {"rmse": rmse, "psnr_db": psnr_from_rmse(rmse)}

    beats_box = held["mlp"] < best_box_rmse
    return {
        "task": "render_denoising",
        "seed": seed,
        "patch_size": patch_size,
        "noise_sigma": noise_sigma,
        "counts": {"train": train_n, "validation": val_n, "held_out": test_n},
        "hidden_units": hidden_units,
        "architecture": f"mlp_{patch_size * patch_size}-{hidden_units}-1_tanh",
        "parameter_count": model.parameter_count,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation": {
            "box_blur_rmse": {f"{bs}x{bs}": val_box_rmse[bs] for bs in box_sizes},
            "best_box_size": best_box,
            "mlp_best_rmse": math.sqrt(history["best_val_mse"]),
        },
        "held_out": {
            "noisy": block(held["noisy"]),
            **{f"box_blur_{bs}x{bs}": block(held[f"box_blur_{bs}x{bs}"]) for bs in box_sizes},
            "best_box_blur": {"box_size": best_box, **block(best_box_rmse)},
            "mlp": block(held["mlp"]),
        },
        "rmse_reduction_vs_noisy_pct": 100.0 * (1.0 - held["mlp"] / held["noisy"]),
        "rmse_reduction_vs_best_box_pct": 100.0 * (1.0 - held["mlp"] / best_box_rmse),
        "psnr_gain_vs_best_box_db": psnr_from_rmse(held["mlp"]) - psnr_from_rmse(best_box_rmse),
        "beats_noisy": held["mlp"] < held["noisy"],
        "beats_box_blur": beats_box,
        "verdict": "mlp_beats_box_blur" if beats_box else "mlp_does_not_beat_box_blur",
        "training": history,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 2. Human morph fitting: MLP coefficient regression vs ridge
# ---------------------------------------------------------------------------

# First identity slider names from head_morph.IDENTITY_SLIDER_SPECS
# (craniofacial & jaw group); coefficients are in slider sigma units.
MORPH_COEFFICIENT_NAMES: tuple[str, ...] = (
    "head_scale",
    "jaw_width",
    "jaw_angle",
    "chin_length",
    "chin_protrusion",
    "cheekbone_width",
    "cheekbone_height",
    "cheek_fullness",
)

# 12 template landmarks in metres, head-local: x right, y down, z forward.
_MORPH_TEMPLATE_12: tuple[tuple[float, float, float], ...] = (
    (-0.035, -0.045, 0.010),  # brow left
    (0.035, -0.045, 0.010),  # brow right
    (-0.032, -0.030, 0.018),  # eye left
    (0.032, -0.030, 0.018),  # eye right
    (0.000, -0.010, 0.030),  # nose bridge
    (0.000, 0.015, 0.045),  # nose tip
    (-0.055, 0.005, 0.005),  # cheek left
    (0.055, 0.005, 0.005),  # cheek right
    (-0.025, 0.045, 0.025),  # mouth left
    (0.025, 0.045, 0.025),  # mouth right
    (-0.040, 0.075, 0.000),  # jaw left
    (0.040, 0.075, 0.000),  # jaw right
)


def make_morph_basis(
    coeff_dim: int = 6,
    landmark_count: int = 12,
    *,
    seed: int = 20261220,
) -> tuple[Vector, Matrix]:
    """Return ``(template_flat, basis)`` for the synthetic morph model.

    ``basis`` has shape ``(landmark_count*3, coeff_dim)``: each coefficient
    displaces landmarks by a smooth Gaussian-RBF deformation field (peak
    ~1 cm per sigma, width 4.5-7 cm, centred on a template landmark) plus a
    25% global component, mirroring a ``LinearMorphModel`` identity basis.
    Landmarks beyond the 12 named template points (if requested) are placed
    on a deterministic ellipsoid spiral.
    """
    if not 1 <= coeff_dim <= len(MORPH_COEFFICIENT_NAMES):
        raise ValueError(f"coeff_dim must be in [1, {len(MORPH_COEFFICIENT_NAMES)}]")
    if landmark_count < 4:
        raise ValueError("landmark_count must be >= 4")
    rng = random.Random(int(seed) ^ 0x4D4F525048)  # "MORPH"
    template_pts: list[tuple[float, float, float]] = list(_MORPH_TEMPLATE_12[:landmark_count])
    idx = len(template_pts)
    while len(template_pts) < landmark_count:
        # Deterministic golden-angle spiral on a head-like ellipsoid.
        t = (idx + 0.5) / landmark_count
        phi = math.acos(1.0 - 2.0 * t)
        theta = idx * 2.399963229728653
        template_pts.append(
            (
                0.075 * math.sin(phi) * math.cos(theta),
                0.095 * math.cos(phi),
                0.085 * math.sin(phi) * math.sin(theta),
            )
        )
        idx += 1
    template: Vector = [v for pt in template_pts for v in pt]
    basis: Matrix = [[0.0] * coeff_dim for _ in range(landmark_count * 3)]
    for k in range(coeff_dim):
        centre = template_pts[rng.randrange(landmark_count)]
        direction = [rng.gauss(0.0, 1.0) for _ in range(3)]
        norm = math.sqrt(sum(d * d for d in direction)) or 1.0
        direction = [d / norm for d in direction]
        global_dir = [rng.gauss(0.0, 1.0) for _ in range(3)]
        gnorm = math.sqrt(sum(d * d for d in global_dir)) or 1.0
        global_dir = [d / gnorm for d in global_dir]
        peak = rng.uniform(0.010, 0.014)
        width = rng.uniform(0.045, 0.070)
        inv = 1.0 / (2.0 * width * width)
        for li, pt in enumerate(template_pts):
            r2 = sum((pt[a] - centre[a]) ** 2 for a in range(3))
            falloff = math.exp(-r2 * inv)
            for a in range(3):
                basis[li * 3 + a][k] = peak * (falloff * direction[a] + 0.25 * global_dir[a])
    return template, basis


def generate_morph_dataset(
    n: int,
    template: Sequence[float],
    basis: Matrix,
    *,
    seed: int,
    noise_sigma_m: float = 0.002,
) -> tuple[list[Vector], list[Vector]]:
    """Random coefficients -> noisy landmark measurements.

    Coefficients ~N(0, 1) clamped to the slider bound [-3, 3];
    measurements are ``template + basis @ coeff + N(0, noise_sigma_m)``
    per coordinate (metres).  Returns ``(landmarks_flat, coefficients)``.
    """
    if n < 1 or noise_sigma_m < 0.0:
        raise ValueError("n >= 1 and noise_sigma_m >= 0 required")
    if not basis or len(template) != len(basis):
        raise ValueError("template length must match basis row count")
    coeff_dim = len(basis[0])
    rng = random.Random(int(seed) ^ 0x464954)  # "FIT"
    x_out: list[Vector] = []
    y_out: list[Vector] = []
    for _ in range(n):
        coeff = [min(3.0, max(-3.0, rng.gauss(0.0, 1.0))) for _ in range(coeff_dim)]
        meas = [
            template[i] + _dot(basis[i], coeff) + rng.gauss(0.0, noise_sigma_m)
            for i in range(len(template))
        ]
        x_out.append(meas)
        y_out.append(coeff)
    return x_out, y_out


def _solve_linear_system(matrix: Matrix, rhs: Matrix) -> Matrix:
    """Solve ``matrix @ X = rhs`` by Gaussian elimination, partial pivoting."""
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix) or len(rhs) != n:
        raise ValueError("matrix must be square and rhs must match")
    k_cols = len(rhs[0])
    a = [list(row) for row in matrix]
    b = [list(row) for row in rhs]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-15:
            raise ValueError(f"singular system at column {col}")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            b[col], b[pivot] = b[pivot], b[col]
        inv_pivot = 1.0 / a[col][col]
        for j in range(col, n):
            a[col][j] *= inv_pivot
        for c in range(k_cols):
            b[col][c] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            for c in range(k_cols):
                b[r][c] -= factor * b[col][c]
    return b


def ridge_fit(
    x_train: Sequence[Sequence[float]],
    y_train: Sequence[Sequence[float]],
    gamma: float,
) -> dict[str, Any]:
    """Closed-form ridge regression with train-mean centring.

    Minimises ``||Y - X W||^2 + gamma * ||W||^2`` on centred data, mirroring
    ``head_morph.regularized_least_squares`` (Tikhonov).  Returns a model
    dict for :func:`ridge_predict`.
    """
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}")
    if not x_train or len(x_train) != len(y_train):
        raise ValueError("training split must be non-empty and matched")
    in_dim = len(x_train[0])
    out_dim = len(y_train[0])
    _check_matrix("x_train", x_train, in_dim)
    _check_matrix("y_train", y_train, out_dim)
    n = len(x_train)
    x_mean = [sum(row[i] for row in x_train) / n for i in range(in_dim)]
    y_mean = [sum(row[j] for row in y_train) / n for j in range(out_dim)]
    gram: Matrix = [[0.0] * in_dim for _ in range(in_dim)]
    rhs: Matrix = [[0.0] * out_dim for _ in range(in_dim)]
    for x_row, y_row in zip(x_train, y_train):
        xc = [x_row[i] - x_mean[i] for i in range(in_dim)]
        yc = [y_row[j] - y_mean[j] for j in range(out_dim)]
        for i in range(in_dim):
            if xc[i] == 0.0:
                continue
            g_row = gram[i]
            xi = xc[i]
            for j in range(i, in_dim):
                g_row[j] += xi * xc[j]
            r_row = rhs[i]
            for c in range(out_dim):
                r_row[c] += xi * yc[c]
    for i in range(in_dim):
        gram[i][i] += gamma
        for j in range(i + 1, in_dim):
            gram[j][i] = gram[i][j]
    weights = _solve_linear_system(gram, rhs)  # [in][out]
    return {"weights": weights, "x_mean": x_mean, "y_mean": y_mean, "gamma": gamma}


def ridge_predict(model: Mapping[str, Any], x_batch: Sequence[Sequence[float]]) -> list[Vector]:
    weights: Matrix = model["weights"]  # type: ignore[assignment]
    x_mean: Vector = model["x_mean"]  # type: ignore[assignment]
    y_mean: Vector = model["y_mean"]  # type: ignore[assignment]
    out_dim = len(y_mean)
    # Transpose once: cols[out] is a weight vector over inputs.
    cols = list(zip(*weights)) if weights else [()] * out_dim
    result: list[Vector] = []
    for x_row in x_batch:
        xc = [x_row[i] - x_mean[i] for i in range(len(x_mean))]
        result.append([y_mean[j] + _dot(cols[j], xc) for j in range(out_dim)])
    return result


def _standardise_fit(x_train: list[Vector]) -> tuple[Vector, Vector]:
    n = len(x_train)
    dim = len(x_train[0])
    mean = [sum(row[i] for row in x_train) / n for i in range(dim)]
    std: Vector = []
    for i in range(dim):
        var = sum((row[i] - mean[i]) ** 2 for row in x_train) / n
        std.append(math.sqrt(var) if var > 1e-18 else 1.0)
    return mean, std


def _standardise_apply(xs: list[Vector], mean: Vector, std: Vector) -> list[Vector]:
    return [[(row[i] - mean[i]) / std[i] for i in range(len(mean))] for row in xs]


def morph_benchmark(
    *,
    seed: int = 20261220,
    train_n: int = 3072,
    val_n: int = 512,
    test_n: int = 1024,
    coeff_dim: int = 6,
    landmark_count: int = 12,
    noise_sigma_m: float = 0.002,
    hidden_units: int = 24,
    epochs: int = 16,
    batch_size: int = 32,
    lr: float = 0.006,
    weight_decay: float = 0.01,
) -> dict[str, Any]:
    """Train an MLP morph fitter; held-out coefficient RMSE vs ridge.

    Both models see identically standardised landmark inputs (train-split
    mean/std).  Ridge gamma is selected on validation from a log grid.
    See the module docstring: for this linear-Gaussian forward model ridge
    is Bayes-optimal, so ``mlp_does_not_beat_ridge`` is an expected,
    honest outcome; the RMSE ratio shows how close the MLP gets.
    """
    t0 = time.perf_counter()
    template, basis = make_morph_basis(coeff_dim, landmark_count, seed=seed)
    x_train, y_train = generate_morph_dataset(
        train_n, template, basis, seed=seed ^ 0xA1, noise_sigma_m=noise_sigma_m
    )
    x_val, y_val = generate_morph_dataset(
        val_n, template, basis, seed=seed ^ 0xB2, noise_sigma_m=noise_sigma_m
    )
    x_test, y_test = generate_morph_dataset(
        test_n, template, basis, seed=seed ^ 0xC3, noise_sigma_m=noise_sigma_m
    )
    mean, std = _standardise_fit(x_train)
    xs_train = _standardise_apply(x_train, mean, std)
    xs_val = _standardise_apply(x_val, mean, std)
    xs_test = _standardise_apply(x_test, mean, std)

    model = MLP((landmark_count * 3, hidden_units, coeff_dim), seed=seed)
    history = train_mlp(
        model,
        xs_train,
        y_train,
        xs_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
    )

    gamma_grid = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    val_ridge: dict[float, float] = {}
    ridge_models: dict[float, dict[str, Any]] = {}
    for gamma in gamma_grid:
        fitted = ridge_fit(xs_train, y_train, gamma)
        ridge_models[gamma] = fitted
        val_ridge[gamma] = _rmse_of_pairs(ridge_predict(fitted, xs_val), y_val)
    best_gamma = min(gamma_grid, key=lambda g: val_ridge[g])

    mlp_pred = model.predict(xs_test)
    ridge_pred = ridge_predict(ridge_models[best_gamma], xs_test)
    zero_pred = [[0.0] * coeff_dim for _ in y_test]
    mlp_rmse = _rmse_of_pairs(mlp_pred, y_test)
    ridge_rmse = _rmse_of_pairs(ridge_pred, y_test)
    zero_rmse = _rmse_of_pairs(zero_pred, y_test)

    def per_coeff(pred: list[Vector]) -> list[float]:
        return [
            math.sqrt(sum((pred[i][k] - y_test[i][k]) ** 2 for i in range(len(y_test))) / len(y_test))
            for k in range(coeff_dim)
        ]

    beats = mlp_rmse < ridge_rmse
    return {
        "task": "human_morph_fitting",
        "seed": seed,
        "coefficient_names": list(MORPH_COEFFICIENT_NAMES[:coeff_dim]),
        "coeff_dim": coeff_dim,
        "landmark_count": landmark_count,
        "measurement_dim": landmark_count * 3,
        "noise_sigma_m": noise_sigma_m,
        "counts": {"train": train_n, "validation": val_n, "held_out": test_n},
        "hidden_units": hidden_units,
        "architecture": f"mlp_{landmark_count * 3}-{hidden_units}-{coeff_dim}_tanh",
        "parameter_count": model.parameter_count,
        "epochs": epochs,
        "batch_size": batch_size,
        "validation": {
            "mlp_best_rmse": math.sqrt(history["best_val_mse"]),
            "ridge_rmse_by_gamma": {str(g): val_ridge[g] for g in gamma_grid},
            "best_ridge_gamma": best_gamma,
            "ridge_best_rmse": val_ridge[best_gamma],
        },
        "held_out": {
            "zero_prediction": {"coeff_rmse": zero_rmse},
            "ridge": {
                "coeff_rmse": ridge_rmse,
                "gamma": best_gamma,
                "per_coefficient_rmse": per_coeff(ridge_pred),
            },
            "mlp": {
                "coeff_rmse": mlp_rmse,
                "per_coefficient_rmse": per_coeff(mlp_pred),
            },
        },
        "rmse_reduction_vs_ridge_pct": 100.0 * (1.0 - mlp_rmse / ridge_rmse),
        "mlp_to_ridge_rmse_ratio": mlp_rmse / ridge_rmse,
        "beats_ridge": beats,
        "verdict": "mlp_beats_ridge" if beats else "mlp_does_not_beat_ridge",
        "training": history,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def neural_vision_benchmark(*, seed: int = 20261220) -> dict[str, Any]:
    """Run both benchmarks at their default sizes and combine verdicts."""
    denoise = denoise_benchmark(seed=seed)
    morph = morph_benchmark(seed=seed)
    return {
        "task": "neural_vision",
        "seed": seed,
        "denoise": denoise,
        "morph": morph,
        "verdict": f"denoise:{denoise['verdict']}; morph:{morph['verdict']}",
        "elapsed_s": round(denoise["elapsed_s"] + morph["elapsed_s"], 3),
    }
