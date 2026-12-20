"""Tests for neural_vision: MLP denoising vs box blur, morph fit vs ridge.

Reduced benchmark sizes keep this file fast; the module defaults are larger.
All data is deterministic given the seed, so metric assertions are stable.
"""

from __future__ import annotations

import math
import unittest

from software_factory.neural_vision import (
    MLP,
    box_blur_center,
    denoise_benchmark,
    generate_denoise_dataset,
    generate_morph_dataset,
    make_morph_basis,
    morph_benchmark,
    psnr_from_rmse,
    ridge_fit,
    ridge_predict,
    train_mlp,
)


class TestMLP(unittest.TestCase):
    def test_parameter_count_and_predict_shape(self) -> None:
        model = MLP((25, 24, 1), seed=7)
        self.assertEqual(model.parameter_count, 25 * 24 + 24 + 24 * 1 + 1)
        out = model.predict([[0.0] * 25, [0.1] * 25])
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 1)
        self.assertEqual(len(model.predict_one([0.0] * 25)), 1)

    def test_deterministic_init(self) -> None:
        a = MLP((6, 8, 3), seed=42)
        b = MLP((6, 8, 3), seed=42)
        c = MLP((6, 8, 3), seed=43)
        self.assertEqual(a.weights, b.weights)
        self.assertNotEqual(a.weights, c.weights)

    def test_invalid_construction(self) -> None:
        with self.assertRaises(ValueError):
            MLP((5,), seed=0)
        with self.assertRaises(ValueError):
            MLP((5, 0, 2), seed=0)
        with self.assertRaises(ValueError):
            MLP((5, 4, 2), seed=0, activation="sigmoid")
        with self.assertRaises(ValueError):
            MLP((5, 4, 2), seed=0, output_activation="softmax")

    def test_snapshot_restore(self) -> None:
        model = MLP((4, 6, 2), seed=3)
        snap = model.snapshot()
        before = model.predict_one([0.2, -0.1, 0.0, 0.5])
        model.train_batch([[0.2, -0.1, 0.0, 0.5]], [[1.0, -1.0]], lr=0.01)
        self.assertNotEqual(model.predict_one([0.2, -0.1, 0.0, 0.5]), before)
        model.restore(snap)
        self.assertEqual(model.predict_one([0.2, -0.1, 0.0, 0.5]), before)

    def _gradient_check(self, model: MLP) -> None:
        x = [[0.3, -0.7, 0.1, 0.9], [-0.2, 0.4, -0.5, 0.0], [0.8, 0.8, -0.3, 0.2]]
        y = [[0.5, -0.5, 0.25], [-0.1, 0.9, 0.0], [0.3, 0.3, -0.7]]
        _, grad_w, grad_b = model.gradients(x, y)
        eps = 1e-6
        checked = 0
        for layer in range(len(model.weights)):
            for i, row in enumerate(model.weights[layer]):
                for j in range(len(row)):
                    orig = row[j]
                    row[j] = orig + eps
                    plus = model.loss_mse(x, y)
                    row[j] = orig - eps
                    minus = model.loss_mse(x, y)
                    row[j] = orig
                    numeric = (plus - minus) / (2.0 * eps)
                    self.assertAlmostEqual(grad_w[layer][i][j], numeric, delta=1e-5)
                    checked += 1
            for i in range(len(model.biases[layer])):
                orig = model.biases[layer][i]
                model.biases[layer][i] = orig + eps
                plus = model.loss_mse(x, y)
                model.biases[layer][i] = orig - eps
                minus = model.loss_mse(x, y)
                model.biases[layer][i] = orig
                numeric = (plus - minus) / (2.0 * eps)
                self.assertAlmostEqual(grad_b[layer][i], numeric, delta=1e-5)
                checked += 1
        self.assertGreater(checked, 40)

    def test_gradients_tanh_hidden(self) -> None:
        self._gradient_check(MLP((4, 5, 3), seed=11, activation="tanh"))

    def test_gradients_leaky_hidden_tanh_output(self) -> None:
        self._gradient_check(
            MLP(
                (4, 5, 3),
                seed=12,
                activation="leaky_relu",
                output_activation="tanh",
                output_scale=2.0,
            )
        )

    def test_train_mlp_reduces_validation_loss(self) -> None:
        # y = sin(x0) + 0.5*x1, deterministic grid data.
        xs, ys = [], []
        for i in range(256):
            x0 = -2.0 + 4.0 * (i % 32) / 31.0
            x1 = -1.0 + 2.0 * (i // 32) / 7.0
            xs.append([x0, x1])
            ys.append([math.sin(x0) + 0.5 * x1])
        model = MLP((2, 16, 1), seed=5)
        history = train_mlp(
            model, xs[:192], ys[:192], xs[192:], ys[192:],
            epochs=30, batch_size=32, lr=0.01, seed=5,
        )
        self.assertLess(history["best_val_mse"], 0.25 * history["initial_val_mse"])
        self.assertGreaterEqual(history["best_epoch"], 1)
        self.assertLess(history["last_epoch_train_mse"], history["first_epoch_train_mse"])


class TestDenoiseData(unittest.TestCase):
    def test_dataset_deterministic_and_shaped(self) -> None:
        x1, y1 = generate_denoise_dataset(64, seed=99)
        x2, y2 = generate_denoise_dataset(64, seed=99)
        x3, _ = generate_denoise_dataset(64, seed=100)
        self.assertEqual(x1, x2)
        self.assertEqual(y1, y2)
        self.assertNotEqual(x1, x3)
        self.assertTrue(all(len(row) == 25 for row in x1))
        self.assertTrue(all(0.0 <= row[0] <= 1.0 for row in y1))

    def test_zero_noise_patch_centre_is_target(self) -> None:
        x, y = generate_denoise_dataset(32, seed=1, noise_sigma=0.0)
        for patch, target in zip(x, y):
            self.assertAlmostEqual(patch[12], target[0])

    def test_box_blur_center(self) -> None:
        self.assertAlmostEqual(box_blur_center([0.4] * 25, 5, 3), 0.4)
        self.assertAlmostEqual(box_blur_center([0.4] * 25, 5, 5), 0.4)
        patch = [0.0] * 25
        patch[12] = 0.9
        self.assertAlmostEqual(box_blur_center(patch, 5, 3), 0.1)
        with self.assertRaises(ValueError):
            box_blur_center(patch, 5, 4)

    def test_psnr(self) -> None:
        self.assertAlmostEqual(psnr_from_rmse(0.1), 20.0)
        self.assertAlmostEqual(psnr_from_rmse(0.01), 40.0)
        self.assertEqual(psnr_from_rmse(0.0), 99.0)


class TestMorphDataAndRidge(unittest.TestCase):
    def test_basis_and_forward_model(self) -> None:
        template, basis = make_morph_basis(6, 12, seed=20261220)
        self.assertEqual(len(template), 36)
        self.assertEqual(len(basis), 36)
        self.assertTrue(all(len(row) == 6 for row in basis))
        # Basis is deterministic and non-trivial.
        template2, basis2 = make_morph_basis(6, 12, seed=20261220)
        self.assertEqual((template, basis), (template2, basis2))
        self.assertGreater(max(abs(v) for row in basis for v in row), 0.005)
        # With zero noise, measurements are exactly template + basis @ coeff.
        x, y = generate_morph_dataset(16, template, basis, seed=7, noise_sigma_m=0.0)
        for meas, coeff in zip(x, y):
            self.assertTrue(all(-3.0 <= c <= 3.0 for c in coeff))
            for i in range(36):
                expected = template[i] + sum(basis[i][k] * coeff[k] for k in range(6))
                self.assertAlmostEqual(meas[i], expected, places=12)

    def test_ridge_recovers_exact_linear_map(self) -> None:
        xs, ys = [], []
        for i in range(200):
            x0 = ((i * 37) % 101) / 50.0 - 1.0
            x1 = ((i * 53) % 97) / 48.0 - 1.0
            xs.append([x0, x1])
            ys.append([2.0 * x0 - 3.0 * x1 + 1.0])
        model = ridge_fit(xs, ys, gamma=1e-8)
        pred = ridge_predict(model, [[0.5, -0.25], [0.0, 0.0]])
        self.assertAlmostEqual(pred[0][0], 2.75, delta=1e-4)
        self.assertAlmostEqual(pred[1][0], 1.0, delta=1e-4)
        with self.assertRaises(ValueError):
            ridge_fit(xs, ys, gamma=-1.0)


class TestBenchmarks(unittest.TestCase):
    def test_denoise_benchmark_reduced(self) -> None:
        result = denoise_benchmark(
            train_n=1024, val_n=256, test_n=512, hidden_units=16, epochs=12
        )
        self.assertEqual(result["task"], "render_denoising")
        self.assertEqual(result["counts"], {"train": 1024, "validation": 256, "held_out": 512})
        held = result["held_out"]
        for key in ("noisy", "box_blur_3x3", "box_blur_5x5", "best_box_blur", "mlp"):
            self.assertIn(key, held)
            self.assertGreater(held[key]["rmse"], 0.0)
            self.assertAlmostEqual(
                held[key]["psnr_db"], psnr_from_rmse(held[key]["rmse"]), places=9
            )
        self.assertIn(result["validation"]["best_box_size"], (3, 5))
        # Deterministic seed: the MLP beats both the noisy input and the
        # validation-selected box blur on held-out patches at this size too.
        self.assertTrue(result["beats_noisy"])
        self.assertTrue(result["beats_box_blur"])
        self.assertEqual(result["verdict"], "mlp_beats_box_blur")
        self.assertLess(held["mlp"]["rmse"], held["best_box_blur"]["rmse"])
        self.assertGreater(result["psnr_gain_vs_best_box_db"], 0.0)

    def test_morph_benchmark_reduced(self) -> None:
        result = morph_benchmark(
            train_n=2048, val_n=256, test_n=512, hidden_units=20, epochs=14
        )
        self.assertEqual(result["task"], "human_morph_fitting")
        self.assertEqual(result["coeff_dim"], 6)
        self.assertEqual(len(result["coefficient_names"]), 6)
        self.assertEqual(result["measurement_dim"], 36)
        held = result["held_out"]
        self.assertEqual(len(held["mlp"]["per_coefficient_rmse"]), 6)
        self.assertEqual(len(held["ridge"]["per_coefficient_rmse"]), 6)
        # Both estimators must be far better than predicting zero; the MLP
        # must be in ridge's neighbourhood.  Whether it beats ridge is
        # reported, not asserted: ridge is Bayes-optimal for this
        # linear-Gaussian forward model (see module docstring).
        self.assertLess(held["ridge"]["coeff_rmse"], 0.5 * held["zero_prediction"]["coeff_rmse"])
        self.assertLess(held["mlp"]["coeff_rmse"], 0.5 * held["zero_prediction"]["coeff_rmse"])
        self.assertLess(result["mlp_to_ridge_rmse_ratio"], 1.15)
        self.assertEqual(
            result["beats_ridge"],
            held["mlp"]["coeff_rmse"] < held["ridge"]["coeff_rmse"],
        )
        self.assertEqual(
            result["verdict"],
            "mlp_beats_ridge" if result["beats_ridge"] else "mlp_does_not_beat_ridge",
        )
        self.assertIn(result["validation"]["best_ridge_gamma"],
                      [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0])

    def test_benchmarks_deterministic_tiny(self) -> None:
        kwargs = dict(train_n=256, val_n=128, test_n=128, hidden_units=8, epochs=3)
        d1 = denoise_benchmark(**kwargs)
        d2 = denoise_benchmark(**kwargs)
        d1.pop("elapsed_s")
        d2.pop("elapsed_s")
        self.assertEqual(d1, d2)
        m1 = morph_benchmark(**kwargs)
        m2 = morph_benchmark(**kwargs)
        m1.pop("elapsed_s")
        m2.pop("elapsed_s")
        self.assertEqual(m1, m2)


if __name__ == "__main__":
    unittest.main()
