"""Software tests only: synthetic images and toy models, not scientific results."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from emotion_pipeline.run_revision_evaluation import build_parser, resolve_args, execute
from emotion_pipeline.revision_evaluation.colour import (CONTROL_NAMES, image_quality, intervention,
                                                        lab_to_image, transfer)
from emotion_pipeline.revision_evaluation.core import (balanced_indices, classification_metrics,
                                                      critic_report, factorial_contrasts, image_mean_ci)
from emotion_pipeline.revision_evaluation.runtime import QualityModels, resolve_dataset
from emotion_pipeline.revision_evaluation.stages import method_specs
from emotion_pipeline.palette_transfer.palette_builder_global import GlobalPaletteBuilder


class StatisticsTests(unittest.TestCase):
    def test_perfect_classifier_and_class_mapping(self):
        logits = np.eye(3)[[2, 0, 1, 2]] * 100
        metrics, confusion, bins = classification_metrics([2, 0, 1, 2], logits)
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["macro_f1"], 1)
        self.assertAlmostEqual(metrics["brier"], 0)
        self.assertAlmostEqual(metrics["ece"], 0)
        self.assertEqual(confusion.tolist(), [[1, 0, 0], [0, 1, 0], [0, 0, 2]])
        self.assertEqual(sum(b["n"] for b in bins), 4)

    def test_uniform_calibration_brier_and_nll(self):
        values, _, _ = classification_metrics([0, 1], np.zeros((2, 2)))
        self.assertAlmostEqual(values["accuracy"], .5)
        self.assertAlmostEqual(values["brier"], .5)
        self.assertAlmostEqual(values["nll"], np.log(2))
        self.assertAlmostEqual(values["ece"], 0)

    def test_extreme_incorrect_logit_nll_is_not_clipped(self):
        values, _, _ = classification_metrics([1], np.array([[100., -100.]]))
        self.assertAlmostEqual(values["nll"], 200.)

    def test_repeated_targets_are_not_independent_bootstrap_units(self):
        first = [dict(image_index=0, score=1.), dict(image_index=1, score=3.)]
        repeated = first + [dict(image_index=0, score=1.) for _ in range(50)]
        a, b = (image_mean_ci(rows, "score", 100, 42) for rows in (first, repeated))
        self.assertEqual(a["mean"], 2)
        self.assertEqual(a["ci95"], b["ci95"])
        self.assertEqual(b["n_images"], 2)
        self.assertEqual(b["n_rows"], 52)

    def test_missing_numeric_outcomes_are_explicit(self):
        result = image_mean_ci([dict(image_index=0, score=None)], "score", 10, 1)
        self.assertEqual(result, dict(mean=None, ci95=None, n_images=0, n_rows=0))

    def test_factorial_main_effect_and_interaction(self):
        rows = []
        for extraction, weighting, assignment in product(("global", "regional"), ("frequency", "importance"), ("hard", "soft")):
            rows.append(dict(image_index=0, target="joy", factorial=True, extraction=extraction,
                             weighting=weighting, assignment=assignment, score=2 * (extraction == "regional")
                             + 3 * (weighting == "importance") + 5 * (assignment == "soft")))
        effects = factorial_contrasts(rows, "score", 20, 1)
        for name, expected in (("extraction", 2), ("weighting", 3), ("assignment", 5), ("extraction x weighting", 0)):
            self.assertEqual(effects[name]["mean"], expected)
        rows.pop()
        self.assertIsNone(factorial_contrasts(rows, "score", 20, 1)["extraction"]["mean"])

    def test_critic_bootstrap_reproducible_and_contains_class_metrics(self):
        report = critic_report(np.array([0, 0, 1, 1]), np.array([[3, 0], [1, 0], [0, 1], [2, 1]]), ["a", "b"], 20, 42)
        self.assertEqual(report["class_counts"], [2, 2])
        self.assertIn("ci95", report["metrics"]["class_1_f1"])
        json.dumps(report, allow_nan=False)

    def test_sampling_balanced_reproducible_without_replacement(self):
        labels = [0] * 12 + [1] * 9
        a = balanced_indices(labels, 3, 4, 2)
        self.assertEqual(a, balanced_indices(labels, 3, 4, 2))
        self.assertEqual(len(set(a)), 6)
        self.assertEqual(sum(np.array(labels)[a] == 0), 3)
        with self.assertRaises(ValueError):
            balanced_indices(labels, 10, 4, 2)


class ColourTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.rgb = rng.integers(20, 235, size=(28, 28, 3), dtype=np.uint8)
        self.lab = rgb2lab(self.rgb / 255.)
        self.mask = np.zeros((28, 28), dtype=bool)
        self.mask[8:14, 9:16] = True

    def test_conversion_matches_skimage_after_clipping(self):
        rgb, gamut = lab_to_image(self.lab)
        expected = np.rint(lab2rgb(self.lab) * 255).astype(np.uint8)
        self.assertLessEqual(np.abs(rgb.astype(int) - expected.astype(int)).max(), 1)
        self.assertEqual(gamut, 0)

    def test_gamut_is_measured_before_clipping(self):
        lab = np.full((8, 8, 3), [70., 180., -180.])
        rgb, gamut = lab_to_image(lab)
        self.assertEqual(gamut, 1)
        self.assertTrue(np.isfinite(rgb).all())

    def test_every_control_preserves_intended_l_and_unmasked_pixels(self):
        for name in CONTROL_NAMES:
            output = intervention(self.lab, self.mask, name)
            np.testing.assert_array_equal(output[..., 0], self.lab[..., 0], err_msg=name)
            np.testing.assert_array_equal(output[~self.mask], self.lab[~self.mask], err_msg=name)
            self.assertTrue(np.isfinite(output).all())

    def test_hue_rotation_preserves_chroma_and_scaling_has_expected_factor(self):
        original = np.linalg.norm(self.lab[self.mask, 1:3], axis=1)
        rotated = intervention(self.lab, self.mask, "hue_plus60")
        scaled = intervention(self.lab, self.mask, "saturation_0.5")
        np.testing.assert_allclose(np.linalg.norm(rotated[self.mask, 1:3], axis=1), original)
        np.testing.assert_allclose(np.linalg.norm(scaled[self.mask, 1:3], axis=1), .5 * original)

    def test_context_controls_reject_whole_image_mask(self):
        for name in ("boundary_chroma", "inpaint_chroma"):
            with self.assertRaises(ValueError):
                intervention(self.lab, np.ones_like(self.mask), name)

    def test_identity_quality(self):
        metrics = image_quality(self.rgb, self.rgb, 0.)
        self.assertAlmostEqual(metrics["ssim_rgb"], 1)
        self.assertAlmostEqual(metrics["ssim_l"], 1)
        self.assertEqual(metrics["mean_delta_e76"], 0)

    def test_weighted_hard_is_not_silently_unweighted_nearest(self):
        source = np.full((28, 28, 3), 128, dtype=np.uint8)
        centers = np.array([[50., 1., 0.], [50., 15., 0.]])
        segments = np.zeros((28, 28), dtype=int)
        weighted, _ = transfer(source, segments, centers, np.array([.001, .999]), "hard", strength=1)
        nearest, _ = transfer(source, segments, centers, np.array([.001, .999]), "nearest", strength=1)
        self.assertFalse(np.array_equal(weighted, nearest))

    def test_soft_top_one_equals_hard_and_zero_strength_identity(self):
        centers = np.array([[50., 10., 0.], [50., 0., 10.]])
        segments = np.zeros((28, 28), dtype=int)
        hard, _ = transfer(self.rgb, segments, centers, np.array([.5, .5]), "hard", topk=1)
        soft, _ = transfer(self.rgb, segments, centers, np.array([.5, .5]), "soft", topk=1)
        identity, _ = transfer(self.rgb, segments, centers, np.array([.5, .5]), "soft", strength=0)
        np.testing.assert_array_equal(hard, soft)
        np.testing.assert_array_equal(identity, self.rgb)

    def test_method_matrix_contains_all_eight_and_literal_nn_controls(self):
        specs = method_specs()
        self.assertEqual(sum(s["factorial"] for s in specs), 8)
        self.assertEqual(sum(s["assignment"] == "nearest" for s in specs), 2)


class LabelSelectionTests(unittest.TestCase):
    def test_reference_pass_does_not_decode_already_capped_class_rows(self):
        class Dataset:
            df = pd.DataFrame({"label_str": ["a"] * 100 + ["b"] * 100})
            decoded = []
            def __len__(self):
                return len(self.df)
            def __getitem__(self, index):
                self.decoded.append(index)
                return np.full((8, 8, 3), [100, 30, 80], dtype=np.uint8), torch.tensor(index >= 100), None
        dataset = Dataset()
        builder = GlobalPaletteBuilder(None, SimpleNamespace(), ["a", "b"])
        builder.prepare_aligned_frequency(dataset, lambda x: x, 2, 16, 1)
        self.assertEqual(dataset.decoded, [0, 100])


class ToyCritic(torch.nn.Module):
    def forward(self, tensor):
        red = (tensor[:, 0] - tensor[:, 2]).mean(dim=(1, 2))
        offsets = torch.arange(8, device=tensor.device) * .01
        return red[:, None] + offsets[None, :], torch.zeros((len(tensor), 2), device=tensor.device)


class RunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.names = ["amusement", "anger", "contentment", "disgust", "excitement", "fear", "sadness", "awe"]
        for split, count in (("train_60", 1), ("val_20", 1), ("test_20", 2)):
            rows = []
            for class_id, name in enumerate(self.names):
                for number in range(count):
                    relative = f"{name}/{split}_{number}.png"
                    path = self.root / relative
                    path.parent.mkdir(exist_ok=True)
                    rgb = np.full((40, 40, 3), [210, 30 + class_id, 20], dtype=np.uint8)
                    rgb[:, 18:] = [100, 60, 40]
                    Image.fromarray(rgb).save(path)
                    rows.append(dict(image_path=relative, emotion=name))
            with (self.root / f"emoset_{split}.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_path", "emotion"])
                writer.writeheader()
                writer.writerows(rows)
        checkpoint = self.root / "checkpoints" / "emoset_new" / "attention" / "best_model.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fixture-only-checkpoint-not-a-trained-model")
        self.overrides = {"emoset_new": dict(img_root=str(self.root), train_csv=str(self.root / "emoset_train_60.csv"),
                                            validation_csv=str(self.root / "emoset_val_20.csv"))}
        self.paths_json = self.root / "paths.json"
        self.paths_json.write_text(json.dumps(self.overrides))
        self.args = resolve_args(build_parser().parse_args([
            "--output-dir", str(self.root / "results"), "--paths-json", str(self.paths_json),
            "--checkpoint-root", str(self.root / "checkpoints"), "--datasets", "emoset_new",
            "--variants", "attention", "--quality", "basic", "--device", "cpu", "--image-size", "28",
            "--train-per-class", "1", "--eval-per-class", "1", "--critic-per-class", "2",
            "--bootstrap", "10", "--batch-size", "16", "--threads", "1", "--global-k", "2", "--palette-k", "2",
            "--kmeans-samples", "32", "--pixels-per-image", "32", "--pixels-per-class", "32", "--segments", "4", "--regions", "2"]))

    def tearDown(self):
        self.temp.cleanup()

    def run_pipeline(self):
        cfg = SimpleNamespace(image_size=self.args.image_size, device="cpu")
        with patch("emotion_pipeline.revision_evaluation.runtime.load_critic", return_value=(ToyCritic().eval(), cfg)) as loader:
            with contextlib.redirect_stdout(io.StringIO()):
                execute(self.args)
        return loader.call_count

    def test_entire_runner_outputs_and_no_inference_on_completed_resume(self):
        self.assertEqual(self.run_pipeline(), 2)
        root = self.args.output_dir / "emoset_new"
        for relative in ("critic_evaluation/attention/summary.json", "prototypes/audit.json",
                         "factorial_quality/summary.json", "counterfactuals/summary.json"):
            self.assertTrue((root / relative).is_file(), relative)
        with (root / "factorial_quality/records.csv").open() as handle:
            records = list(csv.DictReader(handle))
        self.assertEqual(len(records), 8 * 7 * 11)  # sources * alternative targets * (8 + 2 NN + identity)
        self.assertEqual(sum(row["factorial"] == "True" for row in records), 8 * 7 * 8)
        self.assertEqual(len(list((root / "factorial_quality/examples").glob("*_pair.png"))), 24)
        with (root / "counterfactuals/records.csv").open() as handle:
            cf_rows = list(csv.DictReader(handle))
        self.assertEqual(len(cf_rows), 8 * 2 * len(CONTROL_NAMES))
        self.assertEqual(self.run_pipeline(), 0)
        self.args.strength = .7
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            self.run_pipeline()

    def test_test_split_cannot_overlap_checkpoint_selection_split(self):
        settings = {"emoset_new": dict(self.overrides["emoset_new"],
                    eval_csv=str(self.root / "emoset_val_20.csv"), eval_role="held_out_test")}
        with self.assertRaisesRegex(ValueError, "checkpoint-selection"):
            resolve_dataset("emoset_new", settings, self.args)

    def test_no_silent_fallback_to_validation_if_true_test_is_missing(self):
        (self.root / "emoset_test_20.csv").rename(self.root / "test_elsewhere.csv")
        with self.assertRaises(FileNotFoundError):
            resolve_dataset("emoset_new", self.overrides, self.args)

    def test_missing_image_is_preflight_failure(self):
        (self.root / "amusement/test_20_0.png").rename(self.root / "moved.png")
        with self.assertRaisesRegex(FileNotFoundError, "required images missing"):
            resolve_dataset("emoset_new", self.overrides, self.args)

    def test_override_requires_explicit_split_role(self):
        self.overrides["emoset_new"]["eval_csv"] = str(self.root / "emoset_test_20.csv")
        with self.assertRaisesRegex(ValueError, "eval_role"):
            resolve_dataset("emoset_new", self.overrides, self.args)

    def test_critic_only_dataset_does_not_require_unused_training_images_or_transfer_sample(self):
        self.args.datasets = ["emotion6"]
        self.args.critic_datasets = ["emoset_new"]
        self.args.train_per_class = 100
        self.args.eval_per_class = 100
        (self.root / "amusement/train_60_0.png").rename(self.root / "unused_train_image.png")
        data = resolve_dataset("emoset_new", self.overrides, self.args)
        self.assertEqual(data["metadata"]["selected_training_indices"], [])
        self.assertEqual(data["metadata"]["selected_evaluation_indices"], [])
        self.assertEqual(len(data["metadata"]["critic_indices"]), 16)

    def test_preflight_never_loads_models(self):
        self.args.preflight_only = True
        self.assertEqual(self.run_pipeline(), 0)
        self.assertFalse((self.args.output_dir / "RUN_STATUS.json").exists())

    def test_duplicate_writer_is_rejected(self):
        import fcntl
        self.args.output_dir.mkdir()
        with (self.args.output_dir / ".runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                self.run_pipeline()

    def test_resume_protocol_detects_changed_selected_image(self):
        self.args.preflight_only = True
        self.run_pipeline()
        image = self.root / "amusement/test_20_0.png"
        Image.new("RGB", (41, 41), "red").save(image)
        with self.assertRaisesRegex(ValueError, "protocol differs"):
            self.run_pipeline()

    def test_failed_stage_resumes_from_saved_critic_batches(self):
        from emotion_pipeline.revision_evaluation.runtime import predict as actual_predict
        self.args.stages = ["critic"]
        self.args.batch_size = 8
        calls = []
        def interrupted(model, images, args):
            calls.append(len(images))
            if len(calls) == 2:
                raise RuntimeError("simulated interruption")
            return actual_predict(model, images, args)
        with patch("emotion_pipeline.revision_evaluation.stages.predict", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                self.run_pipeline()
        status = json.loads((self.args.output_dir / "RUN_STATUS.json").read_text())
        self.assertEqual(status["state"], "failed_resumable")
        with patch("emotion_pipeline.revision_evaluation.stages.predict", wraps=actual_predict) as prediction:
            self.run_pipeline()
        self.assertEqual(prediction.call_count, 1)  # first batch reused, not inferred again

    def test_missing_supportive_palette_is_counted_not_skipped(self):
        from emotion_pipeline.revision_evaluation.stages import transfer_stage
        data = resolve_dataset("emoset_new", self.overrides, self.args)
        palettes = {f"{region}_{weight}": {} for region, weight in product(("global", "regional"), ("frequency", "importance"))}
        with contextlib.redirect_stdout(io.StringIO()):
            report = transfer_stage(data, ToyCritic(), palettes, QualityModels(self.args), self.root / "missing_palettes", self.args)
        methods = {entry["group"]["method"]: entry["metrics"] for entry in report["overall"]}
        self.assertEqual(methods["regional_importance_soft"]["operational_failure"]["mean"], 1.)
        self.assertEqual(methods["regional_importance_soft"]["target_failure"]["mean"], 1.)
        self.assertIsNone(methods["regional_importance_soft"]["logit_gain"]["mean"])
        self.assertEqual(report["n_attempted_pairs_methods"], 8 * 7 * 11)


class QualityModelTests(unittest.TestCase):
    def test_full_quality_normalisation_batching_and_independent_features(self):
        import sys
        class FakeDino(torch.nn.Module):
            def forward(self, x):
                return x.mean(dim=(2, 3))
        class FakeLPIPS(torch.nn.Module):
            def forward(self, source, target):
                assert source.min() >= -1 and source.max() <= 1
                assert target.min() >= -1 and target.max() <= 1
                return (source - target).square().mean(dim=(1, 2, 3), keepdim=True)
        args = SimpleNamespace(quality="full", device="cpu", backbone="fake", batch_size=1)
        with patch.dict(sys.modules, {"lpips": SimpleNamespace(LPIPS=lambda net: FakeLPIPS())}):
            with patch("torch.hub.load", return_value=FakeDino()) as hub:
                models = QualityModels(args)
        source = np.full((28, 28, 3), [210, 40, 30], dtype=np.uint8)
        changed = source[:, :, ::-1].copy()
        results = models.measure(source, [source.copy(), changed])
        hub.assert_called_once_with("facebookresearch/dinov2", "fake")
        self.assertEqual(results[0]["lpips"], 0.)
        self.assertAlmostEqual(results[0]["dino_cosine"], 1., places=6)
        self.assertGreater(results[1]["lpips"], 0.)
        self.assertLess(results[1]["dino_cosine"], results[0]["dino_cosine"])


if __name__ == "__main__":
    unittest.main()
