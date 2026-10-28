"""Verify config-driven revision paths without loading images or a critic."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from emotion_pipeline import config
from emotion_pipeline.run_revision_prototypes import build_parser, resolve_config_paths


class RevisionConfigTests(unittest.TestCase):
    def parse(self, *overrides):
        return build_parser().parse_args([
            "--checkpoint", "critic.pt", "--output-dir", "pilot", *overrides,
        ])

    def test_default_dataset_and_training_paths_come_from_config(self):
        args = resolve_config_paths(self.parse())
        paths = config.get_paths_for(config.DATASET_NAME)
        self.assertEqual(args.dataset, config.DATASET_NAME)
        self.assertEqual(args.img_root, paths.img_root)
        self.assertEqual(args.train_csv, paths.train_csv)
        self.assertEqual(args.checkpoint, Path("critic.pt"))

    def test_configured_dataset_change_is_respected(self):
        with patch.object(config, "DATASET_NAME", "dvisa"):
            args = resolve_config_paths(self.parse())
        self.assertEqual(args.dataset, "dvisa")
        self.assertEqual(args.img_root, config.PathsDVisa.img_root)
        self.assertEqual(args.train_csv, config.PathsDVisa.train_csv)

    def test_explicit_dataset_resolves_its_own_paths(self):
        for dataset in ("emoset_new", "emotion6", "emotion_ori", "dvisa"):
            with self.subTest(dataset=dataset):
                args = resolve_config_paths(self.parse("--dataset", dataset))
                paths = config.get_paths_for(dataset)
                self.assertEqual(args.dataset, dataset)
                self.assertEqual(args.img_root, paths.img_root)
                self.assertEqual(args.train_csv, paths.train_csv)

    def test_image_root_override_preserves_configured_training_csv(self):
        args = resolve_config_paths(self.parse("--img-root", "/different/images"))
        self.assertEqual(args.img_root, Path("/different/images"))
        self.assertEqual(args.train_csv, config.get_paths_for(args.dataset).train_csv)

    def test_training_csv_override_preserves_configured_image_root(self):
        args = resolve_config_paths(self.parse("--train-csv", "/different/train.csv"))
        self.assertEqual(args.train_csv, Path("/different/train.csv"))
        self.assertEqual(args.img_root, config.get_paths_for(args.dataset).img_root)

    def test_both_path_overrides_are_preserved(self):
        args = resolve_config_paths(self.parse(
            "--img-root", "/different/images", "--train-csv", "/different/train.csv",
        ))
        self.assertEqual(args.img_root, Path("/different/images"))
        self.assertEqual(args.train_csv, Path("/different/train.csv"))

    def test_reads_current_config_and_never_substitutes_validation_csv(self):
        paths = SimpleNamespace(img_root=Path("/configured/images"),
                                train_csv=Path("/configured/train.csv"),
                                test_csv=Path("/configured/validation.csv"))
        with patch.object(config, "get_paths_for", return_value=paths) as get_paths:
            args = resolve_config_paths(self.parse("--dataset", "emoset_new"))
        get_paths.assert_called_once_with("emoset_new")
        self.assertEqual(args.img_root, paths.img_root)
        self.assertEqual(args.train_csv, paths.train_csv)
        self.assertNotEqual(args.train_csv, paths.test_csv)


if __name__ == "__main__":
    unittest.main()
