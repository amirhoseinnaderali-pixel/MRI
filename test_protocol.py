"""Meaningful protocol checks with planted leakage, label conflict and patient overlap."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from brain_mri import LABELS, CONDITIONS, corrupt, interval, metrics, prepare


class ProtocolTests(unittest.TestCase):
    def test_leakage_and_accounting(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            for folder in ("Training", "Testing"):
                for label in LABELS:
                    target = root / folder / label
                    target.mkdir(parents=True)
                    for i in range(25 if folder == "Training" else 8):
                        Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8)).save(target / f"{i}.png")
            test_image = root / "Testing" / "glioma" / "0.png"
            with Image.open(test_image) as im:
                ImageOps.expand(im, border=24).save(root / "Training" / "glioma" / "border.png")
                im.save(root / "Training" / "glioma" / "leaked.png")
                ImageOps.mirror(im).save(root / "Training" / "glioma" / "flipped.png")
                im.save(root / "Training" / "glioma" / "aug_copy.png")
            conflict = root / "Training" / "pituitary" / "0.png"
            with Image.open(conflict) as im:
                im.save(root / "Training" / "notumor" / "conflict.png")
            out = Path(tmp) / "audit"
            frame = prepare(root, out)
            excluded = pd.read_csv(out / "excluded.csv")
            self.assertIn("development_overlap_with_source_test", set(excluded.reason))
            self.assertIn("group_with_conflicting_labels", set(excluded.reason))
            self.assertIn("named_augmentation", set(excluded.reason))
            self.assertEqual(frame.groupby("group").split.nunique().max(), 1)
            self.assertEqual(frame.pixel_sha256.nunique(), len(frame))
            self.assertEqual(sum(frame.split == "test"), 32)
            self.assertEqual(len(frame) + len(excluded), 137)
            self.assertIn("Training/glioma/border.png", set(excluded.image_path))
            mapping = frame[["image_path"]].copy()
            mapping["patient_id"] = [f"p{i}" for i in range(len(mapping))]
            # Cover excluded images too, as prepare requires complete mapping before audit.
            extra = excluded[["image_path"]].copy()
            extra["patient_id"] = [f"excluded{i}" for i in range(len(extra))]
            mapping = pd.concat([mapping, extra])
            train_paths = frame.loc[(frame.split == "train") & (frame.label == "glioma"), "image_path"].iloc[:2]
            mapping.loc[mapping.image_path.isin(train_paths), "patient_id"] = "same_patient"
            mapping.to_csv(Path(tmp) / "patients.csv", index=False)
            grouped = prepare(root, Path(tmp) / "patient_audit", Path(tmp) / "patients.csv")
            selected = grouped.loc[grouped.image_path.isin(train_paths)]
            self.assertEqual(selected.group.nunique(), 1)
            self.assertEqual(selected.split.nunique(), 1)

    def test_metrics_and_stress(self):
        truth = np.tile(np.arange(4), 100)
        p = np.eye(4)[truth]
        result = metrics(truth, p)
        self.assertEqual(result["errors"], 0)
        self.assertTrue(result["upper_ci_error_below_1pct"])
        self.assertEqual(interval(0, 10)[0], 0)
        self.assertEqual(interval(10, 10)[1], 1)
        p[0] = [0, 1, 0, 0]
        self.assertEqual(metrics(truth, p)["errors"], 1)
        source = Image.fromarray(np.arange(128 * 128, dtype=np.uint8).reshape(128, 128)).convert("RGB")
        for condition in CONDITIONS:
            transformed = corrupt(source, condition, "fixed")
            self.assertEqual(transformed.size, source.size)
            self.assertTrue(np.array_equal(np.asarray(transformed), np.asarray(corrupt(source, condition, "fixed"))))


if __name__ == "__main__":
    unittest.main()
