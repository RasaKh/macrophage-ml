import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from macrophage_ml import evaluate
from macrophage_ml.cli import verify
from macrophage_ml.uncertainty import expected_calibration_error, fit_temperature
from macrophage_ml.verify import CONDITIONS, ROOT, verify as verify_from_module


RUN = "gse46903_34b8b8ec86_s42"
PATH = ROOT / "artifacts" / RUN


class ReleaseTests(unittest.TestCase):
    def test_recompute_metrics_and_donor_isolation(self):
        manifest = verify(PATH)
        metrics = json.loads((PATH / "metrics.json").read_text())["results"]
        predictions = pd.read_csv(PATH / "predictions.csv.gz")
        self.assertEqual(set(predictions.model_id), set(manifest["procedures"]))
        for name, group in predictions.groupby("model_id"):
            self.assertEqual(len(group), 28)
            self.assertEqual(group.sample_id.nunique(), 28)
            score = balanced_accuracy_score(group.true_label, group.predicted_label)
            matrix = confusion_matrix(group.true_label, group.predicted_label, labels=CONDITIONS).tolist()
            self.assertAlmostEqual(score, metrics[name]["balanced_accuracy"])
            self.assertEqual(matrix, metrics[name]["confusion"])
        splits = json.loads((PATH / "splits.json").read_text())
        held_ids = []
        for fold in splits:
            self.assertFalse(set(fold["train_donors"]) & set(fold["held_donors"]))
            held_ids.extend(fold["held_ids"])
            group = predictions[predictions.outer_fold.eq(fold["fold"])]
            self.assertEqual(set(group.sample_id), set(fold["held_ids"]))
            self.assertEqual(set(group.donor_id), set(fold["held_donors"]))
        self.assertEqual(len(held_ids), len(set(held_ids)))

    def test_verify_rejects_missing_or_altered_files(self):
        self.assertIs(verify, verify_from_module)
        with tempfile.TemporaryDirectory() as tmp:
            altered_dir = Path(tmp) / "altered"
            shutil.copytree(PATH, altered_dir)
            (altered_dir / "metrics.json").write_text((altered_dir / "metrics.json").read_text() + " ")
            with self.assertRaises(ValueError):
                verify(altered_dir)

            missing_dir = Path(tmp) / "missing"
            shutil.copytree(PATH, missing_dir)
            (missing_dir / "metrics.json").unlink()
            with self.assertRaises(ValueError):
                verify(missing_dir)

    def test_calibration_and_temperature_fit(self):
        probs = np.array([
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 0.9, 0.1, 0.0],
            [0.0, 0.0, 0.9, 0.1],
            [0.1, 0.0, 0.0, 0.9],
        ])
        labels = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(expected_calibration_error(probs, labels), 0.10, places=12)

        logits = np.array([
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0],
            [0.0, 0.0, 0.0, 100.0],
        ])
        _, nll, identifiable, errors = fit_temperature(logits, labels)
        self.assertFalse(identifiable)
        self.assertEqual(errors, 0)
        self.assertGreaterEqual(nll, 0.0)
        self.assertGreater(math.copysign(1.0, nll), 0.0)
        self.assertNotEqual(json.dumps(nll), "-0.0")

    def test_broad_lr_fits_without_future_warning(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(24, 20))
        y = np.array(list(CONDITIONS) * 6)
        model = evaluate.build("broad_lr", {"C": 1.0, "l1_ratio": 0.5})
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            model.fit(X, y)
        self.assertEqual(model.predict(X).shape, (24,))

if __name__ == "__main__":
    unittest.main()
