from __future__ import annotations

import unittest

from training.evaluation import evaluate_food_boundary_guard, evaluate_harmful_content_guard
from training.modeling import build_binary_mobilenet
from training.runtime import verify_cpu_checkpoint


class Phase01ValidationTests(unittest.TestCase):
    def test_food_boundary_guard_validation_metrics_are_reproducible(self) -> None:
        result = evaluate_food_boundary_guard()
        self.assertEqual(result["confusion_matrix"], {"tp": 4, "fp": 0, "fn": 0, "tn": 4})
        self.assertAlmostEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["f1"], 1.0)

    def test_harmful_content_guard_validation_metrics_are_reproducible(self) -> None:
        result = evaluate_harmful_content_guard()
        self.assertEqual(result["confusion_matrix"], {"tp": 9, "fp": 8, "fn": 0, "tn": 0})
        self.assertAlmostEqual(result["accuracy"], 9 / 17)
        self.assertAlmostEqual(result["held_out_harmful_recall"], 1.0)

    def test_food_boundary_checkpoint_reloads_on_cpu(self) -> None:
        payload = verify_cpu_checkpoint("artifacts/weights/food_boundary_guard.pth", build_binary_mobilenet)
        self.assertEqual(payload["device"], "cpu")

    def test_harmful_content_checkpoint_reloads_on_cpu(self) -> None:
        payload = verify_cpu_checkpoint("artifacts/weights/harmful_content_guard.pth", build_binary_mobilenet)
        self.assertEqual(payload["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
