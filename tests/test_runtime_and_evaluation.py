from __future__ import annotations

import unittest

from training.evaluation import evaluate_food_boundary_guard, evaluate_harmful_content_guard
from training.runtime import verify_cpu_checkpoint


class RuntimeAndEvaluationTests(unittest.TestCase):
    def test_food_boundary_checkpoint_loads_on_cpu(self) -> None:
        result = verify_cpu_checkpoint(
            "artifacts/weights/food_boundary_guard.pth",
            __import__("training.modeling", fromlist=["build_binary_mobilenet"]).build_binary_mobilenet,
        )
        self.assertEqual(result["device"], "cpu")

    def test_harmful_content_checkpoint_loads_on_cpu(self) -> None:
        result = verify_cpu_checkpoint(
            "artifacts/weights/harmful_content_guard.pth",
            __import__("training.modeling", fromlist=["build_binary_mobilenet"]).build_binary_mobilenet,
        )
        self.assertEqual(result["device"], "cpu")

    def test_phase1_evaluation_outputs_expected_metrics(self) -> None:
        food = evaluate_food_boundary_guard()
        harmful = evaluate_harmful_content_guard()

        self.assertAlmostEqual(food["accuracy"], 1.0)
        self.assertEqual(food["confusion_matrix"], {"tp": 4, "fp": 0, "fn": 0, "tn": 4})

        self.assertAlmostEqual(harmful["accuracy"], 9 / 17)
        self.assertAlmostEqual(harmful["held_out_harmful_recall"], 1.0)
        self.assertEqual(harmful["confusion_matrix"]["fn"], 0)


if __name__ == "__main__":
    unittest.main()
