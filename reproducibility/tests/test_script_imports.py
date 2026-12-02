import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPRO_ROOT = Path(__file__).resolve().parents[1]


class ScriptImportTests(unittest.TestCase):
    def test_analysis_pipeline_and_validation_scripts_are_import_safe(self):
        paths = [
            *sorted((REPRO_ROOT / "Grokking" / "Analysis").glob("*.py")),
            *sorted((REPRO_ROOT / "Grokking" / "Pipelines").glob("*.py")),
            *sorted((REPRO_ROOT / "Grokking" / "Validation").glob("*.py")),
        ]
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                runpy.run_path(str(path), run_name="import_check")

    def test_probe_subset_analysis(self):
        script = REPRO_ROOT / "Grokking" / "Analysis" / "09_probe_subset_robustness.py"
        functions = runpy.run_path(str(script), run_name="import_check")
        epochs = [0, 500, 2000, 4000, 4500]
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as directory:
            for epoch in epochs:
                np.save(Path(directory) / f"act_{epoch}.npy", rng.normal(size=(12, 4)))
            result = functions["analyse_probe_subset"](
                directory, 11, np.arange(10), epochs, [1.0], pca_dim=3, knn=4, k_spec=4
            )
        self.assertEqual(result["valid_epochs"], epochs)
        self.assertEqual(result["subset_idx"], list(range(10)))
        self.assertEqual(result["bw_resolvent"]["midpoints"], [250.0, 1250.0, 3000.0, 4250.0])
        self.assertEqual(len(result["heat_kernel"]["series"]["1.0"]["distances"]), 4)
        aggregate = functions["aggregate_probe_subsets"]([result], [1.0])
        self.assertAlmostEqual(
            aggregate["effective_dimension"]["d_eff_0"]["mean"],
            result["effective_dimensions"]["0"],
        )


if __name__ == "__main__":
    unittest.main()
