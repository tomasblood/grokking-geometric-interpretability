import copy
import tempfile
import unittest
from pathlib import Path

import diffusion_geometry as dg
import numpy as np
from sklearn.decomposition import PCA

from grokking_velocity_hodge.config import ExperimentConfig
from grokking_velocity_hodge.motion import remove_global_motion
from grokking_velocity_hodge.review_controls import summarise_review_controls
from grokking_velocity_hodge.robustness import HodgeSweepConfig, _aggregate, run_hodge_robustness
from grokking_velocity_hodge.runtime import hodge_decompose_fields


class GlobalMotionTests(unittest.TestCase):
    def setUp(self):
        axis = np.linspace(-1, 1, 5)
        self.points = np.array([(x, y) for x in axis for y in axis])

    def test_translation_and_scaling_leave_zero_residual(self):
        source = self.points + [5.0, -7.0]
        velocity = 0.3 * source + [2.0, 4.0]
        residual, fit = remove_global_motion(source, velocity)
        np.testing.assert_allclose(residual, 0, atol=1e-14)
        self.assertAlmostEqual(fit["checkpoint_scale"], 1.3)
        self.assertAlmostEqual(fit["removed_energy_fraction"], 1.0)

    def test_rotation_survives_and_energy_splits_orthogonally(self):
        rotation = self.points[:, ::-1] * [-1, 1]
        velocity = rotation + 0.5 * self.points + [3, -2]
        residual, fit = remove_global_motion(self.points, velocity)
        np.testing.assert_allclose(residual, rotation, atol=1e-14)
        np.testing.assert_allclose(residual.mean(axis=0), 0, atol=1e-14)
        self.assertAlmostEqual(float(np.sum(residual * self.points)), 0)
        self.assertAlmostEqual(
            fit["displacement_energy"],
            fit["translation_energy"] + fit["dilation_energy"] + fit["residual_energy"],
        )

    def test_degenerate_source_and_zero_velocity(self):
        residual, fit = remove_global_motion(np.ones((4, 3)), np.zeros((4, 3)))
        self.assertFalse(fit["scale_identifiable"])
        self.assertIsNone(fit["removed_energy_fraction"])
        np.testing.assert_array_equal(residual, 0)
        with self.assertRaises(ValueError):
            remove_global_motion(np.ones((4, 3)), np.ones((4, 2)))

    def test_real_hodge_preserves_rotation_after_removing_dilation(self):
        rotation = self.points[:, ::-1] * [-1, 1]
        residual, _ = remove_global_motion(self.points, rotation + 2 * self.points + [3, 4])
        results = hodge_decompose_fields(
            self.points,
            {"rotation": rotation, "residual": residual, "zero": np.zeros_like(residual)},
            PCA,
            dg,
            pca_dim=2,
            knn=8,
            n_basis=20,
        )
        self.assertGreater(results["residual"]["coexact"], 0.9)
        self.assertAlmostEqual(results["residual"]["coexact"], results["rotation"]["coexact"])
        self.assertEqual(results["zero"]["total_energy"], 0)
        self.assertIsNone(results["zero"]["pca_retained_displacement_energy"])

    def test_variance_fidelity_does_not_imply_velocity_fidelity(self):
        points = np.array([[3.0, 0], [-3.0, 0], [0, 1.0], [0, -1.0]])
        velocity = np.tile([0.0, 1.0], (4, 1))
        result = hodge_decompose_fields(
            points,
            {"raw": velocity},
            PCA,
            None,
            pca_dim=1,
            projection_only=True,
        )["raw"]
        self.assertAlmostEqual(result["pca_retained_variance"], 0.9)
        self.assertAlmostEqual(result["pca_retained_displacement_energy"], 0)


class ReviewSummaryTests(unittest.TestCase):
    def make_run(self, seed, extra_post_exact):
        records = []
        residual = []
        for index, midpoint in enumerate((250, 2250, 4750)):
            row = {
                "subset_seed": 11,
                "epoch_a": index * 500,
                "epoch_b": (index + 1) * 500,
                "midpoint": midpoint,
                "pca_dim": 10,
                "knn": 15,
                "n_basis": 50,
                "permuted_correspondence": False,
                "pca_retained_variance": 0.8 + index * 0.05,
                "pca_retained_displacement_energy": 0.7,
                "exact": 0.2 + (extra_post_exact if index == 2 else 0),
                "coexact": 0.6 - (extra_post_exact if index == 2 else 0),
                "harmonic": 0.2,
                "total_energy": 1,
            }
            records.append(row)
            residual.append(
                row
                | {
                    "exact": 0.3,
                    "coexact": 0.5,
                    "global_motion_fit": {"removed_energy_fraction": 0.25},
                }
            )
        return {
            "training_seed": seed,
            "training": {"saved_epochs": [0, 3000], "val_accs": [0, 0.5]},
            "result": {
                "experiment_config": ExperimentConfig().to_dict(),
                "projection_only": False,
                "records": records,
                "motion_control_records": residual,
            },
        }

    def test_contrasts_use_seed_means_and_paired_changes(self):
        runs = [self.make_run(598, 0.1), self.make_run(599, 0.2)]
        summary = summarise_review_controls(runs)
        rows = [row for row in summary["contrast_summary"] if row["convention"] == "fixed"]
        stats = {row["metric"]: row["statistics"] for row in rows}
        self.assertEqual(stats["raw_change"]["n_training_seeds"], 2)
        self.assertAlmostEqual(stats["raw_change"]["mean"], -0.3)
        self.assertAlmostEqual(stats["residual_change"]["mean"], 0)
        self.assertAlmostEqual(stats["residual_minus_raw_change"]["mean"], 0.3)
        with self.assertRaises(ValueError):
            summarise_review_controls([runs[0], runs[0]])
        invalid = copy.deepcopy(runs)
        invalid[0]["result"]["motion_control_records"].pop()
        with self.assertRaises(ValueError):
            summarise_review_controls(invalid)

    def test_zero_energy_invalidates_contrast_without_dropping_seed(self):
        runs = [self.make_run(598, 0.1), self.make_run(599, 0.2)]
        runs[0]["result"]["motion_control_records"][-1]["total_energy"] = 0
        summary = summarise_review_controls(runs)
        rows = [row for row in summary["contrast_summary"] if row["metric"] == "residual_change"]
        self.assertTrue(all(row["statistics"] is None and row["n_valid_seeds"] == 1 for row in rows))
        row = runs[0]["result"]["motion_control_records"][-1] | {"phase": "post"}
        aggregate = _aggregate([row])[0]
        self.assertIsNone(aggregate["mean_exact"])
        self.assertEqual(aggregate["n_exact"], 0)

    def test_projection_sweep_matches_legacy_subset_and_null_draws(self):
        experiment = ExperimentConfig(transition_start=500, transition_end=1000, hodge_pca_dim=2)
        sweep = HodgeSweepConfig(
            pca_dims=(2,),
            knn_values=(15,),
            basis_values=(50,),
            subset_size=6,
            subset_seeds=(11,),
            pairs_per_phase=1,
            include_global_motion_control=True,
        )
        rng = np.random.default_rng(22)
        arrays = {epoch: rng.normal(size=(8, 3)) for epoch in (0, 500, 1000, 1500)}
        with tempfile.TemporaryDirectory() as directory:
            for epoch, values in arrays.items():
                np.save(Path(directory) / f"act_{epoch}.npy", values)
            result = run_hodge_robustness(
                directory,
                list(arrays),
                experiment,
                sweep,
                projection_only=True,
            )
        self.assertEqual(len(result["records"]), 6)
        self.assertEqual(len(result["motion_control_records"]), 6)
        rng = np.random.default_rng(11)
        subset = np.sort(rng.choice(8, 6, replace=False))
        for index, (a, b) in enumerate(zip(list(arrays)[:-1], list(arrays)[1:])):
            permutation = rng.permutation(6)
            expected = arrays[b][subset][permutation] - arrays[a][subset]
            row = result["records"][2 * index + 1]
            self.assertTrue(row["permuted_correspondence"])
            self.assertAlmostEqual(row["displacement_energy"], np.sum(expected**2))
        run = {
            "training_seed": 22,
            "training": {"saved_epochs": [0, 500], "val_accs": [0, 1]},
            "result": result,
        }
        summary = summarise_review_controls([run])
        self.assertTrue(summary["seed_phase_metrics"])
        self.assertFalse(summary["seed_contrasts"])


if __name__ == "__main__":
    unittest.main()
