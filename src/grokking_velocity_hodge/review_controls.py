"""Seed-level summaries of projection fidelity and global-motion controls."""

from collections import defaultdict

import numpy as np

from .reporting import _t_interval, classify_phase, phase_bounds


def summarise_review_controls(runs: list[dict]) -> dict:
    """Keep settings separate and pair raw/residual contrasts within each seed.

    Missing or zero-energy fractions invalidate a contrast instead of silently
    changing its checkpoint sample. Ranges describe records, not uncertainty.
    """
    seeds = [run["training_seed"] for run in runs]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Expected nonempty runs with unique training seeds")
    phase_rows = []
    contrasts = []
    for run in runs:
        result = run["result"]
        raw_keys = [_pair_key(row) for row in result["records"]]
        residual_keys = [_pair_key(row) for row in result["motion_control_records"]]
        if not raw_keys or len(raw_keys) != len(set(raw_keys)) or sorted(raw_keys) != sorted(residual_keys):
            raise ValueError("Raw and residual records must have unique, matching pair keys")
        for convention in ("fixed", "event_aligned"):
            config = result["experiment_config"]
            bounds = phase_bounds(
                run["training"],
                convention,
                fixed_window=(config["transition_start"], config["transition_end"]),
                alignment_threshold=config["event_alignment_threshold"],
                alignment_offsets=tuple(config["event_transition_delta"]),
            )
            groups = defaultdict(list)
            for control, records in (
                ("raw", result["records"]),
                ("residual", result["motion_control_records"]),
            ):
                for row in records:
                    phase = classify_phase(row["midpoint"], bounds)
                    key = (row["pca_dim"], row["knn"], row["n_basis"], row["permuted_correspondence"], phase)
                    groups[(control, *key)].append(row)
            means = {}
            for (control, pca_dim, knn, n_basis, permuted, phase), rows in groups.items():
                metadata = {
                    "training_seed": run["training_seed"],
                    "convention": convention,
                    "control": control,
                    "pca_dim": pca_dim,
                    "knn": knn,
                    "n_basis": n_basis,
                    "permuted_correspondence": permuted,
                    "phase": phase,
                    "n_records": len(rows),
                }
                metrics = {
                    name: [row[name] for row in rows]
                    for name in ("pca_retained_variance", "pca_retained_displacement_energy")
                }
                if control == "residual":
                    metrics["removed_energy_fraction"] = [
                        row["global_motion_fit"]["removed_energy_fraction"] for row in rows
                    ]
                if not result["projection_only"]:
                    for name in ("exact", "coexact", "harmonic"):
                        metrics[name] = [row[name] if row["total_energy"] > 1e-16 else None for row in rows]
                    metrics["coexact_minus_exact"] = [
                        row["coexact"] - row["exact"] if row["total_energy"] > 1e-16 else None for row in rows
                    ]
                for metric, values in metrics.items():
                    valid = [value for value in values if value is not None and np.isfinite(value)]
                    mean = float(np.mean(valid)) if len(valid) == len(values) else None
                    phase_rows.append(
                        metadata
                        | {
                            "metric": metric,
                            "mean": mean,
                            "n_valid": len(valid),
                            "min": min(valid) if valid else None,
                            "max": max(valid) if valid else None,
                        }
                    )
                    if metric == "coexact_minus_exact":
                        means[(control, pca_dim, knn, n_basis, permuted, phase)] = mean
            settings = {(key[1], key[2], key[3], key[4]) for key in groups}
            for pca_dim, knn, n_basis, permuted in sorted(settings):
                changes = {}
                for control in ("raw", "residual"):
                    key = (control, pca_dim, knn, n_basis, permuted)
                    before, after = means.get((*key, "transition")), means.get((*key, "post"))
                    changes[control] = after - before if before is not None and after is not None else None
                if not result["projection_only"]:
                    contrasts.append(
                        {
                            "training_seed": run["training_seed"],
                            "convention": convention,
                            "pca_dim": pca_dim,
                            "knn": knn,
                            "n_basis": n_basis,
                            "permuted_correspondence": permuted,
                            "raw_change": changes["raw"],
                            "residual_change": changes["residual"],
                            "residual_minus_raw_change": (
                                changes["residual"] - changes["raw"]
                                if all(value is not None for value in changes.values())
                                else None
                            ),
                        }
                    )
    summary = []
    contrast_groups = defaultdict(list)
    for row in contrasts:
        key = tuple(
            row[name] for name in ("convention", "pca_dim", "knn", "n_basis", "permuted_correspondence")
        )
        contrast_groups[key].append(row)
    for key, rows in contrast_groups.items():
        for metric in ("raw_change", "residual_change", "residual_minus_raw_change"):
            values = [row[metric] for row in rows if row[metric] is not None]
            summary.append(
                dict(
                    zip(
                        ("convention", "pca_dim", "knn", "n_basis", "permuted_correspondence"),
                        key,
                    )
                )
                | {
                    "metric": metric,
                    "n_expected_seeds": len(seeds),
                    "n_valid_seeds": len(values),
                    "statistics": _t_interval(values)
                    if len(values) == len(seeds) and len(values) >= 2
                    else None,
                }
            )
    return {"seed_phase_metrics": phase_rows, "seed_contrasts": contrasts, "contrast_summary": summary}


def _pair_key(row: dict) -> tuple:
    return tuple(
        row[name]
        for name in (
            "subset_seed",
            "epoch_a",
            "epoch_b",
            "pca_dim",
            "knn",
            "n_basis",
            "permuted_correspondence",
        )
    )
