"""Audit PCA fidelity and rerun Hodge after removing global translation/dilation."""

import argparse
from dataclasses import replace
from pathlib import Path

from grokking_velocity_hodge.config import ExperimentConfig
from grokking_velocity_hodge.provenance import verify_diffusion_geometry_provenance
from grokking_velocity_hodge.reporting import phase_bounds
from grokking_velocity_hodge.review_controls import summarise_review_controls
from grokking_velocity_hodge.robustness import HodgeSweepConfig, representative_pairs, run_hodge_robustness
from grokking_velocity_hodge.runtime import load_training_meta, write_json
from grokking_velocity_hodge.seed_sweep import load_seed_sweep_config, write_summary_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).parents[1] / "config" / "seed_sweep.json"
    )
    parser.add_argument("--output", type=Path, default=Path("results/grokking_review_controls"))
    parser.add_argument("--projection-only", action="store_true", help="Skip expensive Hodge decompositions")
    parser.add_argument(
        "--dry-run", action="store_true", help="List required snapshots without running analysis"
    )
    args = parser.parse_args()
    config = load_seed_sweep_config(args.config)
    seeds = [int(run["data_seed"]) for run in config["runs"]]
    if not seeds or len(seeds) != len(set(seeds)):
        parser.error("The configuration must contain unique training seeds")
    sweep = replace(HodgeSweepConfig.from_environment(), include_global_motion_control=True)
    plan = []
    missing = []
    for run in config["runs"]:
        experiment = replace(
            ExperimentConfig.from_environment(),
            data_seed=int(run["data_seed"]),
            probe_seed=int(run["probe_seed"]),
            max_epoch=int(config["training_defaults"]["n_epochs"]),
            save_every=int(config["training_defaults"]["save_every"]),
        )
        directory = Path(run["activation_dir"])
        metadata = directory / "training.json"
        training = load_training_meta(directory) if metadata.exists() else {}
        recorded_seed = training.get("config", {}).get("data_seed")
        if recorded_seed is not None and int(recorded_seed) != experiment.data_seed:
            parser.error(
                f"Seed mismatch in {metadata}: expected {experiment.data_seed}, found {recorded_seed}"
            )
        if training:
            phase_bounds(training, "event_aligned", alignment_threshold=experiment.event_alignment_threshold)
        epochs = experiment.checkpoint_epochs(training)
        pairs = representative_pairs(
            epochs, experiment.transition_start, experiment.transition_end, sweep.pairs_per_phase
        )
        required_epochs = sorted({epochs[0]} | {row[key] for row in pairs for key in ("epoch_a", "epoch_b")})
        required = [metadata, *(directory / f"act_{epoch}.npy" for epoch in required_epochs)]
        absent = [path for path in required if not path.exists()]
        missing.extend(absent)
        print(f"Seed {run['data_seed']}: {directory} ({len(absent)} missing files)", flush=True)
        plan.append((run, experiment, training, epochs))
    if args.dry_run:
        return
    if missing:
        parser.error(
            f"Missing {len(missing)} required files; first: {missing[0]}. Restore activation snapshots first."
        )
    provenance = verify_diffusion_geometry_provenance() if not args.projection_only else None
    output = args.output / ("projection_only" if args.projection_only else "hodge")
    runs = []
    for run, experiment, training, epochs in plan:
        seed = int(run["data_seed"])
        print(f"Analysing seed {seed}", flush=True)
        result = run_hodge_robustness(
            run["activation_dir"],
            epochs,
            experiment,
            sweep,
            projection_only=args.projection_only,
        )
        payload = {
            "training_seed": seed,
            "training": training,
            "result": result,
            "activation_dir": run["activation_dir"],
            "diffusion_geometry_provenance": provenance,
        }
        write_json(output / f"seed_{seed}.json", payload)
        runs.append(payload)
    summary = summarise_review_controls(runs)
    write_json(output / "summary.json", summary)
    write_summary_table(output / "seed_phase_metrics.csv", summary["seed_phase_metrics"])
    if summary["seed_contrasts"]:
        write_summary_table(output / "seed_contrasts.csv", summary["seed_contrasts"])
    print(f"Saved review controls to {output}")


if __name__ == "__main__":
    main()
