"""Compare training-time probe seeds with sweep and analysis configurations."""

import csv
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[3]
    artifacts = root / "reproducibility/artifacts"
    sweep = json.loads((root / "reproducibility/Grokking/config/seed_sweep.json").read_text())
    rows = []
    for run in sweep["runs"]:
        seed = run["data_seed"]
        training = artifacts / "eight_seed_hodge" / f"training_seed{seed}.json"
        analysis = artifacts / "eight_seed_hodge" / f"hodge_robustness_seed{seed}.json"
        recorded = json.loads(training.read_text())["config"].get("probe_seed")
        configured = run["probe_seed"]
        if recorded is not None and recorded != configured:
            raise ValueError(f"Training and sweep probe seeds disagree for seed {seed}")
        inherited = json.loads(analysis.read_text())["experiment_config"]["probe_seed"]
        rows.append(
            {
                "training_seed": seed,
                "sweep_probe_seed": configured,
                "training_probe_seed": recorded,
                "analysis_config_probe_seed": inherited,
                "evidence": "training metadata and sweep" if recorded is not None else "sweep configuration",
            }
        )
    output = artifacts / "review_controls/probe_seed_provenance.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    recorded_count = sum(row["training_probe_seed"] is not None for row in rows)
    print(f"Verified training/sweep agreement for {recorded_count} runs.")
    print("The reference run omits the training-time probe field; its sweep specifies probe seed 42.")
    print("Analysis configuration fields describe analysis defaults, not saved probe selection.")


if __name__ == "__main__":
    main()
