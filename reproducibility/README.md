# Grokking reproduction code

This directory contains the training, analysis, validation, and orchestration
scripts supporting the manuscript in `papers/`. Reusable code and the central configuration live in
the installable `grokking_velocity_hodge` package under `src/`.

## Installation

From the repository root, install the analysis and test dependencies with:

```powershell
python -m pip install -e ".[dev]"
```

Install the model-training dependencies only when retraining:

```powershell
python -m pip install -e ".[training]"
```

For development and linting:

```powershell
python -m pip install -e ".[dev,training]"
```

## Configuration

`ExperimentConfig` in `src/grokking_velocity_hodge/config.py` is the single
source of truth. Analyses use checkpoint epochs recorded in `training.json` and
fall back to the configured epoch schedule only when metadata is unavailable.

Common optional overrides are:

- `THESIS_DATA_ROOT`: data, results, and generated-figure root; defaults to the repository root.
- `GROKKING_ACTIVATION_DIR`: activation directory; defaults below `THESIS_DATA_ROOT/results`.
- `GROKKING_FIGURE_DIR`: generated-figure directory.
- `GROKKING_PCA_DIM`, `GROKKING_KNN`, `GROKKING_K_SPEC`, and `GROKKING_RESOLVENT_EPS`.
- `GROKKING_HODGE_PCA_DIM` and `GROKKING_HODGE_BASIS`.
- `GROKKING_N_EPOCHS`, `GROKKING_SAVE_EVERY`, and the other training overrides documented by the config class.

No `THESIS_SHARED_DIR` or manual `sys.path` configuration is required.

## Main workflow

### Regenerate the reported eight-seed result

The derived empirical records needed for the paper are tracked, so this command
does not require the large activation tensors or model checkpoints:

```powershell
python reproducibility/Grokking/Analysis/12_hodge_cross_seed_summary.py
```

It validates the bundled files against the saved SHA-256 manifest and validates
every record, pairs the actual and permutation-null fields, treats
the eight training seeds as the independent units, computes both fixed and
event-aligned phase summaries, and writes:

- `reproducibility/artifacts/eight_seed_hodge/generated/cross_seed_hodge_summary.json`
- `reproducibility/artifacts/eight_seed_hodge/generated/seed_setting_contrasts.csv`
- `reproducibility/artifacts/eight_seed_hodge/generated/baseline_seed_phase_means.csv`
- `reproducibility/artifacts/eight_seed_hodge/generated/generated_manifest.json`
- `generated/eight_seed_hodge_macros.tex` and two generated table-row files for LaTeX reuse

The saved inputs comprise eight `hodge_robustness_seed*.json` files, eight
`training_seed*.json` files, the remote artifact manifest, aggregate source
summaries, and the synthetic Hodge calibration. The two historical summary names
`cross_seed_summary_8seed.json` and `key_findings_8seed.json` identify identical
bytes; only the former is stored, and the verifier checks both original manifest
entries against it. The raw activation tensors and
model checkpoints are not tracked because of their size; they can be recreated
by the full workflow below. The derived records are sufficient to audit every
number in the manuscript's eight-seed Hodge tables and intervals.

### PCA fidelity and global-motion controls


The review-control analysis requires the original activation snapshots and
`training.json` for each seed. The tracked Hodge fractions cannot recover these
measurements. Set the activation paths in a copy of
`Grokking/config/seed_sweep.json` if the data live elsewhere, then run:

```powershell
python reproducibility/Grokking/Analysis/13_hodge_review_controls.py --dry-run
python reproducibility/Grokking/Analysis/13_hodge_review_controls.py --projection-only
python reproducibility/Grokking/Analysis/13_hodge_review_controls.py
```

All three commands accept `--config path/to/seed_sweep.json` and `--output path`.
The first lists missing inputs. The second computes projection diagnostics without
Hodge decomposition. The third recomputes raw and adjusted Hodge fields. Outputs
go under `results/grokking_review_controls/projection_only` or `hodge`, keeping the
historical artifacts intact. Each completed seed is saved separately, followed by
`summary.json`, `seed_phase_metrics.csv`, and (for Hodge runs) `seed_contrasts.csv`.
The default design uses the original four subsets, nine pairs, seven settings,
and baseline-setting permutations. `GROKKING_HODGE_SWEEP_*` overrides still apply.

PCA fidelity is the sum of `explained_variance_ratio_` for the source checkpoint's
fitted PCA, as defined in the
[scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).
We also record `||V P^T||_F^2 / ||V||_F^2`, the fraction of displacement energy
retained by that same basis. High retained activation variance does not guarantee
high retained displacement energy. Neither quantity identifies the Hodge
composition of discarded coordinates. Both are recorded for every pair and
setting; the CSV reports mean, minimum, maximum, and valid count within each
seed/phase/setting under both fixed and event-aligned phase definitions. The
ordinary Hodge scripts also save these diagnostics on future runs.

For the global-motion control, in the full activation space we fit
`V_i = b + a (X_i - mean(X)) + R_i` with equal probe weights:

- `b = mean(V)` removes centroid translation.
- `a = <X_centered, V - b>_F / ||X_centered||_F^2` removes isotropic dilation;
  the implied checkpoint scale is `1 + a`. The scalar is unconstrained.
- `R` is the residual displacement. We remove no rotation, shear, or independent
  scaling of coordinates. Constant source clouds have no identifiable dilation;
  the implementation removes translation alone and records this condition.

Raw and residual fields share exactly one source PCA and diffusion model per
comparison. The null uses the same permutation draws as the historical sweep;
its global-motion fit is estimated anew after permutation. Saved diagnostics
include the fitted translation, dilation, and the Euclidean energy in translation,
dilation, and residual motion. These energies are distinct from the diffusion
one-form energy used for Hodge fractions. The report pairs residual-minus-raw
transition-to-post changes within seeds and forms Student t intervals across
training seeds separately for each setting and phase convention. A zero-energy
field has undefined component fractions for reporting; affected contrasts are
flagged and no interval is formed from a reduced set of seeds.

The two compact input CSVs are bundled in `artifacts/review_controls/`.
Regenerate the paper controls without activation tensors:

```powershell
python reproducibility/Grokking/Analysis/14_review_controls_macros.py
python reproducibility/Grokking/Validation/03_verify_probe_provenance.py
```

The macro generator computes contrasts from per-seed phase means, pairs observed
and null contrasts by seed, and computes Student t intervals across seeds. It
also recomputes leave-reference-out intervals, phase-wise removed energy, and
PCA retention means and ranges. Its only reference to the historical artifacts
is a read-only comparison of raw contrasts. Those artifacts are not rewritten.
The seed-level reproduction difference rounds to 0.035 rather than the review
summary's approximate 0.03; `brief_checks.csv` records this difference.
The generator also writes `ReviewAdjustedTransitionExact`, used in the final
paper's comparison of adjusted exact fractions during and after grokking.

`seed_phase_means.csv` contains the Hodge phase means and energy-removal means;
`projection_seed_means.csv` contains projection and scale diagnostics averaged
within each seed and phase. `seed_contrasts.csv`, `contrast_summary.csv`,
`reproduction_comparison.csv`, `macro_values.csv`, and `brief_checks.csv` are
regenerated from those inputs and the historical contrasts. Fractions describe
the analysed PCA subspace, not the full activation-space Hodge decomposition.
These derived CSVs, the probe-provenance CSV, and generated TeX are excluded
from version control. Running the commands above recreates them locally.

The new macro script requires pandas, included in the development dependencies.
Optional `--data-dir path/to/camera_ready_data` imports the source CSV layout;
`--output-dir` selects the generated TeX directory. The default is `generated/`.
No compute-service configuration, private review notes, or raw activations are
needed for the compact-data workflow.

### Recompute from training

Train the canonical model when activation snapshots are unavailable:

```powershell
python reproducibility/Grokking/Training/01_train_reproducible.py
```

Run the paper analysis stack:

```powershell
python reproducibility/Grokking/Pipelines/main_charts.py
```

Use `--dry-run` to inspect the planned tasks without requiring activation data.

The portable eight-run sweep is configured in
`reproducibility/Grokking/config/seed_sweep.json`; its relative paths resolve from the repository
root. It trains any missing runs, executes the Hodge robustness task through the
main pipeline, and regenerates the cross-seed outputs:

```powershell
python reproducibility/Grokking/Pipelines/seed_sweep.py
```

For fresh outputs stored at the configured run paths, the reporting-only step is:

```powershell
python reproducibility/Grokking/Analysis/12_hodge_cross_seed_summary.py `
  --config reproducibility/Grokking/config/seed_sweep.json
```

The full run creates 51 activation snapshots per seed and is compute- and
storage-intensive. Use `--dry-run` first to inspect all eight runs and tasks.

## Validation

Run all regression tests, including real DiffusionGeometry calibration of exact,
coexact, and harmonic fields:

```powershell
python -m unittest discover -s reproducibility/tests -v
```

Persist the synthetic calibration result with:

```powershell
python reproducibility/Grokking/Validation/01_synthetic_hodge.py
```

Run the empirical Hodge sensitivity sweep over probe subsets, one-at-a-time
PCA/kNN/basis changes, and a correspondence-permutation null with:

```powershell
python reproducibility/Grokking/Analysis/11_hodge_robustness.py
```

The `GROKKING_HODGE_SWEEP_*` environment variables can reduce or expand this
sweep without editing the analysis source.

## Software versions

- Python 3.11 or newer; continuous integration uses Python 3.12.
- TransformerLens 2.17.0 for the saved training runs.
- `numpy>=2.1,<2.6`, `scipy>=1.15,<1.18`, `matplotlib>=3.9,<3.11`, and
  `scikit-learn>=1.6,<1.9`.
- DiffusionGeometry commit `f5dc795557d07b32795c0bb6bedf465246d999eb`.
- The camera-ready manuscript is provided as a PDF with its checksum in `papers/README.md`.

The PDF's activation-position wording and two archived model-seed fields need
the qualifications documented in
[`PROVENANCE.md`](PROVENANCE.md#manuscript-and-training-provenance). The historical
records are preserved; a fresh training run does not verify those old fields.

The authoritative dependency constraints are in `pyproject.toml`; the exact
training-library version is also recorded in every saved `training_seed*.json`.

Historical BW cache provenance and the comparison command are documented in
`reproducibility/PROVENANCE.md`. GitHub Actions runs linting, compilation, tests,
the real Hodge calibration, and a pipeline dry run on every push and pull request.

## Script map

- `Training/01_train_reproducible.py`: modular-addition training and activations.
- `Analysis/01_velocity_hodge.py`: pointwise velocity Hodge decomposition.
- `Analysis/02_effdim_pca.py`: effective dimension and Fourier diagnostics.
- `Analysis/03_eigenvalues.py`: diffusion-operator eigenspectra.
- `Analysis/04_resolvent_bw.py`: consecutive global resolvent BW distances.
- `Analysis/05_heat_kernel.py`: heat-kernel BW distances.
- `Analysis/07_circular_coords.py`: circular-coordinate recovery.
- `Analysis/09_probe_subset_robustness.py`: probe-subset robustness; saves `09_probe_subset_robustness.json`.
- `Analysis/10_event_study.py`: seed-aligned event study.
- `Analysis/11_hodge_robustness.py`: Hodge parameter, subset, and null checks.
- `Analysis/12_hodge_cross_seed_summary.py`: eight-seed inference, phase sensitivity, and generated paper tables.
- `Analysis/13_hodge_review_controls.py`: PCA retention and removal of global translation and scaling.
- `Analysis/14_review_controls_macros.py`: camera-ready statistics and tables from compact CSVs.
- `Validation/`: synthetic calibration and numerical-provenance audits.
