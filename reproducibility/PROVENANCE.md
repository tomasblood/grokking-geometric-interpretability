# Numerical provenance

The historical canonical BW cache and the current source are not
byte-identical. Two changes are documented: an earlier source-export/refactor
difference and a later fix that makes the requested `k` nearest neighbours mean
`k` non-self neighbours. The manuscript uses the current, corrected output.

- Historical cache SHA-256: `dfc367293485b45e2e0f65b8589183a45732e0f70995d91c95eba9ebb57c86fe`
- Current corrected output SHA-256 (2026-09-01 clean rerun): `f635b1c861a90a82c4ff8740cc5cd07e480bdfb7be0b2e3547e0890c3191d743`
- Historical initial / transition peak / post mean: `7.656752 / 1.624915 / 0.531719`
- Current initial / transition peak / post mean: `7.335185 / 1.646549 / 0.564001`
- Historical transition-peak/post mean ratio: `3.055966`
- Current transition-peak/post mean ratio: `2.919409`
- Maximum absolute series difference: `0.865010`

The numerical values are therefore not interchangeable. Both versions support
the narrower qualitative conclusion that the transition peak exceeds the
post-grokking mean, while all manuscript point estimates must be read from the
current corrected output. The provenance verifier reports numerical stability
and conclusion stability separately so that numeric drift cannot be mistaken
for exact reproduction.

Audit two files with:

```powershell
python reproducibility/Grokking/Validation/02_verify_bw_provenance.py `
  --cached path/to/bw_geodesic_results.json `
  --rerun path/to/resolvent_bw_results.json `
  --output path/to/provenance_report.json
```

## DiffusionGeometry revision and numerical environment

The empirical Hodge and circular-coordinate scripts require the exact
DiffusionGeometry Git revision pinned in `pyproject.toml`:
`f5dc795557d07b32795c0bb6bedf465246d999eb`. They now fail before analysis if
the installed distribution's `direct_url.json` records any other revision.
This check matters because the same package version label can refer to
different Git checkouts.

The 2026-09-01 clean audit used Python 3.14.2, NumPy 2.4.1, SciPy 1.17.0,
scikit-learn 1.8.0, Matplotlib 3.10.8, and the pinned DiffusionGeometry
revision. The exact single-run pre-grokking component fractions showed modest
numerical drift from the archived figure under this newer scientific stack;
the transition/post ordering and the paper's primary eight-seed directional
claim were unchanged. For that reason the manuscript treats the short
pre-grokking fractions as descriptive and bases inference on the checksummed
eight-seed artifacts below.

## Eight-seed Hodge evidence

The completed per-seed Hodge records and corresponding training histories are
stored in `reproducibility/artifacts/eight_seed_hodge`. Their source execution
metadata are embedded in each JSON file, and their SHA-256 digests are recorded
in `remote_artifact_manifest_8seed.json`. Regenerate the cross-seed statistics,
CSV audit tables, LaTeX inputs, and a new output manifest with:

```powershell
python reproducibility/Grokking/Analysis/12_hodge_cross_seed_summary.py
```

The report validates the bundled files against this manifest, then validates
record uniqueness, finiteness, and component sums before calculating results.
It also validates the exact seven-setting one-at-a-time grid, equal record
counts per setting, and that permutation records occur only at the baseline
setting. The merged per-seed JSON files retain `experiment_config.knn = 10`
from one isolated execution batch; this top-level field is not the setting for
all records. The per-record `(pca_dim, knn, n_basis)` fields and the top-level
`settings` array are authoritative, include the `(10, 15, 50)` baseline, and
are what the reporting code validates and aggregates.
The permutation null contains 288 comparisons between observed and shuffled
fields at the baseline setting. For each probe subset, the random generator
draws a destination permutation for each of nine checkpoint pairs. The same
subset generators are reinitialised for each training run, so 36 permutation
index arrays are reused across eight models. These are not 288 independently
drawn permutation arrays.

## Probe selection versus analysis defaults

The portable sweep config specifies probe seed 42 for training seed 598 and
probe seed 43 for the other seven runs. Each of those seven archived training
records also explicitly records probe seed 43. The reference training record
omits this field; its probe seed 42 is recorded by the sweep config.

The archived Hodge results instead retain `experiment_config.probe_seed = 42`
for every run. This is the analysis default, not evidence that the already-saved
activation probes were generated with that seed. The Hodge analysis loads the
saved activation arrays; it does not regenerate their original probe sample.
Its random subsets are a separate operation using the recorded subset seeds.
The historical JSONs remain unchanged.

Run `python reproducibility/Grokking/Validation/03_verify_probe_provenance.py`
to check training/sweep agreement and write the compact provenance CSV. This
audit checks metadata; raw label arrays are not bundled and it does not claim
to repeat a saved-label verification.

## Manuscript and training provenance

### Activation position

The training script passes two tokens, `[a, b]`, to the model and extracts
`blocks.0.mlp.hook_post` at `[:, -1, :]`, the final input position. The
camera-ready PDF calls this the equals-token position, but the code does not
supply an equals token. The configured context capacity of three does not add
a token to the two-token input. The archived extraction metadata for the seven
additional runs also names the final sequence position.

### Historical model seeds

The current training script calls `torch.manual_seed(DATA_SEED)` before model
construction and records that value in `config.model_seed`. The archived
training JSONs contain the following discrepancy:

| Run / data seed | Archived model-seed description | Current script |
|---|---|---|
| 598, 1001, 2027, 3141, 4096, 8080 | `torch.manual_seed` uses the run's data seed | Agrees |
| 599 | `torch.manual_seed(598)` | Would use 599 |
| 777 | `torch.manual_seed(598)` | Would use 777 |

The bundled records do not establish whether the two differing descriptions
were copied from the reference run or reflect the initialisation actually used.
The current script cannot resolve that historical question. The paper's claim
that all eight model initialisations used their respective data seeds therefore
remains unverified for runs 599 and 777. Resolving this requires execution logs,
the executed training source, or initial model states for those runs.

Run identifiers, reported statistics, and the original checksummed training JSONs
are preserved. Recomputing the published aggregates is distinct from verifying
the historical model initialisations.
