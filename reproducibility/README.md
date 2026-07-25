# Reproducibility guide

This repository contains lightweight source code, derived tables, figures, protocols,
and provenance. It deliberately excludes neural recordings, trained model weights,
credentials, caches, and logs.

## 1. Clone the foundations

```bash
git submodule update --init --recursive
```

The pinned submodules provide the original training and decoding implementations:

- `foundations/nejm-brain-to-text` at `980a5b7`
- `foundations/speechBCI` at `522a960`

## 2. Restore public data

The complete pre-purge provenance record lives in
[`data-provenance/`](data-provenance/RESTORE_DATA.md). It contains:

- direct Dryad file-stream links for every T12 and T15 source archive;
- the T15 dataset DOI;
- pinned DANDI identifiers and download commands for three comparison datasets;
- preserved source manifests and validation notes;
- `SHA256SUMS`, covering all 687 files in the removed local data tree.

Restore the data beneath a local `data/` directory. That directory is ignored by Git.
The checksums include research-support files and local acquisition artifacts as well as
raw recordings, so a full `sha256sum -c` is expected to report missing entries unless the
entire original acquisition tree has been reconstructed.

## 3. Environment

The original T15 model code documents a Conda environment named `b2txt25`. Follow
`foundations/nejm-brain-to-text/README.md` and
`foundations/nejm-brain-to-text/model_training/README.md` for the baseline environment
and training setup.

The exploratory scripts in `code/analysis/` were run against that environment and the
project-specific data layout. They require PyTorch, NumPy, SciPy, pandas, h5py, and the
utilities from the pinned NEJM repository. Plot generation additionally uses Matplotlib,
Seaborn, and Plotly.

Hardware used by the upstream baseline documentation: Ubuntu 22.04, two RTX 4090 GPUs,
and 512 GB RAM. Smaller evaluation and plotting tasks do not require the full training
configuration.

## 4. Analysis path

The concise path through the project is:

1. `code/analysis/train_fixed.py` — train the shared-input frozen reader.
2. `code/analysis/fixed_eval.py` — measure forward-in-time phoneme error.
3. `code/analysis/diagnostics_geometry.py` — model-free geometry diagnostics.
4. `code/analysis/align_v3_3.py` — closed-form subspace Procrustes instrument.
5. `code/analysis/planted_calibration.py` — known-transform calibration.
6. `code/analysis/redteam_realregime.py` — realistic high-error stress test.
7. `code/make_figures.py` — regenerate the static research-note figures.

The derived figure inputs are committed under `results/data/` so the reported plots can
be inspected without redistributing participant recordings.

## 5. Integrity checks

Verify the archived data record itself:

```bash
cd reproducibility/data-provenance
sha256sum -c RECORD_SHA256SUMS
```

Inspect the repository for accidentally tracked bulk data:

```bash
git ls-files | grep -E '\\.(nwb|h5|hdf5|mat|pkl|pt|pth|ckpt|safetensors|zip|tar\\.gz)$'
```

The command should produce no output.
