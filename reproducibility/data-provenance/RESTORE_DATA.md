# ALS Translation Test data — restoration record

This record was made immediately before removing the project's `data/` directory.
`SHA256SUMS` contains SHA-256 digests for every removed file, with paths relative to
that directory. After restoration, verify with:

```bash
cd /path/to/restored/data
sha256sum -c /path/to/ALS_BCI_26/reproducibility/data-provenance/SHA256SUMS
```

## ALS datasets — Dryad

Direct per-file links (the file-stream endpoint used for the original download):

### T12 — *A high-performance speech neuroprosthesis*, version 4

| File | Direct download URL |
| --- | --- |
| `t12/README.md` | https://datadryad.org/downloads/file_stream/2547377 |
| `t12/competitionData_readme.txt` | https://datadryad.org/downloads/file_stream/2547362 |
| `t12/derived_readme.txt` | https://datadryad.org/downloads/file_stream/2547357 |
| `t12/diagnosticBlocks_readme.txt` | https://datadryad.org/downloads/file_stream/2547358 |
| `t12/sentences_readme.txt` | https://datadryad.org/downloads/file_stream/2547361 |
| `t12/tuningTasks_readme.txt` | https://datadryad.org/downloads/file_stream/2547363 |
| `t12/diagnosticBlocks.tar.gz` | https://datadryad.org/downloads/file_stream/2547371 |
| `t12/tuningTasks.tar.gz` | https://datadryad.org/downloads/file_stream/2547373 |
| `t12/competitionData.tar.gz` | https://datadryad.org/downloads/file_stream/2547369 |
| `t12/derived.tar.gz` | https://datadryad.org/downloads/file_stream/2547370 |
| `t12/sentences.tar.gz` | https://datadryad.org/downloads/file_stream/2547372 |

The T12 README says Dryad is the sole source. Its release version is recorded there as
version 4. The files above are the exact source endpoints saved in the original project
download script.

### T15 — *An accurate and rapidly calibrating speech neuroprosthesis*

Dataset landing page: https://doi.org/10.5061/dryad.dncjsxm85

| File | Direct download URL |
| --- | --- |
| `t15/README.md` | https://datadryad.org/downloads/file_stream/4150353 |
| `t15/t15_personalUse.pkl` | https://datadryad.org/downloads/file_stream/4150347 |
| `t15/t15_copyTask.pkl` | https://datadryad.org/downloads/file_stream/4150348 |
| `t15/t15_pretrained_rnn_baseline.zip` | https://datadryad.org/downloads/file_stream/4150349 |
| `t15/t15_copyTask_neuralData.zip` | https://datadryad.org/downloads/file_stream/4150350 |

## Non-degenerative baseline datasets — DANDI

Install the DANDI client in a suitable environment, then run the pinned commands below
from the intended `raw/` output directory. The local provenance and validation notes are
preserved in `source-manifests/`.

```bash
# FALCON T5: the source was a mutable draft when downloaded.
dandi download -o baseline_nondegen/falcon_h2_t5/raw -e refresh 'DANDI:000950/draft'

# Gallego / Perich / Miller: immutable version.
dandi download -o baseline_nondegen/gallego_m1pmd_nhp/raw -e refresh 'DANDI:000688/0.250122.1735'

# LINK: immutable version.
dandi download -o baseline_nondegen/link_n_nhp/raw -e refresh 'DANDI:001201/0.251023.2336'
```

Dataset pages:

- https://dandiarchive.org/dandiset/000950/draft
- https://dandiarchive.org/dandiset/000688/0.250122.1735
- https://dandiarchive.org/dandiset/001201/0.251023.2336

The FALCON source was explicitly a draft, so its source cannot be made immutable from
this local record; use `SHA256SUMS` to identify any changed content after re-download.
