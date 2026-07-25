# MANIFEST — falcon_h2_t5

**Dataset:** FALCON Benchmark, H2 split — Human Handwriting iBCI (BrainGate2 participant **T5**)
**Role in this project:** BONUS rig-matched human-SCI control (see VALIDATION.md). The
definition-of-done primary is the sibling dataset `gallego_m1pmd_nhp`.

## Source
- **Repository:** DANDI Archive
- **Identifier:** `DANDI:000950` (downloaded from the `draft` version — no immutable
  published version tag exists yet; see VALIDATION.md "risks")
- **URL:** https://dandiarchive.org/dandiset/000950/draft
- **License:** CC-BY-4.0 (`spdx:CC-BY-4.0`), access status `dandi:OpenAccess`
- **Underlying study:** Willett et al. 2021, *Nature* "High-performance brain-to-text
  communication via handwriting"; packaged as the FALCON (Few-shot Algorithms for
  Consistent Neural Decoding) benchmark, NeurIPS 2024 D&B.
- **Downloaded with:** `dandi download -o <raw> -e refresh 'DANDI:000950/draft'`
  (dandi 0.76.6, pynwb 4.0.0, conda env `baseline_dl`)

## Subject / health status
- **T5**, human male, age P69Y at recording. `species: Homo sapiens`.
- **Non-degenerative:** T5 has a **C4-level (AIS-C) spinal cord injury**. The lesion is
  **spinal**; the recorded **motor cortex (precentral gyrus hand-knob) is anatomically
  intact**. NOT ALS/MND/PD/Alzheimer's/Huntington's/stroke-in-recorded-area. There is no
  ALS split — all three file-groups are the same participant T5.

## Array / channels
- **192 channels** = two chronically-implanted **96-channel Utah microelectrode arrays**,
  left precentral gyrus (hand knob). Same chronic implant across the entire span.

## Task
- **Attempted handwriting**: participant attempts to write individual characters to "copy"
  a cued sentence. One repeated task across every session. Decodable target = the character
  sequence of the cued sentence (`cue` field), analogous to T15's phoneme-sequence decoding.

## Feature type + bin width
- NWB `acquisition/binned_spikes`: **per-channel spike counts pre-binned at 20 ms**
  (float32, shape `[n_bins, 192]`), plus `acquisition/eval_mask` (bool, `[n_bins]`).
- Per-channel, per-time-bin — directly usable. **Cannot rebin finer than 20 ms** (raw
  spike times are not in the public files).

## Sessions (26 unique dates, ~17 months: 2022-05-18 → 2023-10-09)

Trial counts are **sentence** trials; `chars` = summed characters across cues (the decodable
character-target count). `held-in-calib` are the substantive sessions; `held-in-minival`
(2 trials) is a validation stub for the same date; `held-out-calib` (3 trials) are deliberately
small few-shot recalibration sessions.

| date | split | sentence-trials | chars | channels | bin |
|------|-------|-----:|-----:|:---:|:---:|
| 2022-05-18 | held-in-calib | 30 | 902 | 192 | 20ms |
| 2022-05-23 | held-in-calib | 48 | 1250 | 192 | 20ms |
| 2022-05-25 | held-in-calib | 36 | 1254 | 192 | 20ms |
| 2022-06-01 | held-in-calib | 48 | 1283 | 192 | 20ms |
| 2022-06-03 | held-in-calib | 48 | 1410 | 192 | 20ms |
| 2022-06-06 | held-in-calib | 47 | 2950 | 192 | 20ms |
| 2022-06-08 | held-in-calib | 25 | 1555 | 192 | 20ms |
| 2022-06-13 | held-in-calib | 48 | 2163 | 192 | 20ms |
| 2022-06-15 | held-in-calib | 36 | 1582 | 192 | 20ms |
| 2022-06-22 | held-in-calib | 48 | 1978 | 192 | 20ms |
| 2022-09-01 | held-in-calib | 30 | 1256 | 192 | 20ms |
| 2022-09-29 | held-in-calib | 24 | 955 | 192 | 20ms |
| 2022-10-06 | held-in-calib | 24 | 1050 | 192 | 20ms |
| 2022-10-18 | held-in-calib | 24 | 1027 | 192 | 20ms |
| 2022-10-25 | held-in-calib | 23 | 1033 | 192 | 20ms |
| 2022-10-27 | held-in-calib | 24 | 1034 | 192 | 20ms |
| 2022-11-01 | held-in-calib | 24 | 1004 | 192 | 20ms |
| 2022-11-03 | held-in-calib | 24 | 1004 | 192 | 20ms |
| 2022-12-08 | held-in-calib | 24 | 1045 | 192 | 20ms |
| 2022-12-15 | held-in-calib | 12 | 485 | 192 | 20ms |
| 2023-02-28 | held-in-calib | 24 | 1043 | 192 | 20ms |
| 2023-04-17 | held-out-calib | 3 | 87 | 192 | 20ms |
| 2023-05-31 | held-out-calib | 3 | 134 | 192 | 20ms |
| 2023-06-28 | held-out-calib | 3 | 116 | 192 | 20ms |
| 2023-08-16 | held-out-calib | 3 | 109 | 192 | 20ms |
| 2023-10-09 | held-out-calib | 3 | 115 | 192 | 20ms |

(Each held-in-calib date also has a paired `held-in-minival` file with 2 sentences.)

- **Sentence-trials/session:** min 12, median (calib) ~24–48, max 48. **0/47 files ≥ 50.**
- **Char-targets/session:** min 16, median 133, max 2950. **45/47 files ≥ 50.**

## Size on disk
- **1.2 GB**, 47 NWB files under `raw/000950/`.
