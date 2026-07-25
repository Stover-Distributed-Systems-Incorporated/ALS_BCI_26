# MANIFEST — link_n_nhp

**Dataset:** "LINK" — Chestek Lab (Temmar et al., NeurIPS 2025). Chronic intracortical Utah-array
recordings from a healthy macaque (Monkey N) performing a 2-DOF finger task, spanning ~3.4 years
on **one** implant. DANDI:001201.
**Role in this project:** **Additional baseline — the closest feature-type match to T15.** It is
the only baseline whose neural features are **threshold crossings + spiking-band power at 20 ms
bins** — exactly T15's representation (BASELINE_DATA_PLAN §2). Vetted and APPROVED (adversarial
panel 0/3 refuted + direct primary-source file inspection). See VALIDATION.md.

## Source
- **Repository:** DANDI Archive
- **Identifier:** `DANDI:001201`, immutable published version **`0.251023.2336`**
- **URL:** https://dandiarchive.org/dandiset/001201/0.251023.2336
- **License:** CC-BY-4.0, access status `dandi:OpenAccess`
- **Provenance:** Chestek Lab (U. Michigan); LINK benchmark, Temmar et al. NeurIPS 2025;
  same implant epoch as Nason et al. 2021, *Neuron*.
- **Downloaded with:** `dandi download -o <raw> -e refresh 'DANDI:001201/0.251023.2336'`
  (dandi 0.76.6 / pynwb 4.0.0, conda env `baseline_dl`)

## Subject / health status
- **Monkey N**, `Macaca mulatta`, healthy male, DOB 2012-05-26. **Non-degenerative** — healthy
  NHP, intact hand-area M1, no disease model. No ALS/MND/PD/AD/HD/stroke.

## Array / channels
- **One chronic implant**: two Utah microelectrode arrays named **`Lateral`** and **`Medial`**,
  both in **"Hand area of M1"**. Released feature set = **96 channels** (Lateral 32 + Medial 64).
- **Config is byte-identical across all 312 files** — `(96, {Lateral:32, Medial:64})` with zero
  variation from the first session (2020-01-27) to the last (2023-06-22). No re-implant, no
  array swap, no channel-count change. (No separate sensory array is present in the release.)

## Task
- **Self-paced 2-DOF finger target-acquisition**: independent flexion of the **index** finger
  and the **middle-ring-pinky (MRS)** group, target positions 0 (extended) → 1 (flexed).
- Two cueing variants of the one task:
  - **CO** (center-out): discrete target grid — `index/mrs_target_position` take ~7 discrete
    levels. **156 session-files**, 2020-01-27 → 2022-12-09. (Discrete → §5-preferred; use this
    subset for a classification/finite-target analog.)
  - **RD** (random): continuous random targets (`*_target_position` continuous). **156
    session-files**, 2020-02-28 → 2023-06-22. (For a continuous-kinematics / R² analog.)
- Both variants are interleaved across the whole span.

## Feature type + bin width
- Per-channel, per-**20 ms**-bin, on 96 M1 channels, stored as `ElectricalSeries`:
  - **`ThresholdCrossings`** — multiunit threshold-crossing counts (threshold = −4.5×RMS),
    integer-valued (~0–7), shape `[n_bins, 96]`.
  - **`SpikingBandPower`** — spiking-band power (300–1000 Hz), shape `[n_bins, 96]`.
- Also per-session behavior at 20 ms: `index/mrs_position`, `index/mrs_velocity`.
- **This is the T15 feature family (TC + SBP, 20 ms)** — bin ourselves per-trial and z-score to
  match T15 (§5/§8); no self-binning of raw voltage needed (already 20 ms).

## Sessions (312 files, 303 unique dates)
- **Date span:** 2020-01-27 → 2023-06-22.
- **Days post-implant:** **349 → 1591** (implant day-0 ≈ 2019-02-12; matches the Chestek project
  page's stated "day 349 to 1591 post-implant" — reproduced on the downloaded files).
- **Trials/session:** **375 for every session** (min = median = max = 375; 312/312 ≥ 50).
- Task split: 156 CO files + 156 RD files (9 dates carry both a CO and an RD file).
- Recommended: **use all 312** (one fixed implant spans the whole range; chronic-array attrition
  IS the drift signal). For a discrete-target clean series, use the **156 CO** files.

## Size on disk
- **12.6 GB**, 312 NWB files under `raw/001201/`.
