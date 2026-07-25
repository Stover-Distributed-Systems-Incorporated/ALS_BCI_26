# MANIFEST — gallego_m1pmd_nhp

**Dataset:** Gallego, Perich, Miller et al. 2020, *Nature Neuroscience*, "Long-term stability
of cortical population dynamics underlying consistent behavior." Macaque M1/PMd Utah-array
reaching, recorded across up to ~3 years — the canonical non-degenerative longitudinal
stability dataset.
**Role in this project:** **PRIMARY definition-of-done baseline** (passes ALL §3 MUST-HAVEs
cleanly, including #6). The sibling `falcon_h2_t5` is the bonus human-SCI rig-match.

## Source
- **Repository:** DANDI Archive
- **Identifier:** `DANDI:000688`, immutable published version **`0.250122.1735`**
- **URL:** https://dandiarchive.org/dandiset/000688/0.250122.1735
- **License:** CC-BY-4.0, access status `dandi:OpenAccess`
- **Downloaded with:** `dandi download -o <raw> -e refresh 'DANDI:000688/0.250122.1735'`
  (dandi 0.76.6, pynwb 4.0.0, conda env `baseline_dl`)

## Subject(s) / health status
- **Non-human primates, `Macaca mulatta` (rhesus macaque), healthy.** No neurodegenerative
  disease — this is a healthy-NHP long-term-stability study; recorded cortex is intact.
- 4 subjects downloaded: **sub-C** (68 files), **sub-M** (28), **sub-T** (12), **sub-J** (3).
- **This project uses sub-C** (Monkey C) as the primary — it has the longest, densest
  single-array center-out longitudinal series.

## Array / channels
- Chronically-implanted **96-electrode Utah microelectrode arrays**.
- Monkey C: `device electrode_array_M1` = "96-electrode Utah array in M1" present in **every**
  CO session across the full span. In **2016** sessions a second `electrode_array_PMd`
  (96-ch Utah in PMd) is additionally included → 192 electrodes those days. See VALIDATION
  #3 for how this is handled (restrict to the 96-ch M1-only sub-span for a fixed-dim series).

## Task
- **Center-out delayed reaching (CO):** discrete, finite-target — 8 outer targets
  (`target_id`, `target_dir` in radians), `go_cue_time`, `result` ('R' = success). This is a
  discrete condition-structured task (§5-preferred; closest Gallego analog to T15's phoneme
  classification).
- sub-C also has 15 **random-target (RT)** sessions (continuous reaching) — not used as the
  primary series (keep for optional continuous-kinematics comparison).

## Feature type
- **Sorted single/multi-unit spikes**: `nwb.units` table with `spike_times` (seconds),
  `waveforms`, and `electrodes` (maps unit→electrode/array). 38–353 units/session.
- These are **spike TIMES** — we bin them ourselves to match T15's 20 ms bins and
  re-normalize (BASELINE_DATA_PLAN §5/§8). Finer than FALCON's pre-binned 20 ms.
- Behavior: `processing/behavior` has Position / Velocity / Acceleration time series.

## Sessions — sub-C center-out (53 sessions, ~36.6 months: 2013-10-03 → 2016-10-21)

`trials` = all reach attempts; `succ` = 'R' (successful) trials; `units` = sorted units;
`elec` = electrode count (96 = M1 only; 192 = M1+PMd in 2016).

| date | trials | succ | units | elec |
|------|-----:|-----:|-----:|:---:|
| 2013-10-03 | 193 | 159 | 71 | 96 |
| 2013-10-22 | 182 | 152 | 41 | 96 |
| 2013-10-23 | 224 | 193 | 61 | 96 |
| 2013-10-31 | 247 | 218 | 49 | 96 |
| 2013-11-01 | 280 | 246 | 41 | 96 |
| 2013-12-03 | 208 | 166 | 48 | 96 |
| 2013-12-04 | 178 | 163 | 52 | 96 |
| 2013-12-19 | 212 | 180 | 65 | 96 |
| 2013-12-20 | 233 | 198 | 67 | 96 |
| 2015-03-09 | 788 | 606 | 74 | 96 |
| 2015-03-11 | 1067 | 912 | 88 | 96 |
| 2015-03-12 | 1058 | 907 | 91 | 96 |
| 2015-03-13 | 1179 | 1039 | 86 | 96 |
| 2015-03-19 | 1155 | 1026 | 72 | 96 |
| 2015-06-29 | 295 | 179 | 49 | 96 |
| 2015-06-30 | 243 | 178 | 44 | 96 |
| 2015-07-01 | 282 | 196 | 49 | 96 |
| 2015-07-03 | 229 | 185 | 52 | 96 |
| 2015-07-06 | 221 | 184 | 46 | 96 |
| 2015-07-07 | 222 | 189 | 42 | 96 |
| 2015-07-08 | 214 | 190 | 64 | 96 |
| 2015-07-09 | 218 | 196 | 61 | 96 |
| 2015-07-10 | 231 | 203 | 55 | 96 |
| 2015-07-13 | 218 | 185 | 58 | 96 |
| 2015-07-14 | 227 | 199 | 66 | 96 |
| 2015-07-15 | 212 | 192 | 60 | 96 |
| 2015-07-16 | 207 | 191 | 61 | 96 |
| 2015-11-03 | 320 | 250 | 38 | 96 |
| 2015-11-04 | 440 | 320 | 59 | 96 |
| 2015-11-06 | 303 | 258 | 60 | 96 |
| 2015-11-09 | 210 | 175 | 65 | 96 |
| 2015-11-10 | 219 | 199 | 61 | 96 |
| 2015-11-12 | 202 | 188 | 42 | 96 |
| 2015-11-13 | 200 | 188 | 53 | 96 |
| 2015-11-16 | 201 | 169 | 55 | 96 |
| 2015-11-17 | 221 | 186 | 58 | 96 |
| 2015-11-19 | 226 | 208 | 71 | 96 |
| 2015-11-20 | 198 | 169 | 55 | 96 |
| 2015-12-01 | 219 | 189 | 53 | 96 |
| 2016-09-09 | 335 | 155 | 246 | 192 |
| 2016-09-12 | 326 | 201 | 241 | 192 |
| 2016-09-14 | 322 | 195 | 353 | 192 |
| 2016-09-15 | 291 | 182 | 309 | 192 |
| 2016-09-19 | 276 | 186 | 295 | 192 |
| 2016-09-21 | 271 | 176 | 306 | 192 |
| 2016-09-23 | 278 | 203 | 299 | 192 |
| 2016-09-29 | 253 | 209 | 188 | 192 |
| 2016-10-05 | 252 | 202 | 249 | 192 |
| 2016-10-06 | 251 | 210 | 255 | 192 |
| 2016-10-07 | 214 | 171 | 207 | 192 |
| 2016-10-11 | 239 | 199 | 242 | 192 |
| 2016-10-13 | 271 | 239 | 225 | 192 |
| 2016-10-21 | 331 | 286 | 295 | 192 |

- **trials/session:** min 178, median 233, max 1179 — **all 53 ≥ 50**.
- **Recommended clean fixed-dimension primary series:** the **39 M1-only (96-ch) sessions,
  2013-10-03 → 2015-12-01 (~26 months)** — constant electrode set, all ≥178 trials.

## Other content downloaded (not the primary series)
- sub-C: 15 RT (random-target) sessions.
- sub-M (28 files), sub-T (12), sub-J (3): additional monkeys/tasks — available for
  cross-subject checks; not validated here.

## Size on disk
- **13.2 GB total**, 111 NWB files under `raw/000688/`.
