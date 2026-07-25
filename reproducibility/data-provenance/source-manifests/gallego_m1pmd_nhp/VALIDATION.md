# VALIDATION — gallego_m1pmd_nhp

**STATUS: ACCEPTED — PRIMARY baseline. All 8 §3 MUST-HAVEs PASS.**
Evaluated on the **sub-C center-out (CO)** series. This is the definition-of-done dataset
(§9): it passes every hard gate cleanly, including #6 where FALCON is borderline.

## §3 MUST-HAVEs (sub-C, center-out)

1. **Intracortical microelectrode spiking data — PASS.** `nwb.units` = sorted spikes:
   cols `[spike_times, electrodes, waveforms]`, e.g. session 2013-10-03 has 71 units,
   unit0 has 2895 spike_times. Recorded from 96-ch Utah array(s). Not EEG/ECoG/LFP.
2. **Non-degenerative subject — PASS.** `species: Macaca mulatta`, healthy rhesus macaque
   (Monkey C). Long-term-stability study on intact cortex; no ALS/MND/PD/AD/HD/stroke.
   (The adversarial "prove it's degenerative" lens failed to refute — confirmed healthy.)
3. **One chronically-implanted array, stable across span — PASS (with documented inclusion
   choice).** The chronic **96-ch Utah array in M1** (`device electrode_array_M1`) is present
   in **all 53 CO sessions** across the whole span — same chronic implant, not acute, not a
   new array per day. **Caveat:** in the 2016 sessions a second chronic array
   (`electrode_array_PMd`) is additionally included, so electrode count goes 96 → 192 for
   those days. This is an *added* array, not a re-implant of M1.
   → For a **fixed-dimension** drift zero-point, restrict to either (a) the **96-ch M1-only
   sub-span 2013-10-03 → 2015-12-01 (39 sessions, ~26 months)**, or (b) the M1-array
   electrodes across all 53 sessions. Both keep a constant chronic electrode set. Not a
   rejection — it is an inclusion decision for the loader.
4. **Longitudinal ≥10 sessions ≥3 months — PASS (far exceeds; meets preferred ≥20/≥12mo).**
   Full CO span 2013-10-03 → 2016-10-21 ≈ **36.6 months, 53 sessions**. Clean 96-ch sub-span
   ≈ **26 months, 39 sessions**.
5. **One consistent repeated task — PASS.** Center-out delayed reaching every session
   (`experiment_description: "Center-out delayed reaching task"`); identical 8-target
   structure throughout.
6. **≥ ~50 trials/session — PASS (cleanly).** trials/session min **178**, median 233,
   max 1179 — **53/53 sessions ≥ 50** (even successful-only 'R' trials: min ~152).
   Decodable targets: `target_id` (8 directions), `target_dir` (radians), `result`.
7. **Openly & programmatically downloadable — PASS.** DANDI `OpenAccess`/CC-BY-4.0; immutable
   version `0.250122.1735`; `dandi download` fetched all 111 assets anonymously.
8. **Per-channel per-bin features accessible — PASS (best case).** Sorted **spike_times**
   per unit + `electrodes` mapping + `waveforms`. We bin spike times ourselves to T15's 20 ms
   and re-normalize — no inherited preprocessing, finer control than pre-binned data.

## STRONGLY PREFERRED items
- **Discrete/condition-structured task: YES** — 8-target center-out (finite-target
  classification), the closest Gallego analog to T15's phoneme classification.
- **Longest span: YES** — ~36.6 months (or ~26 months for the fixed-96ch subset); longer
  than FALCON's 17 months.
- Human SCI rig-match: NO (this is the NHP set; `falcon_h2_t5` provides the human rig-match).
- Documented channel count / bin width / per-session dates: YES (96/192 ch, spike times we
  bin, dates in filenames + `session_start_time`).

## Risks / caveats
- **Electrode-count change 96→192 in 2016** (added PMd array) — use the fixed-96ch M1-only
  sub-span for the cleanest single-dimension zero-point (see #3).
- **Unit yield varies** across sessions (38–353) and unit identity is NOT tracked across days
  (typical for chronic sorting) — bin to per-electrode/per-array features (or population
  geometry) rather than assuming stable unit identity. This is exactly the drift the analysis
  measures; the geometry comparisons (participation ratio, principal angles) are the
  rig-invariant primary metrics (§5).
- Spike **times**, not threshold-crossings/SBP — bin at 20 ms to match T15 (T15 uses TC+SBP;
  binned sorted spikes are the standard NHP analog and acceptable per §5/§8).
