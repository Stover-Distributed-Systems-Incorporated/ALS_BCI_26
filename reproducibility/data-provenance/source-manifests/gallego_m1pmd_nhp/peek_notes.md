# peek_notes — gallego_m1pmd_nhp (for the future loader)

Inspected session: `raw/000688/sub-C/sub-C_ses-CO-20131003_behavior+ecephys.nwb`
(read-only). All sub-C CO sessions share this structure.

## File → session mapping
- Path: `raw/000688/sub-<S>/sub-<S>_ses-<TASK>-<YYYYMMDD>_behavior+ecephys.nwb`
  - `<S>` ∈ {C, M, T, J}. **Use sub-C.**
  - `<TASK>` ∈ {`CO` (center-out, the primary), `RT` (random-target, skip for primary)}.
  - Date = `YYYYMMDD` in filename == `nwb.session_start_time`.
- `nwb.session_id` e.g. `sub-C_ses-CO-20131003`; `nwb.identifier` is a random UUID (don't use
  for day-index — use the filename date / `session_start_time`).

## Neural features (the thing to load) — SORTED SPIKES
- `nwb.units` — DynamicTable, columns **`[spike_times, electrodes, waveforms]`**.
  - `nwb.units['spike_times'][i]` → 1-D array of spike times (seconds) for unit i.
    (e.g. session 2013-10-03: 71 units; unit 0 has 2895 spikes.)
  - `nwb.units['electrodes'][i]` → DynamicTableRegion into `nwb.electrodes` (which physical
    electrode / array the unit is on) — **use this to filter M1-only vs PMd** in 2016 sessions.
  - `nwb.units['waveforms']` → mean/sample waveform per unit (optional).
- **No pre-binned features and no `nwb.acquisition` ecephys** — YOU bin the spike times.
  Recommended: 20 ms bins to match T15; per-unit or per-electrode counts, then z-score
  per-block (re-derive; nothing is pre-normalized).
- `nwb.electrodes` — 96 rows (192 in 2016), cols `[location, group, group_name, bank, pin,
  label, filtering]`. `group_name`/`location` distinguishes **M1** vs **PMd** arrays.
- `nwb.devices`: `electrode_array_M1` ("96-electrode Utah array in M1"); 2016 sessions also
  `electrode_array_PMd`.

## Trial structure + targets (discrete center-out)
- `nwb.trials` (TimeIntervals), columns:
  **`[start_time, stop_time, target_on_time, go_cue_time, target_id, target_corners,
  target_dir, result]`** (all seconds except ids/dir/result).
  - `target_id`: discrete target index (8 outer directions; some sessions log more ids).
  - `target_dir`: target angle in **radians** (e.g. 3.14159, -0.7854, 2.3562).
  - `result`: `'R'` = success/reward (filter to these for clean decode trials).
  - `go_cue_time`: movement-onset cue; align decode windows to this (e.g. go_cue → go_cue+Δ).
- One row = one reach attempt. 178–1179 trials/session (all ≥50).

## Behavior (optional, for continuous decoders / R² analog)
- `nwb.processing['behavior']`: `Position`, `Velocity`, `Acceleration` (BehavioralTimeSeries /
  Position containers) — hand kinematics, if a regression decoder analog is wanted.

## Loader hints (primary series)
- **Primary fixed-dim series = sub-C, TASK=CO, dates 2013-10-03 → 2015-12-01** (39 sessions,
  96-ch M1 only, ~26 months). Optionally extend to all 53 CO sessions but then filter units
  to M1-array electrodes so feature dim stays constant (96-ch) across the 96→192 change.
- Per session: bin `spike_times` into 20 ms bins over each trial window
  (`go_cue_time`-aligned), assemble `[n_trials, n_bins, n_features]`; feature = per-electrode
  (or per-unit) count; z-score per block.
- Day-index = ordinal of unique session date from filename.
- Realignment map parameterized to this dataset's own feature dim d (96-ch → e.g. d≈96), per
  BASELINE_DATA_PLAN §5 — no matching to T15's 512.
- Targets for the classification/error-rate analog = `target_id` (8-way); use `result=='R'`.
