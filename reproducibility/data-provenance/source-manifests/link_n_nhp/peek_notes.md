# peek_notes — link_n_nhp (for the future loader)

Inspected: `raw/001201/sub-Monkey-N/sub-Monkey-N_ses-20200127_ecephys.nwb` + a full 312-session
scan (read-only). All sessions share this structure.

## File → session mapping
- Path: `raw/001201/sub-Monkey-N/sub-Monkey-N_ses-YYYYMMDD_ecephys.nwb`.
- 312 files over 303 unique dates (9 dates have two files — one CO, one RD).
- Session date = `ses-YYYYMMDD` in filename. **Day-post-implant = (date − 2019-02-12)**; ranges
  349 (first) → 1591 (last) — use this as the drift time axis.
- `nwb.subject.subject_id = "Monkey N"`, DOB 2012-05-26, `Macaca mulatta`.

## Neural features — NOT in acquisition; reachable via nwb.objects / trials
- `nwb.acquisition` is **empty**; `nwb.processing` is empty; `nwb.units` is None.
- The features are two session-level `pynwb.ecephys.ElectricalSeries`, retrievable by name from
  `nwb.objects` (or via each trial's `timeseries` links):
  - **`ThresholdCrossings`** — `.data` shape `[n_bins, 96]`, multiunit TC counts (−4.5×RMS),
    integer ~0–7, **20 ms bins**, `.timestamps` `[n_bins]` seconds.
  - **`SpikingBandPower`**  — `.data` shape `[n_bins, 96]`, 300–1000 Hz power, 20 ms bins.
  ```python
  from pynwb.ecephys import ElectricalSeries
  es = {o.name: o for o in nwb.objects.values() if isinstance(o, ElectricalSeries)}
  tx  = es["ThresholdCrossings"].data[:]   # [n_bins, 96]
  sbp = es["SpikingBandPower"].data[:]     # [n_bins, 96]
  t   = es["ThresholdCrossings"].timestamps[:]
  ```
- `nwb.electrodes`: 96 rows, cols `[location, group, group_name, array_name, bank, pin, row, col,
  imp, filtering]`. `group_name` ∈ {`Lateral` (32), `Medial` (64)}; all `location = "Hand area
  of M1"`. `imp` = per-electrode impedance (usable to sanity-check implant continuity across days).

## Behavior (per-session, 20 ms) — also via nwb.objects / trials.timeseries
- `index_position`, `mrs_position` (flexion 0→1), `index_velocity`, `mrs_velocity` — each
  `TimeSeries` `[n_bins, 1]`, 20 ms bins (aligned to the same timestamps).

## Trial structure + targets
- `nwb.trials` cols: `[start_time, stop_time, trial_number, trial_count, run_id,
  index_target_position, mrs_target_position, target_style, trial_timeout, timeseries]`.
  - **375 trials every session.**
  - `target_style`: `'CO'` (discrete center-out grid; `*_target_position` ~7 levels) or `'RD'`
    (random continuous). A file is entirely one style.
  - `index_target_position`, `mrs_target_position`: the 2-DOF target (the decodable target).
  - `start_time`/`stop_time`: seconds → segment features via
    `np.searchsorted(es.timestamps, [start_time, stop_time])`.
  - `trials['timeseries'][i]` links each trial to the session series with a (start_idx, count)
    into `ThresholdCrossings`/`SpikingBandPower`/positions/velocities.

## Loader hints
- **Primary series = all 312 sessions** (single fixed 96-ch implant; drift axis = day 349→1591).
  For a **discrete-target classification analog**, use the **156 CO** files; targets =
  (`index_target_position`, `mrs_target_position`) quantized to the CO grid.
- Per session: `X = ThresholdCrossings.data[:]` (or SBP, or concat → 192 features) `[n_bins, 96]`;
  z-score per block (T15-style); segment into `[n_trials, n_bins, feat]` by trial times.
- **Feature dim d = 96 (TC) or 192 (TC+SBP)** — realignment map parameterized to this d, no
  matching to T15's 512 (BASELINE_DATA_PLAN §5). TC+SBP@20ms is the closest analog to T15's
  512 = 256ch×(TC,SBP)@20ms.
- Day-index = day-post-implant (unique, monotone) — ideal continuous time covariate for the
  drift-vs-time slopes (participation ratio, principal angles).
