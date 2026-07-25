# peek_notes — falcon_h2_t5 (for the future loader)

Inspected session: `raw/000950/sub-T5-held-in-calib/sub-T5-held-in-calib_ses-20220608.nwb`
(read-only, via `data/baseline_nondegen/peek.py`). All 47 files share this structure.

## File → session mapping
- Path pattern: `raw/000950/sub-T5-<split>/sub-T5-<split>_ses-YYYYMMDD.nwb`
  where `<split>` ∈ {`held-in-calib`, `held-in-minival`, `held-out-calib`}.
- Session date = `ses-YYYYMMDD` in filename == `nwb.session_start_time` (tz -05:00).
- `nwb.identifier` e.g. `T5_2022.06.08_held_in_calib`. `nwb.subject.subject_id` encodes the
  split (`T5_held_in_calib`) — NOT a clean participant id; use the date for the day-index.

## Neural features (the thing to load)
- `nwb.acquisition["binned_spikes"]` — `TimeSeries`
  - `.data`: shape **`[n_bins, 192]`**, dtype **float32**, unit "int" (spike COUNTS per bin).
  - **bin width = 20 ms** (constant; confirmed from `.timestamps` deltas across all files).
  - `.timestamps`: shape `[n_bins]`, seconds — use to align to trials.
- `nwb.acquisition["eval_mask"]` — `TimeSeries`, `.data` bool `[n_bins]`. True where the
  benchmark scores; use to select valid decode windows.
- No `nwb.units` table, no processing modules, no electrodes table, no devices populated —
  channels are just the 192 columns of `binned_spikes` (no per-channel geometry provided).

## Trial structure + targets
- `nwb.trials` (a `TimeIntervals`), columns: **`start_time`, `stop_time`, `cue`, `block_num`**.
  - `start_time`/`stop_time`: seconds, align to `binned_spikes.timestamps`.
  - **`cue`**: the prompted sentence string, words joined by `>` and terminated by `~`,
    e.g. `their>patient>was>still>alive...deteriorating>visibly~`. **Decodable target =
    the character sequence of `cue`** (strip `>`/`~` or treat them as space/end tokens).
    This is the T15-phoneme analog.
  - `block_num`: integer block id within the session.
- One `nwb.trials` row = one sentence. Character-level targets must be derived from `cue`.

## Loader hints
- Feature matrix per session: `X = binned_spikes.data[:]` → `[n_bins, 192]`; z-score
  per-channel per-block (T15-style rolling/blockwise normalization) — re-derive, do not
  assume any normalization is baked in (values are raw counts).
- Segment trials with `searchsorted(binned_spikes.timestamps, [start_time, stop_time])`.
- Day-index = ordinal of unique session date; span 2022-05-18 (day 0) → 2023-10-09 (~509 d).
- Use `eval_mask` to restrict to scored bins if matching benchmark conditions; otherwise the
  full session is usable for drift geometry.
- 192 channels are fixed and identical across sessions — no channel-matching needed, but the
  realignment map is still parameterized to d=192 (its own dim), per BASELINE_DATA_PLAN §5.
