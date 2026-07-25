# VALIDATION — falcon_h2_t5

**STATUS: ACCEPTED (as bonus rig-matched human-SCI control).**
Overall: 7 MUST-HAVEs PASS outright; **#6 passes at character-target granularity and FAILS at
sentence-trial granularity** (see below). Because T15's decodable unit is the *phoneme within
continuous attempted speech* (CTC sequence decoding) — not a discrete trial — the character-
level reading is the apt analog, so this is treated as ACCEPTED rather than REJECTED. The
sibling `gallego_m1pmd_nhp` is the unambiguous all-gates-PASS primary; keep this as the
human-SCI rig match (§4 "bonus" outcome).

## §3 MUST-HAVEs

1. **Intracortical microelectrode spiking data — PASS.** `acquisition/binned_spikes`,
   shape `[n_bins, 192]`, per-channel spike counts from two 96-ch Utah arrays. Not
   EEG/ECoG/LFP.
2. **Non-degenerative subject — PASS.** T5 is a **C4 (AIS-C) spinal cord injury** participant
   (Willett et al. 2021, *Nature*). Spinal lesion; recorded precentral motor cortex intact.
   No ALS/MND/PD/AD/HD/stroke. No degenerative split exists (all groups are the same T5).
3. **One chronically-implanted array, stable across span — PASS.** Same two chronic 96-ch
   Utah arrays (192 ch) reported in every session file across the full 17-month span;
   channel count constant = 192 in all 47 files.
4. **Longitudinal ≥10 sessions ≥3 months — PASS (also meets preferred ≥20/≥12mo).**
   26 unique session dates spanning 2022-05-18 → 2023-10-09 ≈ **16.7 months**.
5. **One consistent repeated task — PASS.** Attempted handwriting / sentence-copy every
   session (`experiment_description: "handwriting with prompted sentences"`).
6. **≥ ~50 trials/session — PARTIAL (character-level PASS, sentence-level FAIL).**
   - Sentence trials: **0/47 files ≥ 50** (max 48; held-in-calib 12–48, held-out-calib = 3).
   - Character targets (decodable symbols within the continuous attempt, the T15-phoneme
     analog): **45/47 files ≥ 50**, median 133, max 2950. The 2 exceptions are tiny
     `held-in-minival` stubs (2 sentences).
   → Adequate for drift analysis at character granularity; NOT if a discrete ≥50-trial
     count is strictly required. This is the one item the adversarial panel did not
     stress-test; verified here empirically.
7. **Openly & programmatically downloadable — PASS.** DANDI `OpenAccess`/CC-BY-4.0;
   `dandi download 'DANDI:000950/draft'` fetched all 47 assets anonymously (no auth/embargo).
8. **Per-channel per-bin features accessible — PASS.** `binned_spikes` = per-channel 20 ms
   spike counts (float32). Note: pre-binned at 20 ms; raw spike times NOT included, so
   cannot rebin finer than 20 ms (fine for drift geometry; adequate for T15-style
   z-scored feature re-derivation at 20 ms).

## STRONGLY PREFERRED items
- Discrete/condition-structured task: **partial** — handwriting is a discrete-symbol
  *sequence* task (closer to T15's phoneme classification than pure kinematics), but not a
  finite small target set.
- Longest span: 16.7 months — good; shorter than Gallego's ~36 months.
- Human SCI rig-match to T15: **YES** — this is the reason to keep it alongside the NHP set.
- Documented channel count / bin width / per-session dates: **YES** (192 ch, 20 ms, dates
  in every filename + `session_start_time`).

## Risks / caveats
- **Draft version only.** `000950` has no immutable published version tag; content could in
  principle change. Per-asset SHA-256 are recorded by dandi under `raw/000950/.dandi/`
  — pin against those. (Recorded at download 2026-07-07.)
- **20 ms pre-binned**, not raw spike times — cannot go finer.
- **Held-out-calib sessions are deliberately tiny** (3 sentences) for few-shot recalibration,
  so trial counts are intentionally uneven across the span; weight sessions accordingly.
- Single subject; 192 ch vs T15's ~256; handwriting vs T15's speech — all cross-rig
  differences that are expected and handled downstream, not rejection reasons.
