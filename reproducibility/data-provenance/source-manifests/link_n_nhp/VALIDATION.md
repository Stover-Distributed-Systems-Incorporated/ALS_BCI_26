# VALIDATION — link_n_nhp

**STATUS: ACCEPTED — all 8 §3 MUST-HAVEs PASS. Closest feature-type match to T15.**
Vetted by (a) an adversarial panel (2 researchers APPROVE @0.90/0.95; all 3 refutation lenses
returned refuted=FALSE, including a dedicated re-implant hunt) AND (b) direct primary-source
inspection of the downloaded files (early/mid/late + a full 312-session scan). Both agree.

## §3 MUST-HAVEs

1. **Intracortical microelectrode spiking data — PASS.** `ThresholdCrossings` (multiunit TC,
   −4.5×RMS, integer counts) + `SpikingBandPower` (300–1000 Hz), `[n_bins, 96]` ElectricalSeries
   on two Utah arrays in M1. Not EEG/ECoG/LFP.
2. **Non-degenerative subject — PASS.** Healthy `Macaca mulatta` (Monkey N, DOB 2012-05-26),
   intact hand-area M1, no disease model. (Adversarial "prove degenerative / non-intracortical"
   lens: refuted=FALSE.)
3. **One chronically-implanted array, stable across span — PASS (decisively).**
   - **Day-post-implant axis reproduced on the files:** first session 2020-01-27 = day 349,
     last 2023-06-22 = day 1591 (implant day-0 ≈ 2019-02-12) — lands **exactly** on both
     endpoints the Chestek project page states; a single monotonic day-0 axis cannot be stitched
     from multiple implants (a re-implant resets it). Same epoch as Nason et al. 2021.
   - **Array metadata identical across ALL 312 files:** `(96 electrodes, {Lateral:32, Medial:64},
     "Hand area of M1")` — zero variation from first to last session. No swap, no re-implant, no
     channel-count change.
   - (Adversarial re-implant/array-swap lens: refuted=FALSE, "zero evidence for a swap.")
   - *Caveat:* continuity is inferred from days-post-implant + consistent metadata + study
     design, not from a stored surgery-date field or hardware serial. Expected chronic attrition
     (unit turnover / dropped channels over 3.5y) is decay of the SAME implant — the drift signal
     this dataset exists to study — not a swap.
4. **Longitudinal ≥10 sessions ≥3 months — PASS (best of all baselines).** 312 files / 303 dates
   over **~40.8 months** (day 349→1591 = 1242 days). Far exceeds preferred ≥20/≥12mo.
5. **One consistent repeated task — PASS.** One 2-DOF finger target-acquisition task throughout;
   CO (discrete) and RD (random) are cueing variants of that same task, both across the span.
   For a strictly-one-cue series, restrict to the 156 CO files.
6. **≥ ~50 trials/session — PASS (trivially).** **375 trials in every session** (312/312).
7. **Openly & programmatically downloadable — PASS.** CC-BY-4.0 OpenAccess, immutable version
   `0.251023.2336`; `dandi download` pulled all 312 assets anonymously.
8. **Per-channel per-bin features accessible — PASS (T15-exact).** Per-channel 20 ms TC + SBP on
   96 channels — the same feature family and bin width as T15 (TC + SBP, 20 ms). Best match of
   the three baselines (Gallego = sorted spikes; FALCON = binned counts).

## STRONGLY PREFERRED items
- **Discrete/condition-structured task:** YES via the 156 CO sessions (discrete finger-target
  grid).
- **Longest span:** YES — ~40.8 months, the longest of all three baselines.
- Human-SCI rig match: NO (NHP; `falcon_h2_t5` covers the human rig match).
- **Feature-type match to T15:** YES — the reason to prefer this set (TC + SBP @20 ms).
- Documented channel count / bin width / per-session dates + day-post-implant: YES.

## Risks / caveats
- #3 continuity is **inferred**, not proven by a stored serial/surgery date (see #3). If stronger
  proof is ever needed: track per-electrode impedance (`electrodes.imp`) across sessions, or read
  Temmar et al. 2025 / Nason et al. 2021 Methods for an explicit implant-history statement.
- **Chronic degradation over 3.5y** lowers signal quality in later sessions — this is the drift
  of interest; model it, don't treat channels as stationary.
- **CO vs RD** cueing variants: for a single-cue discrete series use the 156 CO files; for
  continuous kinematics use the 156 RD files.
- Draft-vs-published: we pulled the **immutable** version `0.251023.2336` (good; unlike FALCON's
  draft-only).
