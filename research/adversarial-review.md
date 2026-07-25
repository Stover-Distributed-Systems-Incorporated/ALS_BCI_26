# Red Team #2 — Pre-real-trials adversarial review of the v3.3 instrument (2026-07-07)

Four independent reviewers, each reading the actual code + calibration CSVs + literature, run
before applying the validated closed-form aligner to real T15 sessions. **Consolidated verdict:
GO-WITH-FIXES → effectively NO-GO for real trials; NO-GO for the neurodegeneration headline on
this data.** The project was wrapped as a negative result on the strength of this review (see
`EXPERIMENT_LOG.md` §7.9 and `writeup/the-reader-not-the-book.md`).

---

## Consolidated synthesis

**The three independently-sufficient reasons not to proceed:**

1. **The instrument fails silently in the deployment regime (empirically demonstrated).** The
   robustness reviewer *ran* the deferred stress test (`redteam_realregime.py`,
   `redteam_breakage_stress.py`). Forced-alignment frame agreement collapses 93%→~30% as F0
   breakage rises 10%→67% PER; a pure recoverable rotation can only *produce* ≤47% PER, but real
   sessions are 62–72%, so real breakage is non-rotational and an orthogonal map cannot recover it.
   On a realistic rotation⊕partial-loss transform at 56% PER (truth ≈ half recoverable) the
   instrument reported **negative** recovery and its EM iteration **diverged**; the "honesty guard"
   inverts at real PER. Validated regime and real regime are **disjoint**.

2. **There is ~no content-loss to find in this window.** The same participant, with ordinary
   recalibration, sustains very high accuracy across the span (≈97.5%/8.4 mo, NEJM 2024; higher in
   later follow-up). Recalibration recovering the accuracy ⇒ the information was in the recording
   throughout ⇒ within-window content-loss ≈ 0; any residual is artifact. Genuine ALS content-loss
   appears years later (Pels 2019), beyond T15's ~20 months.

3. **Precedent + framing.** Method = rediscovery of Degenhart 2020 (subspace-orthogonal alignment→
   frozen decoder) + Williams 2021 (Procrustes on class means). Reader-vs-book framing is a
   category error for motor-*encoder* cortex whose biological downstream "reader" is bypassed by the
   BCI.

**Cross-cutting instrument flaws (would matter even if 1–3 didn't):** the headline "100%
content-rotation recovery" is partly **circular** (plant subspace ⊆ aligner subspace by
construction; rank-cap = plant dimension); the recovery-fraction **denominator is undefined on real
data** (no un-drifted "base"; real floor ≈12.3%, not 7.3% — report bounds, not point estimates);
the 52–57% full-rotation **ceiling lands in the ambiguous zone** so mid-range readings can't be
interpreted; **no statistical inference** (single seed, no null band); the orthogonal/no-bias map
**can't represent** gain/offset/dead-channel drift (empirically, a late session shows ~1 z-unit
residual offset the map charges to "content-loss"); missing controls (held-out-phoneme CV for
re-orient-vs-re-learn, electrode/channel-death controls, floor placebo, drift-scaling, negative
controls, unsupervised alignment); baseline zero-point mis-specified (use the participant's own
early window; slopes are not rig-invariant).

**Strongest honest claim the finished experiment could have supported (reviewer 4):** *"In one
person with ALS over ~20 months, a synthetic-ground-truth-calibrated, information-preserving
estimator shows that a lower-bounded fraction of a frozen speech-decoder's large accuracy loss can
be undone by re-aiming the neural readout — consistent with recoverable representational drift
rather than information loss — with an upper-bounded irrecoverable residual; a methods contribution
plus a single-system proof-of-concept, not evidence that neurodegeneration in general is readout
failure."*

---

## Reviewer 1 — Estimator validity

**MAJOR findings.**
- **F1 Circularity.** The plant `R_content` rotates within `span(Qc)` where `Qc` = SVD of anchor
  class means; the aligner's subspace is built from the same anchor class means. So the aligner
  provably searches the plant's subspace → ~100% recovery guaranteed by construction (and it
  overshoots: recovery 100.3%, 101.5%). "content_rotation 100%" is a self-consistency check, not
  validity. Fix: plant in subspaces at controlled principal angle to `span(CM_anchor)`; require
  graceful degradation.
- **F2 Rank-cap = plant dim = #phonemes = teaching to the test.** `r_c` is just the count of used
  phoneme classes (permissive `1e-6` threshold), not a measured intrinsic dim (participation ratio
  is ~150–195). Instrument is identity outside the ≤40-d class-mean span → any real drift recruiting
  new dims is misread as content-loss. The "52–57% full-rotation worst case" is actually the
  *expected* real geometry.
- **F3 Recovery-fraction denominator undefined on real data.** `base` = anchor 7.28% has no analog
  on a real future session; floor sessions already sit at 12.3%; the fraction's variance explodes
  near the floor. Report absolute PER-points + per-session operational floor + gap guard + CIs.
- **F4 Forced-alignment never tested at real PER** (calibration ≤20%; real 62–72%).
- **F5 Ill-posed:** ~780 orthogonal params from ~40 points in 40-d (sample ≈ dimension) → overfit
  regime; regularize + phoneme-held-out CV.
- **F6 Researcher DoF:** v1→v3.3 tuned until calibration passed; rank-cap pinned to plant dim; pass
  bar chosen post hoc. Pre-register plant family + thresholds; add an un-tuned/real held-out plant.
- **F7 No inference:** single seed, no null band; content-loss "recovers" 29% = false-positive
  floor; usable dynamic range a narrow ~30–55%.

**MINOR:** orthogonality biases toward content-loss (real drift non-orthogonal). **NITPICKS:** `r_c`
misnamed "content dimension"; reframe full-rotation as expected not worst-case.

**Literature:** Procrustes-contamination/overfitting when fit-subspace overlaps evaluation;
Degenhart 2020 (domain-standard, but validated on *real* held-out days); Williams 2021; Elsayed &
Cunningham 2017 (surrogate nulls); high-dim CCA overfitting (dim≈n → sample directions don't track
population). **Overall:** implementation sound + standard; calibration methodology validates the
estimator inside its own construction, at sample≈dimension, with no null/CIs, never in-regime.

**Verdict:** GO-WITH-FIXES; currently NO-GO for any headline. Need F1 (off-subspace plants), F3
(operational floor + absolute PER + gap guard), F4 (real-PER calibration), F7 (multi-seed CIs +
projection-as-null) at minimum.

---

## Reviewer 2 — Inference / claims / experimental design

**MAJOR findings.**
- **Re-orient vs re-learn confound not closed; the decisive control is missing.** The alignment
  uses labels, so a supervised orthogonal map is observationally a constrained *re-learned* readout.
  Orthogonality licenses "no information added," not "same reader re-aimed." Fix: **held-out-phoneme
  cross-validation** — fit the map on half the phonemes, measure recovery on the held-out half; a
  true global re-aim recovers held-out phonemes ≈ as well; re-learning doesn't. Add an unsupervised
  alignment cross-check (NoMAD-style) and the fitted-vs-measured principal-angle check on real
  sessions.
- **The 52–57% full-rotation ceiling breaks the "residual = content-loss" reading.** A pure,
  zero-content-loss rotation recovers only ~55%, so a real ~55% reading is formally indistinguishable
  between "100% readout-failure" and "50/50." Report recovery as a **lower bound** on readout-failure
  and residual as an **upper bound** on content-loss; bracket against both ceilings.
- **Forced-alignment bootstrap unvalidated at real PER, and its failure mimics content-loss** (low
  recovery on late sessions = both instrument breakdown *and* the content-loss prediction).
- **Baseline subtraction invalid as designed** (species/task/breakage mismatch); match on breakage
  level not calendar time; promote a within-ALS electrode-degradation control.

**MINOR→MAJOR:** the "rotation" signature partly benign day-state (anchor already 36–45° at 8% PER);
floor placebo + drift-scaling are load-bearing. **MINOR:** negative-control battery not ported to
v3; n=1 + keep the essay/dementia framing quarantined from the ALS result.

**Literature:** Ritchie/Kaplan/Klein 2019 (decoding ≠ the region uses the info); NoMAD (unsupervised
alignment = the missing clean control); Gallego 2020 (realignment implies a stable manifold — the
zero-point that must be subtracted); counterfactual identifiability (recovery = lower bound only);
Rainey 2020 (decoding-overclaim norms).

**Verdict:** GO-WITH-FIXES. Close (1) re-orient/re-learn control, (2) bound against ceilings, (3)
real-PER forced-alignment test, (4) breakage-matched baseline before any real reading is trusted.

---

## Reviewer 3 — Prior art + neuroscience (deep literature)

**MAJOR findings.**
- **Rediscovery.** Degenhart 2020 (*Nat Biomed Eng*): subspace-restricted **orthogonal** alignment
  → fixed decoder, justified by "coordinate system up to a rotation" — structurally identical.
  Williams 2021 (NeurIPS `netrep`): orthogonal Procrustes on **class means** after PCA to a common
  subspace — the exact operator. The only unclaimed detail: CTC-forced-aligned phoneme class-means as
  correspondences in a speech iBCI (incremental label-source substitution). Position as
  application/recombination; benchmark on FALCON.
- **Content-loss residual contradicted by the dataset's own ground truth.** T15 with recalibration:
  97.5%/2.5% WER over 8.4 mo (Card 2024, NEJM); sustained high accuracy in later follow-up. So the
  frozen decoder's lost information is still in the recording → within-window content-loss ≈ 0; the
  reported residual is a budget/instrument artifact. Real content-loss appears ~6 yr out (Pels 2019).
- **Electrode/channel-death confound.** An orthogonal map preserves rank → dead channels' unique
  contribution lands in the "content-loss" residual; redundant contribution is over-credited as
  "recovered rotation." Missing cheap controls: active-channel count, per-channel SNR, stable-channel
  ablation, rank spectrum, residual-per-channel. Use neutral term "recording nonstationarity."
- **Category error.** Motor/speech cortex is an *encoder*; the biological "reader" that degenerates
  (corticospinal→α-motoneuron) is downstream and *bypassed* by the BCI. ALS hyperexcitability
  *changes the code* → "recoverable ⇒ intact" would misclassify disease-driven remapping as benign.
- **Heavily precedented** (~92% of iBCI studies recalibrate; Gallego 2020).
- **Baseline weak/mis-specified.** Gallego is a *stability* result (near-flat slopes = floor, not
  scale); PR-slope and principal-angle-slope are **not** rig-invariant (contra BASELINE_DATA_PLAN
  §5). Use the participant's own early window as primary zero-point; FALCON H2 is *handwriting*
  (T5, SCI) not speech — a rig/timescale match only.

**MINOR:** geometry-rotation vs ladder-rotation circularity; PR collapse decoupled from decodability
(not a content-loss signature); frozen decoder is an artificial constraint; estimator validated only
in mild-breakage regime.

**Verdict:** GO-WITH-FIXES for a narrow methods/estimator contribution; **NO-GO for the
neurodegeneration lift on this data.** Before any trial: drop the metaphor; add electrode controls;
replace macaque-reach baseline with the participant's own early window + FALCON H2/H1 with matched-k
shuffle-normalized ordinal statistics; stress-test at 60–70% PER + non-rigid + channel-dropout.

---

## Reviewer 4 — Real-data robustness (ran the in-regime test)

Added `redteam_breakage_stress.py` and `redteam_realregime.py` (+ CSVs/logs). Verified the code path:
`class_means()`→`logits_batch()`→ frozen `fixed_F0`; on iteration 0 the alignment is driven by the
raw broken decoder; `procrustes_sub` is strictly orthogonal, no bias term.

**MAJOR findings (measured).**
- **F1 Forced-alignment collapses with PER.** iter-0 frame agreement vs induced PER: 93%@9.6% →
  74%@19% → 62%@30% → 54%@38% → 45%@47% → **30%@67%** → 7%@94%. Calibration passed at 20.6% (~74%);
  real sessions at 62–72% → ~30%.
- **F2 A recoverable rotation can't reach real breakage.** A pure content-subspace rotation even at
  88° only breaks F0 to 47.1% — below the mildest real session (48.5%). Geometry: floor already 40.7°
  / 12.3% PER; future sessions add ~20° net rotation but PER jumps to 62–72% with 33% PR collapse →
  real breakage is **non-rotational**.
- **F3 Decisive in-regime test.** Content rotation (80°) ⊕ destroy 20/40 content dims, scaled to
  F0=56% (truth ≈ half recoverable): recovery **−1% → −6% → −6%** (labels recoverable content
  "content-loss," makes PER worse) while alignment agreement **falls 27%→20% (EM diverges)**. Silent,
  confident, wrong.
- **F4 Honesty guard inverts.** At real PER, projection recovery *rises* with iteration (k=70:
  23%→27%; k=50: 20%→23%) instead of falling as in calibration (29%→12%).
- **F5 Non-rigid drift mislabeled.** Per-channel offset (std 2.0) → F0 94.5%, recovery 0% (map has no
  bias). Diagonal gain / 128 dead channels barely dent F0 (9.6%) yet spuriously "recover" 20–25%.
  Empirically, the late session 2025-03-14 shows ~1 z-unit residual per-channel offset surviving
  block-z-scoring (p95 ≈ 1.09 vs anchor 0.35) — an offset-driven decay slice would be misread as
  content-loss.

**MINOR:** stale anchor subspace + corpus/sentence/SNR nuisances (calibration held trials fixed);
EM "rescue" only works when content is truly intact with valid gold timing.

**Literature:** Kürzinger 2020 (CTC-segmentation discards alignments below ~0.22 confidence — real
regime is below that floor); Zhu 2024 (CTC peakiness makes "mean feature over aligned frames"
ill-defined even at best case); Zeyer 2021 (CTC can converge to peaky 100%-error fixed points);
Rousso 2024 (aligners degrade sharply out-of-domain); Arazo 2020 (pseudo-label confirmation bias =
the F3 EM divergence); BrainGate/Hochberg 2025 + Degenhart 2020 (chronic drift is non-rigid; the
method's ancestor mean-centers first); Gallego 2020 (strongest opposing evidence — much long-horizon
drift *is* a recoverable linear re-embedding, but only with good units + reliable labels, never at
62–72% PER).

**Verdict:** GO-WITH-FIXES, bordering NO-GO — do not report any real-session split until the
instrument passes a **real-PER mixed-ground-truth calibration** (plant rotation at the measured ~20°
net drift ⊕ known rank-k loss ⊕ known ~1 z-unit offset, scaled to break F0 to 62–72%, require correct
readback in both directions + floor placebo). Their case M is a first instance and it already fails.
Repairs needed first: alignment-confidence abstain gate; bias/scale-augmented map; per-session
alignment-quality diagnostic reported with every number.
