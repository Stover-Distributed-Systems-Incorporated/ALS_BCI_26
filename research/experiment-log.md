# The Reader, Not the Book — an empirical probe on public ALS neural data

**Working documentation. Last updated: 2026-07-07.**
Companion files: `PLAN.md` (living plan), `PHASE1_PROTOCOL.md` (full protocol), and the
scripts under `code/nejm-brain-to-text/model_training/`.

---

## 1. The question we are trying to answer (and where it comes from)

The origin is the blog essay **"The Reader, Not the Book"**
(stoverdistributed.com/blog/neurodegeneration-readout-hypothesis). Its central claim,
the **readout hypothesis**, is a dichotomy about what is actually failing in
neurodegeneration:

- **Content-loss (the "book" is being erased):** the information itself — memories,
  intentions, the internal representation — is progressively destroyed. When behavior
  fails, it is because there is nothing left to express.
- **Readout-failure (the "reader" is breaking, the "book" is more intact than it looks):**
  the internal representation persists, but the machinery that *translates* it into
  behavior/speech degrades or drifts out of alignment. The content is still there; the
  system can no longer read it out.

The essay's provocation: if some fraction of what we call "cognitive decline" is
readout-failure rather than content-loss, then a sufficiently good **external reader**
could recover content that appears lost — and our entire picture of what a degenerating
brain still contains would be wrong.

**The scientific problem this poses:** content-loss and readout-failure produce the *same*
surface observation (the patient can't do the task). To separate them you need to (a)
observe the internal neural representation directly, over time, and (b) ask whether an
*adapted* reader can recover performance that a *fixed* reader lost. If an adapted reader
recovers it → the content was present → readout-failure. If no reader can → content-loss.

---

## 2. The constraint, and why we are using ALS speech-BCI data

The decisive experiment is a longitudinal **MEG** study in a speech-production
neurodegenerative disease (e.g. nfvPPA), with an external decoder bypassing the degraded
biological reader. We have **no MEG, no patients, no institutional standing, no budget.**
That ideal experiment is documented and parked for a future MEG-equipped lab (see
`memory/meg-nfvppa-readout-experiment.md`).

What we *can* get is public, longitudinal, single-neuron-resolution recordings from a
**degrading neural system read by a fixed artificial decoder** — exactly the "reader vs
book" setup, in a different disease:

- **T15** — Card et al., *NEJM* 2024. Intracortical speech BCI in a person with ALS.
  ~20 months of sessions (Aug 2023 → Apr 2025), 512 neural features, phoneme-level labels.
- **T12** — Willett et al., *Nature* 2023. The earlier ALS intracortical speech BCI.

Both are on Dryad; both are now fully downloaded and integrity-verified.

### 2a. The analogy, stated honestly (this is the crux the whole thing rests on)

We are **not** claiming ALS motor-speech cortex is a model of dementia. The mapping is
structural, not clinical:

| Article's construct | Our instantiation |
|---|---|
| The "book" (content/information) | Speech information present in the neural population |
| The "reader" (biological readout) | A frozen neural decoder (the fixed GRU) |
| Neurodegeneration over time | Representational drift + signal change over 20 months of ALS |
| Content-loss | Information genuinely gone — *no* decoder can recover it |
| Readout-failure | Code drifted/rotated but intact — a re-aligned decoder recovers it |

The value is twofold and we are explicit about which is which:
1. **A methods contribution that is fully valid:** a concrete, reproducible pipeline that
   *operationalizes and separates* readout-failure from content-loss on real longitudinal
   neural data. This machinery is exactly what a future MEG/dementia study would need.
2. **A proof-of-concept, analogical result:** *in this system*, we can measure how much of
   a fixed reader's failure is recoverable by low-complexity re-alignment (readout-failure)
   versus irrecoverable (content-loss upper bound). Whether that generalizes to dementia is
   explicitly **out of scope and unproven.**

The known weakness — that ALS array "drift" includes electrode micromotion, gliosis, and
impedance change, not only neural representational change — is treated as a first-class
threat, addressed by the negative-control battery (§7) and bounded in interpretation.

---

## 3. Data, splits, and hardware

- **Corpus control:** all decoding/PER is computed on **Switchboard** blocks only, to hold
  the language/content distribution fixed across time (drift, not vocabulary, is the target).
- **Features** are per-block z-scored in the released data, so any drift we measure is
  *higher-order* (covariance/geometry), not mean/scale — a conservative starting point.
- **Session splits** (`splits.json`), chosen to keep training strictly early and testing
  strictly later, with an untouched early hold-out as a no-drift reference:
  - **Anchor (11, 2023):** early sessions the fixed reader is trained on.
  - **Floor (2–3, 2023):** early sessions held out of training — the no-drift reference
    (how well a fixed reader does on *unseen but contemporaneous* data).
  - **Future-early (9, 2024)** and **Future-late (6, 2025):** the test window.
- **Hardware:** NVIDIA GB10 (Blackwell, sm_121), 128 GB unified LPDDR5X (~250 GB/s),
  aarch64, PyTorch 2.11.0+cu128. The 5-layer GRU is memory-bandwidth-bound (~40 trials/s).

---

## 4. Phase 0 — reproduce the published decoder (done)

Before any novel claim, we reproduced the Card et al. decoder to establish that our
pipeline is faithful. The released `GRUDecoder` (day-specific 512×512 input layers → 5-layer
GRU(768) → 41-class CTC, 44.3M params) reproduces at **10.20% validation PER**, consistent
with the paper. This is our sanity floor: the machinery works.

---

## 5. Phase 1 — the readout-vs-content-loss experiment

### 5.1 The fixed reader F0 (done)

The released checkpoint has **per-session input layers**, which silently re-adapt to each
day — that would *mask* drift and contaminate the whole question. So we trained an honest
**fixed reader from scratch**: a single shared input layer (`n_days=1`), trained only on
anchor-window Switchboard, then **frozen**. Every session is read through the same weights.

- Gate: best anchor-val Switchboard PER = **8.04%** — *better* than the released ~10%
  baseline, so the fixed reader is legitimate and strong, not a crippled strawman.

### 5.2 The decay curve (done) — does the fixed reader fail forward in time?

Applying frozen F0 to floor + future sessions (`fixed_eval.py` → `fixed_decay.csv`):

| Epoch | Mean Switchboard PER |
|---|---|
| Floor (held-out-early, no-drift reference) | **12.3%** |
| Future-early (2024) | **62.4%** |
| Future-late (2025) | **72.1%** |

Spearman ρ = **+0.807**, p = 0.0003; Theil–Sen slope **+10.7 PER-points/year**. The frozen
reader goes from ~8–12% error to 62–72% error. **This establishes the failure. It does not,
by itself, say why.** (Note: this uncontaminated decay is far larger than the ~8–14% seen
with the released per-session layers — confirming those layers were hiding the drift.)

### 5.3 Geometry diagnostics (done) — what *kind* of failure? (model-free)

Directly on the neural covariance (`diagnostics_geometry.py` → `geometry_stats.csv`),
independent of any decoder:

- **Rotation** — mean principal angle of each session's subspace to the anchor subspace vs
  time: ρ = **+0.845**. The code *rotates away* from the early subspace. Rotation is, in
  principle, *trackable* by an adapted reader → a **readout-failure signature**.
- **Collapse** — participation ratio (effective dimensionality) vs time: ρ = **−0.825**. The
  code *loses dimensions*. Lost dimensions cannot be recovered by any reader → a
  **content/signal-loss signature.**

So the degradation is visibly **both**. Geometry motivates, but cannot quantify in PER terms,
how much each contributes. That is what the adaptive ladder does.

### 5.4 The adaptive DOF ladder (running) — THE payoff experiment

Freeze F0. On each future session, fit a feature-realignment map **x′ = M·x + c** on a few
labeled Switchboard trials (CTC loss + ridge-to-anchor penalty λ‖M−I‖²), then score the
session's held-out val trials. The rungs vary in **two distinct properties that must not be
conflated** — parameter count (DOF) and whether the map can destroy information:

| rung | free params (DOF) | information-preserving? |
|---|---|---|
| diagonal | ~1,024 | no (can zero channels) |
| lowrank8 (I+UVᵀ) | ~8,700 | no |
| **rotation** (matrix_exp of skew) | **~131,000** | **yes** (orthogonal, invertible) |
| dense (512×512) | ~263,000 | no |

**CORRECTION (red-team, 2026-07-07):** an earlier draft called rotation "the lowest-DOF
rung." That is **wrong** — a 512×512 skew generator has 512·511/2 ≈ 130,816 free parameters,
making rotation the *second most* expressive rung. Its scientific value is that it is
**information-preserving** (orthogonal ⇒ cannot collapse or create dimensions), NOT that it is
parsimonious. So "a rotation recovers ⇒ content intact" only holds if the recovery is *not*
just a 131k-parameter supervised re-learning of a new orthogonal readout. Distinguishing those
two requires the additional controls below (label-free alignment; fitted-vs-measured angle;
planted ground truth) — the supervised CTC fit alone cannot.

**Logic of the inference:**
- Recovery by a **low-DOF** map ⇒ the information was present and merely re-oriented ⇒
  **readout-failure** (the article's "reader broke, book intact").
- Recovery *only* by the **dense** map is indistinguishable from re-learning and is **not**
  counted as readout-failure.
- The gap that **even dense cannot close** (dense PER still above the floor) is an
  **upper bound on content-loss** — information no reader recovered at this data budget.
- **Shuffled-label null:** refit with permuted labels. Real recovery must beat this;
  if the null "recovers" too, the effect is fitting slack, not information.

**Proof result (one session, day 223, F0 = 48.46% PER, N = 40 labeled trials):**

| Rung (↑ DOF) | Adapted PER | Recovered | Shuffled-label null |
|---|---|---|---|
| rotation | 36.1% → 31.5%* | **+12–17 pts** | 75–76% (worse ✓) |
| diagonal | 37.9% | +10.5 pts | 81.3% (worse ✓) |
| dense | 28.2% | +20.2 pts | 82.2% (worse ✓) |

*(rotation improves from +12.4 pts at 100 optimization steps to +17.0 at 150 — the headline
run uses 150.)*

Read against the hypothesis (interpretation revised after red-team):
- An **information-preserving (orthogonal) map** recovers a large fraction of the loss — but
  it is a 131k-parameter *supervised* fit, so this is **suggestive, not proof**, of
  readout-failure. It does not yet exclude re-learning a new orthogonal readout.
- The **null runs the right direction** (shuffled labels make it worse) — recovery is
  label-driven, not fitting-noise. But this controls overfitting, *not* re-learning.
- A **large residual survives even dense** (28% vs 12% floor) — a *loose upper bound* on
  content-loss (N=40 under-determined), not a demonstration of loss.
- **n = 1, and day 223 is the mildest-drift future session.** Not yet a result.

**Headline sweep (currently running, ~6–7 h):** all 15 future + 3 floor sessions × all 4
rungs × N=40 × [real + shuffled-null], incremental CSV. Then:
- `build_adaptive_figure.py` → decay decomposed into floor + content-loss residual +
  readout-failure-recoverable, with the pure-rotation line overlaid.
- `adaptive_stats.py` → paired Wilcoxon (recovery > 0), recovery-vs-null, recovery scales
  with drift, irrecoverable-residual test, and a **floor placebo** (recovery on no-drift
  sessions must be ~0).

---

## 6. How each result maps back to the article

| Article's claim | Our evidence so far | Strength (post red-team) |
|---|---|---|
| Readout-failure exists (reader breaks, book intact) | Fixed reader collapses (12→62%); an information-preserving map recovers a slice; geometry shows rotation | **NOT YET ESTABLISHED** — recovery is from a 131k-param *supervised* map, so re-orientation is not distinguished from re-learning. Needs label-free alignment + angle-consistency (below). |
| Content-loss also exists (book does fade) | Participation-ratio collapse; residual even dense can't recover | **Upper-bound only, and loose** — budget-limited (N=40), and PR-collapse is confounded (occurs within the stable anchor window; z-scoring). |
| The two are empirically separable | The DOF ladder + floor + null | **Instrument not yet calibrated** — must pass planted-ground-truth (recover a known rotation, fail on a known projection) before readings are trustworthy. |
| This generalizes to dementia | — | **Not claimed. Out of scope.** ALS motor cortex is the output *encoder*, not a "reader" — the analogy is weaker than the article's construct. |

---

## 7. Limitations and threats we are tracking (deliberately not hidden)

1. **ALS ≠ dementia.** Structural analogy only. No clinical generalization claimed.
2. **Drift ≠ pure neural change.** Electrode micromotion/gliosis/impedance can masquerade as
   representational drift. → negative-control battery: channel-degradation simulation on
   anchor data (does simulated electrode loss reproduce the geometry?), train-size-matched
   and shuffle-time controls.
3. **Content-loss is only ever an upper bound.** We can bound irrecoverable information at a
   data budget; we cannot prove information is *gone* (a better reader or more data might
   recover it). We state this, never overclaim.
4. **z-scored features** mean we measure covariance-structure drift, so participation-ratio
   collapse is *consistent with* signal loss but not proof of it.
5. **Few-shot budget (N=40).** The dense "upper bound" is under-determined; readout share is
   a *lower* bound, content-loss residual an *upper* bound. The N-sweep tests sensitivity.
6. **Is "rotation recovers" already known?** BCI recalibration literature shows drift and that
   realignment restores decoding. Our novelty is the *framing and decomposition* — using the
   DOF ladder to partition failure into readout vs content-loss in the service of a specific
   neurodegeneration hypothesis — not the discovery that recalibration works. This must be
   argued honestly against that literature.

---

## 7.5 Red-team audit (2026-07-07) — five independent adversarial reviewers

A five-lens adversarial panel (inferential rigor, neuroscience, ML methodology, novelty,
decisive-skeptic) reviewed the code + results. Unanimous verdict: **"partial — a legitimate
step toward a contribution, but the headline is not yet supported."** Scores 3–5/10. None
called it fatal or fraudulent. The convergent findings (multiple reviewers each):

- **[error, now corrected] Rotation is not low-DOF** (~131k params) — see §5.4 correction.
- **[core hole] Supervised map ⇒ recovery can't separate re-orient from re-learn.** The
  shuffled-null controls overfitting, not re-learning.
- **[loose] Content-loss residual is budget-limited and low-resolution** (263k params on 40
  trials; swings ~40% with optimizer steps).
- **[thin evidence] Positive result is n=1**, on the mildest-drift session.
- **[confound] Not yet separated from ordinary recalibration** (floor already 12.3% vs 8.0%).
- **[circularity] Geometry "rotation" and ladder "rotation-recovers" are the same covariance
  drift viewed twice** — unless the fitted angle matches the measured angle.
- **[biology] ALS motor cortex is the output encoder, not a "reader"**; drift is plausibly
  substantial electrode degradation; PR collapses *within* the stable anchor window
  (194→146 while PER holds ~8%); PER swings 2.6× in 48h (day-state, not degeneration).
- **[novelty] Phenomenon is heavily precedented** (Gallego 2020, Rule 2020, Degenhart 2020,
  Karpowicz NoMAD, Jarosiewicz 2015; FALCON benchmark uses these very datasets).

**Required before the sweep can be called a result — calibrate the instrument, don't just
scale it:**
1. ✅ Correct DOF framing (done, §5.4).
2. Ablation triad: bias-only, rotation(c≡0), diagonal(c≡0), same budget.
3. **Label-free, anchor-referenced alignment** rung (Procrustes/CORAL, no labels) — the clean
   "same book" test.
4. **Fitted-vs-measured rotation angle** consistency check against `geometry_stats.csv`
   (breaks circularity).
5. **Planted-ground-truth calibration**: recover a *known* rotation (must ≈100%), fail on a
   *known* rank projection (must ≈0%).
6. Finish sweep → drift-scaling + floor placebo + multi-seed CIs (kills n=1).
7. Non-degenerative iBCI reference dataset as the biological zero-point.
8. Reframe honestly as methods/estimator + proof-of-concept vs the drift literature; soften
   the neurodegeneration lift.

---

## 7.6 Experiment: v1 instrument instability → v2 fixes (open-research record)

Rather than discard the red-team-flagged instability, we ran the v1 sweep to completion as a
**documented experiment** and measured *how* it fails (`instrument_diagnostics.py` →
`instrument_v1_diagnostics.md`). Measured pathologies (first 4 sessions; updates as sweep runs):

- **P1 blow-ups:** adaptation made PER *worse* than the frozen decoder on 2 rung-sessions
  (dense −18.1 on day242; rotation −15.2 on day244).
- **P2 dense-not-an-upper-bound:** dense recovered *less* than a lower rung in 2/4 sessions —
  so the "content-loss upper bound" is invalid as fit.
- **P3 no DOF monotonicity:** 0/4 sessions had recovery ordered by capacity — the "ladder"
  isn't one under these settings.
- **P4 rotation instability:** mean +7.2, **SD 13.2**, range [−15.2, +17.0] — the rung the
  readout-failure claim leans on is unstable session-to-session.
- **P5 null discipline holds:** the shuffled-label null never "helped" (0 violations) — so the
  *signal* is genuinely label-driven; it is the *fitting* that is broken, not the effect.

**Diagnosis:** v1's fit (Adam lr=0.02, fixed 150 steps, no early stopping, bias in every rung)
overfits/diverges on some sessions. This is an **instrument** problem, not a fact about cortex.

**v2 fixes** (`adaptive_fewshot_v2.py`, built + syntax-checked, queued for when the GPU frees):
1. **Monitor-split early stopping** — hold out a few fit trials, score every K steps, keep the
   best map; identity (step 0) is always a candidate, so the returned map **cannot be worse
   than F0** → eliminates P1 blow-ups.
2. **Gentler optimization** — lr 0.02→0.005, grad-norm clip 1.0 → no divergence.
3. **Label-free CORAL rung** — align this session's feature covariance to the *anchor*
   covariance using **no labels** (M = Σ_anchor^½ Σ_sess^{−½}), read through frozen F0. Recovery
   here is the honest "same book, reader realigned" test (re-learning is excluded — no labels).
4. **`--no_bias`** — freeze the translation c=0 so recovery isn't just re-centering; and report
   the **fitted rotation angle** for the fitted-vs-measured-angle consistency check.

**Validation gate:** before v2 numbers are trusted, `planted_calibration.py` must show the v2
fit recovers a *known* planted rotation (≈100%) and fails on a *known* rank projection (≈0%).
Only then is the recoverable-vs-irrecoverable split a real measurement.

---

## 7.7 The gate FAILED — and the failure kills CTC-fitting, not the experiment (2026-07-07)

The v2 fit was run through the planted gate (`planted_calibration.py`). **It failed the rotation
test:** on a known ~46.7° orthogonal rotation of anchor features (content *provably intact*, F0
broke 7.3%→16.9%), the rotation rung recovered **0%** with fitted angle **0.0°**. Reading the
recipe, the failure is arithmetically forced: the plant needs skew-norm ‖A‖≈deg2rad(46.7)·√512≈18,
but W starts at 0 and Adam @ lr 0.005 × 200 steps grows ‖W‖ to ~1 → angle ~0; the monitor-split
early-stop then keeps the identity fallback. **An instrument that returns "identity / no recovery"
on a provably-recoverable rotation would mislabel readout-failure as content-loss.** So the v2
sweep was *not* launched — its recovery numbers would be meaningless-by-construction.

**Probe to decide the fix** (`calib_rotation_probe.py`): recover the *same* planted rotation four
ways. Result (`calib_rotation_probe.csv`):

| method | recovered PER | frac of gap | fitted angle (planted 46.7°) |
|---|---|---|---|
| (a) v2 as-shipped (lr .005/200/gate) | 16.9% | **0%** | 0.0° (blind) |
| (b) cold-start GD lr .05/600 | 33.9% | −177% | 81.1° (overfit, wrong) |
| (b) cold-start GD lr .1/1000 | 39.1% | −230% | 76.9° (overfit, wrong) |
| (b) cold-start GD lr .2/1500 | 71.2% | −563% | 82.5° (overfit, diverging) |
| **(c) closed-form Procrustes (oracle)** | **7.3%** | **100%** | **46.7° (exact)** |
| **(d) Procrustes-init + short polish** | **7.3%** | **100%** | **46.7° (exact)** |

**What this proves.**
- **Cold-start CTC fitting has no working regime.** Too gentle → blind; harder → drives train
  CTC down while rotating to the *wrong* place (77–82°) and making real PER *worse* than F0
  (recovery negative). A 131k-DOF rotation memorizes 40 trials. This is the red-team "supervised
  map can't separate re-orient from re-learn" hole, measured. **The whole CTC-fit DOF ladder (v1
  and v2) is retired as an instrument.**
- **The map class is fine; the fix is closed-form.** Orthogonal Procrustes recovers the plant
  *exactly* — back to base PER, fitted angle matches planted to the decimal — because it is solved,
  not gradient-fit, so there is nothing to overfit. Warm-start + polish is equally exact and stable.

**Honest caveat.** (c)/(d) use the *planted frame correspondence* (we know each rotated frame's
un-rotated source). Real drift gives no "un-drifted" session, so this is a *ceiling/method* proof,
not a deployable number. But the deployable route is standard and available: every trial carries
its true phoneme sequence (`seq_class_ids`), so **CTC-forced alignment** yields robust
frame→phoneme labels → per-phoneme class-mean features on session and anchor → **Procrustes on the
class means**. Closed-form, determined by ~40 class-mean vectors (not free-fit on trials) →
overfit-resistant by construction. This is classic reference-based recalibration (Jarosiewicz
2015; Degenhart 2020 manifold alignment), i.e. literally "same book, reader realigned."

**Correction to the §7.6 plan.** The red-team's *label-free CORAL* rung will **not** pass this
gate: covariance-matching does not invert a rotation (M = Σ_a^½ Σ_s^{−½} ≠ Rᵀ when Σ is
anisotropic). The rung that passes is **label-conditional closed-form Procrustes**. v3 is built
around it, and must be calibrated against **both** the planted rotation (≈100%, angle match) **and**
the planted rank-projection (≈0% at small k → correctly fails on true content-loss) before any
real-session reading is trusted.

---

## 7.8 v3 built and calibrated — the validated closed-form instrument (2026-07-07)

The label-conditional Procrustes idea was built and hardened across three calibration runs
(`align_v3.py` → `align_v3_1.py` → `align_v3_2.py` → `align_v3_3.py`), each fixing a measured
failure of the last. All runs plant known transforms on the anchor pool (base F0 = 7.28%) and read
recovery through frozen F0. No frame correspondence is used — class means come from **CTC forced
alignment to each trial's true phoneme sequence**.

**v3 (naive full-space Procrustes) — FAILED, diagnosed.** Orthogonal Procrustes on ~40 phoneme
class means over all 512 dims: on the planted rotation it recovered −90% (worse than F0), fitted
86°. Cause (confirmed in v3.1 by an oracle-class-means variant that failed *identically*): the
solve is **under-determined** — `AᵀB` has rank ≤40, so the SVD's orthogonal completion in the
other ~472 dims is arbitrary, a random high-dim rotation that mangles the decoder's input. Smoking
gun: on a k=512 identity projection (nothing destroyed) naive Procrustes still returned 25.2% vs
base 7.3% — it destroys content *unconditionally*.

**v3.1 → v3.2 → v3.3 (subspace-restricted, rank-capped, iterated) — PASSED.** Fixes, each measured:
1. **Subspace restriction** — solve the rotation only inside the joint span of the session+anchor
   class means, identity on the complement: `M = QωQᵀ + (I−QQᵀ)` (provably orthogonal). Turned
   −90% into +61%.
2. **Rank cap at the content dimension** (r_c ≈ 40) — forced-alignment noise had inflated the
   estimated span to 80 dims, and fitting those 40 noise directions cost ~24 pts. Capping at r_c
   took deployable recovery of a **content-subspace rotation from 76% → 100%.**
3. **Iteration (EM-like)** — align → decoder reads better → re-force-align → sharper means →
   re-align. Confirms a stable fixed point (not needed once rank-capped, but validates robustness).

**Final calibration table (`align_v3_3_calibration.csv`, deployable single-/multi-pass):**

| planted ground truth | what it models | recovered fraction of the F0 gap |
|---|---|---|
| **content-subspace rotation** (rotate only the 40-d phoneme subspace) | *readout drift* — the code re-oriented, content intact | **99–101%** (stable over 5 iters) — **PASS** |
| full-512-dim rotation | adversarial worst case (rotates content into label-invisible noise dims) | 52–57% (documented ceiling; no label-based method can see the invisible part) |
| rank-100 projection | true content-loss | 29% → **drops to 12%** with iteration — correctly does **not** recover |
| rank-512 (identity) | nothing wrong | 0% (map is harmless; naive gave 25.2%) |

**Honesty guard PASSED:** on true content-loss, iterating the aligner makes recovery *fall*, not
rise — the estimator cannot manufacture false recovery. `sub+oracle` = 100% and `sub+forced` = 100%
on the content rotation prove the estimator is exact and forced-alignment noise is fully controlled
by the rank cap.

**The validated instrument (frozen for real trials):** for a session, compute per-phoneme mean
input features via CTC forced alignment to the true sequence, on the session and on the anchor;
solve orthogonal Procrustes restricted to the joint content subspace, rank-capped at r_c; read PER
through frozen F0. Recovery fraction = (F0_session − F0_after_map) / (F0_session − base). Orthogonal
⇒ information-preserving (a genuine re-aim, cannot invent lost content). **This replaces the retired
CTC-fit DOF ladder entirely.**

**Known limitation flagged for the pre-real-trials red team:** calibration broke F0 only to
17–20% PER; real late sessions reach 62–72%. The forced-alignment bootstrap has *not* been stress-
tested where the decoder is that broken. This, and the linearity/orthogonality assumptions vs real
(non-rigid, non-stationary) drift, are the open risks going into real trials.

---

## 7.9 Red-team #2 (pre-real-trials) → NO-GO, and the project is wrapped (2026-07-07)

Before running the validated v3.3 instrument on real sessions, a four-lens adversarial panel
reviewed the code + calibration CSVs + literature (estimator validity; prior-art/neuroscience;
real-data robustness; inference/claims). Unanimous **GO-WITH-FIXES → effectively NO-GO** for real
trials and **NO-GO for the neurodegeneration headline on this data.** Three independently-sufficient
findings (the robustness reviewer *ran* the deferred stress test):

1. **The instrument fails silently in the deployment regime (empirically demonstrated,
   `redteam_realregime.py` / `redteam_breakage_stress.py`).** Forced-alignment frame agreement
   collapses 93%→~30% as F0 breakage goes 10%→67% PER; a pure recoverable rotation can only
   *produce* ≤47% PER, yet real sessions are 62–72%, so real breakage is non-rotational and an
   orthogonal map cannot recover it. On a realistic rotation⊕partial-loss transform at 56% PER
   (truth ≈ half recoverable) the instrument reported **negative** recovery (labeled recoverable
   content "content-loss," made PER worse) while EM **diverged**. The honesty guard *inverts* at
   real PER. Validated regime and real regime are disjoint.
2. **There is ~no content-loss to find in this window.** The *same* participant, with ordinary
   recalibration, sustains very high accuracy across the span (≈97.5%/8.4 mo, NEJM 2024; higher in
   later follow-up). If recalibration recovers it, the information was in the recording throughout
   → within-window content-loss ≈ 0. Any residual the instrument emits is artifact. Genuine ALS
   content-loss appears years later (Pels 2019), beyond T15's ~20-month span.
3. **Precedent + framing.** The method is a rediscovery (Degenhart 2020 subspace-orthogonal
   alignment→frozen decoder + Williams 2021 Procrustes-on-class-means); the reader-vs-book framing
   is a category error for motor-*encoder* cortex whose true downstream "reader" is bypassed by the
   BCI.

**Correction to §7.8 (kept, not hidden):** the §7.8 "content_rotation → 100%" PASS was **partly
circular** — the planted rotation lived in `span(anchor class means)` and the aligner's subspace is
built from those same anchor class means, so ~100% recovery was guaranteed by construction, not a
proof of validity. The rank-cap = plant-dimension choice compounded it.

**Decision:** do **not** run real trials; **wrap the project as a negative result.** The public
write-up (honest methods + negative result + design lesson) lives at
`writeup/the-reader-not-the-book.md` with figures in `writeup/figures/` (generated by
`writeup/make_figures.py` from the real CSVs). Full red-team #2 detail preserved in
`RED_TEAM_2.md`.

---

## 8. Status

- ✅ Data downloaded + verified (T15, T12). Dryad creds now revocable.
- ✅ Phase 0 reproduced (10.20% PER).
- ✅ Fixed reader F0 trained (8.04% gate), decay curve, geometry diagnostics.
- ✅ Adaptive ladder built + proof (ladder shows recovery; null correct).
- ✅ Red-team audit (§7.5) — headline corrected, calibration plan set.
- ✅ v1 sweep run + diagnosed as unstable (§7.6); v2 built.
- ✅ **Planted gate run (§7.7): v2 FAILED; CTC-fit ladder retired; closed-form Procrustes
  recovers the plant exactly → v3 = label-conditional Procrustes aligner.**
- ✅ v3 built + calibrated (§7.8): closed-form subspace Procrustes; passed synthetic gate.
- ✅ Red-team #2 (§7.9): NO-GO for real trials + neurodegeneration headline; instrument fails
  silently at real PER; ~no content-loss in this window.
- ✅ **Project wrapped as a negative result** → `writeup/the-reader-not-the-book.md` + figures.
- ⛔ Real-session decomposition NOT run (and correctly so). Non-degen baseline no longer needed
  for this project (would only matter if the instrument worked at real PER, which it doesn't).

**Final bottom line (§7.9):** A time-frozen speech decoder decays ~8%→62–75% PER over ~20 months
on real ALS data — solid but heavily precedented. The instrument built to split that decay into
recoverable-readout vs lost-content **does not work in the regime the real data occupies** (it
fails *silently* above ~50% PER, calling recoverable content "lost"), and — more fundamentally —
**there is essentially no content-loss to measure here**, because the deployed system's own
recalibrated performance stays high across the window (the information is intact throughout). A
working motor BCI is structurally the wrong instrument for the readout-vs-content question: its
drift is recoverable by construction, and the cortex it taps is an encoder, not the content-carrying
tissue the hypothesis concerns. **Honest deliverable:** the decay curve + a calibrated estimator
with a documented silent-failure envelope + the design lesson. **Retired:** the neurodegeneration
"readout hypothesis" lift on this data. The question itself survives — it needs data where content
loss actually happens (later-stage disease, or content-carrying cortex via MEG), not a working iBCI.
