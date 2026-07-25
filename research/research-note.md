# The Reader, Not the Book

### What a failing brain–computer decoder can — and can't — tell us about neurodegeneration

*A research note on a negative result. ~20 months of public ALS intracortical speech-BCI data, one honest instrument, and the wall I hit.*

---

## Summary

I set out to test a specific idea about neurodegeneration: that when the brain stops producing usable output, it may not be because the *information* is gone, but because the *readout* of that information has drifted out of alignment — the reader is broken, not the book. If that were true, a decoder that "fails" over time might be recoverable by re-aiming it at the drifted neural code, rather than by assuming the content was destroyed.

I tried to measure this on public intracortical speech-BCI data from a person with ALS, using a decoder frozen in time and then asked to read neural activity months and years later. Three things are true at the end of it, and I think all three are worth writing down:

1. **The frozen decoder does fail, dramatically and reproducibly** — from ~8% phoneme error rate on the early sessions to ~70% a year and a half later. That part is solid.
2. **I built a calibrated instrument to split that failure into "recoverable drift" vs "lost content"** — and, after an adversarial review, it does not work in the error regime where the real data lives. On synthetic transforms matched to that regime it fails *silently*: it labels genuinely recoverable content as "lost."
3. **Even a perfect instrument couldn't answer the question on this dataset.** A decoder that is *allowed to recalibrate* keeps working at high accuracy across the whole window (I reproduced one at ~10% error; the deployed system sustains ~97%+ word accuracy over ~2 years with recalibration). If recalibration recovers the accuracy, the information was still in the recording — so there is little to no *detectable* content loss here to measure in the first place.

So this is a negative result, and a lesson about experimental design: **a working brain–computer interface is close to the worst place to look for lost content — its drift is recoverable almost by definition.** Below is what I tried, what I found, and why I stopped.

---

## 1. The question

There's an intuition worth taking seriously about diseases like the dementias and aphasias: that some of what looks like *loss* is actually *access failure*. The message is still written down; the mechanism that reads it aloud has degraded. Call it the **readout hypothesis**. Its opposite is the common-sense view — **content loss** — that the information itself is being erased.

The distinction matters enormously, because the two have opposite implications for intervention. If content is lost, you are trying to restore something that no longer exists. If the *reader* is broken but the content persists, then in principle a good-enough decoder — or a therapy that re-aligns the readout — could recover function that looked permanently gone.

The trouble is that from the outside, the two are hard to tell apart. A person who can't produce a word looks the same whether the word is gone or merely unreachable. To separate them you need to get *underneath* the behavior — to the neural representation itself — and ask: **is the information still in there, and is the only problem that our way of reading it has drifted?**

That is exactly the kind of question an intracortical brain–computer interface is built to probe, because it *is* a readout of the neural code. So I went looking for a dataset where I could freeze a reader in place and watch what happens to it over time in a degenerating system.

---

## 2. Why this data

I ran this deliberately with only public data — no proprietary recordings, no institutional infrastructure, no scanner time — to see how far the question can be pushed with what everyone has access to. The field has, admirably, made some extraordinary recordings public. The recent intracortical speech neuroprostheses — where microelectrode arrays in speech motor cortex let people with paralysis "type" or speak by attempting to talk — include a participant with ALS ("T15") recorded across **~45 sessions over roughly 20 months**. Each session gives ~500 neural features (threshold crossings and spike-band power from 256 channels) at 20 ms resolution, with the intended phoneme sequence as the label.

ALS is a motor neurodegenerative disease. So the setup writes itself:

- Train a decoder — **"the fixed reader," F0** — on the earliest ("anchor") sessions, then **freeze it**.
- Run it forward in time on later sessions.
- If it decays, ask: **how much of that decay can be undone by re-aligning the reader to the drifted neural code (readout failure), versus how much is irrecoverable by any information-preserving map (content loss)?**

That ratio, if I could measure it cleanly, would be a small, concrete, empirical handle on the readout hypothesis.

---

## 3. The one solid result: a frozen reader fails forward in time

The first finding is unambiguous, and it's the part I'd stand behind with only a scoping caveat.

![A frozen speech decoder fails forward in time](../results/figures/fig1_decay.png)

On the early sessions the frozen reader runs at **~5–12% phoneme error rate** (anchor mean ≈ 8%). Roughly seven months to a year later it is mostly in the **60s** (one session as low as 48%); a year and a half out it sits at **69–75%**. A decoder that was essentially fluent becomes essentially unusable, purely from being held fixed while the brain and the electrode interface move underneath it.

I want to scope the word "solid" honestly: the *magnitude and direction* of the decay are rock-solid (the effect dwarfs any within-window noise). What the decay is *made of* is not clean — it conflates at least three things: genuine drift in the neural code, degradation of the electrode–tissue interface (micromotion, gliosis, impedance), and ordinary day-to-day variability (error already swings substantially within the stable early window). So this is a clean demonstration that a genuinely *frozen* reader fails forward in time — not a clean measurement of neurodegeneration per se.

It is also — importantly — **not new**. Fixed-decoder decay and the need for constant recalibration is one of the most established facts in the field; the overwhelming majority of intracortical BCI studies recalibrate every session. So the decay curve sets the stage but is not itself the contribution. The contribution was supposed to be the *decomposition* of that decay.

---

## 4. Building — and calibrating — an honest instrument

To split the decay into "recoverable" vs "lost," I needed a map that takes a later session's neural features and re-aligns them to the space the frozen reader expects. If accuracy comes back through a **rigid, information-preserving** map — one restricted to *orthogonal* transforms, which can rotate and reorient the code but cannot rescale, reweight, or invent information — that's evidence of readout failure. If no such map recovers it, that's the signature of genuine content loss. (I use orthogonal maps specifically because they are both information-preserving *and* rigid: they can't smuggle in recovery by reweighting channels, which would look more like re-learning the readout than re-aiming it.)

The first version fit this map by gradient descent through the frozen decoder. **It failed its own calibration** — when I planted a *known*, information-preserving rotation of the features (content provably intact) and asked the instrument to recover it, the gradient-fit either went blind (returned "no change," 0% recovery) or, pushed harder, overfit to the *wrong* map and made accuracy *worse*. A map with ~130,000 free parameters simply memorizes 40 trials.

So I retired it and switched to a **closed-form** solution: align the per-phoneme average neural features between the session and the anchor using orthogonal **Procrustes analysis**, restricted to the subspace the phonemes actually occupy. This is solved, not fit — there is nothing to overfit — and on the planted rotation it recovers the answer.

![Building and calibrating an honest instrument](../results/figures/fig2_calibration.png)

The calibration (right panel) looked like a success. Feed the instrument known ground truth and it does the right thing: it recovers a **content re-orientation** essentially fully (the "readout drift" case); it *does not* resurrect **destroyed content** (a rank-reducing projection that genuinely erases information — it reports a modest 29%, falling to 12% under a refinement guard, versus ~100% for a true re-orientation); and it does nothing when nothing is wrong.

Two honest caveats belong right here, not buried later. First, that headline "**100%**" recovery is **partly circular**: the transform I planted lived in the same phoneme subspace the aligner is built to search, and the aligner's capacity was capped at exactly that subspace's dimension — so near-perfect recovery was in part *guaranteed by construction* (the numbers even overshoot 100% slightly, a tell). It shows the solver is implemented correctly and is noise-robust; it does **not** by itself prove the instrument is valid on real drift. Second, these are single-seed point estimates without error bars — fine for a sanity check, but I retired the instrument (below) before multi-seed confidence intervals were worth computing.

Before running any of this on the real sessions, I ran a full adversarial review — four independent red-team analyses, each reading the actual code and calibration data and searching the literature. That review is why this is a negative result and not a wrong positive one.

---

## 5. The wall: why the question can't be answered on this data

Three findings came back, each independently sufficient to stop the real experiment. Together they are decisive.

### 5a. The instrument breaks exactly where the real data lives

The *recoverable-rotation* calibration cases only ever broke the decoder to about **20% error**. But the real drifted sessions run at **62–75% error** (the full future range is 48–75%, clustering in the 60s–70s). That gap turns out to be everything.

The instrument depends on **forced alignment** — using the frozen (broken) decoder to guess which time-slice of neural activity corresponds to which phoneme, so it can average features per phoneme. When the decoder is only mildly broken, those guesses are mostly right. When it's badly broken, they're mostly wrong.

![Why the question can't be answered on this data](../results/figures/fig3_thewall.png)

The left panel measures this directly. Frame-level alignment agreement collapses from ~93% at low error to **~30% at the 62–75% error of real sessions**. Worse: a rotation *confined to the phoneme subspace the labels can see* can only ever *produce* about 47% error (the dotted line). Whatever pushes the real sessions past that, into the 62–75% range, is either genuine information loss or a rotation into dimensions the labels *can't* see — and **a label-driven realignment like this one cannot recover either.** (The failure is a property of label-conditional estimation in high dimensions, not a claim that information-preserving maps in general can't recover the drift; the point is that *this* instrument can't.)

The right panel is the part that would have burned me. I built a *realistic synthetic transform* — a re-orientation on top of destroying half the content, tuned to 56% error, where the ground truth is "about half is recoverable." An honest instrument should report a large positive partial recovery. Instead it reported **negative recovery**: it labeled the recoverable half as "content loss," made accuracy slightly *worse*, and its refinement iteration *degraded* (alignment quality falling across passes) rather than improving. This is the dangerous kind of failure — not a crash, but a **plausible, confident, wrong number**, with nothing internal to flag it. Every reading I would have taken on the real late sessions would have been exactly this: a believable figure of unknown sign. (Note the earliest future session, at ~48% error, sits right at the rotation ceiling — even it is in the ambiguous zone.)

### 5b. There is little content loss to find in this window

This is the deeper wall, and it doesn't depend on the instrument at all.

The *frozen* decoder fails — but a decoder *allowed to recalibrate* does not. When I reproduced the published decoder — which is permitted a per-session input layer — it ran at **~10% phoneme error** on held-out data, an order of magnitude better than the frozen reader's 62–75% on those same later sessions. And the *deployed* T15 system, with ordinary session-to-session recalibration, sustains very high accuracy across this whole window: **~97.5% word accuracy over the first 8.4 months** (Card et al., 2024) and **>99% over nearly two years** in later follow-up (T15 long-term study, 2026).

If a short recalibration restores near-original performance, then **the information the frozen decoder lost was in the recording the whole time.** The content was never gone; only the frozen reader's alignment to it had drifted.

Which means the "content loss residual" I set out to measure is, on this dataset and in this window, **small enough to be undetectable** — recalibration overcomes it entirely. That is an *inference* from the recalibrated decoder's success, not a number my instrument produced (it can't produce one; see 5a). And where genuinely recalibration-proof content loss *begins* in ALS is not something this ~20-month window can locate: even multi-year implanted-ALS studies report *stable*, usable signal over years (e.g. Pels et al., 2019, stable control over 36 months), so the onset of true content loss is later and not pinned down here.

There's a general lesson in this, and it's the one I most want to keep: **a working BCI's drift is, almost by definition, recoverable — that's *why* recalibration keeps it working.** I went looking for lost content in a system whose continued success is proof that its content is intact. The dataset answers its own question before my instrument gets a turn.

### 5c. The method is precedented and the framing is a stretch

Two more findings, briefer but real. First, the "novel" instrument is largely a **rediscovery**: subspace-restricted orthogonal alignment read through a frozen decoder is the core of established BCI-stabilization work (Degenhart et al., 2020), and orthogonal Procrustes on class-mean neural responses is a standard tool (Williams et al., 2021). The one genuinely new detail — using forced-aligned *phoneme* class-means as the correspondences in a speech BCI — is an incremental substitution, not a new idea.

Second, the **"reader vs book" framing is a stretch for this tissue**. Speech motor cortex is an *encoder* of intended speech, not a store-and-read library. The biological "reader" that actually degenerates in ALS is downstream (the corticospinal-to-motoneuron pathway) — and the BCI *bypasses* it entirely. So "readout failure" is literally true of the biology in a way that is exactly *not* what a frozen cortical decoder measures. Whatever this experiment could show, it could not license a claim about neurodegeneration-as-readout-failure in general.

---

## 6. What kind of drift, for the curious

For completeness, the model-free geometry of the drift is consistent with "re-orientation plus dimensional collapse," but with heavy caveats that themselves argue against over-reading it.

![What kind of drift](../results/figures/fig4_geometry.png)

The neural code does rotate over time (mean principal angle rising from ~40° to ~60°) and its effective dimensionality does fall (participation ratio ~180 → ~120). But note the confounds baked right into the figure: the code is *already* ~40° rotated among the anchor days while error holds at ~8%, and dimensionality drops *within* the stable window too. So neither "rotation" nor "collapse" is a clean readout of anything degeneration-specific. This is suggestive texture, not evidence.

---

## 7. What actually holds up

Stripped of the ambition, here is what I'd claim and defend:

- **A clean demonstration** — free of any hidden per-session adaptation — that a time-frozen speech decoder decays from ~8% to 62–75% error over ~20 months on real ALS data. (Solid, if unsurprising, and not a clean measure of degeneration on its own.)
- **A calibrated closed-form drift-alignment estimator with an honestly mapped failure envelope** — including the specific, measured finding that it fails *silently* above ~50% error, where forced-alignment collapses. Documenting *where an instrument lies* is a real, if modest, methods contribution, and it's the kind of thing that usually goes unpublished.
- **A concrete negative result and a design lesson**: within this window the frozen-decoder decay is dominated by *recoverable* drift, not information loss — because a recalibrated decoder recovers the accuracy, so the information is still there. This is (weakly, and precedentedly) *consistent* with the readout side of the hypothesis, but it is near-tautological — any working BCI's drift is recoverable — and it is **not** evidence about neurodegeneration. The dataset cannot provide a non-trivial recoverable-vs-lost decomposition, because there is little detectable lost content here to decompose.

What does **not** hold up: any headline that this shows neurodegeneration is readout failure. The dataset can't carry that weight, and I'm not going to pretend it can.

---

## 8. Why I stopped, and where the question goes

I stopped because continuing would have meant reporting numbers from an instrument I had just shown doesn't work in the relevant regime, to answer a question this dataset has already answered trivially. That's not a close call.

But the underlying question — is degeneration sometimes broken readout rather than lost content? — is not dead. It's that a *working motor BCI* is structurally the wrong instrument for it: its drift is recoverable by construction, and the tissue it taps is an encoder, not the content-carrying cortex the hypothesis is really about. To test the idea properly you would want a system that has genuinely *failed* — accuracy collapsed and *stayed* collapsed despite recalibration — in cortex that stores or composes content, in a disease that erodes it. That points away from motor iBCIs and toward, for instance, non-invasive readout (MEG) of language-network activity in a progressive aphasia, where the "book" is the thing under attack. That's a different experiment, for a differently-equipped lab, and it's where I'd take this next if I could.

For now, the honest version of the result is the one above: a good question, a real decay curve, an instrument I stress-tested adversarially until it failed — in exactly the regime the real data occupies — and a clear-eyed account of why this particular door doesn't open.

---

## 9. Methods (brief)

- **Data.** Public intracortical speech-BCI recordings from an ALS participant (T15), ~45 sessions over ~20 months; ~512 neural features (threshold crossings + spike-band power from 256 channels) at 20 ms bins; phoneme-sequence labels; analysis restricted to a single sentence corpus (Switchboard) to hold content type fixed.
- **Fixed reader F0.** A 5-layer GRU–CTC phoneme decoder trained with a *single shared* input layer (so it cannot adapt per session), then frozen. Anchor-session error ≈ 8%. (For reference, a decoder *with* per-session input layers reproduces at ~10% error across the data — the recalibrated benchmark.)
- **Alignment estimator.** Per-phoneme mean input features computed via CTC forced alignment to the true sequence, on the session and on the anchor; orthogonal Procrustes between the two sets of class means, restricted to the joint phoneme subspace (identity on the complement), rank-capped at the subspace dimension; recovery read as the change in phoneme error through the frozen F0.
- **Calibration.** Known transforms planted on anchor data: a within-subspace rotation (content intact), a full-dimensional rotation (≈ the expected real-drift geometry, which recruits dimensions outside the phoneme subspace), and a rank-reducing projection (content destroyed), plus a real-error-regime stress test (transforms scaled to break F0 to 56–94% error) and a mixed rotation-plus-loss transform. Single seed per condition (point estimates, no confidence intervals).
- **Review.** Four independent adversarial reviews (estimator validity; prior-art/neuroscience; real-data robustness; inference/claims), each grounded in the code, the calibration data, and the literature. The real-data reviewer *ran* the real-error stress test that produced §5a's right panel.

## 10. Limitations & honesty notes

- **n = 1** participant, one drift trajectory; nothing here generalizes to a population.
- The **recovery metric has no well-defined floor on real sessions** (there is no un-drifted version of a future session to compare against), which alone makes real-session decomposition fraught.
- The estimator's **near-100% calibration recovery was partly circular** — the planted transform and the aligner shared a subspace by construction, and the aligner's rank was capped at that subspace's dimension — so that number demonstrates a working, noise-robust solver, not validity on real drift. (Surfaced in §4; repeated here so it isn't missed.)
- **Calibration figures are single-seed point estimates** without confidence intervals; the instrument was retired before multi-seed CIs were warranted.
- The **content-loss ≈ small/undetectable** conclusion is an inference from the published deployment record and from a recalibrated decoder's success, not a measurement my instrument produced.
- The **silent-failure demonstration is on synthetic transforms** matched to the real error regime — I never ran the instrument on real late sessions (that's the point of stopping).
- The **phenomenon is heavily precedented**; the honest contribution is the calibrated estimator and its documented failure envelope, not the discovery that fixed decoders drift.

---

## References (key sources)

The instrument and its critique draw on:

- Card, Willett, Hochberg, et al. *An accurate and rapidly calibrating speech neuroprosthesis.* **New England Journal of Medicine**, 2024. (The T15 ALS speech-BCI system; ~97.5% word accuracy / 2.5% WER sustained over 8.4 months with per-session recalibration.)
- Card, Singer-Clark, Peracha, Iacobacci, Hou, Wairagkar, Fogg, Offenberg, Hochberg, Brandman, Stavisky. *Long-term independent use of an intracortical brain–computer interface for speech and cursor control.* **Nature Medicine**, 2026 (doi:10.1038/s41591-026-04414-6; bioRxiv 2025.06.26.661591, doi:10.1101/2025.06.26.661591). (The T15 follow-up: nearly two years of at-home use, >3,800 hours, >99% word accuracy in controlled testing — the strongest single support for "the content stays intact across the window.")
- Willett, Kunz, Fan, et al. *A high-performance speech neuroprosthesis.* **Nature**, 2023. (Participant T12 — a different individual from T15.)
- Gallego, Perich, Chowdhury, Solla, Miller. *Long-term stability of cortical population dynamics underlying consistent behavior.* **Nature Neuroscience**, 2020. (Fixed decoders drift; realignment of stable latent dynamics recovers them — the canonical non-degenerative reference.)
- Degenhart, Bishop, et al. *Stabilization of a brain–computer interface via the alignment of low-dimensional spaces of neural activity.* **Nature Biomedical Engineering**, 2020. (The subspace-orthogonal-alignment-to-a-fixed-decoder method this instrument rediscovers.)
- Williams, Kunz, Kornblith, Linderman. *Generalized shape metrics on neural representations.* **NeurIPS**, 2021. (Orthogonal Procrustes on class-mean neural responses.)
- Jarosiewicz, Sarma, et al. *Virtual typing by people with tetraplegia using a self-calibrating intracortical BCI.* **Science Translational Medicine**, 2015. (Retrospective, label-conditional recalibration.)
- Karpowicz, et al. *Stabilizing brain–computer interfaces through alignment of latent dynamics (NoMAD).* **Nature Communications**, 2025. (Unsupervised alignment — the stronger control this work lacks.)
- Perge, et al. *Intra-day signal instabilities affect decoding performance in an intracortical neural interface system.* **Journal of Neural Engineering**, 2013. (Drift is partly interface/micromotion, not neural re-encoding.)
- Elsayed, Cunningham. *Structure in neural population recordings: an expected byproduct of simpler phenomena?* **Nature Neuroscience**, 2017. (Surrogate/null-control methodology.)
- Pels, et al. *Stability of a chronic implanted brain–computer interface in late-stage amyotrophic lateral sclerosis.* **Clinical Neurophysiology**, 2019. (An implanted communication-BCI remained stable and usable over 36 months, with only a slow, non-disabling decline in high-frequency-band power — evidence that usable signal persists for years.)

---

*Written as an open-research note: the point of publishing a negative result is that the next person doesn't have to hit the same wall to learn where it is.*
