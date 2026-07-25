# Pre-publication red team of `the-reader-not-the-book.md` (2026-07-07)

Four independent reviewers audited the paper against two bright lines: **it may state nothing false
or unsupported** ("research can be fruitless but cannot lie") and **it may reveal no methodological
error that embarrasses the author**. Each cross-checked the paper against the actual CSVs/code and
the real literature. **Consensus: publishable after a defined set of edits — all of which were
applied.** No fabrications were found; the science and core numbers verified correct.

## Verdicts
- **Internal fact-check:** every headline number (decay endpoints, calibration %s, the wall numbers,
  geometry, method descriptions) traces to the CSVs. One must-fix (anchor mean mislabel) + four
  precision fixes.
- **Citations/literature:** every citation real and correctly characterized; **the load-bearing
  "T15 recalibrates to high accuracy" claim is TRUE** (Card 2024 NEJM 97.5%/8.4mo; T15 Nature
  Medicine 2026 follow-up >99%/~2yr). One miscitation (Pels) + one title slip.
- **"Does it look stupid":** terminology correct, framing mature; ~4 sentences + 2 figure labels to
  fix; the metric-mismatch and one self-congratulatory line were the priorities.
- **Overclaim/honesty:** no claim that we did work we didn't; a handful of attribution/scope fixes.

## Fixes applied to the paper and figures

**Integrity ("cannot lie"):**
1. **Recalibration evidence (§5b) reworked.** Was comparing word-accuracy-with-language-model (~97.5%)
   against raw phoneme error — apples-to-oranges. Now uses our own comparable number (a recalibrated
   decoder reproduces at ~10% PER vs frozen 62–75%) and cites Card 2024 (8.4mo) + the T15 Nature
   Medicine 2026 follow-up (~2yr) for the word-level deployment record.
2. **"content-loss ≈ 0" softened** to "little/no *detectable* content loss, *inferred* from the
   recalibrated decoder's success" — never presented as a measured zero.
3. **Pels et al. 2019 miscitation fixed.** It is a *stability-over-36-months* result, not evidence of
   decline; reworded (it now correctly supports "usable signal persists for years").
4. **§5a technical error fixed.** "an information-preserving map structurally cannot recover it" was
   false (a full-space rotation is information-preserving and invertible); reworded to locate the
   failure in *label-conditional estimation*, not in information-preserving maps generally.
5. **Circularity surfaced in the body** (§4 + Fig 2 caption), not only §10: the ~100% recovery was
   partly guaranteed by construction (plant ⊆ aligner subspace; rank-cap = subspace dim).
6. **Numbers corrected:** anchor mean 8% (was 9% = pooled floor sessions; Fig 1 relabelled);
   "~45 sessions" (was ~40); PR "~180→120" (was ~195); "only broke to ~20%" scoped to rotation cases;
   drifted-session range given as 62–75% with full range 48–75% stated once.

**Reputation ("not stupid"):**
7. **"calibrated it hard enough to catch it lying" removed** — the calibration *passed* (and was
   circular); the *adversarial stress test* caught the failure. Reworded.
8. **"information-preserving = orthogonal" corrected** to "information-preserving *and rigid*"
   (orthogonality is sufficient, not equivalent).
9. **"worst case" → "≈ expected real drift"** (Fig 2 + §9): a full-space rotation is the expected
   geometry, not a remote worst case — as our own earlier review had noted.
10. **"correctly fails on destroyed content"** now notes the 29% is a false positive falling to 12%
    under the honesty-guard iteration (shown on Fig 2).
11. **Single-seed / no-CI disclosed** (§4, §10).
12. **"diverged" → "degraded"** (the recovery plateaued; alignment *quality* degraded).
13. **"no lab, no patients, no budget" reframed** as scope ("public data only"), not poverty.
14. **Figure fixes:** Fig 1 anchor-only band + "≈8%"; Fig 3 "validated" band shrunk to ~20% PER,
    pooled trend line removed; Fig 2 as above; voice standardized to "I".

## Not changed (verified fine / deliberately kept)
- Correct use of PER, principal angle, participation ratio, Procrustes, CTC/forced alignment,
  threshold crossings / spike-band power.
- The rediscovery admission (Degenhart 2020 + Williams 2021), the category-error note, n=1, and the
  sober "solid, if unsurprising" tone — the paper's credibility; left intact.
