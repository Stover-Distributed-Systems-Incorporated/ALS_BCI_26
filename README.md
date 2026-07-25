<div align="center">

# The Reader, Not the Book

### A stress-tested investigation of longitudinal decoder failure in an ALS speech BCI

**~20 months · 45 sessions · 256 neural channels · one deliberately frozen decoder**

[Read the research note](research/research-note.md) ·
[Inspect the protocol](research/protocol.md) ·
[Reproduce the data](reproducibility/README.md)

</div>

![A frozen speech decoder fails forward in time](results/figures/fig1_decay.png)

## The question

When a brain–computer decoder fails over time, has neural information disappeared—or
has the reader simply drifted out of alignment with a still-intact code?

We tested that distinction on public longitudinal intracortical speech-BCI recordings
from a participant with ALS. A five-layer GRU–CTC decoder was trained on early sessions,
frozen, and evaluated forward in time. We then built and adversarially calibrated an
orthogonal alignment instrument intended to separate recoverable representational drift
from irrecoverable content loss.

The most important result is not a triumphant positive. It is a carefully bounded
negative result: the instrument fails silently in the high-error regime occupied by the
real late sessions, while ordinary recalibration restores high accuracy. This repository
publishes both the finding and the failure envelope.

## What held up

| Finding | Evidence | Interpretation |
| --- | --- | --- |
| The frozen reader decays from ≈8% to 62–75% phoneme error | 27 longitudinal evaluation sessions | Fixed decoder alignment fails dramatically over time |
| Error increases with elapsed time | Spearman ρ = +0.807; Theil–Sen +10.7 PER points/year | Strong longitudinal association, not a clean degeneration measure |
| Neural geometry rotates and contracts | Principal angle rises; participation ratio falls | Suggestive drift texture with substantial confounding |
| The proposed estimator fails above ≈50% error | Real-regime synthetic stress tests | Real-session decomposition would produce plausible but unreliable numbers |
| Recalibration restores ≈10% phoneme error in our reproduction | Session-adaptive benchmark | The information remains decodable across the observed window |

> **Bottom line:** a working BCI is a poor place to search for lost content. Its continued
> success under recalibration is evidence that the recorded information remains available.

## The instrument—and the wall

| Calibration | Result |
| --- | ---: |
| Within-subspace content re-orientation | ≈100% recovered |
| Full-space rotation | 57% recovered |
| Rank-reducing content destruction | 29% recovered |
| Realistic mixed drift + loss at 56% error | Negative recovery; silent failure |

![Calibration and failure envelope](results/figures/fig3_thewall.png)

The synthetic success case validates the solver, not the real-data inference. Forced
alignment quality collapses as the frozen decoder becomes inaccurate, precisely where the
future sessions live. We stopped before producing real-session decomposition numbers.

## Repository map

```text
ALS_BCI_26/
├── research/          paper-style note, protocol, experiment log, red-team reviews
├── results/           publication figures, source tables, interactive Plotly assets
├── code/              fixed-reader, alignment, calibration, diagnostics, plotting
├── reproducibility/   data restoration links, checksums, provenance, environment guide
└── foundations/       pinned upstream repositories used as the technical foundation
```

## Reproduce the work

The raw neural data and trained model weights are intentionally not committed. Public
source links, exact dataset versions, direct Dryad file endpoints, DANDI commands, and
SHA-256 checksums for the original local data tree are preserved in
[reproducibility](reproducibility/README.md).

```bash
git clone --recurse-submodules \
  git@github.com:Stover-Distributed-Systems-Incorporated/ALS_BCI_26.git
cd ALS_BCI_26

# Follow the data acquisition and environment notes:
less reproducibility/README.md
```

The analysis code reflects an exploratory research workflow and assumes the data layout
documented in the reproducibility guide. Start with `code/analysis/fixed_eval.py`,
`code/analysis/align_v3_3.py`, and `code/analysis/redteam_realregime.py`.

## Research integrity

This project was designed around explicit falsifiers and a pre-real-data gate. Four
independent adversarial reviews examined estimator validity, prior art, robustness, and
claim scope. When the estimator failed its real-regime stress test, the decomposition
experiment was stopped rather than reported.

- [Full research note](research/research-note.md)
- [Predefined protocol](research/protocol.md)
- [Open experiment log](research/experiment-log.md)
- [Adversarial review](research/adversarial-review.md)
- [Paper red-team](research/paper-red-team.md)

## Foundations and attribution

This work builds on two public research codebases, pinned here as Git submodules:

- [Neuroprosthetics-Lab/nejm-brain-to-text](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text)
  at commit `980a5b7`
- [fwillett/speechBCI](https://github.com/fwillett/speechBCI)
  at commit `522a960`

The underlying T15 data are associated with Card et al., *An Accurate and Rapidly
Calibrating Speech Neuroprosthesis* (NEJM, 2024), Dryad DOI
[10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85).
See [CITATION.md](CITATION.md) for the primary literature and attribution details.

## Scope

This is an `n = 1` longitudinal case study. It does not establish that
neurodegeneration is generally a readout failure, and the frozen-decoder decay conflates
neural drift, electrode-interface change, and day-to-day variability. Those limits are
part of the result, not footnotes to it.

---

**Stover Distributed Systems Incorporated · Open research, including the walls**
