"""
Generate figures for the write-up 'The Reader, Not the Book'.
Reads the committed experiment CSVs; writes PNGs to results/figures/.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MT = ROOT / "code" / "analysis"
OUT = ROOT / "results" / "figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 150, 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 11,
    'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
})
C = {'anchor': '#2a7fb8', 'floor': '#7bb6d6', 'future_early': '#e08214', 'future_late': '#b2182b',
     'good': '#2a924a', 'bad': '#b2182b', 'neutral': '#666666', 'accent': '#5e3c99'}

# ---------------------------------------------------------------- FIG 1: decay
d = pd.read_csv(f"{MT}/fixed_decay.csv")
fig, ax = plt.subplots(figsize=(8, 4.6))
labels = {'anchor': 'anchor (decoder trained here)', 'floor': 'held-out early (no drift)',
          'future_early': 'future — early (months later)', 'future_late': 'future — late (~1.5–2 yr later)'}
for tag in ['anchor', 'floor', 'future_early', 'future_late']:
    s = d[d.tag == tag]
    ax.scatter(s.day, s.per, c=C[tag], s=48, label=labels[tag], zorder=3, edgecolor='white', linewidth=0.6)
anch = d[d.tag == 'anchor']   # anchor-only (floor sessions excluded so the label isn't a pooled mean)
ax.axhspan(anch.per.min(), anch.per.max(), color=C['anchor'], alpha=0.06, zorder=0)
ax.axhline(anch.per.mean(), color=C['anchor'], ls=':', lw=1, alpha=0.7, zorder=1)
ax.text(d.day.max(), anch.per.mean() - 2, f"anchor mean ≈ {anch.per.mean():.0f}% PER",
        ha='right', va='top', color=C['anchor'], fontsize=9)
ax.set_xlabel("Days since the decoder was trained")
ax.set_ylabel("Phoneme error rate (%)  ↑ = worse")
ax.set_title("A frozen speech decoder fails forward in time")
ax.set_ylim(0, 82); ax.legend(loc='center left', fontsize=9)
ax.annotate("catastrophic decay\n(≈8% → 48–75%)", xy=(420, 66), xytext=(210, 40),
            fontsize=9, color=C['future_late'],
            arrowprops=dict(arrowstyle='->', color=C['future_late'], lw=1.2))
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_decay.png", bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- FIG 2: calibration (2 panels)
probe = pd.read_csv(f"{MT}/calib_rotation_probe.csv")
def pf(cfg): return float(probe[probe.config == cfg].recovered_frac.iloc[0]) * 100
v3 = pd.read_csv(f"{MT}/align_v3_3_calibration.csv")
def v3f(test, it=0):
    r = v3[(v3.test == test) & (v3.iteration == it)]
    return float(r.recovered_frac.iloc[0]) * 100

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

# panel A: gradient-fit fails, closed-form works
namesA = ["gradient-fit\n(gentle)", "gradient-fit\n(aggressive)", "closed-form\nProcrustes"]
valsA = [pf('a_v2_lr.005_s200_gate'), pf('b_gd_lr0.1_s1000'), pf('c_procrustes_oracle')]
colA = [C['bad'], C['bad'], C['good']]
disp = [max(v, -100) for v in valsA]  # clip for display
bars = a1.bar(namesA, disp, color=colA, width=0.62, edgecolor='white')
a1.axhline(0, color='#333', lw=0.8); a1.axhline(100, color=C['good'], ls=':', lw=1, alpha=0.6)
for b, v, yy in zip(bars, valsA, disp):
    if v >= 0:
        a1.text(b.get_x()+b.get_width()/2, yy+4, f"{v:.0f}%", ha='center', va='bottom', fontsize=9, color='#222')
    else:
        a1.text(b.get_x()+b.get_width()/2, yy-6, f"{v:.0f}% (off scale)", ha='center', va='top', fontsize=8.5, color=C['bad'])
a1.set_ylim(-120, 120); a1.set_ylabel("% of the accuracy gap recovered")
a1.set_title("Fitting the re-aiming map: what worked")
a1.text(0.5, -0.34, "Recovering a KNOWN, information-preserving rotation. Gradient-fit\ngoes blind or overfits to the wrong map (−177% to −563% across\nsettings); the closed-form solve recovers it. (I kept the closed-form.)",
        transform=a1.transAxes, ha='center', va='top', fontsize=8.3, color='#444')

# panel B: closed-form instrument response to ground truth
namesB = ["content\nre-orientation", "full-space\nrotation", "content\ndestroyed", "nothing\nwrong"]
valsB = [v3f('content_rotation'), v3f('full_rotation'), v3f('projection_k100'), 0.0]
colB = [C['good'], '#b8912a', C['bad'], C['neutral']]
subs = ["readout drift", "≈ real drift", "content loss", "identity"]
bars = a2.bar(namesB, valsB, color=colB, width=0.62, edgecolor='white')
a2.axhline(0, color='#333', lw=0.8); a2.axhline(100, color=C['good'], ls=':', lw=1, alpha=0.6)
for b, v, s in zip(bars, valsB, subs):
    a2.text(b.get_x()+b.get_width()/2, v + 3, f"{v:.0f}%", ha='center', va='bottom', fontsize=9)
    if v >= 20:
        a2.text(b.get_x()+b.get_width()/2, 6, s, ha='center', va='bottom', fontsize=7.8, color='white')
    else:
        a2.text(b.get_x()+b.get_width()/2, -3.5, s, ha='center', va='top', fontsize=7.8, color='#555')
a2.annotate("→12%\nunder guard", xy=(2, valsB[2]), xytext=(2.05, 48), fontsize=7.3, color='#555',
            ha='center', arrowprops=dict(arrowstyle='->', color='#aaa', lw=0.8))
a2.set_ylim(-8, 120); a2.set_ylabel("% of the accuracy gap recovered")
a2.set_title("Calibrated response to known ground truth")
a2.text(0.5, -0.32, "The 100% is partly guaranteed by construction (plant and\naligner share a subspace) and holds only in an easy regime;\nthe honest test is the silent failure at real error (Fig. 3).",
        transform=a2.transAxes, ha='center', va='top', fontsize=8.3, color='#444')
fig.suptitle("Building — and calibrating — an honest instrument", fontsize=13, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_calibration.png", bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- FIG 3: the wall (2 panels)
brk = pd.read_csv(f"{MT}/redteam_breakage_stress.csv")
rr = pd.read_csv(f"{MT}/redteam_realregime.csv")
b0 = brk[brk.iteration == 0]
rr0 = rr[rr.iteration == 0]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

# panel A: alignment agreement vs induced PER
real_lo, real_hi = 62, 75  # real future-session PER band from fixed_decay
a1.axvspan(real_lo, real_hi, color=C['future_late'], alpha=0.12, zorder=0)
a1.text((real_lo+real_hi)/2, 0.02, "real late\nsessions", ha='center', va='bottom',
        color=C['future_late'], fontsize=8.5)
a1.axvspan(0, 20, color=C['good'], alpha=0.08, zorder=0)
a1.text(10, 0.02, "calibration\nvalidated here", ha='center', va='bottom', color=C['good'], fontsize=8.5)
# points: rotations (recoverable) vs loss/offset (not)
rot = b0[b0.kind == 'rotation']
a1.scatter(rot.f0_per, rot.align_agree, c=C['good'], s=55, zorder=3, edgecolor='white', label='recoverable rotation')
loss = pd.concat([rr0[rr0.case.str.startswith('proj')], b0[b0.kind.isin(['diag','dead','affine'])]])
a1.scatter(loss.f0_per, loss.align_agree, c=C['bad'], s=55, marker='s', zorder=3, edgecolor='white',
           label='content-loss / offset')
mix = rr0[rr0.case == 'mixed_rot80_kill20']
a1.scatter(mix.f0_per, mix.align_agree, c=C['accent'], s=90, marker='*', zorder=4, edgecolor='white',
           label='realistic mix (Fig 3B)')
# (no connecting line: the points span different transform families, so a single curve would
#  imply one functional law; the scatter + shaded regions carry the point on their own)
a1.axvline(47, color='#b8912a', ls=':', lw=1.3)
a1.text(47.5, 0.9, "max PER a pure\nrecoverable rotation\ncan even produce", fontsize=8, color='#8a6d1f', va='top')
a1.set_xlabel("Decoder error the transform induces (% PER)")
a1.set_ylabel("Forced-alignment frame agreement")
a1.set_title("The instrument breaks where the data lives")
a1.set_xlim(0, 100); a1.set_ylim(0, 1.0); a1.legend(loc='upper right', fontsize=8.2)

# panel B: recovery vs iteration — silent failure on realistic mix
def series(df, case, col='case'):
    s = df[df[col] == case].sort_values('iteration')
    return s.iteration.values, s.recovered_frac.values * 100
it, y = series(brk, 'content_rot_80deg', 'case'); a2.plot(it, y, '-o', color=C['good'], label='pure re-orientation (content intact)')
it, y = series(rr, 'proj_k70'); a2.plot(it, y, '-s', color=C['bad'], label='content destroyed (k=70)')
it, y = series(rr, 'mixed_rot80_kill20'); a2.plot(it, y, '-*', color=C['accent'], ms=12, label='realistic mix @ 56% PER\n(truth: ~half recoverable)')
a2.axhline(0, color='#333', lw=0.8)
a2.fill_between([-0.2, 2.2], -12, 0, color=C['bad'], alpha=0.06)
a2.set_xlim(-0.15, 2.15); a2.set_ylim(-15, 110); a2.set_xticks([0, 1, 2])
a2.set_xlabel("Refinement iteration"); a2.set_ylabel("% recovered  (negative = made it worse)")
a2.set_title("At realistic breakage, it fails silently")
a2.legend(loc='center right', fontsize=8.2)
a2.annotate("labels recoverable\ncontent 'lost' and\nmakes accuracy worse", xy=(2, -6), xytext=(0.55, -11),
            fontsize=8, color=C['accent'], arrowprops=dict(arrowstyle='->', color=C['accent'], lw=1))
fig.suptitle("Why the question can't be answered on this data", fontsize=13, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_thewall.png", bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- FIG 4: geometry (supporting)
g = pd.read_csv(f"{MT}/geometry_stats.csv")
g = g[g.tag.isin(['anchor', 'floor', 'future_early', 'future_late'])]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
for tag in ['anchor', 'floor', 'future_early', 'future_late']:
    s = g[g.tag == tag]
    a1.scatter(s.day, s.mean_principal_angle_deg, c=C[tag], s=42, edgecolor='white', linewidth=0.5, label=tag.replace('_', ' '))
    a2.scatter(s.day, s.participation_ratio, c=C[tag], s=42, edgecolor='white', linewidth=0.5)
a1.set_xlabel("Days since training"); a1.set_ylabel("Mean principal angle (°)")
a1.set_title("The code rotates over time…"); a1.legend(fontsize=8.2, loc='lower right'); a1.set_ylim(25, 70)
a1.text(0.03, 0.96, "…but note it is already ~40° among the\nanchor days at ~8% PER (confound).",
        transform=a1.transAxes, va='top', fontsize=8, color='#555')
a2.set_xlabel("Days since training"); a2.set_ylabel("Participation ratio (effective dim.)")
a2.set_title("…and its effective dimensionality collapses")
a2.text(0.03, 0.05, "PR also drops within the stable window,\nso it is not a clean 'content-loss' readout.",
        transform=a2.transAxes, va='bottom', fontsize=8, color='#555')
fig.suptitle("What kind of drift? (supporting, heavily caveated)", fontsize=13, fontweight='bold', y=1.02)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_geometry.png", bbox_inches='tight'); plt.close(fig)

print("wrote:")
for f in sorted(os.listdir(OUT)):
    print("  ", os.path.join(OUT, f))
