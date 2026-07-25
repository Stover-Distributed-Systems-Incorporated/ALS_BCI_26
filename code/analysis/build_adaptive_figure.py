"""
Phase 1 payoff figure — decompose the fixed-reader decay into a READOUT-FAILURE
component (recoverable by a low-DOF realignment of the frozen reader) and a
CONTENT-LOSS residual (not recoverable even by a full dense refit).

Reads adaptive_N40.csv (per-session DOF-ladder recovery) + fixed_decay.csv (floor).
Panel A: recovery ladder vs time (F0 decay -> each rung -> floor band).
Panel B: per-session decomposition  per_f0 = floor + content-loss + readout-failure,
         with the pure-rotation line showing how much the LOWEST-DOF map alone recovers.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(HERE, 'adaptive_N40.csv'))
D = pd.read_csv(os.path.join(HERE, 'fixed_decay.csv'))
floor_mean = D[D.tag == 'floor'].per.mean()
floor_sd   = D[D.tag == 'floor'].per.std()

real = A[~A.permuted].copy()
fut = real[real.tag.str.startswith('future')]
def piv(col='per_adapted'):
    return fut.pivot_table(index=['session', 'day'], columns='rung', values=col).reset_index()
P = piv().sort_values('day')
f0 = fut.groupby(['session', 'day']).per_f0.first().reset_index().sort_values('day')
P = P.merge(f0, on=['session', 'day'])
rungs = [r for r in ['rotation', 'diagonal', 'lowrank8', 'dense'] if r in P.columns]

INK, MUT, GRID = '#1a1a1a', '#666666', '#dddddd'
col = {'per_f0':'#1a1a1a', 'rotation':'#0072B2', 'diagonal':'#56B4E9',
       'lowrank8':'#009E73', 'dense':'#CC79A7'}
plt.rcParams.update({'font.size':10,'axes.edgecolor':MUT,'axes.linewidth':0.8,'text.color':INK,
                     'axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'figure.dpi':140})
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
fig.suptitle('Phase 1 — how much of the frozen reader’s decay is readout failure (fixable) vs content loss (not)?',
             fontsize=13, fontweight='bold', y=1.0, color=INK)

# ---- Panel A: recovery ladder vs time ----
a = ax[0]
a.axhspan(floor_mean - floor_sd, floor_mean + floor_sd, color='#999999', alpha=0.18, zorder=0)
a.axhline(floor_mean, color='#555555', lw=1.0, ls=':', zorder=1,
          label=f'held-out-early floor ({floor_mean:.0f}%)')
a.plot(P.day, P.per_f0, '-o', color=col['per_f0'], lw=1.8, ms=5, zorder=5,
       label='F0 frozen (do nothing)')
for r in rungs:
    a.plot(P.day, P[r], '-o', color=col[r], lw=1.4, ms=4, alpha=0.9, zorder=4,
           label=f'+ {r} map (N=40)')
a.set_title('A. Adaptive recovery ladder over 20 months', fontsize=10.5, loc='left')
a.set_xlabel('Post-implant day'); a.set_ylabel('Switchboard phoneme error rate (%)')
a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=8, loc='center left', bbox_to_anchor=(0.0, 0.62))

# ---- Panel B: decomposition (mean across future sessions) ----
b = ax[1]
P2 = P.dropna(subset=rungs)
best_low = P2[[r for r in rungs if r != 'dense']].min(axis=1) if len(rungs) > 1 else P2['rotation']
resid  = np.maximum(0, P2['dense'] - floor_mean)          # content loss (even dense can't fix)
readout = np.maximum(0, P2['per_f0'] - P2['dense'])       # recoverable by adaptation
x = P2.day.values
b.fill_between(x, 0, floor_mean, color='#cccccc', alpha=0.6, label=f'floor (unavoidable, {floor_mean:.0f}%)')
b.fill_between(x, floor_mean, floor_mean + resid, color='#D55E00', alpha=0.65,
               label='content-loss residual (dense refit can’t recover)')
b.fill_between(x, floor_mean + resid, floor_mean + resid + readout, color='#0072B2', alpha=0.55,
               label='readout-failure (recovered by adaptation)')
b.plot(x, P2['per_f0'], '-', color=INK, lw=1.4, zorder=6)
b.plot(x, P2['rotation'], '--o', color='#ffffff', mec=col['rotation'], mfc='white', ms=5, lw=1.3,
       zorder=7, label='pure rotation alone (lowest DOF)')
b.set_title('B. Decomposition of the decay (N=40 few-shot)', fontsize=10.5, loc='left')
b.set_xlabel('Post-implant day'); b.set_ylabel('Switchboard phoneme error rate (%)')
b.grid(True, color=GRID, lw=0.6); b.set_axisbelow(True)
b.legend(frameon=False, fontsize=8, loc='upper left')

# aggregate readout fraction + null
gap = (P2.per_f0 - floor_mean)
rot_frac = ((P2.per_f0 - P2.rotation) / gap).replace([np.inf, -np.inf], np.nan).mean()
dense_frac = (readout / gap).mean()
nullrec = A[A.permuted & A.tag.str.startswith('future')]
null_txt = ''
if len(nullrec):
    nm = (nullrec.per_f0 - nullrec.per_adapted).mean()
    null_txt = f'  shuffled-label null recovers {nm:+.1f} pts (should be ≤0).'
fig.text(0.5, -0.02,
         f'Across future sessions, a pure orthogonal ROTATION recovers ~{100*rot_frac:.0f}% of the above-floor gap; '
         f'a full dense refit recovers ~{100*dense_frac:.0f}%. The remaining {100*(1-dense_frac):.0f}% (orange) is '
         f'irrecoverable even by re-learning — a content-loss upper bound.' + null_txt +
         '\nCaveat: N=40 few-shot + fixed ridge/step budget; dense is under-determined, so the readout share is a '
         'lower bound and the content-loss residual an upper bound (see PHASE1_PROTOCOL.md).',
         ha='center', fontsize=8.3, color=MUT, style='italic')
plt.tight_layout(rect=[0, 0.02, 1, 0.96])
out = os.path.join(HERE, 'phase1_adaptive.png')
plt.savefig(out, bbox_inches='tight', facecolor='white')
print('wrote', out, '| rotation recovers %.0f%% of gap, dense %.0f%%' % (100*rot_frac, 100*dense_frac))
