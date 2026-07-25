"""
Geometry-drift figure: the ALS degradation is BOTH rotation (readout-fixable)
AND collapse (content loss). Two panels (no dual-axis), model-free, Switchboard.
"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, 'geometry_stats.csv'))

# Okabe-Ito, epoch as a time gradient
tagcol = {'anchor':'#0072B2', 'floor':'#56B4E9', 'future_early':'#E69F00',
          'future_late':'#D55E00', 'quarantined_or_train':'#999999'}
INK, MUT, GRID = '#1a1a1a', '#666666', '#dddddd'
plt.rcParams.update({'font.size':10,'axes.edgecolor':MUT,'axes.linewidth':0.8,'text.color':INK,
                     'axes.labelcolor':INK,'xtick.color':MUT,'ytick.color':MUT,'figure.dpi':140})

fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.4))
fig.suptitle('Phase 1 diagnostic — neural manifold drift over 20 months (model-free, Switchboard)',
             fontsize=13, fontweight='bold', y=0.99, color=INK)

def panel(a, ycol, title, ylab, interp, higher_is):
    for t, c in tagcol.items():
        s = df[df.tag == t]
        if len(s):
            a.scatter(s.day, s[ycol], s=34, color=c, alpha=0.85, edgecolor='white',
                      linewidth=0.5, label=t.replace('_', '-'), zorder=3)
    r, p = spearmanr(df.day, df[ycol]); ts = theilslopes(df[ycol], df.day)
    xs = np.array([df.day.min(), df.day.max()])
    a.plot(xs, ts[1] + ts[0]*xs, color=INK, linewidth=1.6, zorder=4)
    a.set_title(title, fontsize=10.5, loc='left')
    a.set_xlabel('Post-implant day'); a.set_ylabel(ylab)
    a.grid(True, color=GRID, linewidth=0.6); a.set_axisbelow(True)
    a.annotate(f'Spearman ρ={r:+.2f}, p={p:.1e}\n{interp}', xy=(0.03, 0.03 if higher_is=='up' else 0.97),
               xycoords='axes fraction', va='bottom' if higher_is=='up' else 'top',
               fontsize=9, color=MUT)
    return r, p

panel(ax[0], 'mean_principal_angle_deg',
      'A. Manifold ROTATION vs time  →  readout-failure component (fixable)',
      'Mean principal angle to\nanchor subspace (deg)',
      'code rotates away from early subspace', 'up')
panel(ax[1], 'participation_ratio',
      'B. Manifold COLLAPSE vs time  →  content/signal-loss component (not fixable)',
      'Participation ratio\n(effective dimensionality)',
      'neural code loses dimensions', 'down')
ax[0].legend(frameon=False, fontsize=8, loc='lower right', title='epoch', title_fontsize=8)

fig.text(0.5, 0.005,
         'The degradation is BOTH: the code rotates (an adaptive reader could track this) AND collapses in dimensionality '
         '(no reader can recover this). Phase 1 quantifies how much PER decay each accounts for.\n'
         'Caveat: features are per-block z-scored, so these measure covariance-structure drift; participation-ratio collapse '
         'is consistent with signal loss but not proof of it (see PHASE1_PROTOCOL.md §6-8).',
         ha='center', fontsize=8.3, color=MUT, style='italic')
plt.tight_layout(rect=[0, 0.04, 1, 0.95])
out = os.path.join(HERE, 'phase1_geometry.png')
plt.savefig(out, bbox_inches='tight', facecolor='white')
print('wrote', out)
