"""
Phase 0 drift figure + corpus-controlled analysis.
Honest story in 4 panels:
  A) val PER vs post-implant day (session points, colored by dominant corpus,
     sized by phonemes) — the raw temporal signal, with corpus visible.
  B) PER by corpus — the size of the corpus-difficulty confound.
  C) Switchboard-ONLY per-session PER vs day — drift controlled for corpus.
  D) training-set size vs day — shows late degradation isn't a train-data artifact.
Outputs phase0_drift.png and prints the key stats.
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = os.path.dirname(os.path.abspath(__file__))
tl = pd.read_csv(os.path.join(HERE, 'trial_level.csv'))
ss = pd.read_csv(os.path.join(HERE, 'session_stats.csv'), parse_dates=['date'])

# Okabe-Ito CVD-safe categorical palette, fixed assignment by corpus
OI = ['#0072B2', '#009E73', '#E69F00', '#CC79A7', '#D55E00', '#56B4E9']
corpora = ['Switchboard', 'Freq words', 'Openwebtext', 'Random', 'Harvard']
cmap = {c: OI[i] for i, c in enumerate(corpora)}
INK, MUT, GRID = '#1a1a1a', '#666666', '#dddddd'

def per(g): return 100 * g.edits.sum() / g.gt_phonemes.sum()

# ---- per-session PER + dominant corpus + day ----
sess = tl.groupby('session').apply(
    lambda g: pd.Series(dict(per=per(g), phon=g.gt_phonemes.sum(),
        day=g.post_implant_day.median(),
        dom=g.groupby('corpus').gt_phonemes.sum().idxmax())), include_groups=False
).reset_index()

# ---- corpus-controlled: Switchboard-only per-session PER ----
sw = tl[tl.corpus == 'Switchboard']
sw_sess = sw.groupby('session').apply(
    lambda g: pd.Series(dict(per=per(g), phon=g.gt_phonemes.sum(),
        day=g.post_implant_day.median())), include_groups=False
).reset_index()
sw_sess = sw_sess[sw_sess.phon >= 200]  # drop tiny sessions

# ---- stats ----
r_all, p_all = spearmanr(sess.day, sess.per)
r_sw,  p_sw  = spearmanr(sw_sess.day, sw_sess.per)
ts = theilslopes(sw_sess.per, sw_sess.day)  # robust slope, %PER per day
r_tr, p_tr = spearmanr(ss.dropna(subset=['val_per']).n_train_trials,
                       ss.dropna(subset=['val_per']).val_per)
print(f'PER vs day (all corpora): rho={r_all:+.3f} p={p_all:.4f}')
print(f'PER vs day (Switchboard only, corpus-controlled): rho={r_sw:+.3f} p={p_sw:.4f}')
print(f'Switchboard robust slope: {ts[0]*30:+.3f} %PER per 30 days ({ts[0]*365:+.1f} %PER/yr)')
print(f'PER vs train trials: rho={r_tr:+.3f} p={p_tr:.4f}')
swm = sw_sess.day.median()
print(f'Switchboard early-half PER {sw_sess[sw_sess.day<=swm].per.mean():.2f}% '
      f'-> late-half {sw_sess[sw_sess.day>swm].per.mean():.2f}%')

# ---- figure ----
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUT, 'axes.linewidth': 0.8,
                     'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUT,
                     'ytick.color': MUT, 'figure.dpi': 140})
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
fig.suptitle('Phase 0 — Card T15 baseline: decoder accuracy across 20 months (val split)',
             fontsize=13, fontweight='bold', y=0.98, color=INK)

# A) PER vs day, colored by dominant corpus, sized by phonemes
a = ax[0, 0]
for c in corpora:
    s = sess[sess.dom == c]
    if len(s):
        a.scatter(s.day, s.per, s=np.sqrt(s.phon)*3.5, color=cmap[c], alpha=0.8,
                  edgecolor='white', linewidth=0.6, label=c, zorder=3)
a.set_title('A. Val PER by session (color = dominant corpus, size = phonemes)', fontsize=10.5, loc='left')
a.set_xlabel('Post-implant day'); a.set_ylabel('Phoneme error rate (%)')
a.grid(True, color=GRID, linewidth=0.6); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=8, loc='upper left', title='corpus', title_fontsize=8)
a.annotate(f'all-corpora trend: Spearman ρ={r_all:+.2f}, p={p_all:.3f}',
           xy=(0.97, 0.03), xycoords='axes fraction', ha='right', fontsize=8.5, color=MUT)

# B) PER by corpus (the confound magnitude) — horizontal bars sorted
b = ax[0, 1]
cp = tl.groupby('corpus').apply(lambda g: per(g), include_groups=False).sort_values()
ph = tl.groupby('corpus').gt_phonemes.sum()
ypos = np.arange(len(cp))
b.barh(ypos, cp.values, color=[cmap.get(c, MUT) for c in cp.index], height=0.62, zorder=3)
for i, (c, v) in enumerate(cp.items()):
    b.text(v + 0.3, i, f'{v:.1f}%  (n={ph[c]//1000}k ph)', va='center', fontsize=8, color=INK)
b.set_yticks(ypos); b.set_yticklabels(cp.index, fontsize=9)
b.set_title('B. PER by corpus — corpus difficulty is a large confound', fontsize=10.5, loc='left')
b.set_xlabel('Phoneme error rate (%)'); b.set_xlim(0, cp.max()*1.35)
b.grid(True, axis='x', color=GRID, linewidth=0.6); b.set_axisbelow(True)

# C) Switchboard-only PER vs day — corpus-controlled drift test
c = ax[1, 0]
c.scatter(sw_sess.day, sw_sess.per, s=np.sqrt(sw_sess.phon)*3.5, color=cmap['Switchboard'],
          alpha=0.85, edgecolor='white', linewidth=0.6, zorder=3)
xs = np.array([sw_sess.day.min(), sw_sess.day.max()])
c.plot(xs, ts[1] + ts[0]*xs, color=INK, linewidth=1.6, zorder=4,
       label=f'Theil-Sen: {ts[0]*365:+.1f} %PER/yr')
c.set_title('C. Switchboard-only PER vs time — drift controlled for corpus', fontsize=10.5, loc='left')
c.set_xlabel('Post-implant day'); c.set_ylabel('Switchboard PER (%)')
c.grid(True, color=GRID, linewidth=0.6); c.set_axisbelow(True)
c.legend(frameon=False, fontsize=8.5, loc='upper left')
c.annotate(f'ρ={r_sw:+.2f}, p={p_sw:.3f}', xy=(0.97, 0.03), xycoords='axes fraction',
           ha='right', fontsize=8.5, color=MUT)

# D) training-set size vs day — confound check
d = ax[1, 1]
sd = ss.dropna(subset=['val_per']).copy()
d.scatter(sd['date'], sd['n_train_trials'], s=28, color=MUT, alpha=0.75, zorder=3)
d.set_title('D. Training trials per session vs time — not a train-data artifact', fontsize=10.5, loc='left')
d.set_xlabel('Session date'); d.set_ylabel('# training trials')
d.grid(True, color=GRID, linewidth=0.6); d.set_axisbelow(True)
d.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
d.annotate(f'PER vs train trials: ρ={r_tr:+.2f}, p={p_tr:.3f}',
           xy=(0.97, 0.95), xycoords='axes fraction', ha='right', va='top', fontsize=8.5, color=MUT)
for lab in d.get_xticklabels(): lab.set_rotation(30); lab.set_ha('right')

fig.text(0.5, 0.005, 'CAVEAT: val splits were seen in training (per-session day-layers). '
         'This is a motivating look, NOT the fixed-reader drift test (that is Phase 1).',
         ha='center', fontsize=8.5, color=MUT, style='italic')
plt.tight_layout(rect=[0, 0.02, 1, 0.96])
out = os.path.join(HERE, 'phase0_drift.png')
plt.savefig(out, bbox_inches='tight', facecolor='white')
print('wrote', out)
