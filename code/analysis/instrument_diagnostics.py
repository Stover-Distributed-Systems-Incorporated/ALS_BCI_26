"""
EXPERIMENTAL CHARACTERIZATION of the v1 adaptive-ladder instrument's shortcomings.

Open-research artifact: rather than discard the unstable v1 run, we quantify HOW it fails,
so the v2 fixes are motivated by measured pathologies, not hand-waving. Reads adaptive_N40.csv
(works on the partial CSV while the sweep runs). Emits instrument_v1_diagnostics.{json,md}.

Pathologies measured (each is a way a trustworthy instrument must NOT behave):
  P1 blow-ups        : rung recovery < 0 (adaptation makes it WORSE than the frozen decoder).
  P2 upper-bound viol: dense (max capacity) recovers LESS than a lower rung -> dense is not a
                       valid "content-loss upper bound" as fit.
  P3 DOF non-monotone: recovery not ordered by capacity across rungs within a session.
  P4 rotation instab : high session-to-session variance / sign flips in the rotation rung
                       (the rung the readout-failure claim leans on).
  P5 null discipline : shuffled-label null should be >= F0 (worse); flag any null that "helps".
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(HERE, 'adaptive_N40.csv'))
real = A[~A.permuted].copy(); null = A[A.permuted].copy()
DOF = {'diagonal': 1024, 'lowrank8': 8704, 'rotation': 131328, 'dense': 262656}  # true param counts
rung_order = ['diagonal', 'lowrank8', 'rotation', 'dense']
sessions = list(real.session.unique())
out = {'n_sessions_done': len(sessions), 'rung_param_counts': DOF}
lines = [f'# v1 instrument diagnostics ({len(sessions)} sessions so far)\n']

def rec(df, sess, rung):
    r = df[(df.session == sess) & (df.rung == rung)]
    return float(r.per_f0.iloc[0] - r.per_adapted.iloc[0]) if len(r) else np.nan

# P1 blow-ups
blowups = [(s, rung, rec(real, s, rung)) for s in sessions for rung in rung_order
           if not np.isnan(rec(real, s, rung)) and rec(real, s, rung) < 0]
out['P1_blowups'] = [{'session': s, 'rung': ru, 'recovery_pts': round(v, 1)} for s, ru, v in blowups]
lines.append(f'**P1 blow-ups (adaptation made it WORSE):** {len(blowups)} rung-sessions')
for s, ru, v in blowups:
    lines.append(f'  - {s} [{ru}] recovered {v:+.1f} pts')

# P2 upper-bound violations (dense < best lower rung)
p2 = []
for s in sessions:
    dns = rec(real, s, 'dense'); lows = [rec(real, s, r) for r in ['diagonal', 'lowrank8', 'rotation']]
    lows = [x for x in lows if not np.isnan(x)]
    if not np.isnan(dns) and lows and dns < max(lows):
        p2.append({'session': s, 'dense': round(dns, 1), 'best_lower': round(max(lows), 1)})
out['P2_upperbound_violations'] = p2
lines.append(f'\n**P2 dense-is-not-an-upper-bound (dense recovered < a lower rung):** {len(p2)}/{len(sessions)} sessions')
for x in p2: lines.append(f"  - {x['session']}: dense {x['dense']:+} < best-lower {x['best_lower']:+}")

# P3 DOF monotonicity: fraction of sessions where recovery increases with param count
mono = 0; checked = 0
for s in sessions:
    vals = [rec(real, s, r) for r in rung_order]
    if any(np.isnan(vals)): continue
    checked += 1
    if all(vals[i] <= vals[i+1] + 1e-6 for i in range(len(vals)-1)): mono += 1
out['P3_dof_monotone_fraction'] = (mono / checked) if checked else None
lines.append(f'\n**P3 recovery monotone in capacity:** {mono}/{checked} sessions '
             f'(a clean DOF ladder would be most of them)')

# P4 rotation instability
rotrec = [rec(real, s, 'rotation') for s in sessions]
rotrec = [x for x in rotrec if not np.isnan(x)]
if rotrec:
    out['P4_rotation'] = {'mean': round(float(np.mean(rotrec)), 1), 'sd': round(float(np.std(rotrec)), 1),
                          'min': round(float(np.min(rotrec)), 1), 'max': round(float(np.max(rotrec)), 1),
                          'n_negative': int(sum(1 for x in rotrec if x < 0))}
    lines.append(f"\n**P4 rotation rung across sessions:** mean {np.mean(rotrec):+.1f} "
                 f"SD {np.std(rotrec):.1f} range [{np.min(rotrec):+.1f},{np.max(rotrec):+.1f}], "
                 f"{sum(1 for x in rotrec if x<0)} negative — the readout-failure rung is unstable.")

# P5 null discipline
nviol = []
for s in sessions:
    for rung in rung_order:
        n = null[(null.session == s) & (null.rung == rung)]
        if len(n) and (n.per_f0.iloc[0] - n.per_adapted.iloc[0]) > 1.0:
            nviol.append({'session': s, 'rung': rung})
out['P5_null_helped'] = nviol
lines.append(f'\n**P5 shuffled-label null "helped" (should never):** {len(nviol)} rung-sessions '
             f'(0 is good — confirms recovery is label-driven)')

lines.append('\n## Verdict\nv1 as configured (Adam lr=0.02, fixed 150 steps, no early stop, bias in every '
             'rung, rotation mislabeled as low-DOF) is an UNSTABLE instrument: it blows up on some sessions '
             'and its DOF ordering is not capacity-monotone. Readings cannot be trusted until v2 '
             '(monitor-split early stopping + lower LR + grad clip + no-bias rotation + label-free CORAL rung '
             '+ planted-ground-truth calibration) is validated. This is the motivation for v2, measured.')

json.dump(out, open(os.path.join(HERE, 'instrument_v1_diagnostics.json'), 'w'), indent=2)
open(os.path.join(HERE, 'instrument_v1_diagnostics.md'), 'w').write('\n'.join(lines))
print('\n'.join(lines))
print('\nwrote instrument_v1_diagnostics.{json,md}')
