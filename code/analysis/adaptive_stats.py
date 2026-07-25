"""
Phase 1 statistics for the adaptive DOF ladder (adaptive_N40.csv).
Formal tests behind the payoff figure:
  1. Does a low-DOF map recover accuracy?  paired Wilcoxon per_f0 vs per_rung (future).
  2. Is recovery label-driven?             per_f0 - per_real  vs  per_f0 - per_shuffled (null).
  3. Does recovery scale with drift?       Spearman(recovery pts, per_f0).
  4. Is there an irrecoverable residual?    one-sample Wilcoxon (per_dense - floor) > 0.
  5. Placebo: recovery on held-out-early FLOOR sessions should be ~0.
Writes adaptive_stats.json.
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(HERE, 'adaptive_N40.csv'))
D = pd.read_csv(os.path.join(HERE, 'fixed_decay.csv'))
floor_mean = D[D.tag == 'floor'].per.mean()
real = A[~A.permuted]; null = A[A.permuted]
fut = real[real.tag.str.startswith('future')]
out = {'floor_mean_PER': float(floor_mean), 'n_future_sessions': int(fut.session.nunique())}

print(f'floor (no-drift) PER = {floor_mean:.2f}%   future sessions = {fut.session.nunique()}\n')
print(f'{"rung":10s} {"mean F0":>8s} {"mean adpt":>9s} {"recover":>8s} {"vs-floor gap closed":>20s} {"Wilcoxon p":>11s}')
for rung in ['rotation', 'diagonal', 'lowrank8', 'dense']:
    r = fut[fut.rung == rung]
    if len(r) < 3: continue
    rec = (r.per_f0 - r.per_adapted).values
    gap = (r.per_f0 - floor_mean).values
    frac = np.clip(rec / gap, -2, 2)
    try: p = wilcoxon(r.per_adapted, r.per_f0, alternative='less').pvalue
    except Exception: p = np.nan
    out[rung] = {'mean_f0': float(r.per_f0.mean()), 'mean_adapted': float(r.per_adapted.mean()),
                 'mean_recovery_pts': float(rec.mean()), 'mean_frac_gap_closed': float(np.nanmean(frac)),
                 'wilcoxon_p_lt_f0': float(p)}
    print(f'{rung:10s} {r.per_f0.mean():7.2f}% {r.per_adapted.mean():8.2f}% {rec.mean():+7.1f} '
          f'{100*np.nanmean(frac):18.0f}% {p:11.4f}')

# 2. recovery vs shuffled-label null (rotation), paired by session
print('\n[null] rotation recovery vs shuffled-label null (paired by session):')
for rung in ['rotation', 'dense']:
    rr = fut[fut.rung == rung][['session', 'per_f0', 'per_adapted']].rename(columns={'per_adapted': 'real'})
    nn = null[null.rung == rung][['session', 'per_adapted']].rename(columns={'per_adapted': 'shuf'})
    m = rr.merge(nn, on='session')
    if len(m) >= 3:
        rec_real = m.per_f0 - m.real; rec_shuf = m.per_f0 - m.shuf
        p = wilcoxon(rec_real, rec_shuf, alternative='greater').pvalue
        out[f'{rung}_vs_null_p'] = float(p)
        print(f'  {rung:10s}: real recovers {rec_real.mean():+.1f} pts vs null {rec_shuf.mean():+.1f} pts  '
              f'(Wilcoxon real>null p={p:.4f})')

# 3. recovery scales with drift?
print('\n[scaling] does more decay => more recoverable?')
for rung in ['rotation', 'dense']:
    r = fut[fut.rung == rung]
    if len(r) >= 4:
        rho, p = spearmanr(r.per_f0, r.per_f0 - r.per_adapted)
        out[f'{rung}_recovery_vs_drift'] = {'rho': float(rho), 'p': float(p)}
        print(f'  {rung:10s}: Spearman(recovery, F0 decay) rho={rho:+.2f} p={p:.4f}')

# 4. irrecoverable residual
dns = fut[fut.rung == 'dense']
if len(dns) >= 3:
    resid = dns.per_adapted - floor_mean
    p = wilcoxon(resid, alternative='greater').pvalue
    out['content_loss_residual'] = {'mean_pts_above_floor': float(resid.mean()), 'wilcoxon_p_gt0': float(p)}
    print(f'\n[content loss] dense-adapted still {resid.mean():+.1f} pts above floor '
          f'(Wilcoxon >0 p={p:.4f}) => irrecoverable residual even with full refit')

# 5. placebo on floor sessions
flr = real[(real.tag == 'floor') & (real.rung == 'rotation')]
if len(flr):
    out['placebo_floor_rotation_recovery_pts'] = float((flr.per_f0 - flr.per_adapted).mean())
    print(f'\n[placebo] rotation recovery on held-out-early FLOOR sessions: '
          f'{(flr.per_f0 - flr.per_adapted).mean():+.1f} pts (should be ~0; F0 already works there)')

json.dump(out, open(os.path.join(HERE, 'adaptive_stats.json'), 'w'), indent=2)
print('\nwrote adaptive_stats.json')
