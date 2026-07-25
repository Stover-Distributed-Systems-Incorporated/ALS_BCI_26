"""
Phase 1 step 1-2: build splits manifest + neural-geometry diagnostics (no model).
For each session's Switchboard TRAIN features (already per-block z-scored), measure
covariance/manifold drift vs the early-anchor reference:
  - participation ratio (effective dimensionality): COLLAPSE over time => signal/content loss
  - VAF-in-anchor-subspace: falls => activity moved out of the anchor's principal subspace
  - mean principal angle to anchor subspace: grows => rotation (code drift, readout failure)
Correlate each vs post-implant day. This distinguishes 'rotation' (readout) from
'collapse' (content) BEFORE any decoder is trained.
Outputs: splits.json, geometry_stats.csv  (+ prints trends)
"""
import os, json
import numpy as np, pandas as pd, h5py
from scipy.stats import spearmanr
from scipy.linalg import subspace_angles

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
csv_df = pd.read_csv(CSV)
blk = {(r['Date'], int(r['Block number'])): (r['Corpus'], int(r['Post-implant day']))
       for _, r in csv_df.iterrows()}

# splits from the synthesized protocol
ANCHOR = ['t15.2023.08.13','t15.2023.08.18','t15.2023.08.20','t15.2023.09.01','t15.2023.09.03',
          't15.2023.09.24','t15.2023.09.29','t15.2023.10.01','t15.2023.10.06','t15.2023.10.13','t15.2023.10.20']
FLOOR  = ['t15.2023.08.27','t15.2023.10.08','t15.2023.10.15']
DEV    = ['t15.2023.10.06']  # (overlaps anchor list in protocol; used only for hyperparam pre-reg)
FUT_E  = ['t15.2024.02.25','t15.2024.03.08','t15.2024.03.15','t15.2024.03.17','t15.2024.05.10',
          't15.2024.06.14','t15.2024.07.19','t15.2024.07.21','t15.2024.07.28']
FUT_L  = ['t15.2025.01.10','t15.2025.01.12','t15.2025.03.14','t15.2025.03.16','t15.2025.03.30','t15.2025.04.13']

def session_switchboard_moment(sess):
    """Return (XtX 512x512, n_timesteps, median_day) over Switchboard TRAIN trials."""
    f = os.path.join(DATA, sess, 'data_train.hdf5')
    if not os.path.exists(f): return None, 0, np.nan
    y, mo, dd = sess.split('.')[1:]; date = f'{y}-{mo}-{dd}'
    XtX = np.zeros((512, 512)); n = 0; days = []
    with h5py.File(f, 'r') as h:
        for k in h.keys():
            g = h[k]
            b = int(g.attrs['block_num'])
            corp, day = blk.get((date, b), (None, None))
            if corp != 'Switchboard': continue
            X = np.asarray(g['input_features'][:], dtype=np.float64)  # (T,512)
            XtX += X.T @ X; n += X.shape[0]; days.append(day)
    return XtX, n, (np.median(days) if days else np.nan)

# ---- anchor reference subspace ----
anchor_XtX = np.zeros((512, 512)); anchor_n = 0
for s in ANCHOR:
    M, n, _ = session_switchboard_moment(s)
    if n: anchor_XtX += M; anchor_n += n
Canchor = anchor_XtX / anchor_n
wA, VA = np.linalg.eigh(Canchor)          # ascending
order = np.argsort(wA)[::-1]; wA = wA[order]; VA = VA[:, order]
K = 20                                     # anchor subspace dim
Vk = VA[:, :K]
def part_ratio(w):
    w = np.clip(w, 0, None); return (w.sum()**2) / (np.square(w).sum() + 1e-12)
anchor_pr = part_ratio(wA)
print(f'anchor: {anchor_n} timesteps, participation ratio {anchor_pr:.1f}, top-{K} VAF {wA[:K].sum()/wA.sum():.3f}')

# ---- per-session geometry ----
tag = {}
for s in ANCHOR: tag[s] = 'anchor'
for s in FLOOR: tag[s] = 'floor'
for s in FUT_E: tag[s] = 'future_early'
for s in FUT_L: tag[s] = 'future_late'

rows = []
for sess in sorted(os.listdir(DATA)):
    if not os.path.isdir(os.path.join(DATA, sess)): continue
    M, n, day = session_switchboard_moment(sess)
    if n < 500: continue
    Cs = M / n
    ws, Vs = np.linalg.eigh(Cs); o = np.argsort(ws)[::-1]; ws = ws[o]; Vs = Vs[:, o]
    vaf_in_anchor = float(np.trace(Vk.T @ Cs @ Vk) / np.trace(Cs))
    angles = subspace_angles(Vk, Vs[:, :K])       # radians
    rows.append(dict(session=sess, day=day, tag=tag.get(sess, 'quarantined_or_train'),
                     n_timesteps=n, participation_ratio=part_ratio(ws),
                     vaf_in_anchor_subspace=vaf_in_anchor,
                     mean_principal_angle_deg=float(np.degrees(angles.mean())),
                     max_principal_angle_deg=float(np.degrees(angles.max()))))

df = pd.DataFrame(rows).sort_values('day').reset_index(drop=True)
df.to_csv(os.path.join(HERE, 'geometry_stats.csv'), index=False)
json.dump(dict(anchor=ANCHOR, floor=FLOOR, dev=DEV, future_early=FUT_E, future_late=FUT_L),
          open(os.path.join(HERE, 'splits.json'), 'w'), indent=2)

print(f'\n{len(df)} sessions with Switchboard data (>=500 timesteps)')
print('\n--- Spearman vs post-implant day (the geometry drift signals) ---')
for col, interp in [('participation_ratio','effective dim: DOWN=>collapse/content-loss'),
                    ('vaf_in_anchor_subspace','anchor-subspace VAF: DOWN=>code left anchor subspace'),
                    ('mean_principal_angle_deg','subspace rotation: UP=>drift/rotation')]:
    r, p = spearmanr(df['day'], df[col])
    print(f'  {col:26s} rho={r:+.3f} p={p:.4f}   [{interp}]')

fe = df[df.tag=='future_early']; fl = df[df.tag=='future_late']; an = df[df.tag=='anchor']
print(f'\nanchor        : PR {an.participation_ratio.mean():5.1f} | angle {an.mean_principal_angle_deg.mean():5.1f} deg | anchorVAF {an.vaf_in_anchor_subspace.mean():.3f}')
print(f'future-early  : PR {fe.participation_ratio.mean():5.1f} | angle {fe.mean_principal_angle_deg.mean():5.1f} deg | anchorVAF {fe.vaf_in_anchor_subspace.mean():.3f}')
print(f'future-late   : PR {fl.participation_ratio.mean():5.1f} | angle {fl.mean_principal_angle_deg.mean():5.1f} deg | anchorVAF {fl.vaf_in_anchor_subspace.mean():.3f}')
print('\nwrote geometry_stats.csv, splits.json')
