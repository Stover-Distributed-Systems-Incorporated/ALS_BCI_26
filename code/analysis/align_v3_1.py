"""
v3.1 INSTRUMENT — subspace-restricted orthogonal Procrustes aligner.

v3 (align_v3.py) failed the planted-rotation gate: full-space orthogonal Procrustes on ~40 phoneme
class means is UNDER-DETERMINED (A^T B has rank <=40, so the SVD's orthogonal completion in the
other ~472 dims is arbitrary -> a random high-dim rotation that mangles the decoder's input;
recovered 25.6% > F0 16.9%, fitted 86deg vs planted 46.7deg). Diagnosis: 40 constraints, ~131k
unknowns.

Fix: solve the rotation ONLY inside the joint content subspace spanned by the session+anchor class
means (<=~80 dims), and make the map IDENTITY on the orthogonal complement. This re-orients the
content-bearing directions and provably leaves the rest untouched (no random destruction). The
embedded map M = Q omega Q^T + (I - Q Q^T) is exactly orthogonal.

To disentangle the two error sources we run the ROTATION test four ways:
  full  + forced-align  (= v3, reproduce failure)
  full  + oracle-means  (isolate under-determination: fails even with perfect means)
  sub   + oracle-means  (isolate the fix with perfect means: should recover)
  sub   + forced-align  (the DEPLOYABLE instrument: means from CTC forced alignment, no correspondence)
and the PROJECTION test with the deployable (sub + forced-align) method.

PASS: sub+forced-align recovers rotation >~80% AND correctly FAILS on small-k projection.
Writes align_v3_1_calibration.csv. Read-only w.r.t. all other artifacts.
"""
import os, sys, json, time
import numpy as np, pandas as pd, torch, h5py, editdistance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
SPL  = json.load(open(os.path.join(HERE, 'splits.json')))
PATCH, STRIDE, NCLS = 14, 4, 41
PLANT_ANGLE = 55.0; PROJ_KS = [10, 25, 50, 100, 256, 512]; SEED = 0; RANK_CAP = 80
device = torch.device('cuda:0'); torch.manual_seed(SEED)

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}
model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=NCLS, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, 'trained_models/fixed_F0/checkpoint/best_checkpoint'),
                weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device)
for p in model.parameters(): p.requires_grad_(False)
model.eval()

def load_trials(sess, split):
    path = os.path.join(DATA, sess, f'data_{split}.hdf5')
    if not os.path.exists(path): return []
    y, mo, dd = sess.split('.')[1:]; date = f'{y}-{mo}-{dd}'
    out = []
    with h5py.File(path, 'r') as f:
        for k in f.keys():
            b = int(f[k].attrs['block_num'])
            if corpus_of.get((date, b)) != 'Switchboard': continue
            g = f[k]
            out.append((np.asarray(g['input_features'][:], dtype=np.float32),
                        np.asarray(g['seq_class_ids'][:g.attrs['seq_len']], dtype=np.int64)))
    return out

base_sessions = SPL['anchor'][:4]
fit_pool, score_pool = [], []
for s in base_sessions:
    fit_pool += load_trials(s, 'train'); score_pool += load_trials(s, 'val')
print(f'[v3.1] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials', flush=True)

def random_orthogonal(angle_deg):
    A = torch.randn(512, 512, device=device); A = A - A.T
    A = A / A.norm() * (np.deg2rad(angle_deg) * np.sqrt(512)); return torch.linalg.matrix_exp(A)
def rank_projection(k):
    Q, _ = torch.linalg.qr(torch.randn(512, 512, device=device)); Vk = Q[:, :k]; return Vk @ Vk.T
def rotation_angles(M):
    ev = torch.linalg.eigvals(torch.as_tensor(M).detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())
def transform_trials(trials, T):
    Tn = T.detach().cpu().numpy().T; return [(x @ Tn, y) for x, y in trials]

def make_batch(trials, idxs):
    feats = [torch.from_numpy(np.ascontiguousarray(trials[i][0])) for i in idxs]
    nts = torch.tensor([f.shape[0] for f in feats])
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True).to(device)
    al = ((nts - PATCH) / STRIDE + 1).to(torch.int32); return x, al
def apply_map(x, M):
    if M is None: return x
    Mt = torch.as_tensor(M, device=device, dtype=x.dtype); return torch.einsum('btd,ed->bte', x, Mt)

@torch.no_grad()
def logits_batch(trials, idxs, M=None):
    x, al = make_batch(trials, idxs)
    xa = gauss_smooth(apply_map(x, M), device=device, smooth_kernel_std=2, smooth_kernel_size=100)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lg = model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device)).float()
    return lg, al

@torch.no_grad()
def score(trials, M=None):
    e = l = 0
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M)
        for j, ti in enumerate(idx):
            seq = torch.unique_consecutive(torch.argmax(lg[j, :al[j]], -1))
            pred = [int(v) for v in seq.cpu().numpy() if v != 0]
            e += editdistance.eval(pred, list(trials[ti][1])); l += len(trials[ti][1])
    return 100.0 * e / max(1, l)

def forced_align(logp, seq):
    T = logp.shape[0]; S = len(seq)
    if S == 0 or T == 0: return np.zeros(T, dtype=np.int64)
    ext = np.zeros(2 * S + 1, dtype=np.int64); ext[1::2] = seq
    L = len(ext); NEG = -1e30
    dp = np.full((T, L), NEG); bp = np.zeros((T, L), dtype=np.int64)
    dp[0, 0] = logp[0, ext[0]]
    if L > 1: dp[0, 1] = logp[0, ext[1]]
    for t in range(1, T):
        for j in range(L):
            best, bj = dp[t - 1, j], j
            if j - 1 >= 0 and dp[t - 1, j - 1] > best: best, bj = dp[t - 1, j - 1], j - 1
            if j - 2 >= 0 and ext[j] != 0 and ext[j] != ext[j - 2] and dp[t - 1, j - 2] > best:
                best, bj = dp[t - 1, j - 2], j - 2
            dp[t, j] = best + logp[t, ext[j]]; bp[t, j] = bj
    j = L - 1 if dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = ext[j]; j = bp[t, j]
    return path

def class_means_forced(trials, M=None):
    ssum = np.zeros((NCLS, 512), dtype=np.float64); cnt = np.zeros(NCLS, dtype=np.int64)
    Mn = None if M is None else torch.as_tensor(M, device=device).detach().cpu().numpy().T
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M)
        logp = torch.log_softmax(lg, -1).cpu().numpy()
        for j, ti in enumerate(idx):
            Ti = int(al[j]); path = forced_align(logp[j, :Ti], list(trials[ti][1]))
            feat = trials[ti][0] if Mn is None else trials[ti][0] @ Mn; nf = feat.shape[0]
            for t in range(Ti):
                p = int(path[t])
                if p == 0: continue
                a, b = t * STRIDE, min(t * STRIDE + PATCH, nf)
                if a >= nf: break
                ssum[p] += feat[a:b].sum(0); cnt[p] += (b - a)
    mean = np.zeros((NCLS, 512)); nz = cnt > 0; mean[nz] = ssum[nz] / cnt[nz, None]
    return mean, cnt

def used_classes(cnt_a, cnt_b, min_count=20):
    use = (cnt_a >= min_count) & (cnt_b >= min_count); use[0] = False; return use

def procrustes_full(CM_from, CM_to, use):
    A, B = CM_from[use], CM_to[use]
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False); Om = U @ Vt
    return (Om.T).astype(np.float32)

def procrustes_sub(CM_from, CM_to, use, rank_cap=RANK_CAP):
    """Orthogonal rotation restricted to the joint span of the used class means; identity elsewhere."""
    X = np.concatenate([CM_from[use], CM_to[use]], 0)          # (2P x 512)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(min(rank_cap, (S > 1e-6 * S[0]).sum()))
    Q = Vt[:r].T                                              # 512 x r orthonormal basis of joint span
    a = CM_from[use] @ Q; b = CM_to[use] @ Q                  # P x r
    u2, _, v2t = np.linalg.svd(a.T @ b, full_matrices=False); om = u2 @ v2t   # r x r
    T = Q @ om @ Q.T + (np.eye(512) - Q @ Q.T)                # maps rows from->to; identity off span
    om_ang = float(np.rad2deg(np.abs(np.angle(np.linalg.eigvals(om)))).mean())
    return (T.T).astype(np.float32), r, om_ang

rows = []; t0 = time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor = class_means_forced(fit_pool)
print(f'[v3.1] base F0 = {base_per:.2f}%  | anchor phonemes >=20 frames: {int((cnt_anchor>=20).sum())-1}\n', flush=True)

# ---------- A. planted rotation, four ways ----------
R = random_orthogonal(PLANT_ANGLE); planted = rotation_angles(R)
rot_fit = transform_trials(fit_pool, R); rot_score = transform_trials(score_pool, R)
f0_rot = score(rot_score)
Rn = R.detach().cpu().numpy()
CM_forced, cnt_forced = class_means_forced(rot_fit)          # forced-align on broken F0, no correspondence
CM_oracle = CM_anchor @ Rn.T                                 # exact rotated class means (isolates under-determ.)
use_f = used_classes(cnt_forced, cnt_anchor); use_o = used_classes(cnt_anchor, cnt_anchor)
print(f'[A rotation]  planted {planted:.1f}deg  F0 {base_per:.1f}%->{f0_rot:.1f}%')

def report_rot(tag, M, extra=''):
    per = score(rot_score, M); ang = rotation_angles(M)
    frac = (f0_rot - per) / max(1e-9, f0_rot - base_per)
    print(f'   {tag:22s} recovered->{per:5.1f}%  ({100*frac:4.0f}% of gap)  M-angle {ang:5.1f}deg {extra}', flush=True)
    rows.append(dict(test=f'rotation_{tag}', k=np.nan, planted_angle=planted, fitted_angle=ang,
                     base_per=base_per, f0_per=f0_rot, recovered_per=per, recovered_frac=frac))

report_rot('full+forced', procrustes_full(CM_forced, CM_anchor, use_f))
report_rot('full+oracle', procrustes_full(CM_oracle, CM_anchor, use_o))
Ms, r_s, oa_s = procrustes_sub(CM_oracle, CM_anchor, use_o)
report_rot('sub+oracle', Ms, extra=f'| span r={r_s}, omega-angle {oa_s:.1f}deg')
Md, r_d, oa_d = procrustes_sub(CM_forced, CM_anchor, use_f)
report_rot('sub+forced', Md, extra=f'| span r={r_d}, omega-angle {oa_d:.1f}deg')

# ---------- B. planted projection, deployable (sub+forced) ----------
print('\n[B projection]  deployable sub+forced-align (must FAIL at small k, rise with k)')
for k in PROJ_KS:
    P = rank_projection(k)
    pf = transform_trials(fit_pool, P); ps = transform_trials(score_pool, P)
    f0_p = score(ps); CMp, cntp = class_means_forced(pf); usep = used_classes(cntp, cnt_anchor)
    Mp, rp, oap = procrustes_sub(CMp, CM_anchor, usep)
    rec_p = score(ps, Mp); fr = (f0_p - rec_p) / max(1e-9, f0_p - base_per)
    print(f'   k={k:3d}/512: F0 {f0_p:5.1f}% -> sub {rec_p:5.1f}% (base {base_per:.1f}%) => {100*fr:4.0f}%  (span r={rp})', flush=True)
    rows.append(dict(test='projection_sub+forced', k=k, planted_angle=np.nan, fitted_angle=np.nan,
                     base_per=base_per, f0_per=f0_p, recovered_per=rec_p, recovered_frac=fr))

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'align_v3_1_calibration.csv'), index=False)
print(f'\n[v3.1] wrote align_v3_1_calibration.csv  ({time.time()-t0:.0f}s)')
print('PASS: sub+forced recovers rotation >~80% & fails small-k projection.')
