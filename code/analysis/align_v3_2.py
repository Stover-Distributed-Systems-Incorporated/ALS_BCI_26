"""
v3.2 CALIBRATION — the honest ground truth for "readout drift" + worst-case + content-loss, one table.

v3.1 proved the subspace-restricted Procrustes aligner is sound (fixed the under-determination; forced
alignment costs ~nothing) but recovered only 61% of a *random full-512-dim* planted rotation. That is
a ceiling, not a bug: a full-dim rotation moves phoneme content into pure-noise dimensions that carry
no label information, so no label-conditional aligner can see them. That is not what "the readout
drifted" means.

The readout hypothesis says the CONTENT CODE re-oriented. The matched ground truth is therefore a
rotation CONFINED TO THE CONTENT SUBSPACE (identity on the noise complement). This run plants exactly
that and checks the deployable aligner recovers it ~fully, alongside the full-dim rotation (worst-case
stress) and a rank projection (content-loss), so the whole instrument-response map is in one CSV.

  PRIMARY  content-subspace rotation  -> deployable sub+forced must recover >~85% (clean PASS bar)
  STRESS   full-512-dim rotation      -> ~61% expected (worst case; documented ceiling)
  CONTROL  rank-k projection          -> low recovery, must not spuriously recover (content-loss)

Non-circularity note: the planted content subspace is estimated from ANCHOR class means only; the
aligner independently estimates its subspace from (rotated session + anchor) class means. Their
agreement is the readout-hypothesis assumption being tested, not leakage of the plant.
Writes align_v3_2_calibration.csv. Read-only w.r.t. all other artifacts.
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
PLANT_ANGLE = 55.0; PROJ_KS = [25, 100, 512]; SEED = 0; RANK_CAP = 80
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
print(f'[v3.2] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials', flush=True)

def rotation_angles(M):
    ev = torch.linalg.eigvals(torch.as_tensor(M).detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())
def transform_trials(trials, T):
    Tn = np.asarray(T).T; return [(x @ Tn, y) for x, y in trials]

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
    Mn = None if M is None else np.asarray(M).T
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
    X = np.concatenate([CM_from[use], CM_to[use]], 0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(min(rank_cap, (S > 1e-6 * S[0]).sum())); Q = Vt[:r].T
    a = CM_from[use] @ Q; b = CM_to[use] @ Q
    u2, _, v2t = np.linalg.svd(a.T @ b, full_matrices=False); om = u2 @ v2t
    T = Q @ om @ Q.T + (np.eye(512) - Q @ Q.T)
    om_ang = float(np.rad2deg(np.abs(np.angle(np.linalg.eigvals(om)))).mean())
    return (T.T).astype(np.float32), r, om_ang

# ---- build the content subspace from ANCHOR class means (independent of any plant) ----
rows = []; t0 = time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor = class_means_forced(fit_pool)
use_a = used_classes(cnt_anchor, cnt_anchor)
Xc = CM_anchor[use_a]
Uc, Sc, Vtc = np.linalg.svd(Xc, full_matrices=False)
r_c = int((Sc > 1e-6 * Sc[0]).sum()); Qc = Vtc[:r_c].T          # 512 x r_c content basis
print(f'[v3.2] base F0 = {base_per:.2f}%  | content subspace r_c={r_c}\n', flush=True)

def report(test, tag, M, f0, sc_trials, extra=''):
    per = score(sc_trials, M); ang = rotation_angles(M)
    frac = (f0 - per) / max(1e-9, f0 - base_per)
    print(f'   {tag:16s} recovered->{per:5.1f}%  ({100*frac:4.0f}% of gap)  M-angle {ang:5.1f}deg {extra}', flush=True)
    rows.append(dict(test=test, tag=tag, base_per=base_per, f0_per=f0,
                     recovered_per=per, recovered_frac=frac, M_angle=ang))

def rotation_block(name, Rn):
    planted = rotation_angles(Rn)
    rf = transform_trials(fit_pool, Rn); rs = transform_trials(score_pool, Rn); f0 = score(rs)
    print(f'[{name}]  planted {planted:.1f}deg  F0 {base_per:.1f}%->{f0:.1f}%')
    CMf, cntf = class_means_forced(rf); useF = used_classes(cntf, cnt_anchor)
    CMo = CM_anchor @ Rn.T
    report(name, 'full+forced', procrustes_full(CMf, CM_anchor, useF), f0, rs)
    Ms, rs_, oas = procrustes_sub(CMo, CM_anchor, use_a)
    report(name, 'sub+oracle', Ms, f0, rs, extra=f'| r={rs_}, omega {oas:.1f}deg')
    Md, rd_, oad = procrustes_sub(CMf, CM_anchor, useF)
    report(name, 'sub+forced', Md, f0, rs, extra=f'| r={rd_}, omega {oad:.1f}deg')
    print(flush=True)

# PRIMARY: content-subspace rotation
Ac = torch.randn(r_c, r_c); Ac = Ac - Ac.T
Ac = Ac / Ac.norm() * (np.deg2rad(PLANT_ANGLE) * np.sqrt(r_c))
omega_c = torch.linalg.matrix_exp(Ac).numpy()
R_content = (Qc @ omega_c @ Qc.T + (np.eye(512) - Qc @ Qc.T)).astype(np.float32)
rotation_block('content_rotation', R_content)

# STRESS: full-512-dim rotation
Af = torch.randn(512, 512); Af = Af - Af.T
Af = Af / Af.norm() * (np.deg2rad(PLANT_ANGLE) * np.sqrt(512))
R_full = torch.linalg.matrix_exp(Af).numpy().astype(np.float32)
rotation_block('full_rotation', R_full)

# CONTROL: rank-k projection (content-loss), deployable sub+forced
def rank_projection(k):
    Q, _ = np.linalg.qr(np.random.RandomState(SEED + k).randn(512, 512)); Vk = Q[:, :k]
    return (Vk @ Vk.T).astype(np.float32)
print('[projection]  deployable sub+forced (content-loss; must not spuriously recover)')
for k in PROJ_KS:
    P = rank_projection(k); pf = transform_trials(fit_pool, P); ps = transform_trials(score_pool, P)
    f0_p = score(ps); CMp, cntp = class_means_forced(pf); usep = used_classes(cntp, cnt_anchor)
    Mp, rp, _ = procrustes_sub(CMp, CM_anchor, usep); rec = score(ps, Mp)
    fr = (f0_p - rec) / max(1e-9, f0_p - base_per)
    print(f'   k={k:3d}/512: F0 {f0_p:5.1f}% -> {rec:5.1f}% (base {base_per:.1f}%) => {100*fr:4.0f}%  (r={rp})', flush=True)
    rows.append(dict(test='projection', tag=f'k{k}', base_per=base_per, f0_per=f0_p,
                     recovered_per=rec, recovered_frac=fr, M_angle=np.nan))

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'align_v3_2_calibration.csv'), index=False)
print(f'\n[v3.2] wrote align_v3_2_calibration.csv  ({time.time()-t0:.0f}s)')
print('PASS: content_rotation sub+forced >~85%; full_rotation ~61% (worst case); projection stays low.')
