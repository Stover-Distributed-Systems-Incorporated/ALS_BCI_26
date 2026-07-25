"""
v3 INSTRUMENT — closed-form, label-conditional Procrustes aligner (replaces the retired CTC-fit ladder).

Motivation (see EXPERIMENT_LOG 7.7): the planted gate proved cold-start CTC fitting of a 512x512
map is untrustworthy (blind when gentle, overfits to the WRONG rotation when pushed). The same gate
proved a CLOSED-FORM orthogonal Procrustes solve recovers a planted rotation EXACTLY. This module
is the deployable version of that solve, using only information available on real drift:

  For each phoneme class p, compute the mean input-feature vector on the session and on the anchor,
  using CTC FORCED ALIGNMENT to the trial's TRUE phoneme sequence (seq_class_ids) to assign frames
  to phonemes. Then solve orthogonal Procrustes between the two sets of class means -> M. Read
  recovery through the frozen decoder F0.

  * No frame correspondence is used (unlike the oracle in calib_rotation_probe.py). The only pairing
    is "phoneme p on the session <-> phoneme p on the anchor", which real data provides via labels.
  * M is determined by ~40 class-mean vectors solved in closed form -> it CANNOT overfit 40 trials
    the way the 131k-DOF CTC fit did.

CALIBRATION (default mode): plant the SAME known transforms as the gate and check the deployable
aligner reads true:
  A. planted rotation (content intact)   -> recovery must be ~100%, fitted angle ~= planted.
  B. planted rank-k projection (content destroyed for small k) -> recovery ~0 at small k, rising.
Writes align_v3_calibration.csv. Read-only w.r.t. all other artifacts.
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
PLANT_ANGLE = 55.0; PROJ_KS = [10, 25, 50, 100, 256, 512]; SEED = 0
device = torch.device('cuda:0'); torch.manual_seed(SEED)

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}

model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=NCLS, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, 'trained_models/fixed_F0/checkpoint/best_checkpoint'),
                weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device)
for p in model.parameters(): p.requires_grad_(False)
model.eval()   # v3 needs no backprop -> genuine eval mode (dropout off), cleanest F0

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
print(f'[v3] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials', flush=True)

# ---------------- planted transforms (identical to the gate) ----------------
def random_orthogonal(angle_deg):
    A = torch.randn(512, 512, device=device); A = A - A.T
    A = A / A.norm() * (np.deg2rad(angle_deg) * np.sqrt(512))
    return torch.linalg.matrix_exp(A)

def rank_projection(k):
    Q, _ = torch.linalg.qr(torch.randn(512, 512, device=device))
    Vk = Q[:, :k]; return Vk @ Vk.T

def rotation_angles(M):
    ev = torch.linalg.eigvals(torch.as_tensor(M).detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())

def transform_trials(trials, T):
    Tn = T.detach().cpu().numpy().T
    return [(x @ Tn, y) for x, y in trials]

# ---------------- decoder forward / scoring ----------------
def make_batch(trials, idxs):
    feats = [torch.from_numpy(np.ascontiguousarray(trials[i][0])) for i in idxs]
    nts = torch.tensor([f.shape[0] for f in feats])
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True).to(device)
    al = ((nts - PATCH) / STRIDE + 1).to(torch.int32)
    return x, al

def apply_map(x, M, c=None):
    if M is None: return x
    Mt = torch.as_tensor(M, device=device, dtype=x.dtype)
    y = torch.einsum('btd,ed->bte', x, Mt)
    return y + torch.as_tensor(c, device=device) if c is not None else y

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

# ---------------- CTC forced alignment (Viterbi on the true label sequence) ----------------
def forced_align(logp, seq):
    """logp: (T,41) log-probs; seq: 1-D int phoneme ids (blank=0 excluded from seq).
    Returns per-logit-step assigned phoneme id (0 = blank), length T, via best CTC path."""
    T = logp.shape[0]; S = len(seq)
    if S == 0 or T == 0: return np.zeros(T, dtype=np.int64)
    ext = np.zeros(2 * S + 1, dtype=np.int64)
    ext[1::2] = seq                       # blank, s1, blank, s2, ... blank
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

def class_means(trials, M=None):
    """Per-phoneme mean of INPUT features (the space M acts on), frames assigned by forced
    alignment of the frozen decoder's logits to each trial's TRUE phoneme sequence. If M is given,
    both the logits AND the accumulated features use the mapped features (self-consistent)."""
    ssum = np.zeros((NCLS, 512), dtype=np.float64); cnt = np.zeros(NCLS, dtype=np.int64)
    Mn = None if M is None else torch.as_tensor(M, device=device).detach().cpu().numpy().T  # apply x@M.T
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M)
        logp = torch.log_softmax(lg, -1).cpu().numpy()
        for j, ti in enumerate(idx):
            Ti = int(al[j]); seq = list(trials[ti][1])
            path = forced_align(logp[j, :Ti], seq)          # length Ti (logit resolution)
            feat = trials[ti][0] if Mn is None else trials[ti][0] @ Mn   # frames x 512 (mapped)
            nf = feat.shape[0]
            for t in range(Ti):
                p = int(path[t])
                if p == 0: continue
                a, b = t * STRIDE, min(t * STRIDE + PATCH, nf)
                if a >= nf: break
                ssum[p] += feat[a:b].sum(0); cnt[p] += (b - a)
    mean = np.zeros((NCLS, 512)); nz = cnt > 0; mean[nz] = ssum[nz] / cnt[nz, None]
    return mean, cnt

def procrustes(CM_from, CM_to, cnt_from, cnt_to, min_count=20):
    """Orthogonal Omega minimizing ||CM_from Omega - CM_to|| over phonemes present in BOTH.
    Returns M with apply(x)=x@M.T mapping 'from'(session)->'to'(anchor): M = Omega.T."""
    use = (cnt_from >= min_count) & (cnt_to >= min_count)
    use[0] = False                                   # never align on blank
    A = CM_from[use]; B = CM_to[use]                 # (P x 512)
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    Omega = U @ Vt                                   # 512x512 orthogonal
    return (Omega.T).astype(np.float32), int(use.sum())

# ---------------- calibration ----------------
rows = []; t0 = time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor = class_means(fit_pool)                      # clean anchor class means (F0 works)
print(f'[v3] base F0 = {base_per:.2f}%  | anchor phonemes with >=20 frames: {int((cnt_anchor>=20).sum())-1}\n', flush=True)

# A. planted rotation (content intact)
R = random_orthogonal(PLANT_ANGLE); planted = rotation_angles(R)
rot_fit = transform_trials(fit_pool, R); rot_score = transform_trials(score_pool, R)
f0_rot = score(rot_score)
CM_sess, cnt_sess = class_means(rot_fit)                           # forced-align on BROKEN F0, no correspondence
M_rot, npair = procrustes(CM_sess, CM_anchor, cnt_sess, cnt_anchor)
rec_rot = score(rot_score, M_rot); ang = rotation_angles(M_rot)
frac = (f0_rot - rec_rot) / max(1e-9, f0_rot - base_per)
print(f'[A rotation]  planted {planted:.1f}deg  F0 {base_per:.1f}%->{f0_rot:.1f}%  | {npair} phoneme pairs')
print(f'   deployable Procrustes: recovered->{rec_rot:.1f}%  ({100*frac:.0f}% of gap)  fitted {ang:.1f}deg\n', flush=True)
rows.append(dict(test='rotation', k=np.nan, planted_angle=planted, fitted_angle=ang, n_pairs=npair,
                 base_per=base_per, f0_per=f0_rot, recovered_per=rec_rot, recovered_frac=frac))

# B. planted rank-k projection (content destroyed for small k)
print('[B projection]  (orthogonal Procrustes cannot un-project -> must FAIL at small k)')
for k in PROJ_KS:
    P = rank_projection(k)
    pf = transform_trials(fit_pool, P); ps = transform_trials(score_pool, P)
    f0_p = score(ps)
    CMp, cntp = class_means(pf)
    Mp, npp = procrustes(CMp, CM_anchor, cntp, cnt_anchor)
    rec_p = score(ps, Mp)
    fr = (f0_p - rec_p) / max(1e-9, f0_p - base_per)
    print(f'   k={k:3d}/512: F0 {f0_p:5.1f}% -> Procrustes {rec_p:5.1f}% (base {base_per:.1f}%) => {100*fr:4.0f}% recovered', flush=True)
    rows.append(dict(test='projection', k=k, planted_angle=np.nan, fitted_angle=np.nan, n_pairs=npp,
                     base_per=base_per, f0_per=f0_p, recovered_per=rec_p, recovered_frac=fr))

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'align_v3_calibration.csv'), index=False)
print(f'\n[v3] wrote align_v3_calibration.csv  ({time.time()-t0:.0f}s)')
print('PASS: (A) rotation recovers >~80% AND fitted~planted angle; (B) recovery low at small k, rising with k.')
