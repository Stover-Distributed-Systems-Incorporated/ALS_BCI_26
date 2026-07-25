"""
v3.3 CALIBRATION — iterative subspace Procrustes: close the deployable gap (76% -> oracle 100%).

v3.2 showed the subspace aligner is EXACT with clean class means (sub+oracle = 100% on a content
rotation) but the deployable single-pass version reaches 76%, limited purely by forced-alignment
noise (a 46deg content rotation breaks F0 to 20.6%, so the frame->phoneme paths are noisy).

Standard cure = iterate (EM-like): align -> the decoder now reads better -> re-run forced alignment
on the corrected features -> sharper class means -> re-align. The map is always solved on the
ORIGINAL session features grouped by the IMPROVED alignment, so only the assignment sharpens.
Rank is capped at the true content dim r_c (=40) so noise-inflated span directions are not fitted.

GUARD: iteration must sharpen a real re-orientation but must NOT manufacture recovery on true
content-loss. So we also iterate on a rank-k projection; its recovery must stay flat/low.

  content_rotation  iterative sub+forced -> should climb 76% toward ~100%   (PASS bar >~85%)
  full_rotation     iterative sub+forced -> climbs modestly (worst case)
  projection k=100  iterative sub+forced -> must stay low (no spurious climb) = honesty guard

Writes align_v3_3_calibration.csv. Read-only w.r.t. all other artifacts.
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
PLANT_ANGLE = 55.0; SEED = 0; N_ITER = 5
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
print(f'[v3.3] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials', flush=True)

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

def class_means(trials, M_logits=None):
    """Forced-align using M_logits-corrected logits; accumulate ORIGINAL (unmapped) features.
    -> the returned means map original-session -> anchor; only the alignment sharpens with M_logits."""
    ssum = np.zeros((NCLS, 512), dtype=np.float64); cnt = np.zeros(NCLS, dtype=np.int64)
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M_logits)
        logp = torch.log_softmax(lg, -1).cpu().numpy()
        for j, ti in enumerate(idx):
            Ti = int(al[j]); path = forced_align(logp[j, :Ti], list(trials[ti][1]))
            feat = trials[ti][0]; nf = feat.shape[0]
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

def procrustes_sub(CM_from, CM_to, use, rank_cap):
    X = np.concatenate([CM_from[use], CM_to[use]], 0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(min(rank_cap, (S > 1e-6 * S[0]).sum())); Q = Vt[:r].T
    a = CM_from[use] @ Q; b = CM_to[use] @ Q
    u2, _, v2t = np.linalg.svd(a.T @ b, full_matrices=False); om = u2 @ v2t
    T = Q @ om @ Q.T + (np.eye(512) - Q @ Q.T)
    return (T.T).astype(np.float32), r

rows = []; t0 = time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor = class_means(fit_pool)
use_a = used_classes(cnt_anchor, cnt_anchor)
Xc = CM_anchor[use_a]; Uc, Sc, Vtc = np.linalg.svd(Xc, full_matrices=False)
r_c = int((Sc > 1e-6 * Sc[0]).sum()); Qc = Vtc[:r_c].T
print(f'[v3.3] base F0 = {base_per:.2f}%  | content dim r_c={r_c}  | rank_cap={r_c}, n_iter={N_ITER}\n', flush=True)

def iterate(name, fit_trials, score_trials, f0, rank_cap):
    print(f'[{name}]  F0 {base_per:.1f}%->{f0:.1f}%')
    M = None
    for it in range(N_ITER):
        CM, cnt = class_means(fit_trials, M_logits=M)          # sharper alignment each round
        use = used_classes(cnt, cnt_anchor)
        M, r = procrustes_sub(CM, CM_anchor, use, rank_cap)
        per = score(score_trials, M); frac = (f0 - per) / max(1e-9, f0 - base_per)
        print(f'   iter {it}: recovered->{per:5.1f}%  ({100*frac:4.0f}% of gap)  (r={r})', flush=True)
        rows.append(dict(test=name, iteration=it, base_per=base_per, f0_per=f0,
                         recovered_per=per, recovered_frac=frac))
    print(flush=True)

# PRIMARY: content-subspace rotation
Ac = torch.randn(r_c, r_c); Ac = Ac - Ac.T
Ac = Ac / Ac.norm() * (np.deg2rad(PLANT_ANGLE) * np.sqrt(r_c))
omc = torch.linalg.matrix_exp(Ac).numpy()
R_content = (Qc @ omc @ Qc.T + (np.eye(512) - Qc @ Qc.T)).astype(np.float32)
cf, cs = transform_trials(fit_pool, R_content), transform_trials(score_pool, R_content)
iterate('content_rotation', cf, cs, score(cs), r_c)

# STRESS: full-512-dim rotation
Af = torch.randn(512, 512); Af = Af - Af.T
Af = Af / Af.norm() * (np.deg2rad(PLANT_ANGLE) * np.sqrt(512))
R_full = torch.linalg.matrix_exp(Af).numpy().astype(np.float32)
ff, fs = transform_trials(fit_pool, R_full), transform_trials(score_pool, R_full)
iterate('full_rotation', ff, fs, score(fs), r_c)

# GUARD: content-loss must NOT climb with iteration
Qp, _ = np.linalg.qr(np.random.RandomState(SEED + 100).randn(512, 512)); P = (Qp[:, :100] @ Qp[:, :100].T).astype(np.float32)
pf, ps = transform_trials(fit_pool, P), transform_trials(score_pool, P)
iterate('projection_k100', pf, ps, score(ps), r_c)

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'align_v3_3_calibration.csv'), index=False)
print(f'[v3.3] wrote align_v3_3_calibration.csv  ({time.time()-t0:.0f}s)')
print('PASS: content_rotation climbs to >~85%; projection_k100 stays low (iteration is not overfitting).')
