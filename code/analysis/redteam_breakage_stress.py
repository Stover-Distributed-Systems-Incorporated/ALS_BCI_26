"""
RED-TEAM STRESS TEST: does the v3.3 forced-alignment Procrustes instrument survive at
REAL breakage (F0 ~62-72% PER)? Calibration only ever broke F0 to 17-20% (rotation).

Two things measured, faithful to align_v3_3.py:
  (1) FORCED-ALIGNMENT COLLAPSE (direct, ground-truthed): for a planted ORTHOGONAL rotation,
      timing is unchanged, so forced alignment on the CLEAN anchor (F0=7%) is the GOLD
      frame->phoneme labeling. We re-run forced alignment on the BROKEN (rotated) features
      and measure frame-level agreement with gold, as a function of the induced PER.
      This isolates the bootstrap: broken logits -> wrong alignment -> noisy class means.
  (2) END-TO-END recovery fraction the instrument would report at each breakage level, using
      the exact v3.3 subspace rank-capped Procrustes, single-pass and iterated.

Also tests NON-RIGID transforms the orthogonal/no-bias map cannot represent:
  diagonal gain, dead channels (zeroed), affine + offset. Reports what "recovery" the
  instrument CLAIMS (silent-mislabel check).

Read-only w.r.t. all other artifacts. Writes redteam_breakage_stress.csv.
"""
import os, sys, json, time, argparse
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

ap = argparse.ArgumentParser()
ap.add_argument('--n_fit', type=int, default=320)   # subsample for speed
ap.add_argument('--n_iter', type=int, default=3)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
SEED = args.seed
device = torch.device('cuda:0'); torch.manual_seed(SEED); np.random.seed(SEED)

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
rng = np.random.RandomState(SEED)
if len(fit_pool) > args.n_fit:
    keep = sorted(rng.choice(len(fit_pool), size=args.n_fit, replace=False))
    fit_pool = [fit_pool[i] for i in keep]
print(f'[stress] fit={len(fit_pool)}  score={len(score_pool)}', flush=True)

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

def class_means(trials, M_logits=None, gold_paths=None, collect_paths=False):
    """Returns (mean, cnt). If gold_paths given, also returns frame-agreement stats.
    gold_paths: list of per-trial int arrays (phoneme id per downsampled frame)."""
    ssum = np.zeros((NCLS, 512), dtype=np.float64); cnt = np.zeros(NCLS, dtype=np.int64)
    paths_out = [None]*len(trials) if collect_paths else None
    agree_nz = 0; total_nz = 0  # agreement on non-blank gold frames
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M_logits)
        logp = torch.log_softmax(lg, -1).cpu().numpy()
        for j, ti in enumerate(idx):
            Ti = int(al[j]); path = forced_align(logp[j, :Ti], list(trials[ti][1]))
            if collect_paths: paths_out[ti] = path.copy()
            if gold_paths is not None:
                gp = gold_paths[ti]; L = min(len(gp), len(path))
                gnz = gp[:L] != 0
                total_nz += int(gnz.sum()); agree_nz += int(((path[:L] == gp[:L]) & gnz).sum())
            feat = trials[ti][0]; nf = feat.shape[0]
            for t in range(Ti):
                p = int(path[t])
                if p == 0: continue
                a, b = t * STRIDE, min(t * STRIDE + PATCH, nf)
                if a >= nf: break
                ssum[p] += feat[a:b].sum(0); cnt[p] += (b - a)
    mean = np.zeros((NCLS, 512)); nz = cnt > 0; mean[nz] = ssum[nz] / cnt[nz, None]
    agree = (agree_nz / max(1, total_nz)) if gold_paths is not None else np.nan
    return mean, cnt, agree, paths_out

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

# ---- anchor reference (clean) ----
t0 = time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor, _, gold_paths = class_means(fit_pool, collect_paths=True)
use_a = used_classes(cnt_anchor, cnt_anchor)
Xc = CM_anchor[use_a]; Uc, Sc, Vtc = np.linalg.svd(Xc, full_matrices=False)
r_c = int((Sc > 1e-6 * Sc[0]).sum()); Qc = Vtc[:r_c].T
print(f'[stress] base F0={base_per:.2f}%  r_c={r_c}  ({time.time()-t0:.0f}s)\n', flush=True)

def content_rot(angle_deg, seed=1):
    g = torch.Generator().manual_seed(seed)
    Ac = torch.randn(r_c, r_c, generator=g); Ac = Ac - Ac.T
    Ac = Ac / Ac.norm() * (np.deg2rad(angle_deg) * np.sqrt(r_c))
    omc = torch.linalg.matrix_exp(Ac).numpy()
    return (Qc @ omc @ Qc.T + (np.eye(512) - Qc @ Qc.T)).astype(np.float32)

rows = []

def run_case(name, T, kind, n_iter=1, note=''):
    cf = transform_trials(fit_pool, T); cs = transform_trials(score_pool, T)
    f0 = score(cs)
    M = None; recs = []
    for it in range(n_iter):
        CM, cnt, agree, _ = class_means(cf, M_logits=M, gold_paths=gold_paths)
        use = used_classes(cnt, cnt_anchor)
        Mn, r = procrustes_sub(CM, CM_anchor, use, r_c)
        per = score(cs, Mn); frac = (f0 - per) / max(1e-9, f0 - base_per)
        # class-mean corruption: for a pure rotation, ideal CM_session = T @ CM_anchor
        ideal = (CM_anchor @ np.asarray(T).T)
        num = np.linalg.norm((CM - ideal)[use]); den = np.linalg.norm(ideal[use]) + 1e-9
        cm_err = num/den if kind == 'rotation' else np.nan
        recs.append((it, f0, per, frac, agree, r, cm_err))
        print(f'  [{name}] iter{it}: F0={f0:5.1f}% -> rec={per:5.1f}%  ({100*frac:4.0f}% of gap) '
              f'| align_agree={100*agree:4.1f}%  CMerr={cm_err if not np.isnan(cm_err) else -1:.2f}  r={r}', flush=True)
        rows.append(dict(case=name, kind=kind, iteration=it, base_per=base_per, f0_per=f0,
                         recovered_per=per, recovered_frac=frac, align_agree=agree,
                         rank=r, cm_relerr=cm_err, note=note))
        M = Mn
    return f0

print('=== A. CONTENT-SUBSPACE ROTATION angle sweep (content PROVABLY intact) ===', flush=True)
for ang in [55, 70, 80, 88]:
    run_case(f'content_rot_{ang}deg', content_rot(ang), 'rotation', n_iter=args.n_iter,
             note='recoverable readout drift; higher angle -> more breakage')

print('\n=== B. NON-RIGID / OUT-OF-CLASS transforms at realistic breakage ===', flush=True)
# diagonal gain (content intact, but non-orthogonal -> map cannot represent inverse)
g = np.random.RandomState(SEED+2).uniform(0.2, 2.5, size=512).astype(np.float32)
run_case('diag_gain', np.diag(g), 'diag', n_iter=1, note='per-channel gain; invertible but non-orthogonal, no-bias map cannot fix')
# dead channels: zero 128 channels (genuine partial content loss + non-orthogonal)
dead = np.ones(512, np.float32); didx = np.random.RandomState(SEED+3).choice(512, 128, replace=False); dead[didx] = 0
run_case('dead_128ch', np.diag(dead), 'dead', n_iter=1, note='128 zeroed channels; partial content loss AND non-orthogonal')
# affine + offset: content rotation then add per-channel offset (map has NO bias term)
Rc = content_rot(55)
off = np.random.RandomState(SEED+4).randn(512).astype(np.float32) * 2.0
def run_affine(name, R, b, note):
    cf = [(x @ R.T + b, y) for x, y in fit_pool]; cs = [(x @ R.T + b, y) for x, y in score_pool]
    f0 = score(cs)
    CM, cnt, agree, _ = class_means(cf, M_logits=None, gold_paths=gold_paths)
    use = used_classes(cnt, cnt_anchor); Mn, r = procrustes_sub(CM, CM_anchor, use, r_c)
    per = score(cs, Mn); frac = (f0 - per)/max(1e-9, f0-base_per)
    print(f'  [{name}] F0={f0:5.1f}% -> rec={per:5.1f}%  ({100*frac:4.0f}% of gap) | align_agree={100*agree:4.1f}%  r={r}', flush=True)
    rows.append(dict(case=name, kind='affine', iteration=0, base_per=base_per, f0_per=f0,
                     recovered_per=per, recovered_frac=frac, align_agree=agree, rank=r, cm_relerr=np.nan, note=note))
run_affine('affine_offset', Rc, off, 'content-rot(55) + per-channel offset; map has NO bias term')

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'redteam_breakage_stress.csv'), index=False)
print(f'\n[stress] wrote redteam_breakage_stress.csv  ({time.time()-t0:.0f}s total)')
