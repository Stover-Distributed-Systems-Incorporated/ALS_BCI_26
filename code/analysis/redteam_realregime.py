"""
RED-TEAM follow-up: push breakage INTO the real 62-72% PER regime with KNOWN ground truth,
and ask whether the v3.3 instrument fails SILENTLY (plausible but wrong) there.

Cases:
  P. Pure rank-k projection tuned to reach ~65-72% PER (true content-loss). Honesty guard:
     recovery must stay ~0 and NOT blow up. Calibration only tested this at 49% PER.
  M. MIXED = content-rot(80 deg) on the 40-d content subspace, THEN destroy HALF the content
     dims (zero 20 of 40). Known truth: ~half the content is recoverable-by-rotation, ~half is
     gone. Total F0 pushed toward the real regime. Does the instrument read ~50%, or does
     alignment collapse make it read ~0% (false total content-loss) or >50% (manufactured)?

Reuses align_v3.3 logic exactly. Read-only. Writes redteam_realregime.csv.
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
SEED = 0; N_FIT = 320; N_ITER = 3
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

fit_pool, score_pool = [], []
for s in SPL['anchor'][:4]:
    fit_pool += load_trials(s, 'train'); score_pool += load_trials(s, 'val')
rng = np.random.RandomState(SEED)
keep = sorted(rng.choice(len(fit_pool), size=N_FIT, replace=False)); fit_pool = [fit_pool[i] for i in keep]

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
def class_means(trials, M_logits=None, gold=None):
    ssum = np.zeros((NCLS, 512), dtype=np.float64); cnt = np.zeros(NCLS, dtype=np.int64)
    agr = tot = 0
    for i in range(0, len(trials), 16):
        idx = list(range(i, min(i + 16, len(trials))))
        lg, al = logits_batch(trials, idx, M_logits)
        logp = torch.log_softmax(lg, -1).cpu().numpy()
        for j, ti in enumerate(idx):
            Ti = int(al[j]); path = forced_align(logp[j, :Ti], list(trials[ti][1]))
            if gold is not None:
                gp = gold[ti]; L = min(len(gp), len(path)); m = gp[:L] != 0
                tot += int(m.sum()); agr += int(((path[:L]==gp[:L]) & m).sum())
            feat = trials[ti][0]; nf = feat.shape[0]
            for t in range(Ti):
                p = int(path[t])
                if p == 0: continue
                a, b = t*STRIDE, min(t*STRIDE+PATCH, nf)
                if a >= nf: break
                ssum[p] += feat[a:b].sum(0); cnt[p] += (b-a)
    mean = np.zeros((NCLS,512)); nz = cnt>0; mean[nz] = ssum[nz]/cnt[nz,None]
    return mean, cnt, (agr/max(1,tot) if gold is not None else np.nan)
def used_classes(a,b,mc=20):
    u=(a>=mc)&(b>=mc); u[0]=False; return u
def procrustes_sub(CM_from, CM_to, use, rank_cap):
    X = np.concatenate([CM_from[use], CM_to[use]], 0)
    U,S,Vt = np.linalg.svd(X, full_matrices=False)
    r = int(min(rank_cap,(S>1e-6*S[0]).sum())); Q = Vt[:r].T
    a = CM_from[use]@Q; b = CM_to[use]@Q
    u2,_,v2t = np.linalg.svd(a.T@b, full_matrices=False); om = u2@v2t
    T = Q@om@Q.T + (np.eye(512)-Q@Q.T)
    return (T.T).astype(np.float32), r

t0=time.time()
base_per = score(score_pool)
CM_anchor, cnt_anchor, _ = class_means(fit_pool, gold=None)
# gold alignment on clean anchor (valid frame->phoneme for any timing-preserving transform)
_,_,_ = (0,0,0)
gold = [None]*len(fit_pool)
for i in range(0, len(fit_pool), 16):
    idx=list(range(i,min(i+16,len(fit_pool)))); lg,al=logits_batch(fit_pool,idx,None)
    logp=torch.log_softmax(lg,-1).cpu().numpy()
    for j,ti in enumerate(idx):
        Ti=int(al[j]); gold[ti]=forced_align(logp[j,:Ti], list(fit_pool[ti][1]))
use_a = used_classes(cnt_anchor,cnt_anchor)
Xc=CM_anchor[use_a]; Uc,Sc,Vtc=np.linalg.svd(Xc,full_matrices=False)
r_c=int((Sc>1e-6*Sc[0]).sum()); Qc=Vtc[:r_c].T
print(f'[real] base F0={base_per:.2f}%  r_c={r_c}  ({time.time()-t0:.0f}s)\n', flush=True)

def content_rot(angle_deg, seed=1):
    g=torch.Generator().manual_seed(seed); Ac=torch.randn(r_c,r_c,generator=g); Ac=Ac-Ac.T
    Ac=Ac/Ac.norm()*(np.deg2rad(angle_deg)*np.sqrt(r_c)); omc=torch.linalg.matrix_exp(Ac).numpy()
    return (Qc@omc@Qc.T + (np.eye(512)-Qc@Qc.T)).astype(np.float32)
def rank_proj(k, seed=7):
    Q,_=np.linalg.qr(np.random.RandomState(seed).randn(512,512)); return (Q[:,:k]@Q[:,:k].T).astype(np.float32)

rows=[]
def run(name, T, n_iter, note):
    cf=transform_trials(fit_pool,T); cs=transform_trials(score_pool,T); f0=score(cs); M=None
    for it in range(n_iter):
        CM,cnt,agr=class_means(cf, M_logits=M, gold=gold)
        use=used_classes(cnt,cnt_anchor); Mn,r=procrustes_sub(CM,CM_anchor,use,r_c)
        per=score(cs,Mn); frac=(f0-per)/max(1e-9,f0-base_per)
        print(f'  [{name}] iter{it}: F0={f0:5.1f}% -> rec={per:5.1f}%  ({100*frac:4.0f}% of gap) | align_agree={100*agr:4.1f}%  r={r}', flush=True)
        rows.append(dict(case=name, iteration=it, base_per=base_per, f0_per=f0, recovered_per=per,
                         recovered_frac=frac, align_agree=agr, rank=r, note=note))
        M=Mn

print('=== P. PURE PROJECTION into real regime (true content-loss; honesty guard) ===', flush=True)
for k in [30, 50, 70]:
    run(f'proj_k{k}', rank_proj(k), N_ITER, 'true content-loss; recovery must stay ~0, not blow up')

print('\n=== M. MIXED rot(80) + destroy half the content dims (known ~50/50) ===', flush=True)
# zero 20 of the 40 content dims, keep the other 20 + all non-content dims, THEN rotate content 80deg
drop = Qc[:, :20]                     # 20 content directions to destroy
keepP = (np.eye(512) - drop@drop.T).astype(np.float32)   # projector that removes those 20 dims
Rc = content_rot(80)
Tmix = (Rc @ keepP).astype(np.float32)   # destroy half content, then rotate
run('mixed_rot80_kill20', Tmix, N_ITER, 'half content destroyed + rotation; truth ~ partial recovery')

pd.DataFrame(rows).to_csv(os.path.join(HERE,'redteam_realregime.csv'), index=False)
print(f'\n[real] wrote redteam_realregime.csv  ({time.time()-t0:.0f}s)')
