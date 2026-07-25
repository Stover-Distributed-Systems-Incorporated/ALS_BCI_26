"""
Adaptive DOF ladder v2 — the anticipated fixes for v1's measured instability
(see instrument_v1_diagnostics.md). Changes vs adaptive_fewshot.py:

  FIX-1 monitor-split early stopping: hold out a few of the N fit trials; every K steps score
        the map on them and KEEP THE BEST; identity (step 0) is always a candidate, so the
        returned map can't be worse than the frozen decoder -> kills the P1 blow-ups.
  FIX-2 gentler optimization: lr 0.02->0.005, grad-norm clip 1.0 -> no divergence.
  FIX-3 label-free CORAL rung: align this session's feature covariance to the ANCHOR covariance
        using NO labels (M = Sigma_anchor^{1/2} Sigma_sess^{-1/2}), then read through frozen F0.
        Recovery here = the honest "same book, reader realigned" test (no re-learning from labels).
  FIX-4 --no_bias: freeze the translation c=0 so a rung's recovery isn't just re-centering.
  Also reports the fitted rotation angle (for the fitted-vs-measured-angle check).

Usage:
  python adaptive_fewshot_v2.py --sessions sweep --rungs coral rotation diagonal lowrank8 dense \
     --N 40 --steps 200 --permute --out adaptive_v2_N40.csv
"""
import os, sys, json, argparse, time, copy
import numpy as np, pandas as pd, torch, h5py, editdistance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
SPL  = json.load(open(os.path.join(HERE, 'splits.json')))
PATCH, STRIDE = 14, 4

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='trained_models/fixed_F0/checkpoint/best_checkpoint')
ap.add_argument('--sessions', nargs='+', default=['sweep'])
ap.add_argument('--rungs', nargs='+', default=['coral', 'rotation', 'diagonal', 'lowrank8', 'dense'])
ap.add_argument('--N', type=int, default=40)
ap.add_argument('--steps', type=int, default=200)
ap.add_argument('--eval_every', type=int, default=15)
ap.add_argument('--lam', type=float, default=0.01)
ap.add_argument('--lr', type=float, default=0.005)     # FIX-2
ap.add_argument('--clip', type=float, default=1.0)     # FIX-2
ap.add_argument('--no_bias', action='store_true')      # FIX-4
ap.add_argument('--permute', action='store_true')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='adaptive_v2_N40.csv')
args = ap.parse_args()
device = torch.device('cuda:0')
csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}
pid_of = {(r['Date'], int(r['Block number'])): int(r['Post-implant day']) for _, r in csv_df.iterrows()}

model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, args.ckpt), weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device)
for p in model.parameters(): p.requires_grad_(False)
model.train(); model.gru.dropout = 0.0
for m in model.modules():
    if isinstance(m, torch.nn.Dropout): m.p = 0.0
ctc = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

def load_split(sess, split):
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
                        np.asarray(g['seq_class_ids'][:g.attrs['seq_len']], dtype=np.int64),
                        pid_of.get((date, b), np.nan)))
    return out

# ---- anchor covariance/mean for label-free CORAL (computed once) ----
def pooled_stats(sessions, cap=250):
    feats = []
    for s in sessions:
        for x, _, _ in load_split(s, 'train'):
            feats.append(x)
            if sum(f.shape[0] for f in feats) > cap * 200: break
    X = np.concatenate(feats, 0)          # (sumT, 512)
    mu = X.mean(0)
    C = np.cov(X, rowvar=False)
    return torch.tensor(mu, dtype=torch.float32, device=device), torch.tensor(C, dtype=torch.float32, device=device)

def sym_pow(S, p, eps=1e-3):
    S = S + eps * torch.eye(512, device=device)
    w, V = torch.linalg.eigh(S)
    w = torch.clamp(w, min=eps)
    return (V * w.pow(p)) @ V.T

print('[v2] computing anchor covariance for CORAL...', flush=True)
mu_a, C_a = pooled_stats(SPL['anchor'])
Ca_half = sym_pow(C_a, 0.5)

# ---- maps ----
class Map(torch.nn.Module):
    def __init__(self, rung, use_bias=True):
        super().__init__(); self.rung = rung
        self.c = torch.nn.Parameter(torch.zeros(512)) if use_bias else None
        if rung == 'rotation': self.W = torch.nn.Parameter(torch.zeros(512, 512))
        elif rung == 'diagonal': self.g = torch.nn.Parameter(torch.ones(512))
        elif rung.startswith('lowrank'):
            k = int(rung.replace('lowrank', ''))
            self.U = torch.nn.Parameter(torch.zeros(512, k)); self.V = torch.nn.Parameter(torch.zeros(512, k) + 1e-3)
        elif rung == 'dense': self.M = torch.nn.Parameter(torch.eye(512))
    def matrix(self):
        I = torch.eye(512, device=device)
        if self.rung == 'rotation': A = self.W - self.W.T; return torch.linalg.matrix_exp(A)
        if self.rung == 'diagonal': return torch.diag(self.g)
        if self.rung.startswith('lowrank'): return I + self.U @ self.V.T
        return self.M
    def apply(self, x):
        y = torch.einsum('btd,ed->bte', x, self.matrix())
        return y + self.c if self.c is not None else y
    def penalty(self): return ((self.matrix() - torch.eye(512, device=device)) ** 2).sum()

class FixedMap:                            # label-free CORAL (no grad)
    def __init__(self, M, mu_in, mu_out): self.M, self.mu_in, self.mu_out = M, mu_in, mu_out
    def apply(self, x): return torch.einsum('btd,ed->bte', x - self.mu_in, self.M) + self.mu_out

def make_batch(trials, idxs, permute=False, rng=None):
    feats = [torch.from_numpy(np.ascontiguousarray(trials[i][0])) for i in idxs]
    labs = [trials[i][1] for i in idxs]
    if permute: labs = [labs[p] for p in rng.permutation(len(labs))]
    nts = torch.tensor([f.shape[0] for f in feats])
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True).to(device)
    lab = torch.cat([torch.from_numpy(l) for l in labs]).to(device)
    llen = torch.tensor([len(l) for l in labs], device=device)
    al = ((nts - PATCH) / STRIDE + 1).to(torch.int32).to(device)
    return x, lab, llen, al

def fwd(mp, x):
    xa = mp.apply(x) if mp is not None else x
    xa = gauss_smooth(xa, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
    return model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device))

@torch.no_grad()
def score(mp, trials):
    e = l = 0
    for i in range(0, len(trials), 16):
        ch = trials[i:i+16]; x, _, _, al = make_batch(ch, range(len(ch)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = fwd(mp, x).float()
        for j in range(len(ch)):
            seq = torch.unique_consecutive(torch.argmax(lg[j, :al[j]], -1))
            pred = [int(v) for v in seq.cpu().numpy() if v != 0]
            e += editdistance.eval(pred, list(ch[j][1])); l += len(ch[j][1])
    return 100.0 * e / max(1, l)

def rotation_angle(M):
    ev = torch.linalg.eigvals(M.detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())

def coral_map(sess_train):
    """label-free: whiten session cov, recolor to anchor cov, align mean. No labels used."""
    X = np.concatenate([x for x, _, _ in sess_train], 0)
    mu_s = torch.tensor(X.mean(0), dtype=torch.float32, device=device)
    C_s = torch.tensor(np.cov(X, rowvar=False), dtype=torch.float32, device=device)
    M = Ca_half @ sym_pow(C_s, -0.5)       # Sigma_a^{1/2} Sigma_s^{-1/2}
    return FixedMap(M.T, mu_s, mu_a)        # apply: (x-mu_s) M^T + mu_a  (M stored transposed)

def fit_map(rung, trials, N, permute):
    """FIX-1 monitor-split early stopping + FIX-2 lr/clip."""
    rng = np.random.RandomState(args.seed)
    idxs = list(rng.choice(len(trials), size=min(N, len(trials)), replace=False))
    n_mon = max(4, int(0.2 * len(idxs))) if len(idxs) >= 12 else 0
    mon_idx = idxs[:n_mon]; fit_idx = idxs[n_mon:] if n_mon else idxs
    mon_trials = [trials[i] for i in mon_idx]
    mp = Map(rung, use_bias=not args.no_bias).to(device)
    opt = torch.optim.Adam([p for p in mp.parameters()], lr=args.lr)
    x, lab, llen, al = make_batch(trials, fit_idx, permute=permute, rng=rng)
    best_state, best_mon = copy.deepcopy(mp.state_dict()), (score(mp, mon_trials) if n_mon else 1e9)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = fwd(mp, x); loss = ctc(lg.log_softmax(2).permute(1, 0, 2), lab, al, llen)
            if args.lam > 0: loss = loss + args.lam * mp.penalty()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mp.parameters(), args.clip)
        opt.step()
        if n_mon and (step + 1) % args.eval_every == 0:
            m = score(mp, mon_trials)
            if m < best_mon: best_mon, best_state = m, copy.deepcopy(mp.state_dict())
    if n_mon: mp.load_state_dict(best_state)     # keep best-monitor map (>= identity)
    return mp

# ---- sessions ----
if args.sessions == ['sweep']: sessions = SPL['future_early'] + SPL['future_late'] + SPL['floor']
elif args.sessions == ['all_future']: sessions = SPL['future_early'] + SPL['future_late']
elif args.sessions == ['floor']: sessions = SPL['floor']
else: sessions = args.sessions
tag = {}
for s in SPL['floor']: tag[s] = 'floor'
for s in SPL['future_early']: tag[s] = 'future_early'
for s in SPL['future_late']: tag[s] = 'future_late'

rows = []; t0 = time.time()
for sess in sessions:
    tr = load_split(sess, 'train'); va = load_split(sess, 'val')
    if len(tr) < 8 or len(va) < 3:
        print(f'  skip {sess} (train {len(tr)}, val {len(va)})'); continue
    day = int(np.nanmedian([t[2] for t in va]))
    per_f0 = score(None, va)
    print(f'\n{sess} day{day} [{tag.get(sess,"?")}]  F0 {per_f0:.2f}%  (train {len(tr)}, val {len(va)})', flush=True)
    for rung in args.rungs:
        if rung == 'coral':
            mp = coral_map(tr); per_a = score(mp, va); ang = np.nan
        else:
            mp = fit_map(rung, tr, args.N, permute=False); per_a = score(mp, va)
            ang = rotation_angle(mp.matrix()) if rung == 'rotation' else np.nan
        rows.append(dict(session=sess, day=day, tag=tag.get(sess, '?'), rung=rung, N=args.N,
                         permuted=False, per_f0=per_f0, per_adapted=per_a, gap=per_f0 - per_a, fit_angle=ang))
        line = f'   {rung:10s}: PER {per_a:5.2f}%  (recovered {per_f0-per_a:+.1f})'
        if rung == 'rotation': line += f'  [fitted angle {ang:.0f}deg]'
        if args.permute and rung != 'coral':
            mpp = fit_map(rung, tr, args.N, permute=True); per_p = score(mpp, va)
            rows.append(dict(session=sess, day=day, tag=tag.get(sess, '?'), rung=rung, N=args.N,
                             permuted=True, per_f0=per_f0, per_adapted=per_p, gap=per_f0 - per_p, fit_angle=np.nan))
            line += f'  | null {per_p:5.2f}%'
        print(line, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, args.out), index=False)   # incremental

print(f'\n[v2] wrote {args.out}  ({len(rows)} rows, {time.time()-t0:.0f}s)')
