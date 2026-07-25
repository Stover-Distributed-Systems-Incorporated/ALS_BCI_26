"""
Phase 1 INSTRUMENT CALIBRATION (red-team #1 priority).

Before trusting the DOF ladder's readings on real ALS drift, prove it reads TRUE on
ground-truth transformations planted on data where F0 already works (anchor sessions):

  A. PLANTED ROTATION (content provably INTACT). Apply a known orthogonal R to features.
     F0 (expects un-rotated features) should FAIL; the rotation rung, if it works, must
     RECOVER ~fully (M -> R^{-1}), and the fitted rotation angle must match the planted angle.
     => validates "a rotation recovers a genuine rotation" and the angle read-out.

  B. PLANTED RANK-k PROJECTION (content provably DESTROYED for small k). Project features
     onto a random k-dim subspace, destroying the rest. F0 fails; NO map (even dense) can
     recover information in the null space. Recovery must rise from ~0 (small k) to ~full
     (k=512, identity). => calibrates the recoverable-fraction <-> retained-content mapping,
     and proves the ladder correctly FAILS on true content-loss.

If A fails (rotation not recovered) or B fails (small-k "recovers"), the instrument is
broken and real-session readings are uninterpretable. Writes planted_calibration.csv.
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
ap.add_argument('--base_sessions', nargs='+', default=SPL['anchor'][:4])  # where F0 works
ap.add_argument('--N', type=int, default=40)          # fit budget (match real experiment)
ap.add_argument('--steps', type=int, default=200)     # v2 recipe
ap.add_argument('--lam', type=float, default=0.01)
ap.add_argument('--lr', type=float, default=0.005)    # v2 recipe (gentler)
ap.add_argument('--clip', type=float, default=1.0)    # v2 recipe
ap.add_argument('--eval_every', type=int, default=15)
ap.add_argument('--plant_angle_deg', type=float, default=55.0)  # ~ real measured principal angle
ap.add_argument('--proj_ks', nargs='+', type=int, default=[10, 25, 50, 100, 256, 512])
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='planted_calibration.csv')
args = ap.parse_args()
device = torch.device('cuda:0')
torch.manual_seed(args.seed)

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}

model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, args.ckpt), weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device)
for p in model.parameters(): p.requires_grad_(False)
model.train(); model.gru.dropout = 0.0
for m in model.modules():
    if isinstance(m, torch.nn.Dropout): m.p = 0.0
ctc = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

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

# pool base trials where F0 works
fit_pool, score_pool = [], []
for s in args.base_sessions:
    fit_pool += load_trials(s, 'train'); score_pool += load_trials(s, 'val')
print(f'[calib] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials from {args.base_sessions}', flush=True)

# ---- planted transforms (fixed, known) ----
def random_orthogonal(angle_deg):
    """Orthogonal R with controlled magnitude: mean |rotation angle| ~ angle_deg."""
    A = torch.randn(512, 512, device=device); A = A - A.T
    A = A / A.norm() * (np.deg2rad(angle_deg) * np.sqrt(512))  # scale skew to target angle
    return torch.linalg.matrix_exp(A)

def rank_projection(k):
    """Project onto a random k-dim subspace (destroys the other 512-k dims)."""
    Q, _ = torch.linalg.qr(torch.randn(512, 512, device=device))
    Vk = Q[:, :k]
    return Vk @ Vk.T

def rotation_angles(M):
    """mean |angle| (deg) of a near-orthogonal matrix's complex eigenvalues."""
    ev = torch.linalg.eigvals(M.detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())

# ---- the fittable map (rotation or dense), optional bias ----
class Map(torch.nn.Module):
    def __init__(self, rung, use_bias=True):
        super().__init__(); self.rung = rung
        self.c = torch.nn.Parameter(torch.zeros(512)) if use_bias else None
        if rung == 'rotation': self.W = torch.nn.Parameter(torch.zeros(512, 512))
        elif rung == 'dense':  self.M = torch.nn.Parameter(torch.eye(512))
    def matrix(self):
        if self.rung == 'rotation':
            A = self.W - self.W.T; return torch.linalg.matrix_exp(A)
        return self.M
    def apply(self, x):
        y = torch.einsum('btd,ed->bte', x, self.matrix())
        return y + self.c if self.c is not None else y
    def penalty(self):
        return ((self.matrix() - torch.eye(512, device=x_dev())) ** 2).sum()

def x_dev(): return device

def transform_trials(trials, T):
    """apply fixed 512x512 T to every trial's features (T on the RIGHT: x @ T.T)."""
    return [(x @ T.detach().cpu().numpy().T, y) for x, y in trials]

def make_batch(trials, idxs):
    feats = [torch.from_numpy(np.ascontiguousarray(trials[i][0])) for i in idxs]
    labs  = [trials[i][1] for i in idxs]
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

def fit(rung, trials, use_bias=True, lam=None):
    """v2 recipe: monitor-split early stopping + gentle lr + grad clip."""
    lam = args.lam if lam is None else lam
    rng = np.random.RandomState(args.seed)
    idxs = list(rng.choice(len(trials), size=min(args.N, len(trials)), replace=False))
    n_mon = max(4, int(0.2 * len(idxs))) if len(idxs) >= 12 else 0
    mon_trials = [trials[i] for i in idxs[:n_mon]]; fit_idx = idxs[n_mon:] if n_mon else idxs
    mp = Map(rung, use_bias).to(device)
    opt = torch.optim.Adam([p for p in mp.parameters()], lr=args.lr)
    x, lab, llen, al = make_batch(trials, fit_idx)
    best_state, best_mon = copy.deepcopy(mp.state_dict()), (score(mp, mon_trials) if n_mon else 1e9)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = fwd(mp, x); loss = ctc(lg.log_softmax(2).permute(1, 0, 2), lab, al, llen)
            if lam > 0: loss = loss + lam * mp.penalty()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mp.parameters(), args.clip)
        opt.step()
        if n_mon and (step + 1) % args.eval_every == 0:
            m = score(mp, mon_trials)
            if m < best_mon: best_mon, best_state = m, copy.deepcopy(mp.state_dict())
    if n_mon: mp.load_state_dict(best_state)
    return mp

rows = []; t0 = time.time()
base_per = score(None, score_pool)
print(f'[calib] F0 baseline PER on untouched base = {base_per:.2f}%\n', flush=True)

# ---------- A. planted rotation (content intact) ----------
R = random_orthogonal(args.plant_angle_deg)
planted_ang = rotation_angles(R)
rot_fit_trials = transform_trials(fit_pool, R)
rot_score_trials = transform_trials(score_pool, R)
per_rot_f0 = score(None, rot_score_trials)
print(f'[A: PLANTED ROTATION, content intact]  planted angle {planted_ang:.1f}deg, F0 broke {base_per:.1f}%->{per_rot_f0:.1f}%')
for lam in [0.0, args.lam]:   # lam=0 = raw capacity; lam=0.01 = as-used-in-real-experiment
    mp = fit('rotation', rot_fit_trials, use_bias=False, lam=lam)   # no-bias: honest orthogonal test
    per_rot_rec = score(mp, rot_score_trials)
    fit_ang = rotation_angles(mp.matrix())
    recov_frac = (per_rot_f0 - per_rot_rec) / max(1e-9, per_rot_f0 - base_per)
    print(f'   lam={lam:>4}: recovered to {per_rot_rec:5.1f}% => {100*recov_frac:4.0f}% recovered | '
          f'fitted angle {fit_ang:.1f}deg (planted {planted_ang:.1f}deg)', flush=True)
    rows.append(dict(test='rotation', k=np.nan, lam=lam, planted_angle=planted_ang, fitted_angle=fit_ang,
                     base_per=base_per, f0_per=per_rot_f0, recovered_per=per_rot_rec, recovered_frac=recov_frac))
print(flush=True)

# ---------- B. planted rank-k projection (content destroyed for small k) ----------
print(f'[B: PLANTED RANK-k PROJECTION, content destroyed for small k]  (dense refit = best case)')
for k in args.proj_ks:
    P = rank_projection(k)
    pf = transform_trials(fit_pool, P); ps = transform_trials(score_pool, P)
    per_f0 = score(None, ps)
    mp = fit('dense', pf, use_bias=True, lam=0.0)             # dense, no shrinkage = most generous recovery
    per_rec = score(mp, ps)
    frac = (per_f0 - per_rec) / max(1e-9, per_f0 - base_per)
    print(f'   k={k:3d}/512: F0 {per_f0:5.1f}% -> dense {per_rec:5.1f}% (base {base_per:.1f}%) => {100*frac:4.0f}% recovered', flush=True)
    rows.append(dict(test='projection', k=k, planted_angle=np.nan, fitted_angle=np.nan,
                     base_per=base_per, f0_per=per_f0, recovered_per=per_rec, recovered_frac=frac))

pd.DataFrame(rows).to_csv(os.path.join(HERE, args.out), index=False)
print(f'\n[calib] wrote {args.out}  ({time.time()-t0:.0f}s)')
print('PASS criteria: (A) rotation recovers >~80% AND fitted~planted angle; '
      '(B) recovery ~0 at small k, rising to ~100% at k=512.')
