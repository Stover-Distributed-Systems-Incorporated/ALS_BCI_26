"""
ROTATION-RUNG PROBE  (open-research diagnostic, motivated by the FAILED planted-rotation gate).

The v2 gate showed: plant a known ~46.7deg orthogonal rotation R on anchor features (content
provably INTACT), and the rotation rung recovers 0% with fitted angle 0.0deg. Reading the recipe,
that is arithmetically forced: the plant needs skew-norm ||A|| ~ deg2rad(46.7)*sqrt(512) ~ 18, but
W starts at 0 and Adam @ lr 0.005 x 200 steps can grow ||W|| to at most ~1 -> angle ~0. The
monitor-split early-stop then keeps the identity fallback. So the gate cannot distinguish
"rotation unrecoverable" from "optimizer never left identity".

This probe settles WHICH by recovering the SAME planted rotation four ways and printing the fitted
angle + recovered fraction for each:
  (a) v2 recipe as-shipped            -> reproduce the failure
  (b) aggressive GD, no monitor-gate  -> does the angle climb toward ~46.7 if we just optimize hard?
  (c) closed-form orthogonal Procrustes (oracle, uses planted correspondence) -> map-class CEILING
  (d) Procrustes-init dense + short CTC polish -> deployable-style warm-start ceiling

Interpretation:
  - (b) climbs to ~46.7 & recovers ~100%  => fix = optimize harder / drop premature identity fallback.
  - (b) stalls but (c)/(d) recover        => fix = the rung NEEDS a label/stat-derived warm-start;
                                             cold-start CTC on a 512x512 rotation is not learnable.
Read-only w.r.t. everything else; writes calib_rotation_probe.{csv,log-to-stdout}. No sweep launched.
"""
import os, sys, json, time, copy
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
N = 40; SEED = 0; PLANT_ANGLE = 55.0
device = torch.device('cuda:0'); torch.manual_seed(SEED)

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}

model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, 'trained_models/fixed_F0/checkpoint/best_checkpoint'),
                weights_only=False, map_location='cpu')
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

base_sessions = SPL['anchor'][:4]
fit_pool, score_pool = [], []
for s in base_sessions:
    fit_pool += load_trials(s, 'train'); score_pool += load_trials(s, 'val')
print(f'[probe] base pool: {len(fit_pool)} fit / {len(score_pool)} score trials', flush=True)

def random_orthogonal(angle_deg):
    A = torch.randn(512, 512, device=device); A = A - A.T
    A = A / A.norm() * (np.deg2rad(angle_deg) * np.sqrt(512))
    return torch.linalg.matrix_exp(A)

def rotation_angles(M):
    ev = torch.linalg.eigvals(M.detach().cpu())
    return float(np.rad2deg(np.abs(np.angle(ev.numpy()))).mean())

def transform_trials(trials, T):
    Tn = T.detach().cpu().numpy().T
    return [(x @ Tn, y) for x, y in trials]

def make_batch(trials, idxs):
    feats = [torch.from_numpy(np.ascontiguousarray(trials[i][0])) for i in idxs]
    labs  = [trials[i][1] for i in idxs]
    nts = torch.tensor([f.shape[0] for f in feats])
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True).to(device)
    lab = torch.cat([torch.from_numpy(l) for l in labs]).to(device)
    llen = torch.tensor([len(l) for l in labs], device=device)
    al = ((nts - PATCH) / STRIDE + 1).to(torch.int32).to(device)
    return x, lab, llen, al

def fwd_mat(Mmat, cvec, x):
    xa = torch.einsum('btd,ed->bte', x, Mmat)
    if cvec is not None: xa = xa + cvec
    xa = gauss_smooth(xa, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
    return model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device))

@torch.no_grad()
def score_mat(Mmat, cvec, trials):
    e = l = 0
    for i in range(0, len(trials), 16):
        ch = trials[i:i+16]; x, _, _, al = make_batch(ch, range(len(ch)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = fwd_mat(Mmat, cvec, x).float()
        for j in range(len(ch)):
            seq = torch.unique_consecutive(torch.argmax(lg[j, :al[j]], -1))
            pred = [int(v) for v in seq.cpu().numpy() if v != 0]
            e += editdistance.eval(pred, list(ch[j][1])); l += len(ch[j][1])
    return 100.0 * e / max(1, l)

I512 = torch.eye(512, device=device)

def fit_rotation(trials, lr, steps, monitor_gate, log_every=0):
    """Fit rotation rung (skew->matrix_exp). monitor_gate=True reproduces v2 (best-monitor + identity
    fallback). monitor_gate=False = pure GD, return final state."""
    rng = np.random.RandomState(SEED)
    idxs = list(rng.choice(len(trials), size=min(N, len(trials)), replace=False))
    n_mon = max(4, int(0.2 * len(idxs))) if (monitor_gate and len(idxs) >= 12) else 0
    mon = [trials[i] for i in idxs[:n_mon]]; fit_idx = idxs[n_mon:] if n_mon else idxs
    W = torch.zeros(512, 512, device=device, requires_grad=True)
    opt = torch.optim.Adam([W], lr=lr)
    x, lab, llen, al = make_batch(trials, fit_idx)
    def cur_M(): A = W - W.T; return torch.linalg.matrix_exp(A)
    best_state, best_mon = W.detach().clone(), (score_mat(cur_M().detach(), None, mon) if n_mon else 1e9)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        A = W - W.T; M = torch.linalg.matrix_exp(A)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xa = torch.einsum('btd,ed->bte', x, M)
            xa = gauss_smooth(xa, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
            lg = model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device))
            loss = ctc(lg.log_softmax(2).permute(1, 0, 2), lab, al, llen)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W], 1.0)
        opt.step()
        if n_mon and (step + 1) % 15 == 0:
            m = score_mat(cur_M().detach(), None, mon)
            if m < best_mon: best_mon, best_state = m, W.detach().clone()
        if log_every and (step + 1) % log_every == 0:
            with torch.no_grad():
                ang = rotation_angles(cur_M())
            print(f'      step {step+1:4d}: loss {loss.item():.3f}  fitted_angle {ang:5.1f}deg', flush=True)
    Wf = best_state if n_mon else W.detach()
    A = Wf - Wf.T; return torch.linalg.matrix_exp(A).detach()

def procrustes_map(rot_trials, base_trials):
    """Closed-form orthogonal Omega minimizing ||X_rot Omega - X_base|| over frame correspondence.
    apply is x@M.T, want x_rot@M.T = x_base => M.T=Omega => M=Omega.T. ORACLE (uses correspondence)."""
    A = np.concatenate([t[0] for t in rot_trials], 0)   # frames x 512 (rotated)
    B = np.concatenate([t[0] for t in base_trials], 0)  # frames x 512 (target)
    M_cov = A.T @ B
    U, _, Vt = np.linalg.svd(M_cov, full_matrices=False)
    Omega = U @ Vt                                       # 512x512 orthogonal
    return torch.from_numpy((Omega.T).astype(np.float32)).to(device)

def fit_dense_from_init(trials, M_init, lr, steps):
    """Dense map polished from a warm-start M_init (deployable-style)."""
    rng = np.random.RandomState(SEED)
    idxs = list(rng.choice(len(trials), size=min(N, len(trials)), replace=False))
    M = M_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([M], lr=lr)
    x, lab, llen, al = make_batch(trials, idxs)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xa = torch.einsum('btd,ed->bte', x, M)
            xa = gauss_smooth(xa, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
            lg = model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device))
            loss = ctc(lg.log_softmax(2).permute(1, 0, 2), lab, al, llen)
        loss.backward(); torch.nn.utils.clip_grad_norm_([M], 1.0); opt.step()
    return M.detach()

# ---------------- run ----------------
R = random_orthogonal(PLANT_ANGLE); planted = rotation_angles(R)
rot_fit = transform_trials(fit_pool, R); rot_score = transform_trials(score_pool, R)
base_per = score_mat(I512, None, score_pool)
f0_rot = score_mat(I512, None, rot_score)
print(f'[probe] planted angle {planted:.1f}deg | base F0 {base_per:.1f}% | rotated F0 {f0_rot:.1f}%\n', flush=True)

def report(tag, Mmat, cvec=None):
    per = score_mat(Mmat, cvec, rot_score); ang = rotation_angles(Mmat)
    frac = (f0_rot - per) / max(1e-9, f0_rot - base_per)
    print(f'  {tag:38s} recovered->{per:5.1f}%  ({100*frac:4.0f}% of gap)  fitted_angle {ang:5.1f}deg', flush=True)
    return dict(config=tag, recovered_per=per, recovered_frac=frac, fitted_angle=ang,
                planted_angle=planted, base_per=base_per, f0_per=f0_rot)

rows = []; t0 = time.time()
print('(a) v2 recipe as-shipped (lr .005 / 200 / monitor-gate):', flush=True)
rows.append(report('a_v2_lr.005_s200_gate', fit_rotation(rot_fit, 0.005, 200, True)))

print('\n(b) aggressive GD, NO monitor-gate (angle should climb if it is just under-optimization):', flush=True)
for lr, steps in [(0.05, 600), (0.1, 1000), (0.2, 1500)]:
    print(f'    -- lr {lr} x {steps} steps --', flush=True)
    Mb = fit_rotation(rot_fit, lr, steps, False, log_every=max(100, steps // 6))
    rows.append(report(f'b_gd_lr{lr}_s{steps}', Mb))

print('\n(c) closed-form orthogonal Procrustes ORACLE (map-class ceiling):', flush=True)
Mp = procrustes_map(rot_fit, fit_pool)
rows.append(report('c_procrustes_oracle', Mp))

print('\n(d) Procrustes-init dense + short CTC polish (deployable-style ceiling):', flush=True)
Md = fit_dense_from_init(rot_fit, Mp, 0.01, 100)
rows.append(report('d_procrustes_init+polish', Md))

pd.DataFrame(rows).to_csv(os.path.join(HERE, 'calib_rotation_probe.csv'), index=False)
print(f'\n[probe] wrote calib_rotation_probe.csv  ({time.time()-t0:.0f}s)', flush=True)
