"""
Phase 1 step 7 — ADAPTIVE DOF ladder (protocol §4). THE payoff experiment.

Freeze F0. On each future session, fit a feature-realignment map x' = M x + c on N
labeled Switchboard TRAIN trials (CTC + ridge-to-anchor penalty lambda*||M-I||^2),
then score the session's Switchboard VAL trials. Increasing DOF:
  rotation  (M orthogonal, matrix_exp of skew)      -- lowest DOF; cleanest readout probe
  diagonal  (per-channel gain g + bias c)
  lowrank8  (M = I + U V^T, rank 8) + bias
  dense     (full 512x512 + bias)                    -- upper bound = "re-learning"
Recovery by a LOW-DOF map => the code merely rotated/rescaled (readout failure, fixable).
Only-dense recovery => indistinguishable from re-learning (not counted as readout failure).
--permute shuffles training labels (null: recovery must be ~0).

Usage:
  python adaptive_fewshot.py --sessions t15.2024.02.25 --rungs rotation diagonal dense --N 40 --steps 150
  python adaptive_fewshot.py --sessions all_future --rungs rotation diagonal lowrank8 dense --N 40 --steps 150 --out adaptive_N40.csv
"""
import os, sys, json, argparse, time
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
ap.add_argument('--sessions', nargs='+', default=['all_future'])
ap.add_argument('--rungs', nargs='+', default=['rotation', 'diagonal', 'lowrank8', 'dense'])
ap.add_argument('--N', type=int, default=40)
ap.add_argument('--steps', type=int, default=150)
ap.add_argument('--lam', type=float, default=0.01)
ap.add_argument('--lr', type=float, default=0.02)
ap.add_argument('--permute', action='store_true')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='adaptive.csv')
args = ap.parse_args()
device = torch.device('cuda:0')
csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}
pid_of = {(r['Date'], int(r['Block number'])): int(r['Post-implant day']) for _, r in csv_df.iterrows()}

# frozen F0
model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, args.ckpt), weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device)
for p in model.parameters(): p.requires_grad_(False)
# cuDNN RNN backward requires train mode (to reach the map's grads THROUGH the frozen
# GRU); disable all stochasticity so the frozen backbone stays deterministic.
model.train()
model.gru.dropout = 0.0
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

# ---- the realignment map ----
class Map(torch.nn.Module):
    def __init__(self, rung):
        super().__init__(); self.rung = rung; d = 512
        self.c = torch.nn.Parameter(torch.zeros(d))
        if rung == 'rotation':
            self.W = torch.nn.Parameter(torch.zeros(d, d))          # A = W - W^T (skew)
        elif rung == 'diagonal':
            self.g = torch.nn.Parameter(torch.ones(d))
        elif rung.startswith('lowrank'):
            k = int(rung.replace('lowrank', ''))
            self.U = torch.nn.Parameter(torch.zeros(d, k)); self.V = torch.nn.Parameter(torch.zeros(d, k) + 1e-3)
        elif rung == 'dense':
            self.M = torch.nn.Parameter(torch.eye(d))
    def matrix(self):
        d = 512; I = torch.eye(d, device=self.c.device)
        if self.rung == 'rotation':
            A = self.W - self.W.T; return torch.linalg.matrix_exp(A)
        if self.rung == 'diagonal': return torch.diag(self.g)
        if self.rung.startswith('lowrank'): return I + self.U @ self.V.T
        if self.rung == 'dense': return self.M
    def apply(self, x):   # x: (B,T,512)
        M = self.matrix()
        return torch.einsum('btd,ed->bte', x, M) + self.c
    def penalty(self):
        return ((self.matrix() - torch.eye(512, device=self.c.device)) ** 2).sum()

def make_batch(trials, idxs, permute_labels=False, rng=None):
    feats = [torch.from_numpy(trials[i][0]) for i in idxs]
    labs = [trials[i][1] for i in idxs]
    if permute_labels:
        perm = rng.permutation(len(labs)); labs = [labs[p] for p in perm]
    nts = torch.tensor([f.shape[0] for f in feats])
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True).to(device)
    lab = torch.cat([torch.from_numpy(l) for l in labs]).to(device)
    llen = torch.tensor([len(l) for l in labs], device=device)
    al = ((nts - PATCH) / STRIDE + 1).to(torch.int32).to(device)
    return x, nts.to(device), lab, llen, al

def forward_logits(mp, x):
    xa = mp.apply(x) if mp is not None else x
    xa = gauss_smooth(xa, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
    return model(xa, torch.zeros(x.shape[0], dtype=torch.long, device=device))

@torch.no_grad()
def score(mp, val_trials):
    tot_e = tot_l = 0
    for i in range(0, len(val_trials), 16):
        chunk = val_trials[i:i+16]
        x, nts, _, _, al = make_batch(chunk, range(len(chunk)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward_logits(mp, x).float()
        for j in range(len(chunk)):
            seq = torch.unique_consecutive(torch.argmax(logits[j, :al[j]], dim=-1))
            pred = [int(v) for v in seq.cpu().numpy() if v != 0]
            gt = list(chunk[j][1])
            tot_e += editdistance.eval(pred, gt); tot_l += len(gt)
    return 100.0 * tot_e / max(1, tot_l)

def fit_map(rung, train_trials, N, permute):
    rng = np.random.RandomState(args.seed)
    idxs = rng.choice(len(train_trials), size=min(N, len(train_trials)), replace=False)
    mp = Map(rung).to(device)
    opt = torch.optim.Adam(mp.parameters(), lr=args.lr)
    x, nts, lab, llen, al = make_batch(train_trials, idxs, permute_labels=permute, rng=rng)
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = forward_logits(mp, x)
            loss = ctc(logits.log_softmax(2).permute(1, 0, 2), lab, al, llen) + args.lam * mp.penalty()
        loss.backward(); opt.step()
    return mp

if args.sessions == ['sweep']:      # all future + floor placebo
    sessions = SPL['future_early'] + SPL['future_late'] + SPL['floor']
elif args.sessions == ['all_future']:
    sessions = SPL['future_early'] + SPL['future_late']
elif args.sessions == ['floor']:
    sessions = SPL['floor']
else:
    sessions = args.sessions
tag = {}
for s in SPL['floor']: tag[s] = 'floor'
for s in SPL['future_early']: tag[s] = 'future_early'
for s in SPL['future_late']: tag[s] = 'future_late'

rows = []; t0 = time.time()
for sess in sessions:
    tr = load_split(sess, 'train'); va = load_split(sess, 'val')
    if len(tr) < 5 or len(va) < 3:
        print(f'  skip {sess} (train {len(tr)}, val {len(va)})'); continue
    day = int(np.nanmedian([t[2] for t in va]))
    per_f0 = score(None, va)   # identity = frozen F0 on this session's val
    print(f'\n{sess} day{day} [{tag.get(sess,"?")}]  F0 PER {per_f0:.2f}%  (train {len(tr)}, val {len(va)})', flush=True)
    for rung in args.rungs:
        mp = fit_map(rung, tr, args.N, permute=False)
        per_a = score(mp, va)
        row = dict(session=sess, day=day, tag=tag.get(sess, '?'), rung=rung, N=args.N,
                   permuted=False, per_f0=per_f0, per_adapted=per_a, gap=per_f0 - per_a)
        rows.append(row)
        line = f'   {rung:10s} N{args.N}: PER {per_a:5.2f}%  (recovered {per_f0-per_a:+.1f} pts)'
        if args.permute:
            mpp = fit_map(rung, tr, args.N, permute=True)
            per_p = score(mpp, va)
            rows.append(dict(session=sess, day=day, tag=tag.get(sess, '?'), rung=rung, N=args.N,
                             permuted=True, per_f0=per_f0, per_adapted=per_p, gap=per_f0 - per_p))
            line += f'  | shuffled-label null PER {per_p:5.2f}% (should stay ~{per_f0:.0f})'
        print(line, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, args.out), index=False)  # incremental: survive power loss

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, args.out), index=False)
print(f'\n[adaptive] wrote {args.out}  ({len(df)} rows, {time.time()-t0:.0f}s)')
