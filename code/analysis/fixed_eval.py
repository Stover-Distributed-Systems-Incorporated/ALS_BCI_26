"""
Phase 1 step 4 — FIXED-reader decay curve (protocol §5).
Apply the FROZEN F0 (n_days=1) to the held-out-early FLOOR + all FUTURE sessions
and score Switchboard-only phoneme error rate per session. day_idx pinned to the
single shared input layer; no adaptation, no future labels. Emits fixed_decay.csv.

Uses the trainer's smoothing/length convention (gauss_smooth 'same';
adjusted_lens=((T-14)/4+1)) to match how F0 was trained.
Usage: python fixed_eval.py --ckpt trained_models/fixed_F0/checkpoint/best_checkpoint
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, torch, h5py, editdistance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from data_augmentations import gauss_smooth

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
SPL  = json.load(open(os.path.join(HERE, 'splits.json')))

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='trained_models/fixed_F0/checkpoint/best_checkpoint')
ap.add_argument('--corpus', default='Switchboard')
ap.add_argument('--out', default='fixed_decay.csv')
args = ap.parse_args()
device = torch.device('cuda:0')
PATCH, STRIDE = 14, 4

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}
pid_of = {(r['Date'], int(r['Block number'])): int(r['Post-implant day']) for _, r in csv_df.iterrows()}

tag = {}
for s in SPL['anchor']: tag[s] = 'anchor'
for s in SPL['floor']: tag[s] = 'floor'
for s in SPL['future_early']: tag[s] = 'future_early'
for s in SPL['future_late']: tag[s] = 'future_late'

model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41, rnn_dropout=0.4,
                   input_dropout=0.2, n_layers=5, patch_size=PATCH, patch_stride=STRIDE)
ck = torch.load(os.path.join(HERE, args.ckpt), weights_only=False, map_location='cpu')
model.load_state_dict(ck['model_state_dict']); model.to(device).eval()
print(f"[fixed_eval] loaded F0 (trained to {ck.get('per','?')}% at step {ck.get('step','?')})")

def switchboard_trials(path, date):
    keep = []
    with h5py.File(path, 'r') as f:
        for k in f.keys():
            b = int(f[k].attrs['block_num'])
            if corpus_of.get((date, b)) == args.corpus:
                keep.append((k, b))
    return keep

@torch.no_grad()
def eval_session(sess):
    path = os.path.join(DATA, sess, 'data_val.hdf5')
    if not os.path.exists(path): return None
    y, mo, dd = sess.split('.')[1:]; date = f'{y}-{mo}-{dd}'
    trials = switchboard_trials(path, date)
    if not trials: return None
    tot_e = tot_l = 0; days = []
    with h5py.File(path, 'r') as f:
        for k, b in trials:
            g = f[k]
            feats = torch.tensor(np.asarray(g['input_features'][:])[None], dtype=torch.float32, device=device)
            nts = torch.tensor([feats.shape[1]], device=device)
            x = gauss_smooth(feats, device=device, smooth_kernel_std=2, smooth_kernel_size=100)
            al = int(((nts - PATCH) / STRIDE + 1).item())
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x, torch.zeros(1, dtype=torch.long, device=device)).float()
            seq = torch.unique_consecutive(torch.argmax(logits[0, :al], dim=-1))
            pred = [int(v) for v in seq.cpu().numpy() if v != 0]
            gt = [int(v) for v in g['seq_class_ids'][:g.attrs['seq_len']]]
            tot_e += editdistance.eval(pred, gt); tot_l += len(gt)
            days.append(pid_of.get((date, b), np.nan))
    return dict(session=sess, day=float(np.nanmedian(days)), tag=tag.get(sess, 'other'),
                per=100.0*tot_e/max(1, tot_l), n_phonemes=tot_l, n_trials=len(trials))

rows = []
for sess in SPL['anchor'] + SPL['floor'] + SPL['future_early'] + SPL['future_late']:
    r = eval_session(sess)
    if r:
        rows.append(r)
        print(f"  {r['tag']:13s} {sess} day{int(r['day']):>4} : PER {r['per']:5.2f}%  ({r['n_phonemes']} ph)")

df = pd.DataFrame(rows).sort_values('day')
df.to_csv(os.path.join(HERE, args.out), index=False)
from scipy.stats import spearmanr, theilslopes
fut = df[df.tag.str.startswith('future')]
flr = df[df.tag == 'floor']
r, p = spearmanr(fut.day, fut.per); ts = theilslopes(fut.per, fut.day)
print(f"\n[fixed_eval] FUTURE decay: Spearman rho={r:+.3f} p={p:.4f}  Theil-Sen {ts[0]*365:+.1f} %PER/yr")
print(f"[fixed_eval] floor (held-out-early) mean PER: {flr.per.mean():.2f}%  (the no-drift reference)")
print(f"[fixed_eval] future-early mean {fut[fut.tag=='future_early'].per.mean():.2f}%  future-late mean {fut[fut.tag=='future_late'].per.mean():.2f}%")
print(f"[fixed_eval] wrote {args.out}")
