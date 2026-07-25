"""
Phase 1 step 3 — train the FIXED reader (protocol §2, variant F0).
GRUDecoder with n_days=1 (single shared 512x512 input layer), trained ONLY on
anchor-window Switchboard TRAIN trials, then frozen. Day-index is forced to 0 for
every trial so all sessions share one input layer (the honest "fixed reader":
no per-session adaptation, no future data). Saves best-by-anchor-val-PER = F0.

GATE (protocol §2): if anchor-val Switchboard PER is far from the ~10% baseline,
halt and revisit anchor length before running the full pipeline.

Reuses the repo's GRUDecoder, BrainToTextDataset, gauss_smooth. Matches the
baseline trainer's CTC setup, augmentations, and length math.
Usage: python train_fixed.py --num_batches 40000 --out trained_models/fixed_F0
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import h5py, editdistance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from dataset import BrainToTextDataset
from data_augmentations import gauss_smooth

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
SPLITS = json.load(open(os.path.join(HERE, 'splits.json')))
ANCHOR = SPLITS['anchor']

ap = argparse.ArgumentParser()
ap.add_argument('--num_batches', type=int, default=40000)
ap.add_argument('--val_every', type=int, default=2000)
ap.add_argument('--batch_size', type=int, default=64)
ap.add_argument('--days_per_batch', type=int, default=4)
ap.add_argument('--out', type=str, default='trained_models/fixed_F0')
ap.add_argument('--corpus', type=str, default='Switchboard')
ap.add_argument('--seed', type=int, default=10)
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
if args.smoke:
    args.num_batches, args.val_every = 600, 300
os.makedirs(os.path.join(HERE, args.out, 'checkpoint'), exist_ok=True)
torch.manual_seed(args.seed); np.random.seed(args.seed)
device = torch.device('cuda:0')

csv_df = pd.read_csv(CSV)
corpus_of = {(r['Date'], int(r['Block number'])): r['Corpus'] for _, r in csv_df.iterrows()}

def corpus_trials(sess, fname):
    """Return trial indices in sess/fname whose block corpus == args.corpus."""
    path = os.path.join(DATA, sess, fname)
    if not os.path.exists(path): return [], path
    y, mo, dd = sess.split('.')[1:]; date = f'{y}-{mo}-{dd}'
    keep = []
    with h5py.File(path, 'r') as f:
        for k in f.keys():
            t = int(k.split('_')[1])
            b = int(f[k].attrs['block_num'])
            if corpus_of.get((date, b)) == args.corpus:
                keep.append(t)
    return keep, path

def build_indices(fname):
    """day-keyed trial dict (one key per anchor session) restricted to the corpus."""
    d = {}
    for i, s in enumerate(ANCHOR):
        trials, path = corpus_trials(s, fname)
        if trials:
            d[i] = {'trials': trials, 'session_path': path}
    # reindex contiguously
    return {i: v for i, v in enumerate(d.values())}

train_idx = build_indices('data_train.hdf5')
val_idx   = build_indices('data_val.hdf5')
n_train = sum(len(v['trials']) for v in train_idx.values())
n_val   = sum(len(v['trials']) for v in val_idx.values())
print(f'[fixed] anchor {args.corpus}: {n_train} train / {n_val} val trials over {len(train_idx)} sessions', flush=True)

train_ds = BrainToTextDataset(train_idx, n_batches=args.num_batches, split='train',
                              batch_size=args.batch_size, days_per_batch=min(args.days_per_batch, len(train_idx)),
                              random_seed=args.seed)
val_ds   = BrainToTextDataset(val_idx, n_batches=None, split='test', batch_size=args.batch_size)
train_dl = DataLoader(train_ds, batch_size=None, shuffle=False, num_workers=4)
val_dl   = DataLoader(val_ds, batch_size=None, shuffle=False, num_workers=2)

PATCH, STRIDE = 14, 4
model = GRUDecoder(neural_dim=512, n_units=768, n_days=1, n_classes=41,
                   rnn_dropout=0.4, input_dropout=0.2, n_layers=5,
                   patch_size=PATCH, patch_stride=STRIDE).to(device)

day_params = [p for n, p in model.named_parameters() if 'day_' in n]
main_params = [p for n, p in model.named_parameters() if 'day_' not in n]
opt = torch.optim.AdamW([
    {'params': day_params, 'lr': 0.005, 'weight_decay': 0.0},
    {'params': main_params, 'lr': 0.005, 'weight_decay': 0.001},
], lr=0.005, betas=(0.9, 0.999), eps=0.1)

def lr_lambda(step):
    warm, total, lo = 1000, args.num_batches, 0.0001 / 0.005
    if step < warm: return step / warm
    prog = (step - warm) / max(1, total - warm)
    return lo + (1 - lo) * 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
ctc = torch.nn.CTCLoss(blank=0, reduction='none', zero_infinity=False)

def augment(x, nts, train=True):
    if train:
        x = x + torch.randn_like(x) * 1.0                                    # white noise
        x = x + torch.randn((x.shape[0], 1, x.shape[2]), device=device) * 0.2  # constant offset
        cut = np.random.randint(0, 3)
        if cut > 0: x = x[:, cut:, :]; nts = nts - cut
    x = gauss_smooth(x, device=device, smooth_kernel_std=2, smooth_kernel_size=100)  # padding='same'
    return x, nts

def adj_lens(nts): return ((nts - PATCH) / STRIDE + 1).to(torch.int32)

@torch.no_grad()
def eval_val():
    model.eval(); tot_e = tot_l = 0
    for b in val_dl:
        x = b['input_features'].to(device); nts = b['n_time_steps'].to(device)
        labels = b['seq_class_ids']; plen = b['phone_seq_lens']
        x, nts = augment(x, nts, train=False)
        al = adj_lens(nts)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x, torch.zeros(x.shape[0], dtype=torch.long, device=device))
        logits = logits.float()
        for i in range(logits.shape[0]):
            seq = torch.argmax(logits[i, :al[i]], dim=-1)
            seq = torch.unique_consecutive(seq)
            seq = [int(v) for v in seq.cpu().numpy() if v != 0]
            gt = [int(v) for v in labels[i][:plen[i]].numpy()]
            tot_e += editdistance.eval(seq, gt); tot_l += len(gt)
    model.train()
    return 100.0 * tot_e / max(1, tot_l)

best = 1e9; hist = []; t0 = time.time()
model.train()
for step, b in enumerate(train_dl):
    x = b['input_features'].to(device); nts = b['n_time_steps'].to(device)
    labels = b['seq_class_ids'].to(device); plen = b['phone_seq_lens'].to(device)
    x, nts = augment(x, nts, train=True)
    al = adj_lens(nts)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(x, torch.zeros(x.shape[0], dtype=torch.long, device=device))
        loss = ctc(torch.permute(logits.log_softmax(2), [1, 0, 2]), labels, al, plen).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step(); sched.step()
    if step % 200 == 0:
        print(f'[fixed] step {step}/{args.num_batches} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)', flush=True)
    if step > 0 and step % args.val_every == 0:
        per = eval_val(); hist.append((step, per))
        print(f'[fixed] >>> step {step} anchor-val {args.corpus} PER {per:.2f}%  (best {min(best,per):.2f}%)', flush=True)
        if per < best:
            best = per
            torch.save({'model_state_dict': model.state_dict(), 'step': step, 'per': per,
                        'sessions': ANCHOR, 'corpus': args.corpus, 'n_days': 1},
                       os.path.join(HERE, args.out, 'checkpoint', 'best_checkpoint'))
final = eval_val(); hist.append((args.num_batches, final))
if final < best:
    best = final
    torch.save({'model_state_dict': model.state_dict(), 'step': args.num_batches, 'per': final,
                'sessions': ANCHOR, 'corpus': args.corpus, 'n_days': 1},
               os.path.join(HERE, args.out, 'checkpoint', 'best_checkpoint'))
json.dump({'best_anchor_val_PER': best, 'final_PER': final, 'history': hist,
           'n_train': n_train, 'n_val': n_val, 'num_batches': args.num_batches},
          open(os.path.join(HERE, args.out, 'train_log.json'), 'w'), indent=2)
print(f'\n[fixed] DONE. best anchor-val {args.corpus} PER = {best:.2f}%  (baseline ~10%)  in {time.time()-t0:.0f}s', flush=True)
print(f'[fixed] GATE: {"PASS" if best < 15 else "REVIEW"} (F0 saved to {args.out}/checkpoint/best_checkpoint)', flush=True)
