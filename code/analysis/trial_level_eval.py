"""
Per-trial val evaluation: for every validation trial, record
  session, date, post_implant_day, block, corpus, edits, gt_phonemes.
Lets us compute PER sliced by BOTH time and corpus, so corpus difficulty
can be separated from genuine temporal drift. Output: trial_level.csv
"""
import os, sys
import numpy as np, pandas as pd, torch
from omegaconf import OmegaConf
import editdistance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from evaluate_model_helpers import load_h5py_file, runSingleDecodingStep

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MP   = os.path.join(REPO, 'data', 't15_pretrained_rnn_baseline')
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

csv_df = pd.read_csv(CSV)
# per (Date, Block) -> post-implant day
pid = {(r['Date'], int(r['Block number'])): int(r['Post-implant day']) for _, r in csv_df.iterrows()}

a = OmegaConf.load(os.path.join(MP, 'checkpoint/args.yaml'))
sessions = list(a['dataset']['sessions'])
model = GRUDecoder(neural_dim=a['model']['n_input_features'], n_units=a['model']['n_units'],
    n_days=len(sessions), n_classes=a['dataset']['n_classes'], rnn_dropout=a['model']['rnn_dropout'],
    input_dropout=a['model']['input_network']['input_layer_dropout'], n_layers=a['model']['n_layers'],
    patch_size=a['model']['patch_size'], patch_stride=a['model']['patch_stride'])
ck = torch.load(os.path.join(MP, 'checkpoint/best_checkpoint'), weights_only=False, map_location='cpu')
sd = ck['model_state_dict']
for k in list(sd.keys()):
    nk = k.replace('module.', '').replace('_orig_mod.', '')
    if nk != k: sd[nk] = sd.pop(k)
model.load_state_dict(sd); model.to(device).eval()

def ctc_greedy(logits):
    ids = logits[0].argmax(-1); out, prev = [], -1
    for i in ids:
        if i != prev and i != 0: out.append(int(i))
        prev = i
    return out

rows = []
for sess in sessions:
    f = os.path.join(DATA, sess, 'data_val.hdf5')
    if not os.path.exists(f): continue
    di = sessions.index(sess)
    data = load_h5py_file(f, csv_df)
    y, mo, dd = sess.split('.')[1:]; date = f'{y}-{mo}-{dd}'
    for feats, seq_ids, seq_len, block, corpus in zip(
            data['neural_features'], data['seq_class_ids'], data['seq_len'],
            data['block_num'], data['corpus']):
        if seq_ids is None or seq_len is None: continue
        x = torch.tensor(feats[None], dtype=torch.float32, device=device)
        pred = ctc_greedy(runSingleDecodingStep(x, di, model, a, device))
        gt = [int(v) for v in seq_ids[:int(seq_len)]]
        rows.append(dict(session=sess, date=date,
                         post_implant_day=pid.get((date, int(block)), np.nan),
                         block=int(block), corpus=corpus,
                         edits=editdistance.eval(pred, gt), gt_phonemes=len(gt)))

df = pd.DataFrame(rows)
out = os.path.join(os.path.dirname(__file__), 'trial_level.csv')
df.to_csv(out, index=False)
print(f'{len(df)} val trials over {df.session.nunique()} sessions')
print(f'overall PER: {100*df.edits.sum()/df.gt_phonemes.sum():.2f}%')
print('\nPER by corpus:')
for c, g in df.groupby('corpus'):
    print(f'  {c:14s}: {100*g.edits.sum()/g.gt_phonemes.sum():5.2f}%  ({g.gt_phonemes.sum()} phonemes, {len(g)} trials)')
print(f'\nwrote {out}')
