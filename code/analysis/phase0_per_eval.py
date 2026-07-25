"""
Phase 0 — offline reproduction of the Card T15 baseline decoder.

Loads the pretrained RNN + T15 neural data, runs the RNN to phoneme logits,
CTC greedy-decodes, and computes phoneme error rate (PER) against ground truth.
NO redis, NO language model needed. Target: ~10.1% aggregate PER on the val split
(per model_training/README.md).

Also prints PER broken down by session date — a first, cheap peek at whether
decode quality varies across the 20-month span (context for Phase 1 drift work;
note the val sessions were seen in training via day-specific input layers, so this
is a sanity view, not the drift test itself).

Run from the model_training/ directory in the b2txt25 env:
    python phase0_per_eval.py --eval_type val
"""
import os, sys, argparse, time
import numpy as np
import torch
import pandas as pd
from omegaconf import OmegaConf
import editdistance

# ensure local imports (data_augmentations, rnn_model, helpers) resolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rnn_model import GRUDecoder
from evaluate_model_helpers import load_h5py_file, runSingleDecodingStep, LOGIT_TO_PHONEME

p = argparse.ArgumentParser()
p.add_argument('--model_path', default='../data/t15_pretrained_rnn_baseline')
p.add_argument('--data_dir',   default='../data/hdf5_data_final')
p.add_argument('--csv_path',   default='../data/t15_copyTaskData_description.csv')
p.add_argument('--eval_type',  default='val', choices=['val', 'test'])
p.add_argument('--gpu_number', type=int, default=0)
args = p.parse_args()

device = torch.device(f'cuda:{args.gpu_number}'
                      if (torch.cuda.is_available() and args.gpu_number >= 0) else 'cpu')
print(f'[phase0] device: {device}')

csv_df = pd.read_csv(args.csv_path)
model_args = OmegaConf.load(os.path.join(args.model_path, 'checkpoint/args.yaml'))
sessions = list(model_args['dataset']['sessions'])

model = GRUDecoder(
    neural_dim   = model_args['model']['n_input_features'],
    n_units      = model_args['model']['n_units'],
    n_days       = len(sessions),
    n_classes    = model_args['dataset']['n_classes'],
    rnn_dropout  = model_args['model']['rnn_dropout'],
    input_dropout= model_args['model']['input_network']['input_layer_dropout'],
    n_layers     = model_args['model']['n_layers'],
    patch_size   = model_args['model']['patch_size'],
    patch_stride = model_args['model']['patch_stride'],
)
# NOTE: checkpoint was saved on cuda:1 (authors had 2 GPUs); this box has 1.
# Load to CPU first, then move to our device, to avoid a device-count deserialize error.
ckpt = torch.load(os.path.join(args.model_path, 'checkpoint/best_checkpoint'),
                  weights_only=False, map_location='cpu')
sd = ckpt['model_state_dict']
for k in list(sd.keys()):
    nk = k.replace('module.', '').replace('_orig_mod.', '')
    if nk != k:
        sd[nk] = sd.pop(k)
model.load_state_dict(sd)
model.to(device).eval()
print(f'[phase0] model loaded: {len(sessions)} day-layers, '
      f"{model_args['dataset']['n_classes']} classes")


def ctc_greedy(logits):
    """logits: (1, T, C) -> list of phoneme class ids (blank=0 collapsed/removed)."""
    ids = logits[0].argmax(-1)
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


agg_edits = agg_len = 0
per_session = {}
t0 = time.time()
for sess in sessions:
    f = os.path.join(args.data_dir, sess, f'data_{args.eval_type}.hdf5')
    if not os.path.exists(f):
        continue
    day_idx = sessions.index(sess)
    data = load_h5py_file(f, csv_df)
    s_edits = s_len = 0
    for feats, seq_ids, seq_len in zip(data['neural_features'],
                                       data['seq_class_ids'], data['seq_len']):
        if seq_ids is None or seq_len is None:
            continue
        x = torch.tensor(feats[None], dtype=torch.float32, device=device)
        logits = runSingleDecodingStep(x, day_idx, model, model_args, device)
        pred = ctc_greedy(logits)
        gt = [int(v) for v in seq_ids[:int(seq_len)]]
        e = editdistance.eval(pred, gt)
        s_edits += e; s_len += len(gt)
    if s_len:
        per_session[sess] = 100.0 * s_edits / s_len
        agg_edits += s_edits; agg_len += s_len
        print(f'  {sess}: PER {per_session[sess]:5.2f}%  ({s_len} phonemes)')

print('-' * 50)
if agg_len:
    print(f'[phase0] AGGREGATE {args.eval_type} PER: '
          f'{100.0*agg_edits/agg_len:.2f}%  (target ~10.1% on val)')
    print(f'[phase0] sessions evaluated: {len(per_session)} | '
          f'elapsed {time.time()-t0:.1f}s')
else:
    print('[phase0] no ground-truth data found — is the val split extracted?')
