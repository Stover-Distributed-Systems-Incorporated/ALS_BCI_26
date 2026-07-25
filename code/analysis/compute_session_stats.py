"""
Compute per-session stats for the Phase 0 drift look:
  date, val PER (parsed from phase0_results.log), val phonemes, val trials,
  train trials, dominant corpus, corpus mix. Also Spearman correlations of
  PER vs (time order, train trials, val phonemes) — to see whether the late
  degradation is time/drift or a confound.
Outputs: session_stats.csv  (+ prints summary)
"""
import os, re, json
import numpy as np, pandas as pd, h5py
from scipy.stats import spearmanr

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(REPO, 'data', 'hdf5_data_final')
LOG  = os.path.abspath(os.path.join(REPO, '..', 'phase0_results.log'))
CSV  = os.path.join(REPO, 'data', 't15_copyTaskData_description.csv')

# 1) parse val PER per session from the phase0 log
per = {}
for line in open(LOG):
    m = re.search(r'(t15\.\d{4}\.\d{2}\.\d{2}):\s+PER\s+([\d.]+)%\s+\((\d+)\s+phonemes\)', line)
    if m:
        per[m.group(1)] = (float(m.group(2)), int(m.group(3)))

csv_df = pd.read_csv(CSV)

def count_trials(h5):
    if not os.path.exists(h5):
        return 0
    with h5py.File(h5, 'r') as f:
        return len(list(f.keys()))

rows = []
for sess in sorted(os.listdir(DATA)):
    d = os.path.join(DATA, sess)
    if not os.path.isdir(d):
        continue
    y, mo, day = sess.split('.')[1:]
    date = pd.Timestamp(f'{y}-{mo}-{day}')
    n_train = count_trials(os.path.join(d, 'data_train.hdf5'))
    n_val   = count_trials(os.path.join(d, 'data_val.hdf5'))
    # corpus mix for this session's blocks from the CSV
    sess_rows = csv_df[csv_df['Date'] == f'{y}-{mo}-{day}']
    corpus_counts = sess_rows.groupby('Corpus')['Number of trials'].sum().to_dict() \
        if 'Number of trials' in csv_df.columns else sess_rows['Corpus'].value_counts().to_dict()
    dom = max(corpus_counts, key=corpus_counts.get) if corpus_counts else 'unknown'
    pv = per.get(sess, (np.nan, 0))
    rows.append(dict(session=sess, date=date, val_per=pv[0], val_phonemes=pv[1],
                     n_val_trials=n_val, n_train_trials=n_train,
                     dominant_corpus=dom, corpus_mix=json.dumps(corpus_counts)))

df = pd.DataFrame(rows).sort_values('date').reset_index(drop=True)
df['days_since_start'] = (df['date'] - df['date'].min()).dt.days
out = os.path.join(os.path.dirname(__file__), 'session_stats.csv')
df.to_csv(out, index=False)

print(f'{len(df)} sessions | {df["date"].min().date()} -> {df["date"].max().date()}')
print(f'sessions with val PER: {df["val_per"].notna().sum()}')
print(f'total train trials: {df["n_train_trials"].sum()} | total val trials: {df["n_val_trials"].sum()}')
print('\ncorpora present:', sorted(df['dominant_corpus'].unique()))

v = df.dropna(subset=['val_per'])
print('\n--- Spearman correlations (val PER vs …) ---')
for col, label in [('days_since_start','calendar time'),
                   ('n_train_trials','train trials (confound)'),
                   ('val_phonemes','val sample size (noise)')]:
    r, p = spearmanr(v['val_per'], v[col])
    print(f'  PER vs {label:28s}: rho={r:+.3f}  p={p:.4f}')

# split early vs late half by time
mid = v['days_since_start'].median()
early, late = v[v.days_since_start <= mid], v[v.days_since_start > mid]
print(f'\nearly half mean PER: {early.val_per.mean():.2f}%  (n={len(early)})')
print(f'late  half mean PER: {late.val_per.mean():.2f}%  (n={len(late)})')
print(f'early half mean train trials: {early.n_train_trials.mean():.0f}')
print(f'late  half mean train trials: {late.n_train_trials.mean():.0f}')
print(f'\nwrote {out}')
