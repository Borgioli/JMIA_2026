"""Paired question bootstrap of unchanged grades; no rescoring or new model calls."""
from pathlib import Path
import csv, collections, json, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ratings=HERE.parent/'data/ratings_long.csv'
OUT=HERE.parent/'reproduced'
OUT.mkdir(parents=True,exist_ok=True)
raw=collections.defaultdict(lambda:collections.defaultdict(list))
for row in csv.DictReader(ratings.open()):
    if row['system'] in ('RASRAG+Mistral-7B','Reference'):
        raw[row['question_id']][row['system']].append(float(row['total']))
assert len(raw)==305 and all(len(v)==3 for systems in raw.values() for v in systems.values())
rows=[]
for label,excluded in [('Original 305 questions',[]),('Exclude documented Q127 pairing error',['Q127']),('Exclude three source-identified question-reference mismatches',['Q074','Q103','Q127'])]:
    ids=sorted(set(raw)-set(excluded))
    a=np.array([np.mean(raw[q]['RASRAG+Mistral-7B']) for q in ids])
    b=np.array([np.mean(raw[q]['Reference']) for q in ids])
    d=a-b
    rng=np.random.default_rng(2026)
    bs=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
    low,high=np.quantile(bs,[.025,.975])
    rows.append(dict(analysis=label,n_questions=len(d),excluded_ids=';'.join(excluded),mean_RASRAG=float(a.mean()),mean_Reference=float(b.mean()),paired_difference=float(d.mean()),ci95_low=float(low),ci95_high=float(high),bootstrap_replicates=10000,seed=2026))
with (OUT/'reference_mismatch_sensitivity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'sensitivity_metadata.json').write_text(json.dumps({'input_sha256':hashlib.sha256(ratings.read_bytes()).hexdigest(),'numpy_version':np.__version__,'resampling_unit':'question; all three grader scores retained together; paired systems','scope':'question bootstrap only, not procedure-cluster bootstrap','grades_changed':False,'rescoring_performed':False,'results':rows},indent=2)+'\n')
for row in rows:print(row['analysis'],row['paired_difference'],row['ci95_low'],row['ci95_high'])
