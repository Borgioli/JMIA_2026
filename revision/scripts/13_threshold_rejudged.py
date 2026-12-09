"""Summarize corrected threshold-sweep judging; never regenerate responses."""
from pathlib import Path
import argparse, json
import pandas as pd

def summarize(inputs, outputs, outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    records=pd.read_csv(inputs,keep_default_na=False)
    parts=[]
    for name,g in records.groupby('configuration',sort=True):
        d=pd.read_csv(outputs/f'{name}_trial1.csv',keep_default_na=False)
        assert len(d)==len(g)
        assert d.user_input.tolist()==g.Question.tolist()
        assert d.reference.tolist()==g.Answer_Surgeon.map(lambda s:' '.join(s.split())).tolist()
        scores=pd.to_numeric(d.nv_accuracy,errors='coerce')
        assert scores.notna().all() and scores.isin([0,.25,.5,.75,1]).all()
        g=g.copy();g['nv_accuracy']=scores.to_numpy();parts.append(g)
    allrows=pd.concat(parts,ignore_index=True)
    duplicate=allrows.duplicated(['configuration','Question'],keep=False)
    mismatch=duplicate & allrows.Answer_Surgeon.str.contains('tumescent injection',regex=False)
    assert mismatch.sum()==111
    assert allrows.loc[mismatch,'Question'].nunique()==1
    assert allrows.loc[mismatch,'Question'].iloc[0].startswith('Which arteries supply the lateral hemi-circumference')
    allrows['excluded_Q127_mismatched_duplicate']=mismatch
    kept=allrows.loc[~mismatch].copy()
    assert len(kept)==18000 and kept.groupby('configuration').size().eq(60).all()
    assert kept.groupby('configuration').Question.nunique().eq(60).all()
    params=['b_super','b_top','s_very','s_precise','s_uncertain']
    cfg=kept.groupby(['configuration']+params,as_index=False).agg(n=('nv_accuracy','size'),nvidia_mean=('nv_accuracy','mean'))
    sensitivity=allrows.groupby('configuration',as_index=False).agg(n_all_records=('nv_accuracy','size'),mean_all_records=('nv_accuracy','mean'))
    cfg=cfg.merge(sensitivity,on='configuration',validate='one_to_one')
    cfg['Q127_exclusion_difference']=cfg.nvidia_mean-cfg.mean_all_records
    rows=[]
    for p in params:
        for value,g in cfg.groupby(p):
            rows.append({'threshold':p,'value':int(value),'n_configurations':len(g),'mean':float(g.nvidia_mean.mean()),'sd':float(g.nvidia_mean.std(ddof=1))})
    marginal=pd.DataFrame(rows)
    allrows.to_csv(outdir/'threshold_scores.csv',index=False)
    cfg.to_csv(outdir/'threshold_configurations.csv',index=False)
    marginal.to_csv(outdir/'threshold_marginal_summary.csv',index=False)
    metadata={'configurations':len(cfg),'original_records_scored':len(allrows),'primary_questions_per_configuration':60,'primary_records':len(kept),'excluded_Q127_mismatched_duplicate_records':int(mismatch.sum()),'Q127_exclusion_max_absolute_change':float(cfg.Q127_exclusion_difference.abs().max()),'missing_context_records_retained':int(kept.context_missing.astype(str).str.lower().eq('true').sum()),'trials':1,'judge':'gemma3:27b-it-fp16','metric':'RAGAS 0.2.15 AnswerAccuracy','response_generation_repeated':False,'figure_8':'Mean and sample SD of configuration means at each threshold value; joint grid and question samples vary, so marginal summaries do not isolate causal threshold effects.'}
    (outdir/'threshold_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--outputs',type=Path,required=True);ap.add_argument('--outdir',type=Path,required=True);a=ap.parse_args()
    summarize(a.inputs,a.outputs,a.outdir)
