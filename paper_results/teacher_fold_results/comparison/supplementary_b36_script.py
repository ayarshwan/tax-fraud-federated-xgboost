import json, csv, statistics as st, pandas as pd
R=json.load(open('phase_b36_work/agg/b36_summary.json'))
rows=pd.DataFrame(R['fold_seed_results']).set_index('fold_seed')
orig=rows.loc[20260819]
out={}
for m in ['auprc','auroc','brier','capture_1pct','capture_5pct','worst_state_auprc','mean_state_auprc']:
    mu=rows[m].mean(); sd=rows[m].std(ddof=1)
    others=rows.drop(index=20260819)[m]
    out[m]={'orig':orig[m],'mean':mu,'sd':sd,'z_orig':(orig[m]-mu)/sd,'mean_other4':others.mean(),'orig_minus_mean_other4':orig[m]-others.mean()}
sr=pd.read_csv('phase_b35_outputs/seed_results.csv')
d=sr[sr.model=='G_XGB_DIRECT']; c=sr[sr.model=='G_XGB_CF_FSD']
out['direct_b35_max']={m:float(d[m].max()) for m in ['auprc','capture_1pct','capture_5pct','worst_state_auprc']}
out['direct_b35_mean']={m:float(d[m].mean()) for m in ['auprc','capture_1pct','capture_5pct','worst_state_auprc']}
out['cf_fold_min']={m:float(rows[m].min()) for m in ['auprc','capture_1pct','capture_5pct','worst_state_auprc']}
out['cf_all_fold_auprc_above_direct_b35_max']=bool(rows.auprc.min()>d.auprc.max())
out['cf_all_fold_worst_above_direct_b35_max']=bool(rows.worst_state_auprc.min()>d.worst_state_auprc.max())
out['cf_fold_mean_minus_direct_b35_mean']={m:float(rows[m].mean()-d[m].mean()) for m in ['auprc','capture_1pct','capture_5pct','worst_state_auprc']}
out['cf_b35_training_range']={m:[float(c[m].min()),float(c[m].max())] for m in ['auprc','capture_5pct','worst_state_auprc']}
# pooled over 10 cells (5 fold seeds + 4 other training seeds)
allc=list(rows.auprc)+list(c[c.seed!=20260819].auprc)
out['pooled_cells_auprc']={'n':len(allc),'mean':st.mean(allc),'sd':st.stdev(allc),'min':min(allc),'max':max(allc)}
out['direct_pairs_cf_gt_direct_auprc_all_cells']=bool(min(allc)>d.auprc.max())
# per-state fold sd
out['state_sd']={s:float(rows['auprc_'+s].std(ddof=1)) for s in ['CA','FL','IL','NY','TX']}
out['state_cf_minus_direct_seed19']={s:float((rows['auprc_'+s]-d[d.seed==20260819]['auprc_'+s].iloc[0]).min()) for s in ['CA','FL','IL','NY','TX']}
json.dump(out,open('phase_b36_work/agg/supplementary_b36.json','w'),indent=2)
print(json.dumps(out,indent=1))
