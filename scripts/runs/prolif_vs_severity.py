import pandas as pd, numpy as np, os
from scipy.stats import spearmanr
rng=np.random.default_rng(0)
act=pd.read_csv('colab_upload/toxprobe_gf/results_local/activity_and_escapers.csv')
o=pd.read_parquet('tahoe_data/obs_subset_3mech.parquet',columns=['plate','drug','cell_line','cell_name','S_score','G2M_score','phase','pass_filter','BARCODE_SUB_LIB_ID'])
o['drug']=o.drug.astype(str);o['phase']=o.phase.astype(str);o['cell_line']=o.cell_line.astype(str);o['cell_name']=o.cell_name.astype(str);o['pass_filter']=o.pass_filter.astype(str).eq('full');d=o[(o.drug=='DMSO_TF')]
print('DMSO cells',len(d),'pass_filter',d.pass_filter.mean())
d=d[d.pass_filter].copy()
d['cyc']=d.S_score+d.G2M_score; d['notg1']=(d.phase!='G1').astype(float)
P=d.groupby('cell_line').agg(S_G2M=('cyc','mean'),frac_cycling=('notg1','mean'),n_dmso=('cyc','size'),name=('cell_name','first'))
gp='results_prolif/dmso_geneset_percell_v2.parquet'
if os.path.exists(gp):
    gs=pd.read_parquet(gp).merge(d[['BARCODE_SUB_LIB_ID','cell_line']].drop_duplicates('BARCODE_SUB_LIB_ID'),on='BARCODE_SUB_LIB_ID')
    P['geneset']=gs.groupby('cell_line').geneset_mean.mean(); P['n_gs']=gs.groupby('cell_line').size()
    print('geneset cells',len(gs))
P.to_csv('results_prolif/line_proliferation_proxies.csv')
proxies=[c for c in ['S_G2M','frac_cycling','geneset'] if c in P]
def boot(x,y,B=2000):
    n=len(x); r=[]
    for _ in range(B):
        i=rng.integers(0,n,n)
        if len(set(x[i]))<3 or len(set(y[i]))<3: continue
        r.append(spearmanr(x[i],y[i]).statistic)
    return np.percentile(r,[2.5,97.5])
rows=[]
for drug in ['Bortezomib','Ixazomib citrate','Ixazomib','Pimitespib']:
    for dose in [0.05,0.5,5.0]:
        a=act[(act.drug==drug)&(act.dose_uM==dose)].set_index('cell_line')
        for sev in ['stat','stat_over_floor']:
            a=a.assign(stat_over_floor=a.stat/a.floor)
            for px in proxies:
                m=a[[sev]].join(P[[px]]).dropna()
                r=spearmanr(m[px],m[sev]); lo,hi=boot(m[px].values,m[sev].values)
                rows.append(dict(drug=drug,dose=dose,severity=sev,proxy=px,n_lines=len(m),rho=r.statistic,p=r.pvalue,ci_lo=lo,ci_hi=hi))
R=pd.DataFrame(rows); R.to_csv('results_prolif/spearman_by_dose.csv',index=False)
# pooled across doses: line-mean severity over 3 doses (also dose-demeaned pooled)
rows=[]
for drug in ['Bortezomib','Ixazomib citrate','Ixazomib','Pimitespib']:
    a=act[act.drug==drug].copy()
    a['sdm']=a.stat-a.groupby('dose_uM').stat.transform('mean')
    lm=a.groupby('cell_line').sdm.mean()
    for px in proxies:
        m=pd.concat([lm,P[px]],axis=1).dropna(); r=spearmanr(m[px],m.sdm); lo,hi=boot(m[px].values,m.sdm.values)
        rows.append(dict(drug=drug,proxy=px,n_lines=len(m),rho=r.statistic,p=r.pvalue,ci_lo=lo,ci_hi=hi))
pd.DataFrame(rows).to_csv('results_prolif/spearman_dose_pooled.csv',index=False)
# nuisance check: severity vs number of cells analysed
rows=[]
for drug in ['Bortezomib','Ixazomib citrate','Ixazomib']:
    for dose in [0.05,0.5,5.0]:
        a=act[(act.drug==drug)&(act.dose_uM==dose)]
        rows.append(dict(drug=drug,dose=dose,rho_stat_vs_n=spearmanr(a.n,a.stat).statistic,min_n=a.n.min(),rho_stat_vs_floor=spearmanr(a.floor,a.stat,nan_policy='omit').statistic))
pd.DataFrame(rows).to_csv('results_prolif/nuisance_n_floor.csv',index=False)
# proxy agreement
print(P[proxies].corr(method='spearman'))
pd.set_option('display.width',200)
print(R[R.severity=='stat'].round(3).to_string()); print(pd.read_csv('results_prolif/spearman_dose_pooled.csv').round(3).to_string()); print(pd.read_csv('results_prolif/nuisance_n_floor.csv').round(3).to_string())
