import sys, numpy as np, pandas as pd, tempfile
from pathlib import Path
sys.path.insert(0,'colab_upload/toxprobe_gf/code'); sys.path.insert(0,'sevstrict')
import gf_analysis as G, gf_sevstrict_20261213_r01 as S
from recipe import causal_rung
names=['A549','NCI-H460','A-427','HOP62','COLO 205','HCT15','HT-29','LS 180','AsPC-1','PANC-1','MIA PaCa-2','CFPAC-1']
Z={'Bortezomib':2.0,'Ixazomib citrate':2.0,'Pimitespib':1.5,'Binimetinib':0.8,'Trametinib':1.2,'Ixazomib':0.0,'DMSO_TF':0.0}
MECH={'Bortezomib':0,'Ixazomib citrate':0,'Pimitespib':1,'Binimetinib':2,'Trametinib':2,'Ixazomib':0,'DMSO_TF':3}
DOSE={'plate1':.05,'plate2':.5,'plate3':5.,'plate10':.05,'plate11':.5,'plate12':5.}
LAY={'plate1':['Bortezomib','Pimitespib','Binimetinib','Trametinib','Ixazomib'],'plate2':['Bortezomib','Pimitespib','Binimetinib','Trametinib','Ixazomib'],'plate3':['Bortezomib','Pimitespib','Binimetinib','Trametinib','Ixazomib'],
     'plate10':['Ixazomib citrate','Binimetinib','Trametinib'],'plate11':['Ixazomib citrate','Binimetinib','Trametinib'],'plate12':['Ixazomib citrate','Binimetinib','Trametinib']}
def build(strength, seed=0, d=30):
    r=np.random.default_rng(seed); rows=[]; E=[]
    mv=r.normal(size=(4,d)); sv=r.normal(size=d)
    for li,nm in enumerate(names):
        off=r.normal(size=d)*2; slope=1+0.5*(li%3)
        for pl,drs in LAY.items():
            poff=r.normal(size=d)*.5
            for dr in drs+['DMSO_TF']:
                n=40
                z=np.where(dr=='DMSO_TF',0,Z[dr]*DOSE_SC(pl))+r.normal(size=n)*.6
                lg=7-0.15*slope*z+r.normal(size=n)*.15; lt=lg+1.5+r.normal(size=n)*.05
                e=off+poff+(0 if dr=='DMSO_TF' else strength)*mv[MECH[dr]]+np.outer(z,sv)*.5+r.normal(size=(n,d))
                E.append(e)
                for i in range(n):
                    rows.append(dict(plate=pl,drug=dr,cell_line=f'CVCL_{li}',cell_name=nm,dose_uM=0. if dr=='DMSO_TF' else DOSE[pl],gene_count=int(np.exp(lg[i])),tscp_count=int(np.exp(lt[i])),mech='x'))
    return pd.DataFrame(rows), np.vstack(E).astype(np.float32)
def DOSE_SC(pl): return {1:.5,2:1,3:1.5}[int(pl[5:])%10 if int(pl[5:])<10 else int(pl[5:])-9]
def go(strength):
    cells,E=build(strength); D=G.Design(cells)
    act=D.cond.loc[D.drug_conds].reset_index().rename(columns={'index':'cond'}); act['active']=True; act['auc']=.9
    units=G.unit_table(D,act)
    r=np.random.default_rng(1)
    feats={'pca50':G.centred(D,E[:,:10].copy()),'gf_trained@17':G.centred(D,E),'gf_random@17':G.centred(D,r.normal(size=E.shape).astype(np.float32))}
    out=Path(tempfile.mkdtemp())/'o'
    return S.run(cells,D,units,feats,out,60,G.centred,causal_rung)
if __name__=='__main__':
    for st in (0.0,1.5):
        print('\n########## mechanism strength',st); go(st)
