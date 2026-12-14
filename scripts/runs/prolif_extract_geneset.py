# Per-cell mean log1p-CP10K of a fixed proliferation gene set, DMSO cells only, from local expr_all shards.
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, numpy as np, pandas as pd, glob, json
GENES = ["MKI67","TOP2A","PCNA","MCM2","MCM3","MCM4","MCM5","MCM6","MCM7","CCNB1","CDK1","CCNB2","UBE2C","CENPF","TYMS","RRM2"]
g = pd.read_parquet('tahoe_data/gene_metadata.parquet')
tok = {s:int(t) for s,t in zip(g.gene_symbol,g.token_id) if s in GENES}
print("found", len(tok), sorted(set(GENES)-set(tok)))
want = np.array(sorted(tok.values())); inv = {v:k for k,v in tok.items()}
cl=pd.read_parquet('colab_upload/toxprobe_gf/data/cells.parquet',columns=['BARCODE_SUB_LIB_ID','drug']);keep=set(cl[cl.drug=='DMSO_TF'].BARCODE_SUB_LIB_ID);print(len(keep));out=[]
fs = sorted(glob.glob('tahoe_data/expr_all/*.parquet'))
for i,f in enumerate(fs):
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=['genes','expressions','drug','BARCODE_SUB_LIB_ID','plate'])
        m = pc.equal(t['drug'], 'DMSO_TF').to_numpy(zero_copy_only=False)
        if not m.any(): continue
        t = t.filter(m); bcs=pc.is_in(t['BARCODE_SUB_LIB_ID'],value_set=pa.array(list(keep))).to_numpy(zero_copy_only=False)
        if not bcs.any(): continue
        t = t.filter(bcs)
        gl = t['genes'].to_pylist(); el = t['expressions'].to_pylist()
        bc = t['BARCODE_SUB_LIB_ID'].to_pylist(); pl = t['plate'].to_pylist()
        for gg,ee,b,p in zip(gl,el,bc,pl):
            gg=np.asarray(gg); ee=np.asarray(ee,dtype=float)
            ok = ee>0                      # drops the -2.0 sentinel
            tot = ee[ok].sum()
            d = dict(zip(gg[ok].tolist(), ee[ok].tolist()))
            vals = [np.log1p(d.get(int(w),0.0)/tot*1e4) for w in want]
            out.append((b,p,tot,float(np.mean(vals)),*vals))
    if i%300==0: print(i,len(out),flush=True)
cols=['BARCODE_SUB_LIB_ID','plate','total','geneset_mean']+[inv[int(w)] for w in want]
pd.DataFrame(out,columns=cols).to_parquet('results_prolif/dmso_geneset_percell_v2.parquet')
print('done',len(out))
