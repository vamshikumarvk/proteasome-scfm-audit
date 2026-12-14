# t1_02_fetch_walchli_20261213.py -- RUN_ID t1r01. Output: t1r01_walchli_brain_capillary_EC.h5ad
# Wälchli 2024 brain capillary EC fetch (Colab cell). Pre-registered primary brain group (accepted 2026-12-13).
# Source: https://cells.ucsc.edu/brain-vasc/facs/adult-control/  (GEO GSE256493). Gene SYMBOLS, integer counts, genes x cells.
# Selects EC_clusters == 'Capillary', <=PER_DONOR cells per donor (same cap as Census groups), streams the 494 MB mtx in chunks
# so the full matrix is never loaded. No scoring here.
# Needs: !pip -q install anndata scipy pandas   (Colab has them)
import os, gzip, io, json, urllib.request
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad

BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"
OUT = os.path.join(BASE, "tier1_atlas_v2"); os.makedirs(OUT, exist_ok=True)
SRC = "https://cells.ucsc.edu/brain-vasc/facs/adult-control/"
PER_DONOR, SEED = 100, 0
TMP = "/content/walchli"; os.makedirs(TMP, exist_ok=True)

def get(fn):
    p = os.path.join(TMP, fn)
    if not os.path.exists(p):
        urllib.request.urlretrieve(SRC + fn, p)
    return p

meta = pd.read_csv(get("meta.tsv"), sep="\t")
print(meta.columns.tolist(), len(meta))
barcodes = pd.read_csv(get("counts_barcodes.tsv.gz"), header=None)[0].astype(str).values
genes = pd.read_csv(get("counts_features.tsv.gz"), header=None, sep="\t")
genes = genes.iloc[:, -1].astype(str).values if genes.shape[1] > 1 else genes[0].astype(str).values
print("matrix expected:", len(genes), "genes x", len(barcodes), "cells")

meta["Cell"] = meta["Cell"].astype(str)
cap = meta[meta.EC_clusters == "Capillary"]
print("capillary cells per donor:", cap.Patient.value_counts().to_dict())
sel = cap.groupby("Patient", group_keys=False).apply(lambda g: g.sample(min(len(g), PER_DONOR), random_state=SEED))
pos = pd.Series(np.arange(len(barcodes)), index=barcodes)
sel = sel[sel.Cell.isin(pos.index)]
cols = np.sort(pos[sel.Cell].values)
colmap = {c: i for i, c in enumerate(cols)}
print("selected", len(cols), "cells from", sel.Patient.nunique(), "donors")

# stream the MatrixMarket file (1-based "gene cell value" lines after header/size line)
colset = np.zeros(len(barcodes) + 1, dtype=bool); colset[cols + 1] = True
remap = np.full(len(barcodes) + 1, -1, dtype=np.int64); remap[cols + 1] = np.arange(len(cols))
rows, cs, vals = [], [], []
with gzip.open(get("counts_matrix.mtx.gz"), "rt") as f:
    line = f.readline()
    while line.startswith("%"): line = f.readline()          # skip header; `line` is now the size line
    for chunk in pd.read_csv(f, sep=" ", header=None, chunksize=5_000_000, dtype={0: np.int32, 1: np.int32}):
        m = colset[chunk[1].values]
        if m.any():
            sub = chunk[m]
            rows.append(sub[0].values - 1); cs.append(remap[sub[1].values]); vals.append(sub[2].values)
X = sp.csr_matrix((np.concatenate(vals), (np.concatenate(cs), np.concatenate(rows))), shape=(len(cols), len(genes)), dtype=np.float32)
obs = sel.set_index("Cell").loc[barcodes[cols]]
a = ad.AnnData(X=X, obs=obs.reset_index(), var=pd.DataFrame(index=genes))
a.obs["group"] = "brain_capillary_EC_walchli"; a.obs["suspension_type"] = "cell"
a.var_names_make_unique()
a.write_h5ad(os.path.join(OUT, "t1r01_walchli_brain_capillary_EC.h5ad"))
print("wrote", a.shape, "donors:", a.obs.Patient.nunique(), "| sum check (first 3 cells, total counts):", np.asarray(X[:3].sum(1)).ravel())
