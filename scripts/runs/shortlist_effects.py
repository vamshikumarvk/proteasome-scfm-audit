"""Whole-transcriptome per-gene effects for Bortezomib, Ixazomib, Ixazomib citrate vs vehicle (read-only on Tahoe)."""
import json, os, pathlib, sys, time
import numpy as np

AI_BIO = pathlib.Path(os.environ.get("AI_BIO_DIR", "."))  # set AI_BIO_DIR to your working folder
ROOT = AI_BIO / "toxprobe_pkg"
DATA = AI_BIO / "tahoe_data"
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
os.chdir(ROOT); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pyarrow.parquet as pq, fetch_tahoe
import toxprobe.data.real_adapters as ra
from toxprobe.data.tahoe_real import DRUG_ALIASES, TahoeSelection, TahoeSparseAdapter, resolve_drug_names
from toxprobe.data.label_feasibility import severity_label
obs_p = DATA/"obs_subset_3mech.parquet"
samples = sorted(set(pq.read_table(obs_p, columns=["sample"]).column("sample").to_pylist()))
plan = json.loads((DATA/"plan.json").read_text()); pos = json.loads((DATA/"positives_plan.json").read_text())
by_sample = {str(r.get("sample")): r for r in plan["sample_rows"]}
meta = {str(r["sample"]): (r["drug"], r["plate"]) for r in (pos["positives"]+pos["vehicle"])}
known = {**fetch_tahoe.PAIR_SAMPLES, **fetch_tahoe.REPLICATION_SAMPLES}
ra.TAHOE_SAMPLES.clear()
for s in samples:
    r = by_sample.get(s, {})
    if s in known: d,p,dose = known[s]
    elif s in meta: d,p = meta[s]; dose=float("nan")
    else: d,p,dose = str(r.get("drug",s)), str(r.get("plate","unknown")), float("nan")
    ra.TAHOE_SAMPLES[s] = {"drug": d, "plate": str(r.get("plate",p)), "dose_uM": dose, "n_cells": None}
KEEP = {"Bortezomib","Ixazomib","Ixazomib citrate","DMSO_TF","DMSO"}
import pandas as _pd
_o=_pd.read_parquet(obs_p,columns=["sample","drug"]).drop_duplicates("sample")
_d=dict(zip(_o["sample"].astype(str),_o["drug"].astype(str)))
for s_ in samples: ra.TAHOE_SAMPLES[s_]["drug"]=_d[s_]
sub = [s for s in samples if _d[s] in KEEP]
print("samples kept", len(sub), "of", len(samples))
from collections import Counter
print(Counter(ra.TAHOE_SAMPLES[s]["drug"] for s in sub))
mm = DATA/"mm_shortlist"
sel = TahoeSelection(samples=sub, max_cells_per_group=int(os.environ.get("CAP","20")), seed=0, keep_raw_counts=False, memmap_dir=str(mm))
t0=time.time()
b = TahoeSparseAdapter(str(DATA/"expr_all"), str(obs_p), str(DATA/"gene_metadata.parquet"), selection=sel).load()
print("loaded", len(b), "cells", round((time.time()-t0)/60,1), "min; expr", b.expr.shape, b.expr.dtype)
print(Counter(b.drug.astype(str)))
X = b.expr
print("expr sample stats: max", float(np.max(X[:200])), "mean", float(np.mean(X[:200])))
ctrl = tuple(resolve_drug_names(str(obs_p), ["DMSO"], aliases=DRUG_ALIASES)["resolved"].get("DMSO", []))
print("vehicle:", ctrl)
sev = np.asarray(severity_label(b), dtype=np.float64)
strata = np.char.add(np.char.add(b.cell_type.astype(str),"|"), b.plate.astype(str))
drugs = b.drug.astype(str); is_c = np.isin(drugs, ctrl)
genes = np.array(b.gene_names)
G = len(genes)
# detection: fraction of cells with expr>0 among treated+vehicle in the relevant plates
out = {}
CAL = 0.25
for d in ["Bortezomib","Ixazomib citrate","Ixazomib"]:
    unm, mat, nst, per = [], [], [], []
    for s in np.unique(strata):
        m = strata==s; di = np.where(m & (drugs==d))[0]; ci = np.where(m & is_c)[0]
        if len(di)<3 or len(ci)<3: continue
        a = X[di].astype(np.float32); c = X[ci].astype(np.float32)
        unm.append(a.mean(0)-c.mean(0))
        # severity-matched: for each drug cell nearest vehicle cell within caliper (with replacement)
        sd, sc = sev[di], sev[ci]
        j = np.abs(sd[:,None]-sc[None,:]).argmin(1); ok = np.abs(sd-sc[j])<=CAL
        if ok.sum()>=3:
            mat.append(a[ok].mean(0)-c[j[ok]].mean(0)); nst.append(ok.sum())
        per.append(len(di))
    U = np.stack(unm); M = np.stack(mat)
    out[d] = dict(unm=U.mean(0), unm_sd=U.std(0), unm_neg=(U<0).mean(0), mat=M.mean(0), mat_neg=(M<0).mean(0), n_strata=len(unm), n_strata_m=len(mat), cells=int(sum(per)))
    print(d, "strata", len(unm), "matched strata", len(mat), "cells", sum(per))
det = (X>0).mean(0)  # detection over loaded cells
np.savez_compressed(DATA/"shortlist_effects.npz", genes=genes, det=det, **{f"{k}__{kk}": vv for k,v in out.items() for kk,vv in v.items()})
print("saved")
