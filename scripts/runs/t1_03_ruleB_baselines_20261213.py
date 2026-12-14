# t1_03_ruleB_baselines_20261213.py -- RUN_ID t1r01, step ruleB. Colab cell. NO Geneformer here.
# Pre-registered in notes/tier1-pi-vulnerability-feasibility-2026-12-12.md. Inputs: t1r01_census_<group>.h5ad + t1r01_walchli_brain_capillary_EC.h5ad
# Does: (1) symbol->Ensembl mapping report, (2) Rule B scores (fixed gene lists, signs fixed below), (3) detected-gene-count baseline,
# (4) dissociation-stress score, (5) dataset-level aggregation, ordinal-key stats + label-permutation null, (6) assay/dataset-spread checks.
# Outputs (never overwritten, run-id prefixed): t1r01_ruleB_*.csv / .json in the same folder.
import os, sys, json, itertools
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from scipy.stats import spearmanr, kendalltau

BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"  # fixed path: sys.argv under Colab is "-f", do not read it
D = os.path.join(BASE, "tier1_atlas_v2"); RUN = "t1r01"

CENSUS_GROUPS = ["lung_capillary_EC", "brain_EC_mixed_vessel", "PBMC_T", "PBMC_B", "PBMC_mono", "plasma_cell", "fibroblast", "hepatocyte"]
# SIGNS FIXED A PRIORI: higher proteasome/UPR load = MORE vulnerable; higher constitutive-vs-immuno ratio = MORE vulnerable;
# higher detected-gene count = MORE vulnerable (biosynthetic-load proxy).
LOAD = [f"PSMA{i}" for i in range(1, 8)] + [f"PSMB{i}" for i in range(1, 8)] + [f"PSMC{i}" for i in range(1, 7)] + \
       [f"PSMD{i}" for i in range(1, 15)] + ["XBP1", "ATF6", "HSPA5", "SQSTM1"]
CONST, IMMUNO = ["PSMB5", "PSMB6", "PSMB7"], ["PSMB8", "PSMB9", "PSMB10"]
STRESS = ["FOS", "FOSB", "JUN", "JUNB", "JUND", "EGR1", "ATF3", "IER2", "HSPA1A", "HSPA1B", "DNAJB1", "HSPB1", "HSPH1"]
KEY = {"brain": 3, "lung": 2, "PBMC": 1}   # ordinal key (bortezomib): HBMEC > HPMEC > PBMC

# ---- load
A = {g: ad.read_h5ad(os.path.join(D, f"{RUN}_census_{g}.h5ad")) for g in CENSUS_GROUPS}
W = ad.read_h5ad(os.path.join(D, f"{RUN}_walchli_brain_capillary_EC.h5ad"))
ref = A["lung_capillary_EC"].var
ens_col = ref["feature_id"].astype(str).values if "feature_id" in ref.columns else ref.index.astype(str).values
name_col = ref["feature_name"].astype(str).values
sym = pd.DataFrame({"ens": ens_col, "sym": name_col})
uniq = sym.groupby("sym").ens.nunique(); uniq = uniq[uniq == 1].index
sym2ens = sym[sym.sym.isin(uniq)].drop_duplicates("sym").set_index("sym").ens

# ---- mapping report
w_syms = pd.Index(W.var_names.astype(str))
mapped = w_syms.isin(sym2ens.index)
tot = np.asarray(W.X.sum(0)).ravel()
rep = {"walchli_genes": int(len(w_syms)), "walchli_genes_mapped_to_ensembl": int(mapped.sum()), "fraction_genes_mapped": float(mapped.mean()),
       "fraction_counts_mapped": float(tot[mapped].sum() / tot.sum()), "census_genes": int(len(ens_col))}
for nm, gl in [("LOAD", LOAD), ("CONST", CONST), ("IMMUNO", IMMUNO), ("STRESS", STRESS)]:
    rep[f"{nm}_in_walchli"] = int(sum(g in set(w_syms) for g in gl)); rep[f"{nm}_in_census"] = int(sum(g in sym2ens.index for g in gl)); rep[f"{nm}_n"] = len(gl)
# common gene space = Ensembl IDs present in both
wcols_ens = np.array([sym2ens.get(s, None) for s in w_syms], dtype=object)
common = pd.Index(sorted(set(ens_col) & set(x for x in wcols_ens if x is not None)))
rep["common_genes"] = int(len(common)); print(json.dumps(rep, indent=1))

def common_matrix(adata, ens_ids):
    pos = pd.Series(np.arange(len(ens_ids)), index=ens_ids)
    pos = pos[~pos.index.duplicated()]
    keep = [(i, c) for c, i in pos.items() if c in common]
    src = np.array([i for i, _ in keep]); dst = common.get_indexer([c for _, c in keep])
    X = sp.csr_matrix(adata.X)[:, src]
    out = sp.csr_matrix((X.data, X.indices, X.indptr), shape=X.shape)
    order = np.argsort(dst); return out[:, order]   # columns now in `common` order

mats, obs_all = {}, []
def add(group, adata, ens_ids, dataset, donor, assay):
    X = common_matrix(adata, ens_ids)
    lib = np.asarray(X.sum(1)).ravel(); det = np.asarray((X > 0).sum(1)).ravel()
    o = pd.DataFrame({"group": group, "dataset": dataset, "donor": donor, "assay": assay, "lib": lib, "detected": det})
    mats[group] = X; obs_all.append(o)
for g in CENSUS_GROUPS:
    a = A[g]; e = a.var["feature_id"].astype(str).values if "feature_id" in a.var.columns else a.var.index.astype(str).values
    add(g, a, e, a.obs["dataset_id"].astype(str).values, a.obs["donor_id"].astype(str).values, a.obs["assay"].astype(str).values)
add("brain_capillary_EC_walchli", W, np.array([x if x is not None else f"NA_{i}" for i, x in enumerate(wcols_ens)]),
    np.array(["walchli2024"] * W.n_obs), W.obs["Patient"].astype(str).values, np.array(["10x_mixed_unlabeled"] * W.n_obs))
obs = pd.concat(obs_all, ignore_index=True)

# ---- log-CP10k for the needed genes, then z over the pooled cells
def sym_idx(gl): return [common.get_loc(sym2ens[s]) for s in gl if s in sym2ens.index and sym2ens[s] in common]
need = {"LOAD": sym_idx(LOAD), "CONST": sym_idx(CONST), "IMMUNO": sym_idx(IMMUNO), "STRESS": sym_idx(STRESS)}
def logcp(X, idx):
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    return np.log1p(np.asarray(X[:, idx].todense()) / lib[:, None] * 1e4)
Z = {}
for k, idx in need.items():
    M = np.vstack([logcp(mats[g], idx) for g in mats])
    Zk = (M - M.mean(0)) / (M.std(0) + 1e-8); Z[k] = Zk
obs["B_load"] = Z["LOAD"].mean(1)
obs["B_ratio"] = Z["CONST"].mean(1) - Z["IMMUNO"].mean(1)
obs["stress"] = Z["STRESS"].mean(1)
obs["genecount"] = (obs.detected - obs.detected.mean()) / obs.detected.std()
SC = ["B_load", "B_ratio", "genecount", "stress"]

# ---- aggregate: donor within dataset -> dataset -> group (equal weight per dataset)
dd = obs.groupby(["group", "dataset", "donor"])[SC].mean().reset_index()
ds = dd.groupby(["group", "dataset"])[SC].mean().reset_index()
G = ds.groupby("group")[SC].mean(); G["n_datasets"] = ds.groupby("group").size(); G["n_donors"] = dd.groupby("group").size()
G["sd_across_datasets_B_load"] = ds.groupby("group")["B_load"].std()
print(G.round(3).to_string())

# ---- ordinal-key statistics (primary: walchli brain; sensitivity: census mixed-vessel brain)
def three(brain_name):
    pb = G.loc[["PBMC_T", "PBMC_B", "PBMC_mono"], SC].mean()
    return {"brain": G.loc[brain_name, SC], "lung": G.loc["lung_capillary_EC", SC], "PBMC": pb}
res = {}
for variant, bn in [("primary_walchli", "brain_capillary_EC_walchli"), ("sensitivity_census_mixed", "brain_EC_mixed_vessel")]:
    t = three(bn); names = list(KEY); key = [KEY[n] for n in names]
    for s in ["B_load", "B_ratio", "genecount"]:
        v = [t[n][s] for n in names]
        rho = spearmanr(key, v)[0]; tau = kendalltau(key, v)[0]
        perm = [spearmanr(p, v)[0] for p in itertools.permutations(key)]
        p1 = float(np.mean(np.array(perm) >= rho - 1e-12))
        res[f"{variant}|{s}"] = {"values": dict(zip(names, map(float, v))), "spearman": float(rho), "kendall": float(tau), "perm_p_one_sided": p1, "n_types": 3, "min_possible_p": 1/6}
print(json.dumps(res, indent=1))

# ---- confound checks: assay/dataset spread and stress
chk = {"stress_by_group": G["stress"].round(3).to_dict(),
       "corr_stress_vs_B_load_across_groups": float(spearmanr(G["stress"], G["B_load"])[0]),
       "cell_level_spearman_stress_vs_B_load": float(spearmanr(obs.stress, obs.B_load)[0])}
assay = obs[obs.group.isin(["lung_capillary_EC", "PBMC_T", "PBMC_B", "PBMC_mono", "brain_EC_mixed_vessel"])].groupby(["group", "assay"])["B_load"].agg(["mean", "size"])
chk["assay_means_B_load"] = {f"{a}|{b}": [round(float(r['mean']), 3), int(r['size'])] for (a, b), r in assay.iterrows() if r["size"] >= 50}
json.dump({"mapping": rep, "stats": res, "checks": chk}, open(os.path.join(D, f"{RUN}_ruleB_results.json"), "w"), indent=1)
G.to_csv(os.path.join(D, f"{RUN}_ruleB_group_scores.csv")); ds.to_csv(os.path.join(D, f"{RUN}_ruleB_dataset_scores.csv"))
obs.to_csv(os.path.join(D, f"{RUN}_ruleB_cell_scores.csv.gz"), index=False)
print("wrote", RUN, "ruleB outputs"); print(json.dumps(chk, indent=1))
