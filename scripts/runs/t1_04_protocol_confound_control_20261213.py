# t1_04_protocol_confound_control_20261213.py -- RUN_ID t1r01, step protocolcontrol. CPU only; reads t1r01_ruleB_cell_scores.csv.gz.
# A reusable control for cross-cell-type scFM claims: for every cell type measured under several assays, compare the WITHIN-type assay shift
# of a score to the BETWEEN-type gap being claimed. Cluster bootstrap over (dataset, donor) units; no cell-level inference.
# Pass rule (fixed here, before reading the output): a claimed between-type gap is interpretable only if P(within-type shift >= gap) < 0.05
# for every type involved, where shift = max pairwise |difference of assay means| among assays with >= MINC cells, and
# gap = |difference of the two group means|. Walchli brain has one unlabeled assay: shift NOT TESTABLE, reported as such (and fails by default).
import os, sys, json, itertools
import numpy as np, pandas as pd

BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"  # fixed: Colab passes -f as argv[1], never read it
D = os.path.join(BASE, "tier1_atlas_v2"); RUN = "t1r01"; MINC, NB, SEED = 50, 500, 0
obs = pd.read_csv(os.path.join(D, f"{RUN}_ruleB_cell_scores.csv.gz"))
SCORES = ["B_load", "B_ratio", "genecount", "stress"]
KEYGROUPS = {"brain(walchli)": ["brain_capillary_EC_walchli"], "brain(census mixed)": ["brain_EC_mixed_vessel"],
             "lung": ["lung_capillary_EC"], "PBMC": ["PBMC_T", "PBMC_B", "PBMC_mono"]}
obs["unit"] = obs.dataset.astype(str) + "|" + obs.donor.astype(str)

def assay_shift(df):
    m = df.groupby("assay").score.agg(["mean", "size"]); m = m[m["size"] >= MINC]
    if len(m) < 2: return np.nan
    v = m["mean"].values; return float(max(abs(a - b) for a, b in itertools.combinations(v, 2)))

def type_df(groups, s):
    d = obs[obs.group.isin(groups)][["unit", "assay", s]].rename(columns={s: "score"}); return d

rng = np.random.default_rng(SEED); out = {}
for s in SCORES:
    T = {k: type_df(g, s) for k, g in KEYGROUPS.items()}
    pt_mean = {k: float(d.score.mean()) for k, d in T.items()}
    pt_shift = {k: assay_shift(d) for k, d in T.items()}
    # cluster bootstrap over units within each type
    boots = {k: [] for k in T}; bmean = {k: [] for k in T}
    for k, d in T.items():
        units = d.unit.unique(); idx = {u: g.index.values for u, g in d.groupby("unit")}
        for _ in range(NB):
            pick = rng.choice(units, len(units)); rows = np.concatenate([idx[u] for u in pick]); b = d.loc[rows]
            boots[k].append(assay_shift(b)); bmean[k].append(b.score.mean())
    rows = []
    for a, b in itertools.combinations(T, 2):
        if a.startswith("brain") and b.startswith("brain"): continue
        gap = abs(pt_mean[a] - pt_mean[b]); gapb = np.abs(np.array(bmean[a]) - np.array(bmean[b]))
        r = {"pair": f"{a} vs {b}", "gap": round(gap, 3)}
        for k in (a, b):
            sh = np.array(boots[k], dtype=float)
            if np.isnan(pt_shift[k]): r[f"shift[{k}]"] = "not testable (1 assay)"; r[f"P(shift>=gap)[{k}]"] = "fail by default"
            else: r[f"shift[{k}]"] = round(pt_shift[k], 3); r[f"P(shift>=gap)[{k}]"] = round(float(np.nanmean(sh >= gapb)), 3)
        rows.append(r)
    out[s] = {"group_means": {k: round(v, 3) for k, v in pt_mean.items()}, "within_type_assay_shift": {k: (None if np.isnan(v) else round(v, 3)) for k, v in pt_shift.items()}, "pairs": rows}
    print(f"\n== {s} ==\nmeans {out[s]['group_means']}\nwithin-type assay shift {out[s]['within_type_assay_shift']}")
    print(pd.DataFrame(rows).to_string(index=False))

# extra: variance explained by assay within type, per type (eta^2), on cells
eta = {}
for k, g in KEYGROUPS.items():
    d = obs[obs.group.isin(g)]; e = {}
    for s in SCORES:
        m = d.groupby("assay")[s].agg(["mean", "size"]); tot = ((d[s] - d[s].mean()) ** 2).sum()
        e[s] = round(float((m["size"] * (m["mean"] - d[s].mean()) ** 2).sum() / tot), 3) if tot > 0 else None
    eta[k] = e
out["eta2_assay_within_type"] = eta; print("\neta^2 of assay within type:", json.dumps(eta, indent=1))
json.dump(out, open(os.path.join(D, f"{RUN}_protocolcontrol_results.json"), "w"), indent=1)
print("wrote", RUN, "protocolcontrol results")
