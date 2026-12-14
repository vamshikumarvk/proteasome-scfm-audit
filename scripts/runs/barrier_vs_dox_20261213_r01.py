"""Barrier-gene response vs generic cytotoxicity on GSE217898.   script id: barrier-dox-20261213-r01

PRE-REGISTRATION (fixed in this header before any score was computed; not changed after).

Question. Is the bortezomib (BTZ) down-shift of endothelial barrier transcripts larger than what a
severity-matched, different-mechanism drug (doxorubicin, mean|logFC| 0.561 vs BTZ 0.581 at 24 h) produces?
Transcripts only; says nothing about barrier function. n = 1 sample per line x drug x time.

DISCLOSURE: CDH5 and TJP1 per-line values were seen earlier today (raw-count recompute), so their direction is
not blind. CLDN5 and OCLN were not scored by us before this script.

GENE LIST (fixed; the four barrier proteins of ref 48 in Sawant et al., Matsumoto 2023):
    BARRIER = CDH5 (VE-cadherin), CLDN5 (claudin-5), OCLN (occludin), TJP1 (ZO-1)
Genes with mean DMSO CPM < 1 across the 4 lines at 24 h are dropped and reported as not expressed.
PREDICTED DIRECTION: DOWN under BTZ.

SCORE. Per line at 24 h: log2(CPM+1) of drug minus same-line DMSO. Module score = mean over barrier genes.
Expressed set = genes with CPM > 1 in >= half of all samples (same as the method reproduced today).

PASS RULE for BTZ (all must hold):
  (a) module score < 0 in >= 3 of 4 lines (PAE1, PAE2, iPSC_EC1, iPSC_EC2);
  (b) module score (mean over lines) at or below the 5th percentile of the same statistic for 2,000 random
      gene sets of equal size drawn from expressed genes (one-sided, down; seed fixed).
Same two criteria are applied unchanged to doxorubicin and to each of the six comparators.
BTZ-vs-DOX contrast (the point of the test): per-line d = score(BTZ) - score(DOX); reported per line.
  "BTZ exceeds generic cytotoxicity" requires BTZ PASS AND d < 0 in >= 3 of 4 lines AND mean d at or below the
  5th percentile of random-set mean (BTZ - DOX) for 2,000 random sets. Otherwise: not distinguishable.
Per-gene values per line are reported alongside (not gated). Unit of inference is the line (n = 4).
Outputs: results_barrier-dox-20261213-r01_<UTC ts>/ (never overwritten). No argv.
"""
import json, os, time
import numpy as np, pandas as pd

SCRIPT_ID = "barrier-dox-20261213-r01"
COUNTS = os.environ.get("GSE_COUNTS", "gse217898/counts.txt.gz")
OUT_PARENT = os.environ.get("GSE_OUT", "barrier/runs")
BARRIER = ["CDH5", "CLDN5", "OCLN", "TJP1"]
COMPARATORS = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
LINES = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
N_RAND, SEED, TIME = 2000, 20261213, "24"

raw = pd.read_csv(COUNTS, sep="\t", index_col=0).groupby(level=0).sum()
cpm = raw / raw.sum(0) * 1e6
L = np.log2(cpm + 1)
meta = pd.DataFrame([c.rsplit("_", 2) for c in raw.columns], columns=["line", "time", "drug"], index=raw.columns)
assert set(meta.line) == set(LINES)
sel = lambda l, d: meta[(meta.line == l) & (meta.time == TIME) & (meta.drug == d)].index
expressed = cpm.index[(cpm > 1).mean(1) >= 0.5]
dm = [sel(l, "DMSO")[0] for l in LINES]
mod = [g for g in BARRIER if g in cpm.index and cpm.loc[g, dm].mean() >= 1]
notexp = [g for g in BARRIER if g not in mod]
print("expressed genes", len(expressed), "| barrier used", mod, "| dropped", notexp)
drugs = sorted(set(meta.drug) - {"DMSO"})
F = {(l, d): L[sel(l, d)[0]] - L[sel(l, "DMSO")[0]] for l in LINES for d in drugs if len(sel(l, d)) == 1}
drugs = [d for d in drugs if all((l, d) in F for l in LINES)]
eidx = np.array(expressed)
sev = {d: float(np.mean([F[(l, d)].loc[eidx].abs().mean() for l in LINES])) for d in drugs}
rng = np.random.default_rng(SEED)
sets = np.stack([rng.choice(len(eidx), len(mod), replace=False) for _ in range(N_RAND)])
M = {d: np.stack([F[(l, d)].loc[eidx].values for l in LINES]) for d in drugs}   # lines x genes


def gate(d):
    sc = [float(F[(l, d)].loc[mod].mean()) for l in LINES]
    rand = np.array([M[d][:, s].mean() for s in sets])
    m = float(np.mean(sc)); pct = float((rand < m).mean())
    a, b = sum(x < 0 for x in sc) >= 3, pct <= 0.05
    return dict(per_line=dict(zip(LINES, sc)), mean=m, random_pct=pct, rand_5_50_95=[float(np.quantile(rand, q)) for q in (.05, .5, .95)],
                n_lines_neg=int(sum(x < 0 for x in sc)), pass_a=bool(a), pass_b=bool(b), PASS=bool(a and b),
                per_gene={g: {l: float(F[(l, d)][g]) for l in LINES} for g in mod})


res = {d: gate(d) for d in drugs}
dd = {l: float(F[(l, "Bortezomib")].loc[mod].mean() - F[(l, "Doxorubicin")].loc[mod].mean()) for l in LINES}
randd = np.array([(M["Bortezomib"][:, s] - M["Doxorubicin"][:, s]).mean() for s in sets])
md = float(np.mean(list(dd.values())))
contrast = dict(d_per_line=dd, mean_d=md, random_pct=float((randd < md).mean()), n_lines_d_neg=int(sum(v < 0 for v in dd.values())),
                per_gene_d={g: {l: float(F[(l, "Bortezomib")][g] - F[(l, "Doxorubicin")][g]) for l in LINES} for g in mod})
contrast["BTZ_EXCEEDS_DOX"] = bool(res["Bortezomib"]["PASS"] and contrast["n_lines_d_neg"] >= 3 and contrast["random_pct"] <= 0.05)
ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
out = os.path.join(OUT_PARENT, f"results_{SCRIPT_ID}_{ts}"); os.makedirs(out, exist_ok=False)
json.dump(dict(script_id=SCRIPT_ID, module=mod, not_expressed=notexp, severity=sev, per_drug=res, btz_vs_dox=contrast),
          open(f"{out}/results.json", "w"), indent=1)
print("severity mean|logFC|:", {k: round(v, 3) for k, v in sev.items()})
for d in drugs:
    r = res[d]; print(f"{d:17s} per-line {[round(r['per_line'][l],2) for l in LINES]} mean {r['mean']:.2f} "
                      f"neg {r['n_lines_neg']}/4 pct {r['random_pct']:.3f} PASS={r['PASS']}")
print("random 5/50/95% (BTZ):", [round(v, 3) for v in res["Bortezomib"]["rand_5_50_95"]])
print("per gene BTZ:", {g: [round(res['Bortezomib']['per_gene'][g][l], 2) for l in LINES] for g in mod})
print("per gene DOX:", {g: [round(res['Doxorubicin']['per_gene'][g][l], 2) for l in LINES] for g in mod})
print("BTZ-DOX per line", {l: round(v, 2) for l, v in dd.items()}, "mean", round(md, 3), "pct", contrast["random_pct"], "EXCEEDS", contrast["BTZ_EXCEEDS_DOX"])
print("written", out)
