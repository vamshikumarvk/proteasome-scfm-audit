"""LonP1 / mitochondrial-proteostasis crossover test on GSE217898.   script id: lonp1-uprmt-20261213-r01

PRE-REGISTRATION (fixed in this header before any module score was computed).

Question. Ref 118 of Sawant et al. (Csizmadia 2016, Takeda) reports bortezomib (BTZ) and ixazomib inhibit LonP1 in
vitro and carfilzomib (CFZ) does not. In GSE217898 CFZ is the MORE severe drug (mean |logFC| 0.680 vs 0.584,
24 h). A mitochondrial-proteostasis module that is HIGHER under BTZ than CFZ would run against the
severity gradient, which no single severity scalar can produce.

Gene list: OURS, a canonical UPRmt / mitochondrial matrix proteostasis list chosen from prior knowledge. It is
NOT from Li et al. 2025 (Nat Metab, PMID 40691304), whose signature is an insoluble-protein proteomics result
with no transcript list in the text. It is not Li et al.'s list.
    MODULE = HSPD1 HSPE1 HSPA9 CLPP LONP1 YME1L1 SPG7 HTRA2 ATF5 TRAP1
(LONP1 stays in because it is the putative target; a leave-LONP1-out variant is reported too.)

Score. Per cell line at 24 h: log2(CPM+1) of drug minus DMSO of the SAME line and timepoint, averaged over the
module genes detected (mean DMSO CPM >= 1 across the 4 lines at 24 h). D_line = score(BTZ) - score(CFZ).
PREDICTED DIRECTION: D > 0 (BTZ higher). Severity alone predicts D < 0.

Unit of inference: the CELL LINE (n = 4: PAE1, PAE2, iPSC_EC1, iPSC_EC2), n = 1 sample per line x drug x time,
no replicates. Doses: BTZ 0.002 uM vs CFZ 0.025 uM (12.5x apart), one dose each.

PASS RULE (all must hold, primary = 24 h):
  (a) D > 0 in >= 3 of 4 lines;
  (b) mean D over lines > 0;
  (c) module mean D lies at or above the 95th percentile of mean D for 2,000 random gene sets of the same size
      drawn from expressed genes (this absorbs the fact that CFZ is globally stronger);
  (d) mean D is above the severity-only expectation: pooled over lines, regress module score on severity
      (mean |logFC| over expressed genes) using the six comparator drugs, predict BTZ and CFZ, and require
      observed D > predicted D (reported; CFZ lies outside the comparator severity range, so (d) is
      extrapolation and is a supporting check, not a gate).
Verdict = PASS only if (a)(b)(c) hold; otherwise NULL. A null is a fine outcome.

Secondary, labelled as such: 72 h with the PAE1 72 h stratum dropped (outlier DMSO, mean |logFC| 0.86-1.06 for
every drug); per-gene table; leave-LONP1-out.

PRIOR (stated before scoring): below 25%. Reasons: (1) 2 nM BTZ is ~8x below the 17 nM LonP1 IC50 reported by
Lee 2022 (ref 116 of Sawant et al.), so LonP1 is probably barely engaged; (2) Csizmadia are in vitro only and say the
biological relevance is unclear, IC50 values only in a figure; (3) CFZ absent from ChEMBL for LONP1, so "CFZ does
not inhibit it" is an absence of measurement; (4) already-scored LONP1 +0.98 BTZ vs +1.35 CFZ and DDIT3 +0.92
vs +1.47 point the wrong way, though both track severity. Bulk RNA of aortic/iPSC endothelium, not HPMEC/HBMEC.

Outputs: results_lonp1-20261213-r01_<UTC ts>/  (never overwritten). No path is read from sys.argv.
"""
import gzip, io, json, os, time
import numpy as np
import pandas as pd

SCRIPT_ID = "lonp1-uprmt-20261213-r01"
# Colab: Drive path. Override with env var GSE_COUNTS for other machines (not argv: Colab passes -f).
BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"
COUNTS = os.environ.get("GSE_COUNTS", f"{BASE}/gse217898/counts.txt.gz")
OUT_PARENT = os.environ.get("GSE_OUT", f"{BASE}/results_lonp1")
MODULE = ["HSPD1", "HSPE1", "HSPA9", "CLPP", "LONP1", "YME1L1", "SPG7", "HTRA2", "ATF5", "TRAP1"]
COMPARATORS = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
LINES = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
N_RAND, SEED = 2000, 20261213

# copy to local disk first (Drive mounts drop mid-run)
local = "/tmp/gse_counts_local.txt.gz"
if os.path.abspath(COUNTS) != local:
    with open(COUNTS, "rb") as f, open(local, "wb") as g:
        g.write(f.read())
raw = pd.read_csv(local, sep="\t", index_col=0)
raw = raw.groupby(level=0).sum()                      # duplicate symbols summed
cpm = raw / raw.sum(0) * 1e6
L = np.log2(cpm + 1)
meta = pd.DataFrame([c.rsplit("_", 2) for c in raw.columns], columns=["line", "time", "drug"], index=raw.columns)  # line may contain "_"
assert set(meta.line) == set(LINES), set(meta.line)
print("samples", raw.shape[1], "genes", raw.shape[0])


def lfc(time_):
    """drug - same-line DMSO, per gene; returns {(line, drug): Series}"""
    out = {}
    for ln in LINES:
        d0 = L[meta[(meta.line == ln) & (meta.time == time_) & (meta.drug == "DMSO")].index[0]]
        for dr in meta.drug.unique():
            if dr == "DMSO":
                continue
            c = meta[(meta.line == ln) & (meta.time == time_) & (meta.drug == dr)].index
            if len(c) == 1:
                out[(ln, dr)] = L[c[0]] - d0
    return out


def run(time_, drop=()):
    lines = [l for l in LINES if (l, time_) not in drop]
    F = lfc(time_)
    dm = [meta[(meta.line == l) & (meta.time == time_) & (meta.drug == "DMSO")].index[0] for l in lines]
    expressed = cpm.index[(cpm[dm].mean(1) >= 1)]
    mod = [g for g in MODULE if g in expressed]
    missing = [g for g in MODULE if g not in expressed]
    sev = {k: F[k].loc[expressed].abs().mean() for k in F if k[0] in lines}
    drugs = sorted({k[1] for k in F})
    sc = {k: F[k].loc[mod].mean() for k in F if k[0] in lines}
    scl = {k: F[k].loc[[g for g in mod if g != "LONP1"]].mean() for k in F if k[0] in lines}
    D = {l: sc[(l, "Bortezomib")] - sc[(l, "Carfilzomib")] for l in lines}
    Dl = {l: scl[(l, "Bortezomib")] - scl[(l, "Carfilzomib")] for l in lines}
    # random gene sets
    rng = np.random.default_rng(SEED)
    exp_idx = np.array(expressed)
    Bz = np.stack([F[(l, "Bortezomib")].loc[exp_idx].values - F[(l, "Carfilzomib")].loc[exp_idx].values for l in lines])
    rand = np.array([Bz[:, rng.choice(len(exp_idx), len(mod), replace=False)].mean() for _ in range(N_RAND)])
    meanD = float(np.mean(list(D.values())))
    pct = float((rand < meanD).mean())
    # severity-only expectation, pooled across lines, comparators only
    xs = np.array([sev[(l, d)] for l in lines for d in COMPARATORS])
    ys = np.array([sc[(l, d)] for l in lines for d in COMPARATORS])
    b, a = np.polyfit(xs, ys, 1)
    pred_D = float(np.mean([(a + b * sev[(l, "Bortezomib")]) - (a + b * sev[(l, "Carfilzomib")]) for l in lines]))
    sev_rng = (float(xs.min()), float(xs.max()))
    out_of_range = {l: [bool(sev[(l, d)] > sev_rng[1]) for d in ("Bortezomib", "Carfilzomib")] for l in lines}
    n_pos = int(sum(v > 0 for v in D.values()))
    res = dict(time=time_, lines=lines, module_used=mod, module_not_expressed=missing,
               D_per_line=D, D_per_line_leaveLONP1out=Dl, n_lines_D_positive=n_pos, mean_D=meanD,
               random_set_percentile_of_mean_D=pct, random_set_mean_D_quantiles={q: float(np.quantile(rand, q)) for q in (.05, .5, .95)},
               severity_slope=float(b), severity_only_predicted_meanD=pred_D, observed_minus_severity_pred=meanD - pred_D,
               severity_BTZ={l: float(sev[(l, "Bortezomib")]) for l in lines},
               severity_CFZ={l: float(sev[(l, "Carfilzomib")]) for l in lines},
               comparator_severity_range=sev_rng, PI_above_comparator_range=out_of_range,
               pass_a=n_pos >= 3, pass_b=meanD > 0, pass_c=pct >= 0.95, check_d=meanD > pred_D)
    res["VERDICT"] = "PASS" if (res["pass_a"] and res["pass_b"] and res["pass_c"]) else "NULL"
    tab = pd.DataFrame({"gene": mod})
    for d in drugs:
        tab[d] = [np.mean([F[(l, d)][g] for l in lines]) for g in mod]
    tab["BTZ_minus_CFZ"] = tab["Bortezomib"] - tab["Carfilzomib"]
    tab["n_lines_BTZ>CFZ"] = [sum(F[(l, "Bortezomib")][g] > F[(l, "Carfilzomib")][g] for l in lines) for g in mod]
    floor = pd.DataFrame({d: [sc[(l, d)] for l in lines] for d in drugs}, index=lines)
    return res, tab, floor


ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
outdir = os.path.join(OUT_PARENT, f"results_{SCRIPT_ID}_{ts}")
os.makedirs(outdir, exist_ok=False)
R24, T24, S24 = run("24")
R72, T72, S72 = run("72", drop={("PAE1", "72")})
json.dump({"script_id": SCRIPT_ID, "primary_24h": R24, "secondary_72h_minusPAE1": R72}, open(f"{outdir}/results.json", "w"), indent=1, default=float)
T24.to_csv(f"{outdir}/per_gene_24h.csv", index=False); S24.to_csv(f"{outdir}/module_score_by_line_drug_24h.csv")
T72.to_csv(f"{outdir}/per_gene_72h.csv", index=False); S72.to_csv(f"{outdir}/module_score_by_line_drug_72h.csv")
pd.set_option("display.width", 200)
for nm, R, T, S in (("PRIMARY 24h", R24, T24, S24), ("SECONDARY 72h (PAE1 72h dropped)", R72, T72, S72)):
    print(f"\n=== {nm} ===  VERDICT: {R['VERDICT']}")
    print("module used:", R["module_used"], "| not expressed:", R["module_not_expressed"])
    print("D = BTZ - CFZ per line:", {k: round(v, 3) for k, v in R["D_per_line"].items()}, "| mean", round(R["mean_D"], 3))
    print("leave-LONP1-out D:", {k: round(v, 3) for k, v in R["D_per_line_leaveLONP1out"].items()})
    print(f"lines D>0: {R['n_lines_D_positive']}/{len(R['lines'])} | random-set percentile {R['random_set_percentile_of_mean_D']:.3f} "
          f"(random 5/50/95%: {[round(v, 3) for v in R['random_set_mean_D_quantiles'].values()]})")
    print(f"severity-only predicted mean D {R['severity_only_predicted_meanD']:.3f} (check d: observed above = {R['check_d']}); "
          f"PI outside comparator severity range: {R['PI_above_comparator_range']}")
    print("module score by line x drug:\n", S.round(2))
    print("per gene:\n", T.round(2).to_string(index=False))
print("\nwritten to", outdir)
