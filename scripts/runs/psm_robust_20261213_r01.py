"""Proteasome/UPS bounce-back robustness on GSE217898.   script id: psm-robust-20261213-r01
Module = expressed PSMA/B/C/D genes excluding PSMB8/9/10 (expected n=34). (a) iPSC_EC1 BTZ diagnostics (b) leave-one-gene-out.
"""
import json, os, re, time
import numpy as np, pandas as pd

SCRIPT_ID = "psm-robust-20261213-r01"
COUNTS = os.environ.get("GSE_COUNTS", r"gse217898\counts.txt.gz")
OUT_PARENT = os.environ.get("GSE_OUT", os.path.join(os.path.dirname(COUNTS), "results_psm_robust"))
LINES = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
COMPARATORS = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
N_RAND, SEED = 1000, 20261213
HALLMARK = ["HMOX1", "DDIT3", "SQSTM1", "UBC", "HSPA1A", "HSPA1B", "HSPA5", "ATF3", "NFE2L1", "NFE2L2", "BAG3", "DNAJB1", "HSPB1", "HERPUD1", "XBP1"]

raw = pd.read_csv(COUNTS, sep="\t", index_col=0).groupby(level=0).sum()
lib = raw.sum(0)
cpm = raw / lib * 1e6
L = np.log2(cpm + 1)
meta = pd.DataFrame([c.rsplit("_", 2) for c in raw.columns], columns=["line", "time", "drug"], index=raw.columns)
assert set(meta.line) == set(LINES), set(meta.line)
print("samples", raw.shape[1], "genes", raw.shape[0], "drugs", sorted(meta.drug.unique()))

def sid(l, t, d):
    c = meta[(meta.line == l) & (meta.time == t) & (meta.drug == d)].index
    assert len(c) == 1, (l, t, d, len(c)); return c[0]

T = "24"
dm = [sid(l, T, "DMSO") for l in LINES]
expressed = cpm.index[cpm[dm].mean(1) >= 1]
print("expressed genes at 24h:", len(expressed))
drugs = sorted(set(meta.drug) - {"DMSO"})
F = {(l, d): (L[sid(l, T, d)] - L[sid(l, T, "DMSO")]) for l in LINES for d in drugs}
mod = [g for g in expressed if re.match(r"^PSM[ABCD]\d+[A-Z]?$", g) and g not in ("PSMB8", "PSMB9", "PSMB10")]
print("module n =", len(mod), mod)
out = {"script_id": SCRIPT_ID, "n_expressed": int(len(expressed)), "module": mod}

def score(l, d, genes): return float(F[(l, d)].loc[genes].mean())
def per_line(d, genes): return {l: score(l, d, genes) for l in LINES}

base = {d: per_line(d, mod) for d in ("Bortezomib", "Carfilzomib")}
base_mean = {d: float(np.mean(list(v.values()))) for d, v in base.items()}
comp_mean = {d: float(np.mean([score(l, d, mod) for l in LINES])) for d in COMPARATORS}
rng = np.random.default_rng(SEED); ex = np.array(expressed)
def rand_means(d, k):
    M = np.stack([F[(l, d)].loc[ex].values for l in LINES])
    return np.array([M[:, rng.choice(len(ex), k, replace=False)].mean() for _ in range(N_RAND)])
rb = {d: rand_means(d, len(mod)) for d in ("Bortezomib", "Carfilzomib")}
out["baseline"] = dict(per_line=base, mean=base_mean, comparators_mean=comp_mean, best_comparator=max(comp_mean.values()),
                       random_percentile={d: float((rb[d] < base_mean[d]).mean()) for d in rb})
print("\nBASELINE per line", {d: {k: round(x, 2) for k, x in v.items()} for d, v in base.items()},
      "\n mean", {k: round(v, 3) for k, v in base_mean.items()}, "| best comparator", round(max(comp_mean.values()), 3),
      "| random pct", out["baseline"]["random_percentile"])

rows = []
for l in LINES:
    for d in ["DMSO"] + drugs:
        s = sid(l, T, d)
        r = dict(line=l, drug=d, lib_size=int(lib[s]), detected_gt0=int((raw[s] > 0).sum()), detected_cpm1=int((cpm[s] >= 1).sum()))
        if d != "DMSO":
            f = F[(l, d)].loc[expressed]
            r.update(severity_mean_abs_lfc=float(f.abs().mean()), n_abs_lfc_gt1=int((f.abs() > 1).sum()),
                     module_score=score(l, d, mod))
        r["module_abs_log2cpm"] = float(L[s].loc[mod].mean())
        rows.append(r)
A = pd.DataFrame(rows)
print("\n(a) sample QC / severity / module score, 24 h\n", A.round(3).to_string(index=False))

def cor(a, b): return float(np.corrcoef(a.loc[expressed], b.loc[expressed])[0, 1])
cmat = {}
for d in ("Bortezomib", "Carfilzomib"):
    cmat[d] = {f"{a}~{b}": cor(F[(a, d)], F[(b, d)]) for i, a in enumerate(LINES) for b in LINES[i + 1:]}
cross = {l: cor(F[(l, "Bortezomib")], F[(l, "Carfilzomib")]) for l in LINES}
slope = {}
for l in LINES:
    ref = pd.concat([F[(o, "Bortezomib")] for o in LINES if o != l], axis=1).mean(1).loc[expressed]
    y = F[(l, "Bortezomib")].loc[expressed]
    slope[l] = float(np.polyfit(ref.values, y.values, 1)[0])
hm = [g for g in HALLMARK if g in expressed]
H = pd.DataFrame({f"{l}_{d[:3]}": F[(l, d)].loc[hm] for l in LINES for d in ("Bortezomib", "Carfilzomib")})
print("\nBTZ lfc profile correlation between lines", {k: round(v, 2) for k, v in cmat["Bortezomib"].items()})
print("CFZ lfc profile correlation between lines", {k: round(v, 2) for k, v in cmat["Carfilzomib"].items()})
print("BTZ~CFZ within line", {k: round(v, 2) for k, v in cross.items()})
print("slope of line's BTZ lfc on other-lines' mean BTZ lfc", {k: round(v, 2) for k, v in slope.items()})
print("hallmark proteotoxic genes lfc\n", H.round(2).to_string())
t72 = {}
for l in LINES:
    try:
        d0 = L[sid(l, "72", "DMSO")]; e72 = cpm.index[cpm[[sid(x, "72", "DMSO") for x in LINES]].mean(1) >= 1]
        m72 = [g for g in mod if g in e72]
        t72[l] = {d: float((L[sid(l, "72", d)] - d0).loc[m72].mean()) for d in ("Bortezomib", "Carfilzomib")}
    except AssertionError: t72[l] = None
print("\n72h module score (context only; PAE1 72h DMSO flagged as outlier)", t72)
no1 = {d: float(np.mean([base[d][l] for l in LINES if l != "iPSC_EC1"])) for d in base}
out["a_ipsc_ec1"] = dict(table=A.to_dict("records"), btz_profile_corr_between_lines=cmat["Bortezomib"], cfz_profile_corr_between_lines=cmat["Carfilzomib"],
                         btz_vs_cfz_within_line=cross, btz_slope_on_other_lines=slope, hallmark=H.round(3).to_dict(), module_72h=t72,
                         mean_without_iPSC_EC1=no1)

def summ(genes):
    r = {}
    for d in ("Bortezomib", "Carfilzomib"):
        pl = per_line(d, genes); r[d] = dict(per_line=pl, mean=float(np.mean(list(pl.values()))), n_pos=int(sum(v > 0 for v in pl.values())))
    return r
LOGO = []
for g in mod:
    s = summ([x for x in mod if x != g])
    LOGO.append(dict(dropped=g, btz_mean=s["Bortezomib"]["mean"], btz_nlines_pos=s["Bortezomib"]["n_pos"],
                     cfz_mean=s["Carfilzomib"]["mean"], cfz_nlines_pos=s["Carfilzomib"]["n_pos"],
                     btz_ipsc_ec1=s["Bortezomib"]["per_line"]["iPSC_EC1"]))
LG = pd.DataFrame(LOGO)
rb33 = rand_means("Bortezomib", len(mod) - 1); rc33 = rand_means("Carfilzomib", len(mod) - 1)
LG["btz_rand_pct"] = [(rb33 < v).mean() for v in LG.btz_mean]; LG["cfz_rand_pct"] = [(rc33 < v).mean() for v in LG.cfz_mean]
print("\n(b) LEAVE-ONE-GENE-OUT (n=%d sets of %d genes)" % (len(mod), len(mod) - 1))
print(" BTZ mean range %.3f - %.3f (baseline %.3f)" % (LG.btz_mean.min(), LG.btz_mean.max(), base_mean["Bortezomib"]),
      "| lines positive min", LG.btz_nlines_pos.min(), "| min random pct %.3f" % LG.btz_rand_pct.min())
print(" CFZ mean range %.3f - %.3f (baseline %.3f)" % (LG.cfz_mean.min(), LG.cfz_mean.max(), base_mean["Carfilzomib"]),
      "| lines positive min", LG.cfz_nlines_pos.min(), "| min random pct %.3f" % LG.cfz_rand_pct.min())
print(" most influential drops (BTZ):\n", LG.reindex(LG.btz_mean.sub(base_mean["Bortezomib"]).abs().sort_values(ascending=False).index).head(5).round(3).to_string(index=False))
print(" most influential drops (CFZ):\n", LG.reindex(LG.cfz_mean.sub(base_mean["Carfilzomib"]).abs().sort_values(ascending=False).index).head(5).round(3).to_string(index=False))
PG = pd.DataFrame({f"{l}_{d[:3]}": F[(l, d)].loc[mod] for d in ("Bortezomib", "Carfilzomib") for l in LINES})
PG["BTZ_mean"] = PG[[f"{l}_Bor" for l in LINES]].mean(1); PG["CFZ_mean"] = PG[[f"{l}_Car" for l in LINES]].mean(1)
print("\ngenes with BTZ mean > 0: %d/%d ; CFZ mean > 0: %d/%d ; median gene BTZ %.2f CFZ %.2f" % (
    (PG.BTZ_mean > 0).sum(), len(mod), (PG.CFZ_mean > 0).sum(), len(mod), PG.BTZ_mean.median(), PG.CFZ_mean.median()))
fam = {}
for f in "ABCD":
    keep = [g for g in mod if not g.startswith("PSM" + f)]
    s = summ(keep); fam[f"drop_PSM{f}"] = dict(n=len(keep), btz=s["Bortezomib"]["mean"], btz_pos=s["Bortezomib"]["n_pos"], cfz=s["Carfilzomib"]["mean"], cfz_pos=s["Carfilzomib"]["n_pos"])
    keep = [g for g in mod if g.startswith("PSM" + f)]
    s = summ(keep); fam[f"only_PSM{f}"] = dict(n=len(keep), btz=s["Bortezomib"]["mean"], btz_pos=s["Bortezomib"]["n_pos"], cfz=s["Carfilzomib"]["mean"], cfz_pos=s["Carfilzomib"]["n_pos"])
print("\nfamily ablation / single-family:\n", pd.DataFrame(fam).T.round(3).to_string())
all_psm = [g for g in expressed if re.match(r"^PSM[ABCD]\d+[A-Z]?$", g)]
s37 = summ(all_psm); print("\nall PSM A-D genes incl. immuno: n=%d BTZ %.3f CFZ %.3f" % (len(all_psm), s37["Bortezomib"]["mean"], s37["Carfilzomib"]["mean"]))
out["b_logo"] = dict(btz_range=[float(LG.btz_mean.min()), float(LG.btz_mean.max())], cfz_range=[float(LG.cfz_mean.min()), float(LG.cfz_mean.max())],
                     btz_min_lines_pos=int(LG.btz_nlines_pos.min()), cfz_min_lines_pos=int(LG.cfz_nlines_pos.min()),
                     btz_min_rand_pct=float(LG.btz_rand_pct.min()), cfz_min_rand_pct=float(LG.cfz_rand_pct.min()),
                     families=fam, all_psm_n=len(all_psm), all_psm=dict(btz=s37["Bortezomib"]["mean"], cfz=s37["Carfilzomib"]["mean"]),
                     genes_btz_mean_pos=int((PG.BTZ_mean > 0).sum()), genes_cfz_mean_pos=int((PG.CFZ_mean > 0).sum()))

ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
od = os.path.join(OUT_PARENT, f"results_{SCRIPT_ID}_{ts}"); os.makedirs(od, exist_ok=False)
json.dump(out, open(os.path.join(od, "results.json"), "w"), indent=1, default=float)
A.to_csv(os.path.join(od, "a_sample_qc_24h.csv"), index=False); H.to_csv(os.path.join(od, "a_hallmark_lfc.csv"))
LG.to_csv(os.path.join(od, "b_logo.csv"), index=False); PG.to_csv(os.path.join(od, "b_per_gene_lfc.csv"))
print("\nwritten to", od)
