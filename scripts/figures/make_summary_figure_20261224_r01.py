"""figure-summary-20261224-r01: four-panel summary built only from committed outputs under results/.
Run from the repo root:  python scripts/figures/make_summary_figure_20261224_r01.py   (needs numpy, pandas, matplotlib)
Writes figures/summary.png."""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
COL = {"trained": "#0072B2", "pca50": "#E69F00", "random": "#8C8C8C"}

fig = plt.figure(figsize=(11, 8.6), dpi=300)
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28, left=0.15, right=0.98, top=0.93, bottom=0.15)

# ---- A: residual mechanism gap, layer 17, 95% cell-line bootstrap CI (results/gf_run_20261212/results.json)
g = json.load(open(R / "gf_run_20261212" / "results.json"))["reps"]
keys = [("gf_trained@17/raw", "Geneformer\nV2-316M", "trained"), ("pca50/raw", "PCA-50", "pca50"), ("gf_random@17/raw", "Random-init\nGeneformer", "random")]
ax = fig.add_subplot(gs[0, 0])
for i, (k, lab, c) in enumerate(keys):
    v = g[k]["mech_gap_resid"]; lo, hi = g[k]["ci95_cell_line_bootstrap"]["mech_gap_resid"]
    ax.bar(i, v, color=COL[c], width=0.6); ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color="k", capsize=3, lw=1)
    ax.text(i, hi + 0.015, f"{v:+.3f}", ha="center", fontsize=8)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(3)); ax.set_xticklabels([k[1] for k in keys])
ax.set_ylabel("residual mechanism gap\n(same minus cross cosine)"); ax.set_ylim(-0.08, 0.58)
ax.set_title("A  Mechanism gap, layer 17 (95% cell-line CI)", loc="left", fontweight="bold", fontsize=9)

# ---- B: DMSO-vs-DMSO leakage AUROC (results/audit_repro/results.json block C)
C = json.load(open(R / "audit_repro" / "results.json"))["C_well_leakage"]
ax = fig.add_subplot(gs[0, 1]); reps = [("trained", "Geneformer"), ("pca50", "PCA-50"), ("random", "Random-init"), ("gene_count", "Gene count")]
for i, (k, lab) in enumerate(reps):
    pl = [C["dmso_vs_dmso"][p][k] for p in C["dmso_vs_dmso"]]
    ax.bar(i - 0.2, C["dmso_vs_dmso_mean_over_plates"][k], 0.36, color=COL.get(k, "#BBBBBB"))
    ax.scatter(np.full(len(pl), i - 0.2), pl, s=9, color="k", zorder=3)
    tw = C["twin_plate_mean"]
    ax.bar(i + 0.2, tw[k], 0.36, color=COL.get(k, "#BBBBBB"), alpha=0.45, hatch="///", edgecolor="w")
ax.axhline(0.5, color="k", lw=0.8, ls="--"); ax.text(3.45, 0.505, "chance", ha="right", fontsize=7.5)
ax.set_xticks(range(4)); ax.set_xticklabels([r[1] for r in reps]); ax.set_ylim(0.4, 1.0); ax.set_ylabel("AUROC (held-out cell lines)")
ax.set_title("B  Two empty (DMSO) wells are separable", loc="left", fontweight="bold", fontsize=9)
ax.text(0.02, 0.97, "solid: DMSO vs DMSO, mean of 6 plates (dots)\nhatched: same drug, twin plates", transform=ax.transAxes, va="top", fontsize=7.5)

# ---- C: 34-subunit proteasome module, log2 vs same-line DMSO (results/marker-catalogue-.../psm_subunits_24h.csv)
P = pd.read_csv(R / "marker-catalogue-20261213-r01" / "psm_subunits_24h.csv", index_col=0)
ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(P.T.values, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5)
ax.set_xticks(range(len(P))); ax.set_xticklabels(P.index, rotation=90, fontsize=5.5)
ax.set_yticks(range(P.shape[1])); ax.set_yticklabels([c.replace("_", " ") for c in P.columns], fontsize=7)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("log2 vs DMSO", fontsize=7.5); cb.ax.tick_params(labelsize=7)
ax.set_title("C  Proteasome subunits (34), GSE217898, 24 h", loc="left", fontweight="bold", fontsize=9)
for s in ax.spines.values(): s.set_visible(False)
ax.text(0, -0.30, "iPSC_EC1 bortezomib is a global non-response (3 of 4 lines).", transform=ax.transAxes, fontsize=7)

# ---- D: CDH5 across endothelial lines, all eight drugs (results/marker-catalogue-.../effects_long_24h.csv)
E = pd.read_csv(R / "marker-catalogue-20261213-r01" / "effects_long_24h.csv"); E = E[E.entry == "CDH5"]
lines = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]; drugs = ["Bortezomib", "Carfilzomib", "Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
ax = fig.add_subplot(gs[1, 1]); w = 0.1
for j, d in enumerate(drugs):
    vals = [E[(E.line == l) & (E.drug == d)].effect.iloc[0] for l in lines]
    c = {"Bortezomib": "#0072B2", "Carfilzomib": "#D55E00"}.get(d, "#BBBBBB")
    ax.bar(np.arange(4) + (j - 3.5) * w, vals, w, color=c, label=d if j < 2 else ("Six comparators" if j == 2 else None))
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(lines); ax.set_ylabel("CDH5 log2 vs same-line DMSO")
ax.set_title("D  CDH5 across endothelial lines, 24 h", loc="left", fontweight="bold", fontsize=9)
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.text(0.0, -0.2, "Not PI-specific: carfilzomib also lowers CDH5, and most comparators fall too.\nDoses differ 12.5x (BTZ 0.002 uM, CFZ 0.025 uM); n = 1 per condition.", transform=ax.transAxes, fontsize=7, va="top")
fig.suptitle("Exploratory research · Not peer-reviewed", fontsize=8.5, x=0.15, ha="left", y=0.985, color="#555555")
(ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "summary.png", dpi=300)
print("wrote figures/summary.png")
