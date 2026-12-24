"""repro-headline-20261224-r01: print and check the README's headline descriptive numbers from committed outputs only
(no raw data, no GPU). Needs numpy-free stdlib + pandas.   python scripts/repro/reproduce_headline_20261224_r01.py
Exit code 1 if any value differs from the value quoted in the README by more than its tolerance."""
import json, sys
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results"
bad = []
def check(name, got, want, tol):
    ok = abs(got - want) <= tol; bad.extend([] if ok else [name])
    print(f"{'ok ' if ok else 'BAD'} {name:58s} got {got:+.4f}  readme {want:+.4f}")

g = json.load(open(R / "gf_run_20261212" / "results.json"))["reps"]
for key, lab, want, lo, hi in [("gf_trained@17/raw", "Geneformer trained L17 gap_resid", 0.329, 0.286, 0.372),
                                ("gf_random@17/raw", "Random-init L17 gap_resid", -0.017, -0.040, 0.008),
                                ("pca50/raw", "PCA-50 gap_resid", 0.455, 0.414, 0.496)]:
    v = g[key]["mech_gap_resid"]; ci = g[key]["ci95_cell_line_bootstrap"]["mech_gap_resid"]
    check(lab, v, want, 0.0006); check(lab + " CI low", ci[0], lo, 0.0006); check(lab + " CI high", ci[1], hi, 0.0006)

C = json.load(open(R / "audit_repro" / "results.json"))["C_well_leakage"]["dmso_vs_dmso_mean_over_plates"]
check("DMSO-vs-DMSO AUROC, trained", C["trained"], 0.746, 0.0006); check("DMSO-vs-DMSO AUROC, PCA-50", C["pca50"], 0.671, 0.0006)

P = pd.read_csv(R / "marker-catalogue-20261213-r01" / "psm_subunits_24h.csv", index_col=0)
print("\n34-subunit module, mean log2 per line (columns) and drug mean over 4 lines")
m = P.mean(); print(m.round(3).to_string())
btz = m[[c for c in m.index if c.startswith("Bortezomib")]].mean(); cfz = m[[c for c in m.index if c.startswith("Carfilzomib")]].mean()
check("module mean log2, bortezomib", btz, 0.838, 0.002); check("module mean log2, carfilzomib", cfz, 0.954, 0.002)
print("\nresult:", "all headline values reproduced from committed outputs" if not bad else f"MISMATCH: {bad}")
sys.exit(1 if bad else 0)
