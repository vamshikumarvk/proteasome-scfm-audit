"""Endothelial proteotoxic-stress marker specificity catalogue on GSE217898.   script id: marker-catalogue-20261213-r01

PRE-REGISTRATION (fixed in this header before any entry was scored).

Question. For each candidate transcript readout: is the bortezomib (BTZ) / carfilzomib (CFZ) response
proteasome-inhibitor-specific, or does a non-PI comparator drug move it as far? The comparator drugs are the
floor: a per-gene null made of six drugs that are NOT proteasome inhibitors (ML analogy: a held-out set of
"other-class" examples; a feature is only useful if the target class lies outside what the others produce).

Data. GSE217898 counts, 4 lines (PAE1, PAE2, iPSC_EC1, iPSC_EC2) x 9 conditions x 2 timepoints, n = 1 per cell.
Effect = log2(CPM+1)(drug) - log2(CPM+1)(DMSO of the SAME line and timepoint). Duplicate symbols summed.
Expressed gene = CPM > 1 in >= half of the samples of that timepoint. A gene that is not expressed gets
verdict "not detected" (NOT "absent": no detection floor / signal-injection test exists yet).
Primary = 24 h, all 4 lines. Secondary = 72 h with PAE1 72 h dropped (outlier DMSO stratum), 3 lines.

Comparators (6): Aspirin, Cyclophosphamide, Lapatinib, Chloroquine, Sunitinib, Doxorubicin.

Entries. Readouts measured by Sawant et al., transcript names: DDIT3, HSPA5, EIF2AK3, ERN1, ICAM1, CASP8,
RIPK1, RIPK3, MLKL, BCL2, MAP1LC3B, TJP1, CDH5; plus HMOX1, CLDN5, OCLN; plus the a-priori 34-subunit
proteasome module (PSMA1-7, PSMB1-7, PSMC1-6, PSMD1-14; PSMB8/9/10 excluded; only detected subunits are
averaged; module = mean of subunit effects per line). The gene list is OURS; the numbers are ours; nothing here
is attributable to Mandal or Sawant.

PASS RULE, per drug in {BTZ, CFZ}, per entry:
  A line "passes in direction d" (d = up or down) if the drug's effect has sign d AND lies BEYOND the
  comparator range in that line: up -> effect > max of the 6 comparator effects in that line;
  down -> effect < min of the 6 comparator effects in that line.
  n_pass_up, n_pass_down = number of lines passing in each direction.
  The drug PASSES if max(n_pass_up, n_pass_down) >= 3 (same sign in >= 3 lines AND beyond the floor there).
  At 72 h (3 lines) the same threshold of 3 means all 3 lines.
VERDICT per entry:
  not detected  : not expressed
  specific      : BTZ and CFZ both pass, same direction
  BTZ-only / CFZ-only : exactly one drug passes
  discordant    : both pass in opposite directions
  generic       : expressed, neither passes
Not an effect-size test and not a significance test: n = 1 per cell, the unit is the cell line.

CAVEATS carried (stated before scoring): iPSC_EC1 BTZ is a global non-response (severity ~0.24, aspirin level),
so "3 of 4" for BTZ means 3 of the 3 lines where it acted; iPSC_EC2 vehicle is low-complexity (~16.6k detected
genes vs ~22k) so all drugs look inflated there; doses BTZ 0.002 uM vs CFZ 0.025 uM (12.5x apart): NOT a potency
comparison; aortic and iPSC endothelium, not HPMEC/HBMEC; n = 1 per condition; no detection floor.

INTEGRITY CHECK (values verified earlier today; printed with a MATCH/MISMATCH flag, tolerance 0.02):
  proteasome module BTZ mean +0.84 (per line +0.92, +1.28, -0.01, +1.17), CFZ +0.95, best comparator mean +0.14;
  HSPA5 BTZ -0.41, CFZ +0.20, chloroquine -0.53, doxorubicin -0.72 (fails); HMOX1 BTZ +2.69, CFZ +3.28,
  aspirin +1.31 (fails); DDIT3 passes 2 of 4 lines; CDH5 passes 4 of 4; TJP1 passes 2 of 4; CLDN5 up under both.

Outputs: results_marker-catalogue-20261213-r01_<UTC ts>/ (never overwritten). No path is read from sys.argv.
"""
import json, os, time
import numpy as np
import pandas as pd

SCRIPT_ID = "marker-catalogue-20261213-r01"
# hardcoded candidate locations (Colab Drive first, then local paths); no argv (Colab passes -f)
CANDIDATES = [
    "/content/drive/MyDrive/ai_bio/toxprobe_gf/gse217898/counts.txt.gz",
    os.path.expanduser("~/ai_bio/gse217898/counts.txt.gz"),
    r"gse217898\counts.txt.gz",
]
OUT_CANDIDATES = [
    "/content/drive/MyDrive/ai_bio/toxprobe_gf/results_markers",
    os.path.expanduser("~/ai_bio/markers/runs"),
    r"markers\runs",
]
COUNTS = next(p for p in CANDIDATES if os.path.exists(p))
OUT_PARENT = OUT_CANDIDATES[CANDIDATES.index(COUNTS)]

LINES = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
COMPARATORS = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
PIS = ["Bortezomib", "Carfilzomib"]
GENES = ["DDIT3", "HSPA5", "EIF2AK3", "ERN1", "ICAM1", "CASP8", "RIPK1", "RIPK3", "MLKL", "BCL2",
         "MAP1LC3B", "TJP1", "CDH5", "HMOX1", "CLDN5", "OCLN"]
PSM = ([f"PSMA{i}" for i in range(1, 8)] + [f"PSMB{i}" for i in range(1, 8)] +
       [f"PSMC{i}" for i in range(1, 7)] + [f"PSMD{i}" for i in range(1, 15)])
assert len(PSM) == 34
MODULE = "PSM_module_34"

raw = pd.read_csv(COUNTS, sep="\t", index_col=0)
raw = raw.groupby(level=0).sum()
cpm = raw / raw.sum(0) * 1e6
L = np.log2(cpm + 1)
parts = [c.rsplit("_", 2) for c in raw.columns]
meta = pd.DataFrame(parts, columns=["line", "time", "drug"], index=raw.columns)
meta["drug"] = meta["drug"].str.capitalize().replace({"Dmso": "DMSO"})
meta["line"] = meta["line"].str.replace("-", "_")
assert set(meta.line) == set(LINES), set(meta.line)
assert meta.groupby(["line", "time", "drug"]).size().max() == 1
print("samples", raw.shape[1], "genes", raw.shape[0], "| counts:", COUNTS)


def col(l, t, d):
    return meta[(meta.line == l) & (meta.time == t) & (meta.drug == d)].index[0]


def run(time_, drop=()):
    lines = [l for l in LINES if (l, time_) not in drop]
    samp = meta[meta.time == time_].index
    expressed = set(cpm.index[(cpm[samp] > 1).sum(1) >= len(samp) / 2])
    F = {(l, d): L[col(l, time_, d)] - L[col(l, time_, "DMSO")] for l in lines for d in PIS + COMPARATORS}
    psm_det = [g for g in PSM if g in expressed]

    def eff(entry, l, d):
        if entry == MODULE:
            return float(F[(l, d)].loc[psm_det].mean())
        return float(F[(l, d)].loc[entry])

    rows, long = [], []
    for entry in GENES + [MODULE]:
        det = (len(psm_det) > 0) if entry == MODULE else (entry in expressed)
        r = dict(entry=entry, detected=det)
        if entry == MODULE:
            r["n_subunits_detected"] = len(psm_det)
        if not det:
            r["verdict"] = "not detected"
            rows.append(r)
            continue
        floor = {l: [eff(entry, l, d) for d in COMPARATORS] for l in lines}
        for d in PIS:
            v = {l: eff(entry, l, d) for l in lines}
            up = sum(v[l] > 0 and v[l] > max(floor[l]) for l in lines)
            dn = sum(v[l] < 0 and v[l] < min(floor[l]) for l in lines)
            r[f"{d}_per_line"] = [round(v[l], 2) for l in lines]
            r[f"{d}_mean"] = round(float(np.mean(list(v.values()))), 2)
            r[f"{d}_n_up"], r[f"{d}_n_down"] = up, dn
            r[f"{d}_pass"] = max(up, dn) >= 3
            r[f"{d}_dir"] = "up" if up >= 3 else ("down" if dn >= 3 else "")
        r["floor_min_per_line"] = [round(min(floor[l]), 2) for l in lines]
        r["floor_max_per_line"] = [round(max(floor[l]), 2) for l in lines]
        r["floor_min_pooled"] = round(min(min(v) for v in floor.values()), 2)
        r["floor_max_pooled"] = round(max(max(v) for v in floor.values()), 2)
        r["comparator_means"] = {d: round(float(np.mean([eff(entry, l, d) for l in lines])), 2) for d in COMPARATORS}
        b, c = r["Bortezomib_pass"], r["Carfilzomib_pass"]
        if b and c:
            r["verdict"] = "specific" if r["Bortezomib_dir"] == r["Carfilzomib_dir"] else "discordant"
        elif b:
            r["verdict"] = "BTZ-only"
        elif c:
            r["verdict"] = "CFZ-only"
        else:
            r["verdict"] = "generic"
        r["n_lines_pass_BTZ"] = max(r["Bortezomib_n_up"], r["Bortezomib_n_down"])
        r["n_lines_pass_CFZ"] = max(r["Carfilzomib_n_up"], r["Carfilzomib_n_down"])
        for l in lines:
            for d in PIS + COMPARATORS:
                long.append(dict(entry=entry, line=l, drug=d, effect=eff(entry, l, d)))
        rows.append(r)
    # per-subunit table
    sub = pd.DataFrame({f"{d}_{l}": [float(F[(l, d)].loc[g]) for g in psm_det] for d in PIS for l in lines}, index=psm_det)
    return dict(time=time_, lines=lines, n_expressed=len(expressed), rows=rows), pd.DataFrame(long), sub


def md_table(res):
    L_ = res["lines"]
    h = (f"| entry | verdict | BTZ per line ({', '.join(L_)}) | CFZ per line | floor min..max per line | lines pass BTZ / CFZ |\n"
         "|---|---|---|---|---|---|\n")
    out = h
    for r in res["rows"]:
        if not r["detected"]:
            out += f"| {r['entry']} | not detected | - | - | - | - |\n"
            continue
        fl = " ; ".join(f"{a:+.2f}..{b:+.2f}" for a, b in zip(r["floor_min_per_line"], r["floor_max_per_line"]))
        f = lambda v: " ".join(f"{x:+.2f}" for x in v)
        out += (f"| {r['entry']} | **{r['verdict']}** | {f(r['Bortezomib_per_line'])} | {f(r['Carfilzomib_per_line'])} | {fl} | "
                f"{r['n_lines_pass_BTZ']}/{len(L_)} {r['Bortezomib_dir']} , {r['n_lines_pass_CFZ']}/{len(L_)} {r['Carfilzomib_dir']} |\n")
    return out


ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
outdir = os.path.join(OUT_PARENT, f"results_{SCRIPT_ID}_{ts}")
os.makedirs(outdir, exist_ok=False)
R24, long24, sub24 = run("24")
R72, long72, sub72 = run("72", drop={("PAE1", "72")})
json.dump({"script_id": SCRIPT_ID, "counts": COUNTS, "primary_24h": R24, "secondary_72h_minusPAE1": R72},
          open(f"{outdir}/results.json", "w"), indent=1, default=float)
long24.to_csv(f"{outdir}/effects_long_24h.csv", index=False)
long72.to_csv(f"{outdir}/effects_long_72h.csv", index=False)
sub24.to_csv(f"{outdir}/psm_subunits_24h.csv")
sub72.to_csv(f"{outdir}/psm_subunits_72h.csv")
with open(f"{outdir}/table.md", "w") as f:
    f.write(f"# Marker catalogue {SCRIPT_ID} {ts}\n\n## 24 h (primary, 4 lines)\n\n" + md_table(R24) +
            "\n## 72 h (secondary, PAE1 72 h dropped, 3 lines)\n\n" + md_table(R72))
print(open(f"{outdir}/table.md").read())

# ---- integrity check (24 h) ----
rows = {r["entry"]: r for r in R24["rows"]}
chk = []
def cmp_(name, got, want, tol=0.02):
    chk.append((name, round(got, 3), want, "MATCH" if abs(got - want) <= tol else "MISMATCH"))
m = rows[MODULE]
for i, w in enumerate([0.92, 1.28, -0.01, 1.17]):
    cmp_(f"module BTZ {LINES[i]}", m["Bortezomib_per_line"][i], w, 0.03)
cmp_("module BTZ mean", m["Bortezomib_mean"], 0.84, 0.03)
cmp_("module CFZ mean", m["Carfilzomib_mean"], 0.95, 0.03)
cmp_("module best comparator mean", max(m["comparator_means"].values()), 0.14, 0.03)
h = rows["HSPA5"]
cmp_("HSPA5 BTZ", h["Bortezomib_mean"], -0.41); cmp_("HSPA5 CFZ", h["Carfilzomib_mean"], 0.20)
cmp_("HSPA5 chloroquine", h["comparator_means"]["Chloroquine"], -0.53); cmp_("HSPA5 doxorubicin", h["comparator_means"]["Doxorubicin"], -0.72)
x = rows["HMOX1"]
cmp_("HMOX1 BTZ", x["Bortezomib_mean"], 2.69); cmp_("HMOX1 CFZ", x["Carfilzomib_mean"], 3.28); cmp_("HMOX1 aspirin", x["comparator_means"]["Aspirin"], 1.31)
cmp_("DDIT3 lines passing (BTZ)", rows["DDIT3"]["n_lines_pass_BTZ"], 2, 0)
cmp_("CDH5 lines passing (BTZ)", rows["CDH5"]["n_lines_pass_BTZ"], 4, 0)
cmp_("TJP1 lines passing (BTZ)", rows["TJP1"]["n_lines_pass_BTZ"], 2, 0)
cl = rows["CLDN5"]
chk.append(("CLDN5 up under both (mean>0)", [cl["Bortezomib_mean"], cl["Carfilzomib_mean"]], "both>0",
            "MATCH" if cl["Bortezomib_mean"] > 0 and cl["Carfilzomib_mean"] > 0 else "MISMATCH"))
chk.append(("HSPA5 fails", h["verdict"], "generic", "MATCH" if h["verdict"] == "generic" else "MISMATCH"))
chk.append(("HMOX1 fails (not 'specific')", x["verdict"], "not specific", "MATCH" if x["verdict"] != "specific" else "MISMATCH"))
chk.append(("n expressed genes 24h", R24["n_expressed"], "13.2-13.8k", "MATCH" if 13000 <= R24["n_expressed"] <= 14000 else "CHECK"))
print("\nINTEGRITY CHECK")
for c in chk:
    print("  ", c)
json.dump(chk, open(f"{outdir}/integrity_check.json", "w"), indent=1, default=str)
print("\nwritten to", outdir)
