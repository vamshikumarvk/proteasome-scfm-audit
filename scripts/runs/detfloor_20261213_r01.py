"""detfloor-20261213-r01 -- signal-injection detection floors for the negative results. CPU only. Paths hardcoded (no argv).
Items: (1) LonP1/UPRmt BTZ-CFZ module rule, (2) marker-catalogue 'generic' verdicts, (3) tier-1 ranking + protocol-confound control.
Item 4 (embeddings, PCA vs trained) NOT run here (1.35 GB per arm + tokens; see note).
Method: take the SAME pass rule the original script used, inject a known effect delta into the data, and report the smallest
delta passed with 80% power. Null world = random gene sets / random genes / bootstrap over units (what the data itself says noise is).
"""
import json, os, time, itertools
import numpy as np, pandas as pd

RUN = "detfloor-20261213-r01"
COUNTS = "gse217898/counts.txt.gz"
# input file is on branch `archive/full-tree` under results/t1r01/
T1 = "toxprobe_gf/tier1_atlas_v2/t1r01_ruleB_cell_scores.csv.gz"
OUT = f"detfloor/runs/results_{RUN}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
os.makedirs(OUT, exist_ok=False)
rng = np.random.default_rng(20261213)
LINES = ["PAE1", "PAE2", "iPSC_EC1", "iPSC_EC2"]
COMP = ["Aspirin", "Cyclophosphamide", "Lapatinib", "Chloroquine", "Sunitinib", "Doxorubicin"]
PIS = ["Bortezomib", "Carfilzomib"]
res = {"run_id": RUN}

raw = pd.read_csv(COUNTS, sep="\t", index_col=0).groupby(level=0).sum()
cpm = raw / raw.sum(0) * 1e6
L = np.log2(cpm + 1)
meta = pd.DataFrame([c.rsplit("_", 2) for c in raw.columns], columns=["line", "time", "drug"], index=raw.columns)
meta["drug"] = meta["drug"].str.capitalize().replace({"Dmso": "DMSO"}); meta["line"] = meta["line"].str.replace("-", "_")
col = lambda l, t, d: meta[(meta.line == l) & (meta.time == t) & (meta.drug == d)].index[0]

def effects(t, lines):
    return {(l, d): (L[col(l, t, d)] - L[col(l, t, "DMSO")]) for l in lines for d in PIS + COMP}

def pct_floor(power_by_delta, grid, target=0.8):
    ok = np.where(np.array(power_by_delta) >= target)[0]
    return float(grid[ok[0]]) if len(ok) else None

# ================= ITEM 1: LonP1/UPRmt rule =================
MODULE = ["HSPD1", "HSPE1", "HSPA9", "CLPP", "LONP1", "YME1L1", "SPG7", "HTRA2", "ATF5", "TRAP1"]
dm = [col(l, "24", "DMSO") for l in LINES]
expr = cpm.index[cpm[dm].mean(1) >= 1]
F = effects("24", LINES)
DD = np.stack([F[(l, "Bortezomib")].loc[expr].values - F[(l, "Carfilzomib")].loc[expr].values for l in LINES])  # lines x genes
gidx = {g: i for i, g in enumerate(expr)}
mi = [gidx[g] for g in MODULE]
Dobs = DD[:, mi].mean(1)
NR = 5000
sets = np.stack([rng.choice(len(expr), 10, replace=False) for _ in range(NR)])
Dr = np.stack([DD[:, s].mean(1) for s in sets], 1)  # lines x sets
thr95 = float(np.percentile(Dr.mean(0), 95))
grid = np.round(np.arange(0, 2.0001, 0.02), 2)
def rule(D, thr):  # D: lines x sets
    return ((D > 0).sum(0) >= 3) & (D.mean(0) > 0) & (D.mean(0) >= thr)
pw_all = [float(rule(Dr + d, thr95).mean()) for d in grid]
mask3 = np.array([1, 1, 0, 1.0])[:, None]  # BTZ-specific effect absent where BTZ is a global non-response (iPSC_EC1)
pw_3 = [float(rule(Dr + d * mask3, thr95).mean()) for d in grid]
# deterministic: margin the real module would have needed (uniform delta, all 4 lines)
def need(Dv):
    m_mean = thr95 - Dv.mean()
    m_lines = np.sort(-Dv)[2]  # 3rd smallest of -D_l: delta must exceed it so >=3 lines positive
    return float(max(m_mean, m_lines, 0))
res["item1_lonp1"] = {
    "n_random_sets": NR, "module_size": len(MODULE), "random_set_mean_D_95pct_threshold": thr95,
    "observed_D_per_line": dict(zip(LINES, map(float, Dobs))), "observed_mean_D": float(Dobs.mean()),
    "null_false_pass_rate(delta=0)": pw_all[0],
    "floor_delta80_all4lines_log2": pct_floor(pw_all, grid), "floor_delta80_3lines_no_iPSC_EC1_log2": pct_floor(pw_3, grid),
    "power_at": {str(d): [pw_all[list(grid).index(d)], pw_3[list(grid).index(d)]] for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.76, 1.0)},
    "margin_the_real_module_would_have_needed_uniform_delta": need(Dobs),
    "note": "delta = extra BTZ-minus-CFZ module log2 difference ABOVE what random gene sets show (which already absorbs CFZ being globally stronger)."}

# ================= ITEM 2: marker catalogue generic verdicts =================
GENES = ["DDIT3", "HSPA5", "EIF2AK3", "ERN1", "ICAM1", "CASP8", "RIPK1", "RIPK3", "MLKL", "BCL2", "MAP1LC3B", "TJP1", "CDH5", "HMOX1", "CLDN5", "OCLN"]
PSM = [f"PSMA{i}" for i in range(1, 8)] + [f"PSMB{i}" for i in range(1, 8)] + [f"PSMC{i}" for i in range(1, 7)] + [f"PSMD{i}" for i in range(1, 15)]
def marker_floor(t, lines):
    samp = meta[meta.time == t].index
    ex = cpm.index[(cpm[samp] > 1).sum(1) >= len(samp) / 2]
    Ft = effects(t, lines)
    ex = [g for g in ex]
    E = {d: np.stack([Ft[(l, d)].loc[ex].values for l in lines]) for d in PIS + COMP}  # lines x genes
    fmax = np.max([E[c] for c in COMP], 0); fmin = np.min([E[c] for c in COMP], 0)
    k = len(lines)  # pass needs >=3 lines (3 of 4, 3 of 3)
    out = {}
    for d in PIS:
        up = np.sort(np.maximum(np.maximum(fmax, 0) - E[d], 0), 0)[2]      # extra up-margin so >=3 lines pass up
        dn = np.sort(np.maximum(E[d] - np.minimum(fmin, 0), 0), 0)[2]
        out[d] = {"up": up, "down": dn}
    lvl = np.log2(cpm.loc[ex, meta[(meta.time == t)].index].mean(1).values + 1)
    return ex, out, lvl, E, fmax, fmin
ex, mo, lvl, E24, fmax, fmin = marker_floor("24", LINES)
q = np.quantile(lvl, [0.25, 0.5, 0.75]); bins = np.digitize(lvl, q)
res["item2_markers_24h"] = {"n_expressed": len(ex), "ensemble_floor_by_drug": {}, "per_gene": {}}
for d in PIS:
    for dr in ("up", "down"):
        v = mo[d][dr]
        res["item2_markers_24h"]["ensemble_floor_by_drug"][f"{d}_{dr}"] = {
            "median_required_margin": float(np.median(v)), "delta80_required_margin": float(np.quantile(v, 0.8)),
            "delta80_by_expr_quartile": [float(np.quantile(v[bins == b], 0.8)) for b in range(4)]}
res["item2_markers_24h"]["expr_quartile_cuts_log2cpm"] = q.tolist()
gi = {g: i for i, g in enumerate(ex)}
for g in GENES:
    if g not in gi: res["item2_markers_24h"]["per_gene"][g] = "not expressed"; continue
    i = gi[g]
    res["item2_markers_24h"]["per_gene"][g] = {"expr_quartile": int(bins[i]), **{f"{d}_{dr}_needed": round(float(mo[d][dr][i]), 2) for d in PIS for dr in ("up", "down")}}
# modules (random sets of non-PSM genes), size 10 and 34
psm_in = [g for g in PSM if g in gi]
nonpsm = np.array([i for g, i in gi.items() if g not in set(PSM)])
mod_fl = {}
for k in (10, 34):
    for d in PIS:
        for dr in ("up", "down"):
            req = []
            for _ in range(3000):
                s = rng.choice(nonpsm, k, replace=False)
                e = E24[d][:, s].mean(1); fx = np.max([E24[c][:, s].mean(1) for c in COMP], 0); fn = np.min([E24[c][:, s].mean(1) for c in COMP], 0)
                r = np.sort(np.maximum(np.maximum(fx, 0) - e, 0))[2] if dr == "up" else np.sort(np.maximum(e - np.minimum(fn, 0), 0))[2]
                req.append(r)
            mod_fl[f"k{k}_{d}_{dr}"] = float(np.quantile(req, 0.8))
res["item2_markers_24h"]["module_floor_delta80"] = mod_fl
ex7, mo7, lvl7, *_ = marker_floor("72", ["PAE2", "iPSC_EC1", "iPSC_EC2"])
res["item2_markers_72h_3lines"] = {f"{d}_{dr}": float(np.quantile(mo7[d][dr], 0.8)) for d in PIS for dr in ("up", "down")}

# ================= ITEM 3: tier-1 ranking + protocol-confound control =================
obs = pd.read_csv(T1); obs["unit"] = obs.dataset.astype(str) + "|" + obs.donor.astype(str)
KEY = {"brain(walchli)": ["brain_capillary_EC_walchli"], "brain(census mixed)": ["brain_EC_mixed_vessel"], "lung": ["lung_capillary_EC"], "PBMC": ["PBMC_T", "PBMC_B", "PBMC_mono"]}
MINC, NB = 50, 1000
def shift(df):
    m = df.groupby("assay").score.agg(["mean", "size"]); m = m[m["size"] >= MINC]
    return np.nan if len(m) < 2 else float(max(abs(a - b) for a, b in itertools.combinations(m["mean"].values, 2)))
r3 = {"ranking_design_floor": {"n3_min_p_one_sided": 1 / 6, "n4_min_p": 1 / 24,
      "note": "with 3 cell types only 6 orderings exist: no effect size, however large, can give p<0.05. Analytic, no data."}}
gridg = np.round(np.arange(0, 1.5001, 0.01), 2)
for s in ["B_load", "B_ratio", "genecount", "stress"]:
    T = {k: obs[obs.group.isin(g)][["unit", "assay", s]].rename(columns={s: "score"}) for k, g in KEY.items()}
    bm, bs, pt_mean, pt_shift = {}, {}, {}, {}
    for k, d in T.items():
        d = d.reset_index(drop=True); units = d.unit.unique(); idx = {u: g.index.values for u, g in d.groupby("unit")}
        pt_mean[k] = float(d.score.mean()); pt_shift[k] = shift(d); bm[k] = []; bs[k] = []
        for _ in range(NB):
            rows = np.concatenate([idx[u] for u in rng.choice(units, len(units))]); b = d.loc[rows]
            bm[k].append(b.score.mean()); bs[k].append(shift(b))
        bm[k] = np.array(bm[k]); bs[k] = np.array(bs[k])
    se = {k: float(bm[k].std()) for k in T}
    ent = {"group_mean": pt_mean, "unit_bootstrap_se_of_mean": se, "within_type_assay_shift_point": pt_shift,
           "shift_q95_boot": {k: (None if np.isnan(bs[k]).all() else float(np.nanquantile(bs[k], .95))) for k in T}, "pairs": {}}
    for a, b in itertools.combinations(T, 2):
        if a.startswith("brain") and b.startswith("brain"): continue
        order_mde = 2.486 * float(np.hypot(se[a], se[b]))  # one-sided alpha .05, 80% power, normal approx: gap needed for sampling noise alone
        qa, qb = ent["shift_q95_boot"][a], ent["shift_q95_boot"][b]
        if qa is None or qb is None:
            ent["pairs"][f"{a} vs {b}"] = {"order_mde_sampling_only": order_mde, "protocol_control_floor": "not computable (one assay: shift untestable, control fails by default)"}
            continue
        thr = max(qa, qb)
        pw = [float((np.abs(bm[a] + dl - bm[b]) > thr).mean()) for dl in gridg]
        ent["pairs"][f"{a} vs {b}"] = {"observed_gap": abs(pt_mean[a] - pt_mean[b]), "order_mde_sampling_only": order_mde,
                                       "protocol_threshold_q95_max_shift": thr, "protocol_control_floor_delta80": pct_floor(pw, gridg)}
    r3[s] = ent
res["item3_tier1"] = r3
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float)); print("OUT", OUT)
