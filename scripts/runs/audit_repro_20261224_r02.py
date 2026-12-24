"""audit-repro-20261224-r02 (supersedes audit-repro-20261213-r01; original kept in scripts/runs/superseded/ and results/audit_repro/) -- re-derives the numbers of the lost cloud audit (audit-20261213-r01..r06) from files.

Standalone: does not import gf_analysis / toxprobe. Run as a notebook cell or `python audit_repro_20261213_r01.py`.
Paths are HARDCODED defaults below; override ONLY through environment variables (never argv: Colab passes -f).

Inputs (all produced earlier, none created here):
  BASE/data/cells.parquet, BASE/data/tokens.npz, BASE/data/recipe.json        83,969 cells, Geneformer tokens
  BASE/emb/trained/*.npz, BASE/emb/random/*.npz                                per cell line x plate, layers [0,4,8,12,16,17,18]
     (alternative: AUDIT_REPRO_L17_TRAINED / AUDIT_REPRO_L17_RANDOM = flat npz with keys ci, emb(83969,1152), fp)
  ACT = activity_and_escapers.csv from the headline run (lenient 'keep' filter; plain ixazomib excluded by name)
  SCORES = tahoe_data/scores_cap20.npz   per-cell axis/severity/inflammatory scores cached by step28
  AUDIT = pair_audit.json                same-target map (for the step28 null)
Output: OUT/results.json  (default <repo>/results/audit_repro/results.json)

What it reproduces (each block states how it compares to the numbers quoted in the audit note):
  A  headline gap_resid (trained L17 / random-init L17 / PCA-50), point estimates
  B  well-level label permutation (9 same-mechanism vs 21 cross-mechanism WELL pairs): trained, PCA-50, random-init
  C  same-plate DMSO-vs-DMSO well leakage (AUROC trained vs PCA-50 vs random-init vs gene-count), twin-plate same-drug AUROC,
     and the MEK pair itself under the same pipeline
  D  independent-vehicle cosine gap (drug A subtracts DMSO well 1, drug B subtracts DMSO well 2) vs the shared vehicle
  E  step28 re-run from the cached per-cell scores: bortezomib vs ixazomib citrate matched proteotoxic offset (cell_type-matched,
     because the two drugs sit on disjoint plates), a null that EXCLUDES the test pair, and the inflammatory decoupling table
"""
import os, sys, json, time, hashlib, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)) if "__file__" in globals() else None
import wellstats_20261224_r01 as WS
import embcheck_20261224 as EC
import pcautil_20261224 as PU
import runguard_20261224 as RG
import provenance_20261224 as PV
warnings.filterwarnings("ignore")

INCLUDE_INERT = os.environ.get("AUDIT_REPRO_INCLUDE_INERT") == "1"   # sensitivity: treat plain ixazomib as an ordinary proteasome-inhibitor arm
ONLY_STATS = os.environ.get("AUDIT_REPRO_ONLY_AB") == "1"            # stop after blocks A/B/B2 (skips leakage, vehicle and step28 blocks)
RUN = RG.run_id("audit-repro-20261224-r02", INCLUDE_INERT, ONLY_STATS)   # distinct id and default folder per mode
BASE = Path(os.environ.get("AUDIT_REPRO_BASE", r"colab_upload\toxprobe_gf"))
ACT = Path(os.environ.get("AUDIT_REPRO_ACT", str(BASE / "results_boot1000" / "activity_and_escapers.csv")))
SCORES = Path(os.environ.get("AUDIT_REPRO_SCORES", r"tahoe_data\scores_cap20.npz"))
AUDIT = Path(os.environ.get("AUDIT_REPRO_AUDIT", r"tahoe_data\pair_audit.json"))
SAVED = Path(os.environ.get("AUDIT_REPRO_SAVED", str(BASE / "results_boot1000" / "results.json")))   # headline run, for comparison only
OUT = Path(os.environ.get("AUDIT_REPRO_OUT", str(Path("results") / RUN)))
FLAT_T = os.environ.get("AUDIT_REPRO_L17_TRAINED"); FLAT_R = os.environ.get("AUDIT_REPRO_L17_RANDOM")
N_PERM = int(os.environ.get("AUDIT_REPRO_NPERM", "20000"))
LAYER, VEH, INERT, SEED = 17, "DMSO_TF", "Ixazomib", 0
PAIRS = [("Bortezomib", "Ixazomib citrate", "dose", "same_mech"), ("Binimetinib", "Trametinib", "plate", "same_mech"),
         ("Bortezomib", "Pimitespib", "plate", "cross_mech"), ("Bortezomib", "Binimetinib", "plate", "cross_mech"),
         ("Bortezomib", "Trametinib", "plate", "cross_mech"), ("Ixazomib citrate", "Binimetinib", "plate", "cross_mech"),
         ("Ixazomib citrate", "Trametinib", "plate", "cross_mech"), ("Pimitespib", "Binimetinib", "plate", "cross_mech"),
         ("Pimitespib", "Trametinib", "plate", "cross_mech"), ("Bortezomib", INERT, "plate", "descriptive_inert")]
if INCLUDE_INERT:
    # SENSITIVITY DESIGN (not the headline): plain ixazomib is treated as an ordinary proteasome-inhibitor arm. It enters the distress axis, is paired
    # same-mechanism with bortezomib and ixazomib citrate, and cross-mechanism with the MEK and HSP90 drugs (six drugs, classes 3/2/1).
    PAIRS = [x for x in PAIRS if x[3] != "descriptive_inert"] + [
        ("Bortezomib", INERT, "plate", "same_mech"), ("Ixazomib citrate", INERT, "dose", "same_mech"),
        (INERT, "Binimetinib", "plate", "cross_mech"), (INERT, "Trametinib", "plate", "cross_mech"), (INERT, "Pimitespib", "plate", "cross_mech")]
OUT = RG.prepare_out(OUT, overwrite=os.environ.get("AUDIT_REPRO_OVERWRITE") == "1")   # refuses a folder that already holds results
R = {"run_id": RUN, "mode": {"include_plain_ixazomib": INCLUDE_INERT, "only_ab": ONLY_STATS}, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": {}, "status": {}}
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def fp(p):
    p = Path(p); return {"file": p.name, "bytes": p.stat().st_size}      # file name only: results files must not carry local paths

# ------------------------------------------------------------------ load
cells = pd.read_parquet(BASE / "data" / "cells.parquet")
rec = json.loads((BASE / "data" / "recipe.json").read_text()); SPEC = rec["extra"]["specials"]
R["inputs"]["cells"] = fp(BASE / "data" / "cells.parquet") | {"n": len(cells)}
R["inputs"]["recipe_fingerprint_tokens"] = rec["fingerprint"]
# ---- embedding identity: the fingerprint inside every embedding file must equal the fingerprint of a PINNED, self-consistent recipe
from recipe import PreprocessingRecipe
from dataclasses import replace as _dc_replace
REPO = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()
PINNED_REVISION = "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5"          # Geneformer-V2-316M revision used for every reported run
def load_pinned(path):
    d = json.loads(Path(path).read_text()); want = d.pop("fingerprint"); r = PreprocessingRecipe(**d)
    if r.fingerprint != want: raise SystemExit(f"{path}: stored fingerprint {want} does not match recipe contents ({r.fingerprint})")
    return r
RECIPE_TR_PATH = Path(os.environ.get("AUDIT_REPRO_RECIPE_TRAINED", REPO / "metadata" / "trained_run_recipe.json")); REC_TR = load_pinned(RECIPE_TR_PATH)
RECIPE_RD_PATH = Path(os.environ.get("AUDIT_REPRO_RECIPE_RANDOM", REPO / "metadata" / "random_run_recipe.json")); REC_RD = load_pinned(RECIPE_RD_PATH)
REC_TOK = load_pinned(BASE / "data" / "recipe.json")
if REC_TR.random_init or not REC_RD.random_init: raise SystemExit("pinned recipes: trained must have random_init=False and random must have random_init=True")
for r_, n_ in ((REC_TR, "trained"), (REC_RD, "random")):
    if not str(r_.checkpoint).endswith("@" + PINNED_REVISION): raise SystemExit(f"{n_} recipe checkpoint {r_.checkpoint} is not the pinned revision {PINNED_REVISION}")
    if LAYER not in (r_.extra or {}).get("layers", []): raise SystemExit(f"{n_} recipe does not list layer {LAYER}")
_dc_replace(REC_RD, random_init=False).assert_same(REC_TR, what="random-init control vs trained")
_dc_replace(REC_TR, fp16=REC_TOK.fp16).assert_same(REC_TOK, what="trained run vs tokenised input")
R["provenance"] = PV.collect(__file__ if "__file__" in globals() else None, extra_files=[RECIPE_TR_PATH, RECIPE_RD_PATH, BASE / "data" / "recipe.json"])
R["inputs"]["pinned_recipes"] = {"trained": REC_TR.fingerprint, "random": REC_RD.fingerprint, "tokens": REC_TOK.fingerprint, "checkpoint_revision": PINNED_REVISION}
check_coverage, check_finite, check_rows, check_shape = EC.check_coverage, EC.check_rows, EC.check_rows, EC.check_shape   # check_finite kept as an alias: now also rejects all-zero rows
EMB_DIM = 1152          # Geneformer V2-316M hidden size (REPRODUCE.md); a different width means different or damaged embeddings
LC_MAX = None if os.environ.get("AUDIT_REPRO_LAYER_CHECK_ALL") == "1" else 12      # default: spot check of 12 evenly spaced shards; =1 checks every shard
def load_flat(f, want_fp=None, run=None):
    z = np.load(f); ci, emb, fp_ = z["ci"], z["emb"], str(z["fp"])      # each array is decompressed ONCE and reused below
    nm = f"flat embedding {Path(f).name}"
    if "layer" in z.files and int(z["layer"]) != LAYER: raise SystemExit(f"{nm}: file declares layer {int(z['layer'])}, expected {LAYER}")
    EC.check_dim(emb, 2, EMB_DIM, nm); check_shape(ci, emb, nm); check_coverage(ci, len(cells), nm)
    a = np.zeros(emb.shape, np.float32); a[ci] = emb; check_finite(a, nm)
    if want_fp and fp_ != want_fp: raise SystemExit(f"{Path(f).name}: fingerprint {fp_} != expected {want_fp}")
    # a flat file has no layer tag and all layers share one fingerprint: verify the layer against the layer-indexed shards
    lc = EC.check_flat_layer(f, BASE / "emb" / run, LAYER, LC_MAX, n_cells=len(cells), expected_dim=EMB_DIM, flat_arrays=(ci, emb))
    return a, fp_, lc
def load_dir(d, want_fp=None):
    arr, fps, seen = None, set(), []
    for f in sorted(Path(d).glob("*.npz")):
        if f.name.endswith(".tmp.npz"): continue
        z = np.load(f); layers_ = list(z["layers"]); li = layers_.index(LAYER); cix, semb = z["cell_index"], z["emb"]   # one decompression each
        EC.check_dim(semb, 3, EMB_DIM, f.name); check_shape(cix, semb, f.name)
        if semb.shape[1] != len(layers_): raise SystemExit(f"{f.name}: {semb.shape[1]} layer slots for {len(layers_)} listed layers")
        if arr is None: arr = np.zeros((len(cells), semb.shape[-1]), np.float32)
        arr[cix] = semb[:, li]; fps.add(str(z["fingerprint"])); seen.append(np.asarray(cix).ravel())
    if arr is None: raise SystemExit(f"no embedding shards in {d}")
    check_coverage(np.concatenate(seen), len(cells), f"embedding shards in {d}"); check_finite(arr, f"embeddings in {d}")
    if len(fps) != 1: raise SystemExit(f"{d}: shards carry {len(fps)} different fingerprints: {sorted(fps)}")
    if want_fp and fps != {want_fp}: raise SystemExit(f"{d}: fingerprint {sorted(fps)} != pinned recipe {want_fp}")
    return arr, ",".join(sorted(fps))
if FLAT_T:
    E_tr, fp_tr, lc_tr = load_flat(FLAT_T, REC_TR.fingerprint, "trained"); E_rd, fp_rd, lc_rd = load_flat(FLAT_R, REC_RD.fingerprint, "random")
    R["inputs"]["flat_layer_check"] = {"trained": lc_tr, "random": lc_rd}
else:
    E_tr, fp_tr = load_dir(BASE / "emb" / "trained", REC_TR.fingerprint); E_rd, fp_rd = load_dir(BASE / "emb" / "random", REC_RD.fingerprint)
R["inputs"]["embedding_fingerprints"] = {"trained": fp_tr, "random": fp_rd}
log("embeddings", E_tr.shape, fp_tr, fp_rd)

z = np.load(BASE / "data" / "tokens.npz"); ids, vals, off = z["ids"], z["vals"], z["offsets"]
keep = np.ones(len(ids), bool); keep[off[:-1]] = False; keep[off[1:] - 1] = False
assert (ids[off[:-1]] == SPEC["cls"]).all() and (ids[off[1:] - 1] == SPEC["eos"]).all()
indptr = np.zeros(len(cells) + 1, np.int64); indptr[1:] = np.cumsum(np.diff(off) - 2)
X = sp.csr_matrix((vals[keep].astype(np.float32), ids[keep].astype(np.int32), indptr), shape=(len(cells), int(ids.max()) + 1)); X.sort_indices()
det = np.asarray((X > 0).mean(0)).ravel() >= 0.05
Xg = X[:, det].tocsr(); del X, z, ids, vals
R["inputs"]["data_space_genes"] = int(det.sum())
E_pca, R["inputs"]["pca"] = PU.centered_pca(Xg, 50, SEED)   # centred PCA-50 only; no uncentred fallback exists
log("PCA", R["inputs"]["pca"])

# ------------------------------------------------------------------ design (same definitions as gf_analysis.py)
key = cells.cell_line + "|" + cells.plate + "|" + cells.drug
codes, names = pd.factorize(key, sort=True)
cond = pd.Series(names).str.split("|", expand=True); cond.columns = ["cell_line", "plate", "drug"]
cond["n"] = np.bincount(codes); first = pd.Series(np.arange(len(cells))).groupby(codes).first()
cond["dose_uM"] = cells.dose_uM.values[first.values]
vidx = {(r.cell_line, r.plate): i for i, r in cond.iterrows() if r.drug == VEH}
cond["veh"] = [vidx.get((r.cell_line, r.plate), -1) for r in cond.itertuples()]
drug_conds = np.flatnonzero((cond.drug != VEH).values & (cond.veh >= 0).values)
def mean_op(mask):
    rows = np.flatnonzero(mask); G = sp.csr_matrix((np.ones(rows.size), (codes[mask], rows)), shape=(len(cond), len(cells)))
    n = np.asarray(G.sum(1)).ravel(); return sp.diags(np.where(n > 0, 1 / np.maximum(n, 1), 0)) @ G
M = mean_op(np.ones(len(cells), bool))
def dense(a): return np.asarray(a.todense()) if sp.issparse(a) else np.asarray(a)
def deltas(E):
    mu = dense(M @ E); return mu[drug_conds] - mu[cond.veh.values[drug_conds]]
act = pd.read_csv(ACT)
assert len(act) == len(drug_conds) and (act.cond.values == drug_conds).all(), "activity csv not aligned with Design"
active = act.active.values if INCLUDE_INERT else (act.active.values & (act.drug.values != INERT))
pos = {c: k for k, c in enumerate(drug_conds)}; a_ = act.set_index("cond")
rows = []
for da, db, match, role in PAIRS:
    A = act[act.drug == da]; B = act[act.drug == db]
    m = A.merge(B, on=["cell_line", "plate"] if match == "plate" else ["cell_line", "dose_uM"], suffixes=("_a", "_b"))
    for r in m.itertuples():
        both = bool(a_.loc[r.cond_a, "active"] and a_.loc[r.cond_b, "active"])
        if role != "descriptive_inert" and not both: continue
        pa = r.plate if match == "plate" else r.plate_a; pb = r.plate if match == "plate" else r.plate_b
        rows.append(dict(pair=f"{da} | {db}", drug_a=da, drug_b=db, well_a=WS.well_id(da, pa), well_b=WS.well_id(db, pb), role=role, match=match, cell_line=r.cell_line, plate_a=pa, plate_b=pb,
                         well=(r.plate if match == "plate" else f"{pa}/{pb}"), ca=r.cond_a, cb=r.cond_b, ka=pos[r.cond_a], kb=pos[r.cond_b]))
units = pd.DataFrame(rows); head = units[units.role != "descriptive_inert"].reset_index(drop=True)
R["inputs"]["units"] = {"total": len(units), "headline": len(head), "by_pair": units.groupby("pair").size().to_dict()}
def cosr(A, B): return (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
def axis(Dl):
    U = Dl[active] / (np.linalg.norm(Dl[active], axis=1, keepdims=True) + 1e-12); u = U.mean(0); return u / (np.linalg.norm(u) + 1e-12)
REPS = {"trained_L17": E_tr, "random_L17": E_rd, "pca50": E_pca}
DL = {k: deltas(v) for k, v in REPS.items()}; U = {k: axis(v) for k, v in DL.items()}
def perp(Dl, u): return Dl - np.outer(Dl @ u, u)
def gap_from(Da, Db, u, t):
    cs = cosr(Da[t.ka.values], Db[t.kb.values]); return cs
log("design ready", len(units), "units")

# ------------------------------------------------------------------ A headline
saved = json.loads(SAVED.read_text())["reps"] if SAVED.exists() else {}
A_out = {}
for k, name in [("trained_L17", "gf_trained@17/raw"), ("random_L17", "gf_random@17/raw"), ("pca50", "pca50/raw")]:
    Dl = DL[k]; Dp = perp(Dl, U[k])
    cs = cosr(Dl[head.ka.values], Dl[head.kb.values]); cr = cosr(Dp[head.ka.values], Dp[head.kb.values])
    s = (head.role == "same_mech").values; x = (head.role == "cross_mech").values
    A_out[k] = {"same_cos": float(cs[s].mean()), "cross_cos": float(cs[x].mean()), "mech_gap": float(cs[s].mean() - cs[x].mean()),
                "same_resid": float(cr[s].mean()), "cross_resid": float(cr[x].mean()), "gap_resid": float(cr[s].mean() - cr[x].mean()),
                "saved_gap_resid": saved.get(name, {}).get("mech_gap_resid"), "saved_mech_gap": saved.get(name, {}).get("mech_gap")}
    A_out[k]["abs_diff_gap_resid_vs_saved"] = (abs(A_out[k]["gap_resid"] - A_out[k]["saved_gap_resid"]) if A_out[k]["saved_gap_resid"] is not None else None)
R["A_headline_point_estimates"] = A_out; log("A", {k: round(v["gap_resid"], 4) for k, v in A_out.items()})

# ------------------------------------------------------------------ B well-level permutation
def well_table(Dl, u):
    Dp = perp(Dl, u); out = []
    for (pair, well), t in head.groupby(["pair", "well"]):
        assert t.well_a.nunique() == 1 and t.well_b.nunique() == 1
        a = Dp[t.ka.values].mean(0); b = Dp[t.kb.values].mean(0)
        a0 = Dl[t.ka.values].mean(0); b0 = Dl[t.kb.values].mean(0)
        out.append(dict(pair=pair, well=well, well_a=t.well_a.iloc[0], well_b=t.well_b.iloc[0], drug_a=t.drug_a.iloc[0], drug_b=t.drug_b.iloc[0], role=t.role.iloc[0], n_lines=len(t),
                        cos_resid=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), cos=float(a0 @ b0 / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))))
    return pd.DataFrame(out)
rng = np.random.default_rng(SEED); B_out = {}; WT = {}
for k in REPS:
    w = well_table(DL[k], U[k]); WT[k] = w; lab = (w.role == "same_mech").values
    for col in ("cos_resid", "cos"):
        v = w[col].values; T = v[lab].mean() - v[~lab].mean(); cnt = 0
        for _ in range(N_PERM):
            p = rng.permutation(lab); cnt += (v[p].mean() - v[~p].mean()) >= T
        B_out.setdefault(k, {})[col] = {"T_same_minus_cross": float(T), "p_one_sided": float((cnt + 1) / (N_PERM + 1)), "n_same": int(lab.sum()), "n_cross": int((~lab).sum()),
                                        "mean_same": float(v[lab].mean()), "mean_cross": float(v[~lab].mean())}
tr, pc = WT["trained_L17"], WT["pca50"]; same = (tr.role == "same_mech").values
B_out["pca_ge_trained_in_same_wells_cos_resid"] = {"count": int((pc.cos_resid.values[same] >= tr.cos_resid.values[same]).sum()), "of": int(same.sum())}
B_out["n_perm"] = N_PERM; B_out["wells_table"] = {k: v.round(4).to_dict("records") for k, v in WT.items()}
B_out["status"] = ("SUPERSEDED: pair-level label permutation treats well pairs that share physical wells as exchangeable (anti-conservative). "
                   "Kept to reproduce audit-repro-20261213-r01; see B2 below.")
# ---- B2: shared-well-aware statistics (drug-level exact permutation; bootstrap resampling physical wells)
MECH = {"Bortezomib": "PI", "Ixazomib citrate": "PI", "Binimetinib": "MEK", "Trametinib": "MEK", "Pimitespib": "HSP90"} | ({INERT: "PI"} if INCLUDE_INERT else {})
B2 = {}
for k in REPS:
    w = WT[k]; v = w.cos_resid.values; sm = (w.role == "same_mech").values
    B2[k] = {"drug_label_permutation": WS.drug_label_permutation(v, w.drug_a, w.drug_b, MECH),
             "shared_well_bootstrap": WS.shared_well_bootstrap(v, sm, w.well_a, w.well_b, n_boot=5000, seed=SEED),
             "n_physical_wells": int(pd.concat([w.well_a, w.well_b]).nunique()), "n_well_pairs": int(len(w))}
R["B2_shared_well_statistics"] = B2; log("B2", {k: (B2[k]["drug_label_permutation"]["p_one_sided"], B2[k]["shared_well_bootstrap"]["ci95"]) for k in REPS})
R["B_well_level_permutation"] = B_out; log("B", {k: B_out[k]["cos_resid"] for k in REPS})
if ONLY_STATS or INCLUDE_INERT:
    R["status"]["partial"] = "blocks A, B and B2 only (leakage, vehicle and step28 blocks skipped by AUDIT_REPRO_ONLY_AB / AUDIT_REPRO_INCLUDE_INERT)"
    _txt = json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); PV.assert_no_local_paths(_txt, "r02 results"); RG.atomic_write_text(OUT / "results.json", _txt); log("wrote partial", OUT / "results.json"); sys.exit(0)

# ------------------------------------------------------------------ C leakage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
lg = np.column_stack([np.log(cells.gene_count.values.astype(float)), np.log(cells.tscp_count.values.astype(float))])
vref = np.where(cells.drug.values == VEH, codes, cond.veh.values[codes])
def centred(E): return E - dense(M @ E)[vref]
FEATS = {"trained": centred(E_tr), "pca50": centred(E_pca), "random": centred(E_rd), "gene_count": centred(lg)}
grp = cells.cell_line.values
def auroc(idx, y, F):
    g = grp[idx]; k = min(5, len(np.unique(g)))
    if k < 2: return None
    p = np.zeros(len(idx))
    for a, b in GroupKFold(k).split(idx, y, g):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)); c.fit(F[idx[a]], y[a]); p[b] = c.predict_proba(F[idx[b]])[:, 1]
    return float(roc_auc_score(y, p))
def run_set(idx, y): return {n: auroc(idx, y, F) for n, F in FEATS.items()}
C_out = {"dmso_vs_dmso": {}, "twin_plate_same_drug": {}, "mek_pair_plate_matched": None}
dm = (cells.drug == VEH).values
for pl in sorted(cells.plate.unique()):
    sub = np.flatnonzero(dm & (cells.plate.values == pl)); s = cells["sample"].values[sub]; u_ = sorted(set(s)); assert len(u_) == 2
    C_out["dmso_vs_dmso"][pl] = run_set(sub, (s == u_[1]).astype(float)) | {"n_cells": int(len(sub))}
    log("C dmso", pl, {k: round(v, 3) for k, v in C_out["dmso_vs_dmso"][pl].items() if k != "n_cells"})
def mean_over(d): return {n: float(np.mean([v[n] for v in d.values() if v.get(n) is not None])) for n in FEATS}
C_out["dmso_vs_dmso_mean_over_plates"] = mean_over(C_out["dmso_vs_dmso"])
for dr in ("Binimetinib", "Trametinib"):
    for p1, p2 in [("plate1", "plate10"), ("plate2", "plate11"), ("plate3", "plate12")]:
        m1 = (cells.drug.values == dr) & (cells.plate.values == p1); m2 = (cells.drug.values == dr) & (cells.plate.values == p2)
        idx = np.flatnonzero(m1 | m2); y = m2[idx].astype(float)
        C_out["twin_plate_same_drug"][f"{dr}:{p1}-vs-{p2}"] = run_set(idx, y) | {"n_cells": int(len(idx))}
C_out["twin_plate_mean"] = mean_over(C_out["twin_plate_same_drug"])
t = head[head.pair == "Binimetinib | Trametinib"]
ia = np.flatnonzero(np.isin(codes, drug_conds[t.ka.values])); ib = np.flatnonzero(np.isin(codes, drug_conds[t.kb.values]))
C_out["mek_pair_plate_matched"] = run_set(np.r_[ia, ib], np.r_[np.ones(len(ia)), np.zeros(len(ib))]) | {"n_cells": int(len(ia) + len(ib)), "n_lines": int(t.cell_line.nunique())}
C_out["margin_trained_minus_pca"] = {"dmso_vs_dmso": C_out["dmso_vs_dmso_mean_over_plates"]["trained"] - C_out["dmso_vs_dmso_mean_over_plates"]["pca50"],
                                      "mek_pair": C_out["mek_pair_plate_matched"]["trained"] - C_out["mek_pair_plate_matched"]["pca50"]}
R["C_well_leakage"] = C_out; log("C done", C_out["margin_trained_minus_pca"])

# ------------------------------------------------------------------ D independent vehicle
wk = (cells.cell_line + "|" + cells.plate + "|" + cells["sample"]).values
dmw = np.flatnonzero(dm); wc, wn = pd.factorize(wk[dmw], sort=True)
G = sp.csr_matrix((np.ones(len(dmw)), (wc, dmw)), shape=(len(wn), len(cells))); n_w = np.asarray(G.sum(1)).ravel()
Wm = sp.diags(1 / n_w) @ G; wname = {n: i for i, n in enumerate(wn)}
samp_by = cells[dm].groupby(["cell_line", "plate"])["sample"].apply(lambda s: sorted(set(s))).to_dict()
def indep_units():
    r = []
    for t in head.itertuples():
        sa = samp_by.get((t.cell_line, t.plate_a)); sb = samp_by.get((t.cell_line, t.plate_b))
        if not sa or not sb or len(sa) < 2 or len(sb) < 2: continue
        ia = wname.get(f"{t.cell_line}|{t.plate_a}|{sa[0]}"); ib = wname.get(f"{t.cell_line}|{t.plate_b}|{sb[1]}")
        if ia is None or ib is None or n_w[ia] < 5 or n_w[ib] < 5: continue
        r.append((t.Index, ia, ib))
    return r
iu = indep_units(); hi = np.array([x[0] for x in iu]); wa = np.array([x[1] for x in iu]); wb = np.array([x[2] for x in iu])
D_out = {"n_units_headline": len(head), "n_units_with_two_vehicle_wells": len(iu)}
Dreps = dict(REPS) | {"expression_log1p": Xg}
for k, E in Dreps.items():
    mu = dense(M @ E); Vw = dense(Wm @ E); ca = head.ca.values[hi]; cb = head.cb.values[hi]
    Dl_all = DL[k] if k in DL else deltas(E)
    u = U[k] if k in U else axis(Dl_all)
    ha = head.iloc[hi]; s = (ha.role == "same_mech").values; x = ~s
    sh_a = Dl_all[ha.ka.values]; sh_b = Dl_all[ha.kb.values]
    in_a = mu[ca] - Vw[wa]; in_b = mu[cb] - Vw[wb]
    def stats(A, B):
        cs = cosr(A, B); cr = cosr(perp(A, u), perp(B, u))
        return {"mech_gap": float(cs[s].mean() - cs[x].mean()), "gap_resid": float(cr[s].mean() - cr[x].mean())}
    D_out[k] = {"shared": stats(sh_a, sh_b), "independent": stats(in_a, in_b)}
    for role, name in (("same_mech", "same"),):
        pass
    bc = (ha.pair == "Bortezomib | Ixazomib citrate").values
    D_out[k]["btz_vs_citrate_cos"] = {"shared": float(cosr(sh_a[bc], sh_b[bc]).mean()), "independent": float(cosr(in_a[bc], in_b[bc]).mean())}
    mk = (ha.pair == "Binimetinib | Trametinib").values
    D_out[k]["mek_cos"] = {"shared": float(cosr(sh_a[mk], sh_b[mk]).mean()), "independent": float(cosr(in_a[mk], in_b[mk]).mean())}
D_out["definition"] = ("drug A subtracts the mean of DMSO well 1 (lower sample id) on its plate, drug B the mean of DMSO well 2 on its plate; shared = both subtract the "
                       "stratum vehicle mean over both wells (the headline definition). Same units in both columns (units with 2 vehicle wells >= 5 cells each). "
                       "The distress axis u is the headline one.")
R["D_independent_vehicle"] = D_out; log("D", {k: D_out[k]["independent"] for k in Dreps})

# ------------------------------------------------------------------ E step28 from cached scores
E_out = {}
if SCORES.exists() and AUDIT.exists():
    zz = np.load(SCORES, allow_pickle=True); sev = zz["sev"]; infl = zz["inflam"]; dg = zz["drug"].astype(str); pl_ = zz["plate"].astype(str); ln = zz["line"].astype(str)
    AX = ["proteotoxic", "isr", "oxidative"]; S = {a: zz[f"ax_{a}"] for a in AX}
    aud = json.loads(AUDIT.read_text()); tgt = {}
    for p in aud.get("same_target_verified") or []:
        tgt.setdefault(p["a"], set()).update(p["shared_targets"]); tgt.setdefault(p["b"], set()).update(p["shared_targets"])
    def gm(sa, sb, cal):
        order = np.argsort(sa); free = np.ones(len(sb), bool); ia, ib = [], []
        for i in order:
            d = np.abs(sb - sa[i]); d[~free] = np.inf; j = int(np.argmin(d))
            if d[j] <= cal: ia.append(i); ib.append(j); free[j] = False
        return np.array(ia, int), np.array(ib, int)
    def compare(a, b, strata, cal=0.25, minc=8):
        ma, mb = dg == a, dg == b; md = {x: [] for x in AX}; ud = {x: [] for x in AX}; gap = []; npair = nstr = 0
        for s in np.unique(strata[ma]):
            ra = np.flatnonzero(ma & (strata == s)); rb = np.flatnonzero(mb & (strata == s))
            if len(ra) < minc or len(rb) < minc: continue
            ia, ib = gm(sev[ra], sev[rb], cal)
            if len(ia) < minc: continue
            A, B = ra[ia], rb[ib]; nstr += 1; npair += len(ia); gap.append(float(np.mean(np.abs(sev[A] - sev[B]))))
            for x in AX: md[x].append(float(S[x][A].mean() - S[x][B].mean())); ud[x].append(float(S[x][ra].mean() - S[x][rb].mean()))
        if nstr == 0: return None
        return {"a": a, "b": b, "n_strata": nstr, "n_matched_pairs": npair, "mean_severity_gap": float(np.mean(gap)),
                "matched": {x: float(np.mean(md[x])) for x in AX}, "matched_sd": {x: float(np.std(md[x])) for x in AX},
                "unmatched": {x: float(np.mean(ud[x])) for x in AX}, "mean_abs_matched": float(np.mean([abs(np.mean(md[x])) for x in AX]))}
    st_plate = np.char.add(np.char.add(ln, "|"), pl_); st_line = ln.copy(); drugs = sorted(set(dg) - {VEH})
    E_out["drugs_in_cache"] = drugs; E_out["n_cells"] = int(len(sev))
    E_out["btz_vs_plain_ixazomib__cell_type_plate"] = compare("Bortezomib", "Ixazomib", st_plate)
    E_out["btz_vs_citrate__cell_type_only_(plate_not_held_fixed)"] = compare("Bortezomib", "Ixazomib citrate", st_line)
    E_out["btz_vs_citrate__cell_type_plate"] = compare("Bortezomib", "Ixazomib citrate", st_plate)
    PI = {"Bortezomib", "Ixazomib", "Ixazomib citrate"}; null = {}
    for i, a in enumerate(drugs):
        for b in drugs[i + 1:]:
            if tgt.get(a, set()) & tgt.get(b, set()): continue
            if a in PI and b in PI: continue          # CORRECTED null: no pair containing the test pair's two proteasome-inhibitor arms
            r = compare(a, b, st_line)
            if r: null[f"{a}|{b}"] = r["mean_abs_matched"]
    E_out["corrected_null_pairs_cell_type_matched"] = null
    r = E_out["btz_vs_citrate__cell_type_only_(plate_not_held_fixed)"]
    if r and null:
        v = np.array(list(null.values())); r["pct_of_corrected_null_below"] = float((v < r["mean_abs_matched"]).mean() * 100); r["n_null_distinct_pairs"] = int(len(v))
    # original (flawed) null for comparison: all non-same-target pairs by pair_audit (citrate has no target -> test pair inside its own null)
    onull = {}
    for i, a in enumerate(drugs):
        for b in drugs[i + 1:]:
            if tgt.get(a, set()) & tgt.get(b, set()): continue
            rr = compare(a, b, st_line)
            if rr: onull[f"{a}|{b}"] = rr["mean_abs_matched"]
    E_out["original_style_null_pairs_includes_test_pair"] = onull
    if r and onull:
        v = np.array(list(onull.values())); r["pct_of_original_style_null_below"] = float((v < r["mean_abs_matched"]).mean() * 100); r["n_original_style_distinct_pairs"] = int(len(v))
    inf = {}
    for d in drugs:
        m = dg == d; di, ds = [], []
        for s in np.unique(st_plate[m]):
            mm = m & (st_plate == s); vv = (dg == VEH) & (st_plate == s)
            if mm.sum() < 5 or vv.sum() < 5: continue
            di.append(float(infl[mm].mean() - np.median(infl[vv]))); ds.append(float(sev[mm].mean() - np.median(sev[vv])))
        if di: inf[d] = {"n": int(m.sum()), "inflam_shift": float(np.mean(di)), "severity_shift": float(np.mean(ds)), "r_inflam_severity_per_cell": float(np.corrcoef(infl[m], sev[m])[0, 1])}
    E_out["inflammatory_decoupling"] = inf
    if len(inf) >= 4: E_out["r_across_drugs_sev_shift_vs_inflam_shift"] = float(np.corrcoef([v["severity_shift"] for v in inf.values()], [v["inflam_shift"] for v in inf.values()])[0, 1])
else:
    E_out["skipped"] = f"missing {SCORES if not SCORES.exists() else AUDIT}"
R["E_step28_from_cached_scores"] = E_out

# ------------------------------------------------------------------ expected-vs-observed table (numbers quoted in the 2026-12-13 audit note)
def g(d, *ks):
    for k in ks:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None: return None
    return d
EXP = [("A trained gap_resid", 0.329, g(R, "A_headline_point_estimates", "trained_L17", "gap_resid"), 0.01),
       ("A random gap_resid", -0.017, g(R, "A_headline_point_estimates", "random_L17", "gap_resid"), 0.01),
       ("A PCA-50 gap_resid", 0.455, g(R, "A_headline_point_estimates", "pca50", "gap_resid"), 0.01),
       ("B perm p trained", 0.004, g(R, "B_well_level_permutation", "trained_L17", "cos_resid", "p_one_sided"), None),
       ("B perm p PCA-50", 0.0005, g(R, "B_well_level_permutation", "pca50", "cos_resid", "p_one_sided"), None),
       ("B perm p random-init", 0.57, g(R, "B_well_level_permutation", "random_L17", "cos_resid", "p_one_sided"), None),
       ("C DMSO-vs-DMSO trained AUROC", 0.778, g(R, "C_well_leakage", "dmso_vs_dmso_mean_over_plates", "trained"), 0.03),
       ("C DMSO-vs-DMSO PCA-50 AUROC", 0.643, g(R, "C_well_leakage", "dmso_vs_dmso_mean_over_plates", "pca50"), 0.03),
       ("C MEK trained AUROC (saved headline 0.840)", 0.840, g(R, "C_well_leakage", "mek_pair_plate_matched", "trained"), 0.02),
       ("C MEK PCA-50 AUROC (saved headline 0.728)", 0.7276, g(R, "C_well_leakage", "mek_pair_plate_matched", "pca50"), 0.02),
       ("D independent-vehicle trained gap", 0.243, g(R, "D_independent_vehicle", "trained_L17", "independent", "mech_gap"), None),
       ("D shared-vehicle trained gap", 0.215, g(R, "D_independent_vehicle", "trained_L17", "shared", "mech_gap"), None),
       ("E BTZ-citrate matched proteotoxic offset", 0.40, g(R, "E_step28_from_cached_scores", "btz_vs_citrate__cell_type_only_(plate_not_held_fixed)", "matched", "proteotoxic"), 0.05)]
tab = []
for n, e, o, tol in EXP:
    st = "not computed" if o is None else ("reproduced" if tol is not None and abs(e - o) <= tol else ("see value (no tolerance set; permutation/other statistic)" if tol is None else "DIFFERS"))
    tab.append({"item": n, "quoted_in_audit_note": e, "this_run": o, "status": st})
R["expected_vs_observed"] = tab
_txt = json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)); PV.assert_no_local_paths(_txt, "r02 results"); RG.atomic_write_text(OUT / "results.json", _txt)
log("wrote", OUT / "results.json")
for r in tab: print(r)
