"""detfloor-wells-20261224-r02 (supersedes detfloor-wells-20261213-r01; original in scripts/runs/superseded/) -- well-level detection floor for "trained Geneformer vs PCA-50" on the mechanism-cosine gap.
COLAB (T4 runtime is fine; the work is CPU/RAM-bound, ~3 GB of fp16 embeddings + a sparse PCA; GPU is not used). Run as a notebook cell.
Paths are HARDCODED (Colab passes -f as argv[1]; nothing reads argv).

What it answers. At the WELL level (one well = one drug at one dose, ~50 lines pooled; this is the unit of independence),
what trained-minus-PCA difference in the same-vs-cross-mechanism cosine gap would this design have detected at 80% power?
  1. Re-uses gf_analysis.py (Design, unit_table, distress_axis, expression_matrix, PCA recipe) so the representations are the
     project's own. Activity filter = the saved activity_and_escapers.csv (lenient 'keep' filter, plain ixazomib excluded).
  2. Per pair of wells (pair, well): average the distress-axis-residualised deltas over cell lines on each side, take the cosine.
  3. d_i = cos_trained_i - cos_PCA_i per well pair. T = mean_same(d) - mean_cross(d)  (= trained gap_resid minus PCA gap_resid).
  4. (r02) NO permutation null and NO detection floor: the pair-level permutation was invalid (shared wells) and the drug-level design
     has 15 assignments (min one-sided p = 1/15), so no floor exists. See audit_repro r02 block B2 for the drug-label ranks.
  5. Report the observed T with a well-BOOTSTRAP interval (resample physical wells drug@plate, pair weight = product of multiplicities).
     The bootstrap holds drug identities, control wells, PCA, activity labels and the distress axis fixed.
CAVEATS stated up front: pairs share wells; the bootstrap addresses well sampling only and is conditional on the five drugs.
Raw (not whitened) space, headline layer 17 fixed in advance. Observed T is reported beside the floor.
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

RUN = "detfloor-wells-20261224-r02"
BASE = os.environ.get("DETFLOOR_TEST_BASE", "/content/drive/MyDrive/ai_bio/toxprobe_gf")   # env var, never argv
SYNTH = os.environ.get("DETFLOOR_SYNTH") == "1"          # smoke test on random embeddings only (my container); never set on Colab
CODE, DATA, EMB = f"{BASE}/code", f"{BASE}/data", f"{BASE}/emb"
# Drive mounts drop mid-read (ConnectionAbortedError seen 2026-12-13): copy inputs to local disk first, with retries per file.
import shutil
def stage_local(src_dir, dst_dir, tries=6):
    os.makedirs(dst_dir, exist_ok=True)
    for root, _, files in os.walk(src_dir):
        for f in files:
            s_, d_ = os.path.join(root, f), os.path.join(dst_dir, os.path.relpath(os.path.join(root, f), src_dir))
            os.makedirs(os.path.dirname(d_), exist_ok=True)
            if os.path.exists(d_) and os.path.getsize(d_) == os.path.getsize(s_): continue
            for t in range(tries):
                try:
                    shutil.copyfile(s_, d_ + ".part"); os.replace(d_ + ".part", d_); break
                except OSError as e:
                    print("retry", f, t, e, flush=True); time.sleep(3 * (t + 1))
            else: raise SystemExit(f"could not copy {s_}")
if not SYNTH:
    DATA = stage_local(DATA, "/content/detfloor_local/data") or "/content/detfloor_local/data"
    EMB = stage_local(EMB, "/content/detfloor_local/emb") or "/content/detfloor_local/emb"
    print("staged inputs to local disk", flush=True)
ACT_CSV = f"{BASE}/results/activity_and_escapers.csv"
OUT = f"{BASE}/results_detfloor_wells/results_{RUN}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
os.makedirs(OUT, exist_ok=False)
sys.path.insert(0, CODE)
import gf_analysis as G
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else CODE)
import wellstats_20261224_r01 as WS
from pathlib import Path
LAYER = G.HEADLINE_LAYER
rng = np.random.default_rng(20261213)

cells = pd.read_parquet(f"{DATA}/cells.parquet")
D = G.Design(cells)
act = pd.read_csv(ACT_CSV)
assert len(act) == len(D.drug_conds) and (act.cond.values == D.drug_conds).all(), "activity csv not aligned with Design"
active = act.active.values & (act.drug.values != G.INERT)
units = G.unit_table(D, act)
units = units[units.role != "descriptive_inert"].reset_index(drop=True)
units = WS.add_well_ids(units)      # physical well id of BOTH drugs (drug@plate)
print("cell-line units", len(units), units.role.value_counts().to_dict(), flush=True)

# ---- representations (cell level, raw) ----
if SYNTH:
    n = len(cells); reps = {"trained": rng.normal(size=(n, 64)).astype(np.float32),
                            "pca50": rng.normal(size=(n, 50)).astype(np.float32),
                            "random": rng.normal(size=(n, 64)).astype(np.float32)}
else:
    tok, tr_rec, rd_rec, layers = G.check_recipes(Path(DATA), Path(EMB))
    X = G.expression_matrix(Path(DATA), tok.extra["specials"], len(cells))
    det = np.asarray((X > 0).mean(0)).ravel() >= 0.05
    Xg = X[:, det].tocsr()
    sys.path.insert(0, str(Path(__file__).resolve().parent)) if "__file__" in globals() else None
    from pcautil_20261224 import centered_pca
    pca, _pca_note = centered_pca(Xg, 50, G.SEED)   # centred PCA-50 only; no uncentred fallback exists
    li = layers.index(LAYER)
    trained = G.load_run(Path(EMB) / "trained", len(cells), tr_rec.fingerprint, layers)[:, li].astype(np.float32)
    random_ = G.load_run(Path(EMB) / "random", len(cells), rd_rec.fingerprint, layers)[:, li].astype(np.float32)
    reps = {"trained": trained, "pca50": pca.astype(np.float32), "random": random_}

# ---- well-level cosines per representation ----
def well_cos(E):
    Dl = D.deltas(E)
    u = G.distress_axis(Dl, active)
    Dp = Dl - np.outer(Dl @ u, u)
    rows = []
    for (pair, well, role, wa, wb, dra, drb), g in units.groupby(["pair", "well", "role", "well_a", "well_b", "drug_a", "drug_b"]):
        A, B = Dp[g.ka.values].mean(0), Dp[g.kb.values].mean(0)
        rows.append(dict(pair=pair, well=well, well_a=wa, well_b=wb, drug_a=dra, drug_b=drb, role=role, n_lines=len(g), cos=float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))))
    return pd.DataFrame(rows)
W = {k: well_cos(E) for k, E in reps.items()}
base = W["trained"][["pair", "well", "well_a", "well_b", "drug_a", "drug_b", "role", "n_lines"]].copy()
for k in W: base[f"cos_{k}"] = W[k].cos.values
base["is_same"] = (base.role == "same_mech")
base.to_csv(f"{OUT}/well_pair_cosines.csv", index=False)
print(base.groupby("role").size().to_dict(), "well pairs", len(base), flush=True)

def gap(c, same): return float(c[same].mean() - c[~same].mean())
same = base.is_same.values
res = {"run_id": RUN, "layer": LAYER, "n_well_pairs": len(base), "n_same": int(same.sum()), "n_cross": int((~same).sum()),
       "observed_gap_resid_well_level": {k: gap(base[f"cos_{k}"].values, same) for k in ("trained", "pca50", "random")}}

# ---- observed contrast + shared-well bootstrap (NO detection floor) ----
# The pair-level label permutation (and the threshold / delta80 / p derived from it) is invalid: well pairs share physical wells, and a
# drug-level relabelling of this design has only 15 distinct assignments, so a one-sided 5% test cannot reach significance and no
# effect size can give 80% power. Those fields are intentionally not computed. See AUDIT_LOG.md#reanalysis-status.
def floor_for(a, b, name):
    d = base[f"cos_{a}"].values - base[f"cos_{b}"].values
    T_obs = gap(d, same)
    # shared-well bootstrap of T: resample PHYSICAL wells (drug@plate); a pair needs both of its wells (weight = product of multiplicities)
    wb_ = WS.shared_well_bootstrap(d, same, base.well_a.values, base.well_b.values, n_boot=2000, seed=20261224)
    return {"contrast": name, "T_observed": T_obs, "shared_well_bootstrap": wb_,
            "detection_floor": "NOT COMPUTED: the pair-level permutation null is invalid and the 15-assignment drug-level design cannot reach p < 0.05 or 80% power",
            "bootstrap_scope": "resamples physical wells only; drug identities, control wells, PCA, activity labels and the distress axis are held fixed"}
res["floors"] = [floor_for("trained", "pca50", "trained minus PCA-50"), floor_for("trained", "random", "trained minus random-init")]
import provenance_20261224 as PV      # staged next to gf_analysis in CODE (on sys.path)
res["provenance"] = PV.collect(globals().get("__file__"))
PV.assert_no_local_paths(json.dumps(res, default=float), "detfloor results")
with open(f"{OUT}/results.json", "w") as _f: json.dump(res, _f, indent=1, default=float)
print(json.dumps(res, indent=1, default=float)); print("OUT", OUT)
