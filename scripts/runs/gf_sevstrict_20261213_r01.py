"""Stricter severity baseline + reverse predictivity.   script id: sevstrict-20261213-r01

  python gf_sevstrict_20261213_r01.py --data DATA --emb EMB --out OUT_PARENT \
         --act REF_RESULTS/activity_and_escapers.csv [--ref-sep REF_RESULTS/separability.csv] [--boot 200]

ML framing. The headline claim is "a Geneformer cell embedding carries drug MECHANISM, not just a
generic 'cell is in trouble' scalar". The control used so far, `gene_count_only`, is a 2-feature
logistic regression on centred log gene count and log transcript count. A natural objection is that
is too weak a severity competitor: severity shows up differently in different tissues, and a
non-linear model can use it. So this script adds:

  PART 1  stricter severity baselines as competing representations in the SAME held-out-cell-line
          classifier (same GroupKFold folds, same cells, same pairs as gf_analysis.separability):
            sev_lin  logistic on [dlg, dlt, dlg^2, dlt^2, dlg*dlt] x (global + coarse cell type)
            sev_gbm  gradient-boosted trees on [dlg, dlt, coarse cell type (categorical)]
          dlg/dlt = log detected-gene count / log transcript count, centred on the same-plate DMSO
          of the same cell line (identical centring to the existing baseline). The evidence level is
          recomputed with baseline = max(pca50, gene_count_only, sev_lin, sev_gbm).
  PART 2  REVERSE PREDICTIVITY. Forward: representation -> drug identity. Reverse: can severity
          alone predict the MODEL'S OWN mechanism score?
            (a) per cell: out-of-fold logit of each model arm for a-vs-b is regressed on severity
                (held-out cell lines). Reported: R2, Spearman, AUROC of the severity-RESIDUALISED
                score, and AUROC within bins of the strict-severity classifier's own score
                ("matched severity"). If severity explains the score, residual AUROC -> 0.5.
            (b) per pair unit: the model's pair cosine is predicted from severity covariates
                (+ coarse type), leave-cell-line-out and leave-well-out; incremental R2 of adding
                the same/cross-mechanism label.

Pre-stated verdict rule (fixed before running): for each pair, the model "beats strict severity"
only if the 95% cell-line-bootstrap interval of AUROC(trained L17) - max(AUROC of gene_count_only,
sev_lin, sev_gbm) lies entirely above 0. Cell-line bootstrap understates well-level uncertainty
(3 wells per drug), so a pass is a statement about cell lines, not about wells.

LIMIT, stated up front: "beats strict severity" is NECESSARY, not sufficient. Severity is only controlled
as far as dlg/dlt/type measure it. A 1,152-d embedding can read the same latent severity better than
two count features do (checked on synthetic data with zero mechanism signal: trained still "beats" the
baselines by ~0.03-0.05 and the residualised AUROC stays ~0.6). So read the residualised and
matched-severity AUROCs and the unit-level incremental R2, not the verdict flag alone.

Layer 17 is the layer fixed before results. Raw space only (whitened rows were within 0.01 of raw).
Coarse cell type is a hand-made tissue-of-origin map (CELLNAME_TYPE below), not a Tahoe column:
check it. Types with < 3 lines are folded into 'other'.
Nothing here is intervened on, so the result shows linear recoverability only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SCRIPT_ID = "sevstrict-20261213-r01"
HEADLINE_LAYER = 17
SEED = 0

# tissue of origin, from general knowledge of these cell lines (NOT read from Tahoe metadata)
CELLNAME_TYPE = {
    "A549": "lung", "NCI-H460": "lung", "A-427": "lung", "HOP62": "lung", "NCI-H1573": "lung",
    "NCI-H1792": "lung", "NCI-H2030": "lung", "NCI-H2122": "lung", "NCI-H23": "lung",
    "NCI-H2347": "lung", "NCI-H596": "lung", "NCI-H661": "lung", "SHP-77": "lung",
    "SW 1271": "lung", "SW 900": "lung",
    "COLO 205": "colorectal", "HCT15": "colorectal", "HT-29": "colorectal", "LS 180": "colorectal",
    "LoVo": "colorectal", "RKO": "colorectal", "SW480": "colorectal", "SW1417": "colorectal",
    "SW48": "colorectal",
    "AsPC-1": "pancreas", "Hs 766T": "pancreas", "MIA PaCa-2": "pancreas", "PANC-1": "pancreas",
    "CFPAC-1": "pancreas", "Panc 03.27": "pancreas", "hTERT-HPNE": "pancreas",
    "SK-MEL-2": "melanoma", "C32": "melanoma", "LOX-IMVI": "melanoma", "RPMI-7951": "melanoma",
    "A-172": "cns", "H4": "cns", "SW 1088": "cns",
    "AN3 CA": "gyn_uro", "HEC-1-A": "gyn_uro", "C-33 A": "gyn_uro", "J82": "gyn_uro", "A498": "gyn_uro",
    "SNU-1": "gastric", "KATO III": "gastric", "SNU-423": "liver", "HepG2/C3A": "liver",
    "BT-474": "breast", "Hs 578T": "breast", "CHP-212": "neuroblastoma",
}


# ----------------------------------------------------------------------------- features
def coarse_types(cells: pd.DataFrame) -> pd.Series:
    t = cells.cell_name.map(CELLNAME_TYPE)
    unknown = sorted(cells.cell_name[t.isna()].unique())
    if unknown:
        print("WARNING cell names with no type (-> other):", unknown)
    t = t.fillna("other")
    n_lines = cells.assign(t=t).drop_duplicates("cell_line").t.value_counts()
    small = set(n_lines[n_lines < 3].index) - {"other"}
    return t.where(~t.isin(small), "other")


def severity_features(cells, D, centred_fn):
    """Per-cell centred severity covariates and the two strict feature sets."""
    lg = np.log(cells.gene_count.values.astype(float))
    lt = np.log(cells.tscp_count.values.astype(float))
    dlt2 = centred_fn(D, np.column_stack([lg, lt]).astype(np.float64))
    dlg, dlt = dlt2[:, 0], dlt2[:, 1]
    typ = coarse_types(cells)
    levels = sorted(typ.unique())
    code = typ.map({k: i for i, k in enumerate(levels)}).values
    base = np.column_stack([dlg, dlt, dlg ** 2, dlt ** 2, dlg * dlt])
    oh = np.eye(len(levels))[code]
    lin = np.hstack([base] + [base * oh[:, [j]] for j in range(len(levels))])   # global + per-type
    gbm = np.column_stack([dlg, dlt, code]).astype(np.float64)
    basic = dlt2                                                               # = gene_count_only
    return dict(dlg=dlg, dlt=dlt, type=typ.values, type_code=code, levels=levels,
                lin=lin, gbm=gbm, basic=basic)


def make_clf(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "emb":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    if kind == "lin":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
                                              categorical_features=[2], early_stopping=False,
                                              random_state=SEED)
    raise ValueError(kind)


def oof_scores(F, y, folds, kind):
    s = np.zeros(len(y))
    for tr, te in folds:
        clf = make_clf(kind).fit(F[tr], y[tr])
        s[te] = clf.decision_function(F[te])
    return s


def oof_regress(Xf, t, folds, kind):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(t))
    for tr, te in folds:
        if kind == "lin":
            m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        else:
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, max_leaf_nodes=15,
                                              categorical_features=[2], early_stopping=False,
                                              random_state=SEED)
        p[te] = m.fit(Xf[tr], t[tr]).predict(Xf[te])
    return p


def r2(t, p):
    return float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def matched_auc(y, s, ref, nb=10):
    """AUROC of s inside deciles of `ref`, weighted by bin size (bins need >=10 per class)."""
    edges = np.quantile(ref, np.linspace(0, 1, nb + 1))[1:-1]
    b = np.searchsorted(edges, ref, side="right")
    tot = w = 0.0
    for k in range(nb):
        m = b == k
        if y[m].sum() >= 10 and (1 - y[m]).sum() >= 10:
            tot += auc(y[m], s[m]) * m.sum()
            w += m.sum()
    return (tot / w if w else np.nan), w / len(y)


# ----------------------------------------------------------------------------- PART 1 + 2a
def analyse_pairs(D, units, cell_feats: dict, sf: dict, groups, boot: int, rung_fn):
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(SEED)
    rows, rev_rows, oof_store = [], [], {}
    dc = D.drug_conds
    sev_arms = {"gene_count_only": ("basic", "emb"), "sev_lin": ("lin", "lin"), "sev_gbm": ("gbm", "gbm")}
    for pair, t in units[units.match == "plate"].groupby("pair"):
        if t.role.iloc[0] == "descriptive_inert":
            continue
        ca, cb = dc[t.ka.values], dc[t.kb.values]
        ia = np.flatnonzero(np.isin(D.cond_codes, ca)); ib = np.flatnonzero(np.isin(D.cond_codes, cb))
        idx = np.concatenate([ia, ib]); y = np.r_[np.ones(len(ia)), np.zeros(len(ib))]
        g = groups[idx]
        k = min(5, len(np.unique(g)))
        if k < 2:
            continue
        folds = list(GroupKFold(k).split(idx, y, g))
        S = {}
        for name, F in cell_feats.items():
            S[name] = oof_scores(F[idx], y, folds, "emb")
        for name, (key, kind) in sev_arms.items():
            S[name] = oof_scores(sf[key][idx], y, folds, kind)
        row = {"pair": pair, "role": t.role.iloc[0], "n_cells": int(len(idx)), "n_lines": int(len(np.unique(g)))}
        row.update({n: auc(y, s) for n, s in S.items()})
        sev_best = max(row["gene_count_only"], row["sev_lin"], row["sev_gbm"])
        row["best_severity_arm"] = max(("gene_count_only", "sev_lin", "sev_gbm"), key=lambda n: row[n])
        row["trained_minus_best_sev"] = row[f"gf_trained@{HEADLINE_LAYER}"] - sev_best
        row["pca_minus_best_sev"] = row["pca50"] - sev_best
        rr = rung_fn(probe_auroc=row[f"gf_trained@{HEADLINE_LAYER}"],
                     baseline_auroc=max(row["pca50"], sev_best),
                     random_init_auroc=row[f"gf_random@{HEADLINE_LAYER}"])
        row["rung_vs_strict"] = rr["rung"]
        # ---- reverse predictivity (a): severity -> the model's own out-of-fold score
        ref_sev = S["sev_gbm"]
        for m in [n for n in cell_feats]:
            s = S[m]
            p_lin = oof_regress(sf["lin"][idx], s, folds, "lin")
            p_gbm = oof_regress(sf["gbm"][idx], s, folds, "gbm")
            p = p_gbm if r2(s, p_gbm) >= r2(s, p_lin) else p_lin
            from scipy.stats import spearmanr
            mt, cover = matched_auc(y, s, ref_sev)
            rev_rows.append(dict(pair=pair, role=row["role"], arm=m, auroc=auc(y, s),
                                 r2_sev_to_score_lin=r2(s, p_lin), r2_sev_to_score_gbm=r2(s, p_gbm),
                                 spearman_sev_to_score=float(spearmanr(s, p).statistic),
                                 auroc_sev_residualised=auc(y, s - p),
                                 auroc_matched_severity=mt, matched_cover=cover))
            if m == f"gf_trained@{HEADLINE_LAYER}":
                oof_store[pair] = dict(y=y, g=g, S=S, resid=s - p, ref=ref_sev)
        # ---- cell-line bootstrap of the verdict quantity
        lines = np.unique(g)
        by = {l: np.flatnonzero(g == l) for l in lines}
        d, dres, dmt = [], [], []
        tr_name = f"gf_trained@{HEADLINE_LAYER}"
        res = oof_store[pair]["resid"]
        for _ in range(boot):
            pick = rng.choice(lines, len(lines), replace=True)
            b = np.concatenate([by[l] for l in pick])
            if y[b].min() == y[b].max():
                continue
            sv = max(auc(y[b], S[n][b]) for n in ("gene_count_only", "sev_lin", "sev_gbm"))
            d.append(auc(y[b], S[tr_name][b]) - sv)
            dres.append(auc(y[b], res[b]))
        if d:
            row["trained_minus_best_sev_ci"] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
            row["trained_resid_auc_ci"] = [float(np.quantile(dres, .025)), float(np.quantile(dres, .975))]
            row["beats_strict_severity"] = bool(row["trained_minus_best_sev_ci"][0] > 0)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(rev_rows)


# ----------------------------------------------------------------------------- PART 2b
def unit_reverse(D, units, reps: dict, sf: dict, centred_fn):
    """Predict a model's pair cosine from severity covariates alone, at the pair-unit level."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    head = units[units.role != "descriptive_inert"].reset_index(drop=True)
    dc = D.drug_conds
    mean_cov = np.asarray(D.M @ np.column_stack([sf["dlg"], sf["dlt"]]))      # per-condition mean
    A, B = mean_cov[dc[head.ka.values]], mean_cov[dc[head.kb.values]]
    line_type = (pd.DataFrame({"l": D.cells.cell_line.values, "t": sf["type"]})
                 .drop_duplicates("l").set_index("l").t)
    T = pd.get_dummies(line_type.loc[head.cell_line.values]).values.astype(float)
    sev = np.column_stack([(A + B) / 2, np.abs(A - B), np.minimum(A, B), T])
    role = (head.role.values == "same_mech").astype(float)[:, None]
    out = []
    for name, E in reps.items():
        Dl = D.deltas(E)
        cos = (Dl[head.ka] * Dl[head.kb]).sum(1) / (np.linalg.norm(Dl[head.ka], axis=1) *
                                                    np.linalg.norm(Dl[head.kb], axis=1) + 1e-12)
        for cv_name, groups, splitter in (
                ("leave_cell_line_out", head.cell_line.values, GroupKFold(5)),
                ("leave_well_out", head.well.values, LeaveOneGroupOut())):
            res = {}
            for fs_name, X in (("severity", sev), ("severity+label", np.hstack([sev, role])), ("label", role)):
                p = np.zeros(len(cos))
                for tr, te in splitter.split(X, cos, groups):
                    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[tr], cos[tr])
                    p[te] = m.predict(X[te])
                res[fs_name] = r2(cos, p)
            out.append(dict(arm=name, cv=cv_name, n_units=int(len(cos)),
                            r2_severity=res["severity"], r2_severity_plus_label=res["severity+label"],
                            r2_label_only=res["label"],
                            incremental_r2_of_label=res["severity+label"] - res["severity"]))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- driver
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def load_layer(run_dir: Path, n_cells: int, fingerprint: str, layers: list, L: int) -> np.ndarray:
    li = list(layers).index(L)
    arr = np.zeros((n_cells, np.load(next(iter(sorted(run_dir.glob("*.npz")))))["emb"].shape[-1]),
                   dtype=np.float32)
    seen = np.zeros(n_cells, dtype=bool)
    for f in sorted(run_dir.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        if str(z["fingerprint"]) != fingerprint or list(z["layers"]) != list(layers):
            raise SystemExit(f"{f}: recipe/layers mismatch")
        arr[z["cell_index"]] = z["emb"][:, li]
        seen[z["cell_index"]] = True
    if not seen.all():
        raise SystemExit(f"{run_dir}: {int((~seen).sum())} cells missing")
    return arr


def run(cells, D, units, cell_feats, out: Path, boot: int, centred_fn, rung_fn, extra_manifest=None):
    sf = severity_features(cells, D, centred_fn)
    groups = cells.cell_line.values
    print(f"coarse types ({len(sf['levels'])}): {sf['levels']}", flush=True)
    sep, rev = analyse_pairs(D, units, cell_feats, sf, groups, boot, rung_fn)
    unit_rev = unit_reverse(D, units, cell_feats, sf, centred_fn)
    out.mkdir(parents=True, exist_ok=False)
    sep.to_csv(out / "sep_strict.csv", index=False)
    rev.to_csv(out / "reverse_cell_level.csv", index=False)
    unit_rev.to_csv(out / "reverse_unit_level.csv", index=False)
    tr = f"gf_trained@{HEADLINE_LAYER}"
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\n=== PART 1: AUROC, held-out cell lines (raw) ===")
    print(sep[["pair", "role", "pca50", tr, f"gf_random@{HEADLINE_LAYER}", "gene_count_only", "sev_lin",
               "sev_gbm", "trained_minus_best_sev", "trained_minus_best_sev_ci", "beats_strict_severity",
               "rung_vs_strict"]].round(3).to_string(index=False))
    print("\n=== PART 2a: severity -> model score (trained L17), per pair ===")
    r = rev[rev.arm == tr]
    print(r[["pair", "auroc", "r2_sev_to_score_lin", "r2_sev_to_score_gbm", "spearman_sev_to_score",
             "auroc_sev_residualised", "auroc_matched_severity", "matched_cover"]].round(3).to_string(index=False))
    print("\n(beats_strict_severity is necessary, not sufficient: see the LIMIT note in this file's docstring)")
    print("\n=== PART 2b: unit-level, severity -> model pair cosine ===")
    print(unit_rev.round(3).to_string(index=False))
    summary = {"script_id": SCRIPT_ID, "boot": boot, "types": sf["levels"], "sep": json.loads(sep.to_json(orient="records")),
               "reverse_cell": json.loads(rev.to_json(orient="records")),
               "reverse_unit": json.loads(unit_rev.to_json(orient="records")), **(extra_manifest or {})}
    (out / "results.json").write_text(json.dumps(summary, indent=1, default=float))
    return sep, rev, unit_rev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--emb", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="parent dir; a unique run dir is created inside")
    ap.add_argument("--act", required=True, type=Path, help="activity_and_escapers.csv from the headline run")
    ap.add_argument("--ref-sep", type=Path, default=None, help="separability.csv from the headline run (integrity check)")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import gf_analysis as G
    from recipe import causal_rung

    run_id = f"{SCRIPT_ID}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out = a.out / f"results_{run_id}"
    tok, tr_rec, rd_rec, layers = G.check_recipes(a.data, a.emb)
    cells = pd.read_parquet(a.data / "cells.parquet")
    D = G.Design(cells)
    X = G.expression_matrix(a.data, tok.extra["specials"], len(cells))
    act = pd.read_csv(a.act)
    chk = D.cond.loc[act.cond.values, ["cell_line", "plate", "drug"]].reset_index(drop=True)
    if not (chk.values == act[["cell_line", "plate", "drug"]].values).all():
        raise SystemExit("activity csv does not align with this cells.parquet (condition order differs)")
    units = G.unit_table(D, act)
    from sklearn.decomposition import PCA
    det = np.asarray((X > 0).mean(0)).ravel() >= 0.05
    pca = PCA(50, svd_solver="arpack", random_state=SEED).fit_transform(X[:, det].tocsr()).astype(np.float32)
    feats = {"pca50": G.centred(D, pca),
             f"gf_trained@{HEADLINE_LAYER}": G.centred(D, load_layer(a.emb / "trained", len(cells), tr_rec.fingerprint, layers, HEADLINE_LAYER)),
             f"gf_random@{HEADLINE_LAYER}": G.centred(D, load_layer(a.emb / "random", len(cells), rd_rec.fingerprint, layers, HEADLINE_LAYER))}
    manifest = {"run_id": run_id, "script_sha": sha(Path(__file__)), "gf_analysis_sha": sha(here / "gf_analysis.py"),
                "act_csv": str(a.act), "act_sha": sha(a.act), "n_cells": int(len(cells)),
                "recipes": {"trained": tr_rec.fingerprint, "random": rd_rec.fingerprint}}
    sep, rev, unit_rev = run(cells, D, units, feats, out, a.boot, G.centred, causal_rung, manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if a.ref_sep and a.ref_sep.exists():
        ref = pd.read_csv(a.ref_sep); ref = ref[ref.space == "raw"].set_index("pair")
        m = sep.set_index("pair")
        worst = max(abs(m.loc[p, c] - ref.loc[p, c]) for p in m.index if p in ref.index
                    for c in ("pca50", f"gf_trained@{HEADLINE_LAYER}", f"gf_random@{HEADLINE_LAYER}", "gene_count_only"))
        print(f"\nINTEGRITY: max |AUROC - headline run separability.csv| = {worst:.4f}",
              "(OK)" if worst < 0.01 else "(MISMATCH - do not quote)")
        manifest["max_abs_diff_vs_headline"] = float(worst)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
