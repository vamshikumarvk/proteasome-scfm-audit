"""Does Geneformer keep drug MECHANISM, or collapse drugs onto one DISTRESS axis? (COLAB, CPU)

  python gf_analysis.py --data DATA_DIR --emb EMB_DIR --out RESULTS_DIR

ML framing. Each cell is an input sequence; a drug is a "class"; DMSO_TF is the null class.
For every representation R (Geneformer trained, Geneformer random-init, PCA-50 of the same
expression) and every (cell_line, plate, drug) condition, the drug's effect is a vector

    delta_R(c) = mean_R(drug cells in c) - mean_R(DMSO cells in the same cell_line|plate)

Vehicle differencing inside a stratum removes the cell line's baseline and the plate's
batch offset. The measured response is the same delta in expression space, z-scaled per
gene by the vehicle's within-stratum spread. The question is whether cos(delta_R) between
two drugs tracks cos(delta_data), and in particular whether R still separates a same-
mechanism pair (bortezomib / ixazomib citrate, binimetinib / trametinib) from cross-
mechanism pairs once the shared "cell is in trouble" axis is removed.

Rules this file enforces (all recorded project decisions):
  * active-vs-active only: a pair unit counts only if BOTH drugs clear the DMSO noise floor
    (permutation floor from vehicle split-halves in that stratum) in expression space;
  * plain Ixazomib is a known-inert arm (suspected bad stock). It is reported
    descriptively, with its DMSO clearance, and never enters a headline number;
  * controls: random-init Geneformer (same dtype, same tokens), PCA-50 on the same cells
    and genes, and a detected-gene-count covariate (as a baseline and as an adjustment);
  * raw AND whitened (Ledoit-Wolf ZCA from vehicle residuals) for every representation;
  * the headline layer is 17 (penultimate), fixed before seeing results; other layers are
    a sweep and are labelled as such;
  * escaper fraction per cell line is reported, since most treated cells show no response;
  * the well is the unit of independence: one well = one drug at one dose with ~50 lines
    pooled, so each drug has 3 wells. Cell-line bootstrap CIs understate well-level
    uncertainty, and per-plate rows are given so the well-level view is visible;
  * no intervention is run, so the result shows linear recoverability only.
"""
from __future__ import annotations

import argparse
import warnings
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcautil_20261224 import centered_pca  # noqa: E402
from runguard_20261224 import prepare_out  # noqa: E402
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe import PreprocessingRecipe, causal_rung  # noqa: E402

VEH = "DMSO_TF"
INERT = "Ixazomib"
HEADLINE_LAYER = 17
SEED = 0
warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn C->alpha rename noise
# (drug_a, drug_b, how units are matched, role)
PAIRS = [
    ("Bortezomib", "Ixazomib citrate", "dose", "same_mech"),   # plates 1-3 vs 10-12, matched dose
    ("Binimetinib", "Trametinib", "plate", "same_mech"),       # weak case: cytostatic
    ("Bortezomib", "Pimitespib", "plate", "cross_mech"),
    ("Bortezomib", "Binimetinib", "plate", "cross_mech"),
    ("Bortezomib", "Trametinib", "plate", "cross_mech"),
    ("Ixazomib citrate", "Binimetinib", "plate", "cross_mech"),
    ("Ixazomib citrate", "Trametinib", "plate", "cross_mech"),
    ("Pimitespib", "Binimetinib", "plate", "cross_mech"),
    ("Pimitespib", "Trametinib", "plate", "cross_mech"),
    ("Bortezomib", INERT, "plate", "descriptive_inert"),
]


# ----------------------------------------------------------------------------- loading
def load_recipe(path: Path) -> PreprocessingRecipe:
    d = json.loads(path.read_text())
    fp = d.pop("fingerprint")
    r = PreprocessingRecipe(**d)
    if r.fingerprint != fp:
        raise SystemExit(f"{path}: fingerprint does not match contents")
    return r


def check_recipes(data: Path, emb: Path):
    tok = load_recipe(data / "recipe.json")
    tr = load_recipe(emb / "trained/run_recipe.json")
    rd = load_recipe(emb / "random/run_recipe.json")
    # Trained and random-init may differ ONLY in random_init (same tokens, same dtype).
    replace(rd, random_init=False).assert_same(tr, what="random-init control")
    # And both must read exactly the tokenized input.
    replace(tr, fp16=tok.fp16).assert_same(tok, what="trained run vs tokens")
    lt, lr = tr.extra.get("layers"), rd.extra.get("layers")
    if lt != lr:
        raise SystemExit(f"layer sets differ: trained {lt} vs random {lr}")
    return tok, tr, rd, lt


def load_run(run_dir: Path, n_cells: int, fingerprint: str, layers: list) -> np.ndarray:
    """All layers of one run as float16 (n_cells, n_layers, d): ~1.4 GB, read from Drive once."""
    arr = None
    seen = np.zeros(n_cells, dtype=bool)
    for f in sorted(run_dir.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        if str(z["fingerprint"]) != fingerprint:
            raise SystemExit(f"{f} carries recipe {z['fingerprint']}, run is {fingerprint}")
        if list(z["layers"]) != list(layers):
            raise SystemExit(f"{f} has layers {list(z['layers'])}, expected {layers}")
        if arr is None:
            arr = np.zeros((n_cells, len(layers), z["emb"].shape[-1]), dtype=np.float16)
        ci = z["cell_index"]
        arr[ci] = z["emb"]
        seen[ci] = True
    if arr is None or not seen.all():
        raise SystemExit(f"{run_dir}: {int((~seen).sum())} cells have no embedding; finish extraction first")
    if not np.isfinite(arr).all():
        raise SystemExit(f"{run_dir}: non-finite values in stored embeddings")
    return arr


def expression_matrix(data: Path, specials: dict, n_cells: int) -> sp.csr_matrix:
    z = np.load(data / "tokens.npz")
    ids, vals, off = z["ids"], z["vals"], z["offsets"]
    # every row is <cls> genes... <eos> by construction; drop exactly those two per row
    if not ((ids[off[:-1]] == specials["cls"]).all() and (ids[off[1:] - 1] == specials["eos"]).all()):
        raise SystemExit("tokens.npz rows are not <cls> ... <eos>")
    keep = np.ones(len(ids), dtype=bool)
    keep[off[:-1]] = False
    keep[off[1:] - 1] = False
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.diff(off) - 2)
    X = sp.csr_matrix((vals[keep].astype(np.float32), ids[keep].astype(np.int32), indptr),
                      shape=(n_cells, int(ids.max()) + 1))
    X.sort_indices()
    return X


# ----------------------------------------------------------------------------- structure
class Design:
    """Conditions (cell_line, plate, drug), their vehicle, and group-mean operators."""

    def __init__(self, cells: pd.DataFrame):
        self.cells = cells
        key = cells.cell_line + "|" + cells.plate + "|" + cells.drug
        self.cond_codes, cond_names = pd.factorize(key, sort=True)
        cond = pd.Series(cond_names).str.split("|", expand=True)
        cond.columns = ["cell_line", "plate", "drug"]
        cond["n"] = np.bincount(self.cond_codes)
        first = pd.Series(np.arange(len(cells))).groupby(self.cond_codes).first()
        cond["dose_uM"] = cells.dose_uM.values[first.values]
        cond["mech"] = cells.mech.values[first.values]
        vidx = {(r.cell_line, r.plate): i for i, r in cond.iterrows() if r.drug == VEH}
        cond["veh"] = [vidx.get((r.cell_line, r.plate), -1) for r in cond.itertuples()]
        self.cond = cond
        self.drug_conds = np.flatnonzero((cond.drug != VEH).values & (cond.veh >= 0).values)
        self.M = self._mean_op(np.ones(len(cells), dtype=bool))

    def _mean_op(self, mask: np.ndarray) -> sp.csr_matrix:
        codes = self.cond_codes[mask]
        rows = np.flatnonzero(mask)
        G = sp.csr_matrix((np.ones(rows.size), (codes, rows)),
                          shape=(len(self.cond), len(self.cells)))
        n = np.asarray(G.sum(1)).ravel()
        return sp.diags(np.where(n > 0, 1 / np.maximum(n, 1), 0)) @ G

    def deltas(self, E, M=None) -> np.ndarray:
        """delta for every drug condition (rows aligned with self.drug_conds)."""
        mu = (self.M if M is None else M) @ E
        mu = np.asarray(mu.todense()) if sp.issparse(mu) else np.asarray(mu)
        mu_veh = (self.M @ E)
        mu_veh = np.asarray(mu_veh.todense()) if sp.issparse(mu_veh) else np.asarray(mu_veh)
        dc = self.drug_conds
        return mu[dc] - mu_veh[self.cond.veh.values[dc]]


def vehicle_residuals(D: Design, E: np.ndarray) -> np.ndarray:
    veh = (D.cells.drug == VEH).values
    mu = np.asarray(D.M @ E)
    return E[veh] - mu[D.cond_codes[veh]]


def zca(E_resid: np.ndarray) -> np.ndarray:
    from sklearn.covariance import LedoitWolf
    C = LedoitWolf().fit(E_resid).covariance_
    w, V = np.linalg.eigh(C)
    return ((V / np.sqrt(np.maximum(w, 1e-12))) @ V.T).astype(np.float32)


def cross_fit(Zd: np.ndarray, Zv: np.ndarray, rng, k: int = 200):
    """Cross-fitted matched-filter test of drug cells against vehicle cells of one stratum.

    ML framing: a 1-D linear probe on the top-k genes, trained on half the data, evaluated on the
    other half, both folds, so the evaluation cells never touch the probe. Returns (one-sided
    Stouffer-combined Mann-Whitney p, per-drug-cell responder flag, mean held-out AUC). A cell is a
    responder if it scores above the 95th percentile of held-out vehicle scores (~5% of vehicle
    cells by construction).
    """
    from scipy.stats import mannwhitneyu, norm
    hd = rng.permutation(len(Zd)) % 2
    hv = rng.permutation(len(Zv)) % 2
    resp = np.zeros(len(Zd), dtype=bool)
    zs, aucs = [], []
    for h in (0, 1):
        d = Zd[hd == h].mean(0) - Zv[hv == h].mean(0)
        top = np.argsort(-np.abs(d))[:k]
        u = d[top] / (np.linalg.norm(d[top]) + 1e-12)
        sd_ = Zd[hd != h][:, top] @ u
        sv_ = Zv[hv != h][:, top] @ u
        U, p = mannwhitneyu(sd_, sv_, alternative="greater", method="asymptotic")
        zs.append(norm.isf(min(max(p, 1e-300), 1 - 1e-16)))
        aucs.append(U / (len(sd_) * len(sv_)))
        resp[hd != h] = sd_ > np.percentile(sv_, 95)
    return float(norm.sf(sum(zs) / np.sqrt(2))), resp, float(np.mean(aucs))


# ----------------------------------------------------------------------------- data space
def data_space(D: Design, X: sp.csr_matrix, min_frac=0.05):
    """Expression deltas (raw log1p and per-gene z), activity, escapers, responder mask."""
    det = np.asarray((X > 0).mean(0)).ravel() >= min_frac
    Xg = X[:, det].tocsr()
    veh = (D.cells.drug == VEH).values
    # pooled within-stratum vehicle SD per gene
    mu = (D.M @ Xg).toarray()
    Xv = Xg[veh]
    ss = np.asarray(Xv.multiply(Xv).sum(0)).ravel()
    cv = D.cond_codes[veh]
    nv = np.bincount(cv, minlength=len(D.cond))
    ss -= (nv[:, None] * mu ** 2).sum(0)
    dof = veh.sum() - (nv > 0).sum()
    sd = np.sqrt(np.maximum(ss / max(dof, 1), 1e-8))

    # Detected-gene-count (depth) covariate. Treated cells often have fewer detected genes, which
    # moves hundreds of genes together in log1p-CP10K and looks like a drug effect. beta is the
    # pooled within-stratum VEHICLE slope of each gene on log(gene_count); x is each cell's log
    # gene_count relative to its stratum's vehicle mean. Adjusting a mean is linear, so it is done
    # on the deltas without densifying the matrix.
    lg = np.log(D.cells.gene_count.values.astype(float))
    vref = np.where(D.cells.drug.values == VEH, D.cond_codes, D.cond.veh.values[D.cond_codes])
    x = lg - np.asarray(D.M @ lg).ravel()[vref]
    xv = x[veh]
    beta = np.asarray(Xv.T @ xv).ravel() / float(xv @ xv)
    dx = np.asarray(D.M @ x).ravel()[D.drug_conds]

    delta_raw = D.deltas(Xg)
    delta_z = delta_raw / sd
    delta_z_adj = (delta_raw - dx[:, None] * beta[None, :]) / sd
    rng = np.random.default_rng(SEED)
    rows = []
    responder = np.zeros(len(D.cells), dtype=bool)
    stat = np.linalg.norm(delta_z_adj, axis=1)
    for k, c in enumerate(D.drug_conds):
        r = D.cond.iloc[c]
        vi = np.flatnonzero(D.cond_codes == r.veh)
        di = np.flatnonzero(D.cond_codes == c)
        if len(vi) < 16 or len(di) < 8:
            # too few cells for a noise floor or a split-half direction: never "active"
            rows.append(dict(cond=int(c), cell_line=r.cell_line, plate=r.plate, drug=r.drug,
                             dose_uM=r.dose_uM, n=int(r.n), stat=float(stat[k]), floor=np.nan,
                             active=False, p_matched_filter=np.nan, auc=np.nan, responder_frac=np.nan,
                             escaper_frac=np.nan))
            continue
        V = (Xg[vi].toarray() - mu[r.veh] - np.outer(x[vi], beta)) / sd     # depth-adjusted
        Z = (Xg[di].toarray() - mu[r.veh] - np.outer(x[di], beta)) / sd
        # noise floor: vehicle split-halves, A of the drug's size (capped at half) vs the rest
        na = min(len(di), len(vi) // 2)
        P = np.zeros((200, len(vi)))
        for p in range(200):
            perm = rng.permutation(len(vi))
            P[p, perm[:na]] = 1 / na
            P[p, perm[na:]] = -1 / (len(vi) - na)
        # The drug's statistic is mean(drug, nd) - mean(vehicle, nv); the null is mean(A, na) -
        # mean(rest, nv-na). Their noise scales differ (1/nd+1/nv vs 1/na+1/(nv-na)), so the null
        # 95th percentile is rescaled to the drug's own scale before `stat > floor` is asked.
        scale_real = np.sqrt(1 / len(di) + 1 / len(vi))
        scale_null = np.sqrt(1 / na + 1 / (len(vi) - na))
        floor = float(np.percentile(np.linalg.norm(P @ V, axis=1), 95) * scale_real / scale_null)
        # ACTIVE and RESPONDER both come from a cross-fitted matched filter (see cross_fit): the
        # direction is learned on one half of the drug cells AND one half of the vehicle cells,
        # and scored on the other halves, so neither the direction nor the threshold has seen the
        # cells being scored. An earlier version centred drug cells on the same vehicle mean that
        # built the direction; that shared error biased scores upward and called ~50% of inert
        # ixazomib cells responders. The whole-vector norm test (`norm_clears_floor`, kept as a
        # diagnostic) admitted ~99% of conditions for the same reason: the signature is sparse,
        # the noise is not.
        p_mf, resp, auc = cross_fit(Z, V, rng)
        responder[di] = resp
        rows.append(dict(cond=int(c), cell_line=r.cell_line, plate=r.plate, drug=r.drug,
                         dose_uM=r.dose_uM, n=int(r.n), stat=float(stat[k]), floor=floor,
                         norm_clears_floor=bool(stat[k] > floor), p_matched_filter=p_mf,
                         auc=auc, active=bool(p_mf < 0.01),
                         responder_frac=float(resp.mean()), escaper_frac=float(1 - resp.mean())))
    act = pd.DataFrame(rows)
    return dict(delta_raw=delta_raw, delta_z=delta_z, delta_z_adj=delta_z_adj, activity=act,
                responder=responder,
                n_genes=int(det.sum()), Xg=Xg)


# ----------------------------------------------------------------------------- comparisons
def unit_table(D: Design, act: pd.DataFrame) -> pd.DataFrame:
    """Pair units (rows into drug_conds), active-vs-active except for the descriptive pair."""
    pos = {c: k for k, c in enumerate(D.drug_conds)}
    a = act.set_index("cond")
    out = []
    for da, db, match, role in PAIRS:
        A = act[act.drug == da]; B = act[act.drug == db]
        on = ["cell_line", "plate"] if match == "plate" else ["cell_line", "dose_uM"]
        m = A.merge(B, on=on, suffixes=("_a", "_b"))
        for r in m.itertuples():
            both = bool(a.loc[r.cond_a, "active"] and a.loc[r.cond_b, "active"])
            if role != "descriptive_inert" and not both:
                continue
            out.append(dict(pair=f"{da} | {db}", role=role, match=match, cell_line=r.cell_line,
                            well=(r.plate if match == "plate" else f"{r.plate_a}/{r.plate_b}"),
                            plate_a=(r.plate if match == "plate" else r.plate_a), plate_b=(r.plate if match == "plate" else r.plate_b),
                            ka=pos[r.cond_a], kb=pos[r.cond_b], both_active=both,
                            min_auc=float(min(a.loc[r.cond_a, "auc"], a.loc[r.cond_b, "auc"]))))
    return pd.DataFrame(out)


def cos_rows(Da, Db):
    return (Da * Db).sum(1) / (np.linalg.norm(Da, axis=1) * np.linalg.norm(Db, axis=1) + 1e-12)


def distress_axis(Dl: np.ndarray, active: np.ndarray) -> np.ndarray:
    U = Dl[active] / (np.linalg.norm(Dl[active], axis=1, keepdims=True) + 1e-12)
    u = U.mean(0)
    return u / (np.linalg.norm(u) + 1e-12)


def compare(Dl, units, active, ref_cos, sev_data, lines_boot, ref_cos2=None):
    """Similarity of one representation's deltas over the pair units, plus collapse stats."""
    u = distress_axis(Dl, active)
    Dperp = Dl - np.outer(Dl @ u, u)
    units = units.assign(cos=cos_rows(Dl[units.ka], Dl[units.kb]),
                         cos_resid=cos_rows(Dperp[units.ka], Dperp[units.kb]))
    head = units[units.role != "descriptive_inert"]

    def stats(t):
        s = t[t.role == "same_mech"]; x = t[t.role == "cross_mech"]
        out = {"same_mech_cos": s.cos.mean(), "cross_mech_cos": x.cos.mean(),
               "same_mech_resid": s.cos_resid.mean(), "cross_mech_resid": x.cos_resid.mean()}
        out["mech_gap"] = out["same_mech_cos"] - out["cross_mech_cos"]
        out["mech_gap_resid"] = out["same_mech_resid"] - out["cross_mech_resid"]
        rc = ref_cos[t.index]
        out["spearman_vs_data"] = spearmanr(t.cos, rc).statistic if len(t) > 3 else np.nan
        if ref_cos2 is not None:
            out["spearman_vs_data_gcadj"] = (spearmanr(t.cos, ref_cos2[t.index]).statistic
                                             if len(t) > 3 else np.nan)
        return out

    point = stats(head)
    rng = np.random.default_rng(SEED)
    by_line = {l: np.flatnonzero(head.cell_line.values == l) for l in head.cell_line.unique()}
    lines = list(by_line)
    boot = []
    for _ in range(lines_boot):
        pick = rng.choice(len(lines), len(lines), replace=True)
        boot.append(stats(head.iloc[np.concatenate([by_line[lines[i]] for i in pick])]))
    b = pd.DataFrame(boot)
    ci = {k: [float(b[k].quantile(.025)), float(b[k].quantile(.975))] for k in b}
    norm = np.linalg.norm(Dl, axis=1)
    align = np.abs(Dl[active] @ u) / (norm[active] + 1e-12)
    # does pair similarity follow severity rather than the data's own similarity?
    sa, sb = sev_data[head.ka.values], sev_data[head.kb.values]
    Xr = np.column_stack([ref_cos[head.index], np.abs(sa - sb) / (sa + sb), np.log(np.minimum(sa, sb))])
    Xr = (Xr - Xr.mean(0)) / (Xr.std(0) + 1e-12)
    y = (head.cos.values - head.cos.mean()) / (head.cos.std() + 1e-12)
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Xr]), y, rcond=None)[0][1:]
    summary = {k: float(v) for k, v in point.items()}
    summary.update(ci95_cell_line_bootstrap=ci,
                   distress_alignment_mean=float(align.mean()),
                   severity_spearman=float(spearmanr(norm[active], sev_data[active]).statistic),
                   beta_std={"data_cos": float(beta[0]), "severity_mismatch": float(beta[1]),
                             "min_severity": float(beta[2])})
    per_pair = units.groupby(["pair", "role"]).agg(
        n_units=("cos", "size"), n_both_active=("both_active", "sum"), min_auc_mean=("min_auc", "mean"),
        n_lines=("cell_line", "nunique"),
        cos_mean=("cos", "mean"), cos_resid_mean=("cos_resid", "mean")).reset_index()
    per_well = units.groupby(["pair", "well"]).cos.mean().unstack()
    return summary, per_pair, per_well, units


def gene_count_adjust(D: Design, E: np.ndarray) -> np.ndarray:
    """Remove the vehicle's gene-count axis: slope fitted on vehicle cells, within stratum."""
    lg = np.log(D.cells.gene_count.values.astype(float))
    veh = (D.cells.drug == VEH).values
    mu_lg = np.asarray(D.M @ lg).ravel()
    vref = D.cond.veh.values[D.cond_codes]
    vref = np.where(D.cells.drug.values == VEH, D.cond_codes, vref)
    x = lg - mu_lg[vref]
    R = vehicle_residuals(D, E)
    beta = (x[veh] @ R) / (x[veh] @ x[veh])
    return (E - np.outer(x, beta)).astype(np.float32)


def separability(D, units, feats: dict, groups) -> pd.DataFrame:
    """Cross-validated AUROC for drug a vs b, vehicle-centred cells, folds by cell line."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = []
    dc = D.drug_conds
    for pair, t in units[(units.match == "plate")].groupby("pair"):
        ca, cb = dc[t.ka.values], dc[t.kb.values]
        ia = np.flatnonzero(np.isin(D.cond_codes, ca)); ib = np.flatnonzero(np.isin(D.cond_codes, cb))
        idx = np.concatenate([ia, ib]); y = np.r_[np.ones(len(ia)), np.zeros(len(ib))]
        g = groups[idx]
        k = min(5, len(np.unique(g)))
        if k < 2:
            continue
        row = {"pair": pair, "role": t.role.iloc[0], "n_cells": int(len(idx)), "n_lines": int(len(np.unique(g)))}
        for name, F in feats.items():
            p = np.zeros(len(idx))
            for tr, te in GroupKFold(k).split(idx, y, g):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
                clf.fit(F[idx[tr]], y[tr]); p[te] = clf.predict_proba(F[idx[te]])[:, 1]
            row[name] = float(roc_auc_score(y, p))
        out.append(row)
    return pd.DataFrame(out)


def centred(D: Design, E: np.ndarray) -> np.ndarray:
    mu = np.asarray(D.M @ E)
    vref = np.where(D.cells.drug.values == VEH, D.cond_codes, D.cond.veh.values[D.cond_codes])
    return E - mu[vref]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--emb", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true", help="allow writing into an output folder that already holds results")
    a = ap.parse_args()
    a.out = prepare_out(a.out, overwrite=a.overwrite)

    tok, tr_rec, rd_rec, layers = check_recipes(a.data, a.emb)
    if HEADLINE_LAYER not in layers:
        raise SystemExit(f"headline layer {HEADLINE_LAYER} was not extracted")
    cells = pd.read_parquet(a.data / "cells.parquet")
    D = Design(cells)
    X = expression_matrix(a.data, tok.extra["specials"], len(cells))
    ds = data_space(D, X)
    act = ds["activity"]
    act.to_csv(a.out / "activity_and_escapers.csv", index=False)
    # plain ixazomib is inert: it must not shape the shared distress axis or any headline number
    active = act.active.values & (act.drug.values != INERT)
    units = unit_table(D, act)
    sev = np.linalg.norm(ds["delta_z"], axis=1)
    ref_cos = cos_rows(ds["delta_z"][units.ka], ds["delta_z"][units.kb])
    ref_cos = pd.Series(ref_cos, index=units.index)
    ref_cos_adj = pd.Series(cos_rows(ds["delta_z_adj"][units.ka], ds["delta_z_adj"][units.kb]),
                            index=units.index)

    from provenance_20261224 import collect as _collect_provenance
    results = {"provenance": _collect_provenance(__file__), "recipe": {"tokens": tok.fingerprint, "trained": tr_rec.fingerprint,
                          "random": rd_rec.fingerprint, "dtype_fp16": tr_rec.fp16},
               "n_cells": int(len(cells)), "n_genes_data_space": ds["n_genes"],
               "headline_layer": HEADLINE_LAYER, "reps": {}}

    # data space is the reference; its own "comparison" gives the target pattern
    reps = {"data_z": ds["delta_z"], "data_z_gcadj": ds["delta_z_adj"], "data_log1p": ds["delta_raw"]}
    pca, pca_note = centered_pca(ds["Xg"], 50, SEED)   # centred PCA-50 only; no uncentred fallback exists
    results["pca"] = pca_note

    # Both runs held as float16 (~1.4 GB each); one layer is widened to float32 at a time.
    trained = load_run(a.emb / "trained", len(cells), tr_rec.fingerprint, layers)
    random_ = load_run(a.emb / "random", len(cells), rd_rec.fingerprint, layers)

    def per_cell_iter():
        yield "pca50", pca
        for li, L in enumerate(layers):
            yield f"gf_trained@{L}", trained[:, li].astype(np.float32)
            yield f"gf_random@{L}", random_[:, li].astype(np.float32)
    keep_for_sep = {"pca50", f"gf_trained@{HEADLINE_LAYER}", f"gf_random@{HEADLINE_LAYER}"}
    per_cell = {}

    resp_mask = (cells.drug == VEH).values | ds["responder"]
    resp_M = D._mean_op(resp_mask)
    n_resp = np.bincount(D.cond_codes[resp_mask], minlength=len(D.cond))[D.drug_conds]
    ok = n_resp >= 5
    for name, Dl in reps.items():
        s, pp, pw, _ = compare(Dl, units, active, ref_cos, sev, a.boot, ref_cos_adj)
        results["reps"][name] = s
        pp.assign(rep=name, space="raw").to_csv(a.out / f"pairs_{name}.csv", index=False)
    for name, E in per_cell_iter():
        if name in keep_for_sep:
            per_cell[name] = E
        W = zca(vehicle_residuals(D, E))
        variants = {"raw": E, "white": E @ W, "geneadj_raw": gene_count_adjust(D, E)}
        for vname, Ev in variants.items():
            Dl = D.deltas(Ev)
            s, pp, pw, _ = compare(Dl, units, active, ref_cos, sev, a.boot, ref_cos_adj)
            # responder-only drug means (vehicle mean unchanged)
            Dr = D.deltas(Ev, M=resp_M)
            u_ok = units[ok[units.ka.values] & ok[units.kb.values]]
            s["responders_only"] = (compare(Dr, u_ok, active & ok, ref_cos, sev, 0)[0]
                                    if (u_ok.role == "same_mech").any() else None)
            key = f"{name}/{vname}"
            results["reps"][key] = s
            pp.assign(rep=name, space=vname).to_csv(a.out / f"pairs_{name.replace('@', '_L')}_{vname}.csv", index=False)
            if name.endswith(f"@{HEADLINE_LAYER}") or name == "pca50":
                pw.to_csv(a.out / f"per_well_{name.replace('@', '_L')}_{vname}.csv")
            print(f"{key:28s} same {s['same_mech_cos']:+.3f}  cross {s['cross_mech_cos']:+.3f}  "
                  f"gap_resid {s['mech_gap_resid']:+.3f}  rho_data {s['spearman_vs_data']:+.3f}  "
                  f"rho_data_gcadj {s['spearman_vs_data_gcadj']:+.3f}", flush=True)

    # separability, headline layer, raw + whitened, with the gene-count-only baseline
    lg = np.column_stack([np.log(cells.gene_count.values.astype(float)),
                          np.log(cells.tscp_count.values.astype(float))])
    groups = cells.cell_line.values
    sep_rows = []
    for space in ("raw", "white"):
        feats = {}
        for name in ("pca50", f"gf_trained@{HEADLINE_LAYER}", f"gf_random@{HEADLINE_LAYER}"):
            E = per_cell[name]
            if space == "white":
                E = E @ zca(vehicle_residuals(D, E))
            feats[name] = centred(D, E)
        feats["gene_count_only"] = centred(D, lg)
        sp_df = separability(D, units[units.role != "descriptive_inert"], feats, groups).assign(space=space)
        sep_rows.append(sp_df)
    sep = pd.concat(sep_rows, ignore_index=True)
    sep.to_csv(a.out / "separability.csv", index=False)
    rungs = []
    for _, r in sep.iterrows():
        rr = causal_rung(probe_auroc=r[f"gf_trained@{HEADLINE_LAYER}"],
                         baseline_auroc=max(r["pca50"], r["gene_count_only"]),
                         random_init_auroc=r[f"gf_random@{HEADLINE_LAYER}"])
        rungs.append({"pair": r["pair"], "space": r["space"], "rung": rr["rung"],
                      "name": rr["name"], "reasoning": rr["reasoning"]})
    results["rungs"] = rungs

    # descriptive inert arm and escapers
    ina = act[act.drug == INERT]
    bor = act[act.drug == "Bortezomib"]
    results["ixazomib_inert_descriptive"] = {
        "frac_conditions_clearing_dmso_floor": float(ina.active.mean()),
        "median_delta_norm": float(ina.stat.median()),
        "frac_conditions_norm_clears_floor": float(ina.norm_clears_floor.mean()),
        "median_responder_frac": float(ina.responder_frac.median()),
        "bortezomib_median_responder_frac": float(bor.responder_frac.median()),
        "bortezomib_frac_clearing": float(bor.active.mean()),
        "bortezomib_median_delta_norm": float(bor.stat.median())}
    act_ok = act[act.active & (act.drug != INERT)]
    esc_line = act_ok.groupby("cell_line").escaper_frac.mean().sort_values()
    esc_drug = act_ok.groupby("drug").escaper_frac.mean()
    esc_line.to_csv(a.out / "escapers_per_cell_line.csv")
    results["escapers"] = {"per_drug_active_only": esc_drug.to_dict(),
                           "median_over_lines": float(esc_line.median()),
                           "note": "matched-filter score vs a 95th-pct vehicle threshold, so "
                                   "~5% of non-responders pass by construction"}
    results["activity"] = act.groupby("drug").active.agg(["mean", "sum", "size"]).to_dict()
    results["notes"] = {
        "cos_is_noise_attenuated": "each drug effect is a mean over <=48 cells, so cosines between "
            "two noisy deltas sit below the true value, more so in higher-dimensional spaces. Compare "
            "representations through spearman_vs_data and the AUROCs, and the mechanism gap relative "
            "to data_z, not against 1.",
        "separability_excludes_bortezomib_vs_citrate": "that pair is cross-plate by design, so a "
            "classifier would separate it by plate offset; it appears in the cosine tables only.",
        "data_space_genes": "data-space deltas use only the genes Geneformer can see (in vocab and "
            "median dictionary, detected in >=5% of sampled cells), so they are not the same numbers "
            "as the earlier whole-genome concordance results.",
        "activity_is_detectability": "ACTIVE means detectably different from same-plate DMSO "
            "(calibrated: ~1% of vehicle-vs-vehicle splits pass at p<0.01), not strong. It cannot tell "
            "a weak real effect from a well-level offset, so every drug has a per-condition held-out "
            "AUC in activity_and_escapers.csv and min_auc_mean per pair; plain ixazomib is excluded "
            "by name, not by this filter. Responder fraction has a ~8% null floor, not 5%.",
        "escaper_definition": "responder = matched-filter score above the 95th percentile of vehicle "
            "cells, cross-fitted; this is not the project's earlier escaper definition."}
    results["independence"] = ("one well = one drug at one dose, ~50 lines pooled; 3 wells per "
                               "drug. Bootstrap CIs resample cell lines and understate well-level "
                               "uncertainty. Bortezomib vs ixazomib citrate is cross-plate by "
                               "design (plates 1-3 vs 10-12); plate offset measured +0.040.")
    _txt = json.dumps(results, indent=1, default=float)
    from provenance_20261224 import assert_no_local_paths
    assert_no_local_paths(_txt, "gf_analysis results")
    (a.out / "results.json").write_text(_txt)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
