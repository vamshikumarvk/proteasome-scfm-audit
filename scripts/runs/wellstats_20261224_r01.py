"""wellstats-20261224-r01 -- well-level statistics that respect shared physical wells.

Why this exists. A physical Tahoe-100M well is one drug at one dose on one plate (~50 cell lines pooled). The earlier
well-level code keyed a "well" by the plate label (plate-matched pairs) or "plateA/plateB" (dose-matched pairs), so the
individual wells of the two drugs were not recorded, and the same physical well (e.g. bortezomib on plate 1) appears in
several well pairs. Consequences: (1) the pair-level label permutation treated 30 well pairs as exchangeable although
they share wells; (2) the well bootstrap resampled pair keys, not physical wells. This module fixes both.

Physical well id = f"{drug}@{plate}". Pure numpy/pandas; no data needed, so it is unit-tested (tests/test_wellstats.py).
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd


def well_id(drug: str, plate) -> str:
    return f"{drug}@{plate}"


def add_well_ids(units: pd.DataFrame) -> pd.DataFrame:
    """units needs columns pair ('A | B'), plate_a, plate_b. Adds drug_a, drug_b, well_a, well_b (physical wells)."""
    u = units.copy()
    ab = u["pair"].str.split(" | ", regex=False, expand=True)
    u["drug_a"], u["drug_b"] = ab[0], ab[1]
    u["well_a"] = [well_id(d, p) for d, p in zip(u.drug_a, u.plate_a)]
    u["well_b"] = [well_id(d, p) for d, p in zip(u.drug_b, u.plate_b)]
    return u


def well_pair_table(wp: pd.DataFrame) -> pd.DataFrame:
    """Collapse unit rows to one row per (well_a, well_b); keeps drug and role columns."""
    cols = ["pair", "role", "drug_a", "drug_b", "well_a", "well_b"]
    return wp[cols].drop_duplicates().reset_index(drop=True)


def _gap(v, same, w=None):
    w = np.ones(len(v)) if w is None else w
    ws, wc = w[same].sum(), w[~same].sum()
    if ws <= 0 or wc <= 0:
        return np.nan
    return float((v[same] * w[same]).sum() / ws - (v[~same] * w[~same]).sum() / wc)


def shared_well_bootstrap(v, same, well_a, well_b, n_boot=2000, seed=0):
    """Bootstrap of (mean same - mean cross) resampling PHYSICAL wells with replacement.
    A pair is kept with weight mult(well_a)*mult(well_b), zero if either well was not drawn."""
    v = np.asarray(v, float); same = np.asarray(same, bool)
    wa = np.asarray(well_a); wb = np.asarray(well_b)
    wells = np.unique(np.concatenate([wa, wb])); idx = {w: i for i, w in enumerate(wells)}
    ia = np.array([idx[w] for w in wa]); ib = np.array([idx[w] for w in wb])
    rng = np.random.default_rng(seed); out = []
    for _ in range(n_boot):
        mult = np.bincount(rng.integers(0, len(wells), len(wells)), minlength=len(wells)).astype(float)
        g = _gap(v, same, mult[ia] * mult[ib])
        if not np.isnan(g):
            out.append(g)
    out = np.array(out)
    return {"T": _gap(v, same), "n_valid": int(len(out)), "n_wells": int(len(wells)), "se": float(out.std()),
            "ci95": [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]}


def drug_label_permutation(v, drug_a, drug_b, mech: dict):
    """Exact permutation test at the DRUG level. Wells of one drug share a mechanism label, so exchangeable units are
    drugs, not well pairs: enumerate every re-assignment of mechanism classes to drugs that keeps the class sizes, recompute
    which tested pairs are 'same', and compare T = mean(same) - mean(cross). One-sided p = P(T_perm >= T_obs).
    Assignments leaving no same or no cross pair among the tested pairs are dropped and counted."""
    v = np.asarray(v, float); da = np.asarray(drug_a); db = np.asarray(drug_b)
    drugs = sorted(mech); labels = [mech[d] for d in drugs]
    seen, Ts, dropped = set(), [], 0
    for perm in set(itertools.permutations(labels)):
        key = frozenset(frozenset(d for d, l in zip(drugs, perm) if l == c) for c in set(perm))
        if key in seen:
            continue
        seen.add(key); m = dict(zip(drugs, perm))
        same = np.array([m[a] == m[b] for a, b in zip(da, db)])
        t = _gap(v, same)
        if np.isnan(t):
            dropped += 1
        else:
            Ts.append((t, key == frozenset(frozenset(d for d in drugs if mech[d] == c) for c in set(labels))))
    obs = [t for t, is_obs in Ts if is_obs]
    assert len(obs) == 1, "observed assignment must be valid"
    T_obs = obs[0]; T_all = np.array([t for t, _ in Ts])
    return {"T_obs": float(T_obs), "p_one_sided": float((T_all >= T_obs - 1e-12).mean()), "n_assignments": int(len(T_all)),
            "min_attainable_p": float(1 / len(T_all)), "n_dropped": int(dropped)}


def naive_pair_permutation(v, same, n_perm=20000, seed=0):
    """The superseded scheme (labels permuted over pairs that share wells). Kept only to reproduce old numbers."""
    v = np.asarray(v, float); same = np.asarray(same, bool); rng = np.random.default_rng(seed)
    T = _gap(v, same); cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(same); cnt += _gap(v, p) >= T
    return float((cnt + 1) / (n_perm + 1))
