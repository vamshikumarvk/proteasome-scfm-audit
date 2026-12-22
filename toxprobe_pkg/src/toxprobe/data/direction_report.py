"""Per-gene direction check, to be run BEFORE any label is built.

Motivation, from the data audit: HSPA5 (BiP), the canonical ER-stress chaperone, moves
UP under bortezomib and DOWN under ixazomib in the same cell lines at the same doses,
with both sides significant in 7 of 9 matched conditions. If the rest of GO:0034976 is
sign-discordant like that, a mean-of-set score averages opposing genes toward zero and
the "ER stress axis" measures nothing.

So: report, per gene, the signed effect of each drug against its own controls, and the
fraction of the set on which the two drugs agree. A set with low concordance is either
split into coherent sub-signatures or dropped -- it is not averaged.
"""
from __future__ import annotations

import numpy as np

from .interface import CellBatch


def signed_effects(batch: CellBatch, drug: str, control_drugs=("DMSO", "untreated"),
                   genes: list[str] | None = None) -> dict[str, float]:
    """Mean difference per gene against controls of the same cell_type x plate stratum.
    Deliberately not a DE test: this is a direction check, not a p-value."""
    name_to_idx = {g: i for i, g in enumerate(batch.gene_names)}
    cols = ([name_to_idx[g] for g in genes if g in name_to_idx] if genes
            else list(range(len(batch.gene_names))))
    names = [batch.gene_names[c] for c in cols]
    strata = np.char.add(np.char.add(batch.cell_type.astype(str), "|"), batch.plate.astype(str))
    is_ctrl = np.isin(batch.drug, list(control_drugs))
    is_drug = batch.drug == drug
    diffs = []
    for s in np.unique(strata):
        m = strata == s
        if not (m & is_drug).any() or not (m & is_ctrl).any():
            continue
        diffs.append(batch.expr[np.ix_(m & is_drug, cols)].mean(0)
                     - batch.expr[np.ix_(m & is_ctrl, cols)].mean(0))
    if not diffs:
        raise ValueError(f"no stratum holds both {drug!r} and a control arm")
    eff = np.mean(np.stack(diffs), axis=0)
    return dict(zip(names, eff.tolist()))


def concordance(batch: CellBatch, gene_sets: dict[str, list[str]], drug_a: str,
                drug_b: str, control_drugs=("DMSO", "untreated")) -> dict:
    """Per-set fraction of genes on which the two drugs move the same way, plus the
    genes that disagree. Read this before trusting any axis score."""
    out = {}
    for name, genes in gene_sets.items():
        ea = signed_effects(batch, drug_a, control_drugs, genes)
        eb = signed_effects(batch, drug_b, control_drugs, genes)
        shared = [g for g in ea if g in eb]
        agree = [g for g in shared if np.sign(ea[g]) == np.sign(eb[g])]
        disagree = sorted((g for g in shared if g not in set(agree)),
                          key=lambda g: -(abs(ea[g]) + abs(eb[g])))
        out[name] = {
            "n_genes": len(shared),
            "concordance": len(agree) / len(shared) if shared else float("nan"),
            "top_discordant": [{"gene": g, drug_a: ea[g], drug_b: eb[g]} for g in disagree[:10]],
            "verdict": ("usable" if shared and len(agree) / len(shared) >= 0.7 else
                        "SPLIT OR DROP: the two drugs move this set in opposite directions, "
                        "so a mean-of-set score averages opposing genes toward zero"),
        }
    return out
