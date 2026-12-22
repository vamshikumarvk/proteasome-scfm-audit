"""Synthetic adapter. Exists so the whole pipeline runs end to end today, with no
downloads and no GPU, and so every utility has a test with a known ground truth.

It is a GENERATIVE MODEL OF THE HYPOTHESIS, not data. It bakes in the effect we want
to detect, so a positive result here proves the code works and nothing about biology.
Structure:
  - 3 latent stress axes (ER, oxidative, proteotoxic), each driving its own gene block.
  - Tumor cells: all three axes rise together for both twin drugs (no divergence).
  - Vascular cells: bortezomib raises all three (coupled); the comparator twin
    (ixazomib, and carfilzomib in the secondary arm) raises only the proteotoxic
    axis. That asymmetry is ASSUMED here, not observed: in GSE217898 carfilzomib
    was in fact MORE cytotoxic than bortezomib. Flip `_axis_response` to test the
    pipeline against the opposite ordering.
  - Canonical single-axis stressors raise exactly one axis each; MG-132, a non-twin
    proteasome inhibitor, raises all three. The probe's positive class comes from
    MG-132 and its negatives from vehicle, so both twin drugs stay held out.
  - A plate effect is added so that batch-confound controls have something to remove.
"""
from __future__ import annotations

import numpy as np

from .interface import CellBatch, PerturbationDataset

AXES = ("er", "ox", "pro")

# drug -> per-axis effect size. Canonical stressors are single-axis by design.
DRUG_EFFECTS: dict[str, dict[str, float]] = {
    "DMSO": {"er": 0.0, "ox": 0.0, "pro": 0.0},
    "tunicamycin": {"er": 2.0, "ox": 0.1, "pro": 0.1},
    "thapsigargin": {"er": 1.8, "ox": 0.2, "pro": 0.0},
    "rotenone": {"er": 0.1, "ox": 2.0, "pro": 0.0},
    "antimycin-a": {"er": 0.0, "ox": 1.9, "pro": 0.1},
    "menadione": {"er": 0.2, "ox": 1.7, "pro": 0.0},
    # MG-132 is itself a proteasome inhibitor, so it induces COUPLED stress -- and it is
    # not one of the twin drugs. That is what makes a probe trainable without ever
    # seeing bortezomib or carfilzomib. Any real dataset used here needs at least one
    # such compound (MG-132, epoxomicin) or a co-treatment arm.
    "MG-132": {"er": 2.0, "ox": 1.8, "pro": 2.4},
}


class SyntheticPerturbation(PerturbationDataset):
    name = "synthetic"

    def __init__(self, n_genes: int = 512, cells_per_condition: int = 40,
                 tumor_cell_types=("MM1S",), vascular_cell_types=("HUVEC",),
                 n_plates: int = 3, seed: int = 0, block_size: int = 24):
        self.n_genes = n_genes
        self.cells_per_condition = cells_per_condition
        self.tumor = list(tumor_cell_types)
        self.vascular = list(vascular_cell_types)
        self.n_plates = n_plates
        self.seed = seed
        self.block_size = block_size
        self._genes = [f"GENE{i:04d}" for i in range(n_genes)]
        # Gene blocks that each latent axis loads on. The label gene sets below are
        # deliberately a SUBSET of these, so the gene-masking control has an effect.
        self._blocks = {ax: list(range(k * block_size, (k + 1) * block_size))
                        for k, ax in enumerate(AXES)}

    def gene_names(self) -> list[str]:
        return list(self._genes)

    def label_gene_sets(self) -> dict[str, list[str]]:
        """Stand-in for GO sets: the first half of each axis block."""
        half = self.block_size // 2
        return {f"{ax}_stress": [self._genes[i] for i in self._blocks[ax][:half]] for ax in AXES}

    def _axis_response(self, cell_type: str, drug: str) -> dict[str, float]:
        if drug in DRUG_EFFECTS:
            return DRUG_EFFECTS[drug]
        is_vascular = cell_type in self.vascular
        if drug == "bortezomib":
            return {"er": 2.2, "ox": 2.0, "pro": 2.4} if is_vascular else {"er": 2.1, "ox": 1.9, "pro": 2.4}
        if drug in ("ixazomib", "carfilzomib"):
            # The whole point: vascular-spared -> proteotoxic axis only, no coupling.
            # ER effect is NEGATIVE: mirrors the audited finding that ixazomib
            # suppresses HSPA5/BiP where bortezomib induces it, at matched dose.
            return {"er": -0.6, "ox": 0.1, "pro": 2.4} if is_vascular else {"er": -0.4, "ox": 1.8, "pro": 2.4}
        raise KeyError(drug)

    def load(self) -> CellBatch:
        rng = np.random.default_rng(self.seed)
        drugs = list(DRUG_EFFECTS) + ["bortezomib", "ixazomib", "carfilzomib"]
        cell_types = self.tumor + self.vascular
        rows, ct, dr, dose, time_h, plate = [], [], [], [], [], []
        # A per-cell-type baseline so cell identity is itself decodable (needed by the
        # cell-type-confound control).
        ct_baseline = {c: rng.normal(0, 0.6, self.n_genes) for c in cell_types}
        plate_shift = {p: rng.normal(0, 0.3, self.n_genes) for p in range(self.n_plates)}
        for c in cell_types:
            for d in drugs:
                eff = self._axis_response(c, d)
                for p in range(self.n_plates):
                    n = self.cells_per_condition
                    base = ct_baseline[c] + plate_shift[p]
                    x = rng.normal(base, 1.0, size=(n, self.n_genes))
                    for ax in AXES:
                        latent = rng.normal(eff[ax], 0.3, size=(n, 1))
                        idx = self._blocks[ax]
                        loadings = rng.normal(1.0, 0.2, size=(1, len(idx)))
                        x[:, idx] += latent * loadings
                    rows.append(np.clip(x, 0, None).astype(np.float32))
                    ct += [c] * n
                    dr += [d] * n
                    dose += [0.0 if d == "DMSO" else 1.0] * n
                    time_h += [24.0] * n
                    plate += [f"P{p}"] * n
        return CellBatch(
            expr=np.concatenate(rows, axis=0),
            gene_names=self.gene_names(),
            cell_type=np.array(ct),
            drug=np.array(dr),
            dose=np.array(dose, dtype=np.float32),
            time_h=np.array(time_h, dtype=np.float32),
            plate=np.array(plate),
            dose_units="potency_normalized",
            meta={"synthetic": True, "label_gene_sets": self.label_gene_sets()},
        )
