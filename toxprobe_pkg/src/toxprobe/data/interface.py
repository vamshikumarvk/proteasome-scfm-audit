"""The one data contract. Every adapter returns CellBatch; nothing downstream knows
which dataset it came from, so the dataset can be swapped without touching the experiments.

Convention: `expr` is log1p of CP10K-normalized counts, genes in `gene_names` order.
`dose` is potency-normalized where the source allows it (see dose_units) -- the
bortezomib/carfilzomib comparison is only valid at matched *potency*, not matched
concentration, so this field carries which one you actually have.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np


@dataclass
class CellBatch:
    expr: np.ndarray                 # (n_cells, n_genes) float32
    gene_names: list[str]
    cell_type: np.ndarray            # (n_cells,) str
    drug: np.ndarray                 # (n_cells,) str
    dose: np.ndarray                 # (n_cells,) float
    time_h: np.ndarray               # (n_cells,) float
    plate: np.ndarray                # (n_cells,) str
    # The WELL is the unit of independence, not the plate and certainly not the cell:
    # in Tahoe the well explains 30-35% of reproducible variance and that component is
    # shared by every cell in it, so two cells from one well are near-duplicates with
    # respect to a stress label. Same-well evaluation inflates AUROC by 0.2-0.4.
    # Left empty, it is derived as drug|dose|plate, which is the well in a screen like
    # Tahoe where one well is one drug-dose on one plate.
    well: np.ndarray | None = None
    dose_units: str = "uM"           # "uM" | "potency_normalized" | "unknown"
    # Per-cell covariates to stratify or regress out. For Tahoe: phase, S_score,
    # G2M_score, pcnt_mito, gene_count. Cell cycle matters here specifically because
    # proteasome inhibition arrests the cycle, so phase leaks straight into any stress
    # probe unless it is balanced or regressed out.
    covariates: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.expr.shape[0]
        if self.well is None:
            self.well = np.array([f"{d}|{s}|{p}" for d, s, p in
                                  zip(self.drug, self.dose, self.plate)])
        for name in ("cell_type", "drug", "dose", "time_h", "plate", "well"):
            arr = np.asarray(getattr(self, name))
            if arr.shape[0] != n:
                raise ValueError(f"{name} has {arr.shape[0]} rows, expr has {n}")
            setattr(self, name, arr)
        if self.expr.shape[1] != len(self.gene_names):
            raise ValueError("expr columns must match gene_names")
        for k, v in self.covariates.items():
            if np.asarray(v).shape[0] != n:
                raise ValueError(f"covariate {k!r} has the wrong length")

    def __len__(self) -> int:
        return self.expr.shape[0]

    def select(self, idx) -> "CellBatch":
        idx = np.asarray(idx)
        return CellBatch(
            expr=self.expr[idx],
            gene_names=list(self.gene_names),
            cell_type=self.cell_type[idx],
            drug=self.drug[idx],
            dose=self.dose[idx],
            time_h=self.time_h[idx],
            plate=self.plate[idx],
            well=np.asarray(self.well)[idx],
            dose_units=self.dose_units,
            covariates={k: np.asarray(v)[idx] for k, v in self.covariates.items()},
            meta=dict(self.meta),
        )

    def where(self, *, cell_types: Sequence[str] | None = None,
              drugs: Sequence[str] | None = None) -> "CellBatch":
        mask = np.ones(len(self), dtype=bool)
        if cell_types is not None:
            mask &= np.isin(self.cell_type, list(cell_types))
        if drugs is not None:
            mask &= np.isin(self.drug, list(drugs))
        return self.select(np.flatnonzero(mask))

    def dose_bin(self, n_bins: int = 3) -> np.ndarray:
        """Quantile dose bins *within drug*, used for counterfactual matching."""
        out = np.zeros(len(self), dtype=int)
        for d in np.unique(self.drug):
            m = self.drug == d
            vals = self.dose[m]
            if np.allclose(vals, vals[0]):
                continue
            edges = np.quantile(vals, np.linspace(0, 1, n_bins + 1)[1:-1])
            out[m] = np.digitize(vals, edges)
        return out


class PerturbationDataset(abc.ABC):
    """Adapters implement this and nothing else."""

    name: str = "abstract"

    @abc.abstractmethod
    def gene_names(self) -> list[str]: ...

    @abc.abstractmethod
    def load(self) -> CellBatch:
        """Return the whole (filtered) dataset in memory. Fine for L1000-scale and for
        a cell-type-filtered slice of a large single-cell corpus; a streaming adapter
        would override `iter_batches` instead."""

    def iter_batches(self, batch_size: int = 256) -> Iterator[CellBatch]:
        full = self.load()
        for i in range(0, len(full), batch_size):
            yield full.select(np.arange(i, min(i + batch_size, len(full))))

    def describe(self) -> dict:
        b = self.load()
        return {
            "adapter": self.name,
            "n_cells": len(b),
            "n_genes": len(b.gene_names),
            "cell_types": sorted(set(b.cell_type.tolist())),
            "drugs": sorted(set(b.drug.tolist())),
            "dose_units": b.dose_units,
            "plates": len(set(b.plate.tolist())),
        }
