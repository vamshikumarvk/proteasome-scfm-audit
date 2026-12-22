"""Adapters for real data.

Dataset facts here were verified against the HuggingFace datasets server and the iLINCS
metadata API on 2026-12-08; the sample ids, counts and matched pairs below are read
values, not guesses. Adapters that are not wired yet raise NotYetWiredError with their
open questions, so nothing can silently fall back to synthetic data.

Scope note that shapes every claim from the Tahoe analysis: carfilzomib does not exist in either
single-cell resource, so the primary pair is bortezomib vs ixazomib, and neither resource
has an endothelial arm. GSE217898 is the only public endothelial proteasome-inhibitor
dataset, it is bulk, and it has no ixazomib.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .interface import CellBatch, PerturbationDataset


class NotYetWiredError(NotImplementedError):
    pass


class H5ADAdapter(PerturbationDataset):
    """Generic AnnData adapter -- the fastest path once a file is in hand.

    Expects obs columns given by `obs_map`, e.g.
        {"cell_type": "cell_line", "drug": "perturbation", "dose": "dose_uM",
         "time_h": "time", "plate": "plate"}
    Assumption: X is already CP10K + log1p. Verify with adata.uns before trusting it.
    """

    name = "h5ad"

    def __init__(self, path: str, obs_map: dict[str, str], cell_types=None, drugs=None,
                 dose_units: str = "unknown"):
        self.path, self.obs_map = path, obs_map
        self.cell_types, self.drugs = cell_types, drugs
        self.dose_units = dose_units

    def gene_names(self):
        import anndata

        return list(anndata.read_h5ad(self.path, backed="r").var_names)

    def load(self) -> CellBatch:
        import anndata

        ad = anndata.read_h5ad(self.path)
        om = self.obs_map
        missing = [v for v in om.values() if v not in ad.obs.columns]
        if missing:
            raise KeyError(f"obs columns not found: {missing}; present: {list(ad.obs.columns)}")
        mask = np.ones(ad.n_obs, dtype=bool)
        if self.cell_types is not None:
            mask &= ad.obs[om["cell_type"]].isin(self.cell_types).to_numpy()
        if self.drugs is not None:
            mask &= ad.obs[om["drug"]].isin(self.drugs).to_numpy()
        ad = ad[mask]
        X = ad.X
        X = np.asarray(X.todense() if hasattr(X, "todense") else X, dtype=np.float32)
        return CellBatch(
            expr=X,
            gene_names=list(ad.var_names),
            cell_type=ad.obs[om["cell_type"]].to_numpy().astype(str),
            drug=ad.obs[om["drug"]].to_numpy().astype(str),
            dose=ad.obs[om["dose"]].to_numpy().astype(np.float32),
            time_h=ad.obs[om["time_h"]].to_numpy().astype(np.float32),
            plate=ad.obs[om.get("plate", om["cell_type"])].to_numpy().astype(str),
            dose_units=self.dose_units,
            meta={"source": self.path},
        )


class LINCSL1000Adapter(PerturbationDataset):
    """LINCS L1000, the matched-pair source for activation patching.

    Verified counts: bortezomib has 2,214 signatures (2,086 of them at 20 uM/24 h, only
    11 at 10 uM); ixazomib has 103 across 51 cell lines; carfilzomib has none. The dose
    distributions barely overlap, so pairing at modal doses compares 20 uM against
    10 uM. Use LINCS_MATCHED_PAIRS: 10 exactly matched (line, dose, time) conditions
    across 8 lines, including HA1E.

    Open questions before use:
      1. L1000 is per-well BULK over ~978 landmark genes, so a well read by a
         single-cell model is a pseudo-cell. State it in any claim.
      2. Check landmark coverage of the GO axes first -- under ~5 genes per axis the
         label is noise.
      3. Level 3 vs Level 5 (z-scored, replicate-collapsed) give different label
         distributions, and Level 5 has no counts, so CP10K+log1p is meaningless there.
    """

    name = "lincs_l1000"

    def gene_names(self):
        raise NotYetWiredError(self.__doc__)

    def load(self) -> CellBatch:
        raise NotYetWiredError(self.__doc__)


class GSE217898BulkAdapter(PerturbationDataset):
    """Endothelial evaluation set: GSE217898, ~72 BULK samples of iPSC-derived and aortic
    endothelial cells, with both bortezomib and carfilzomib.

    This adapter exists so the endothelial step is a pure transfer test: the probe trained on
    Tahoe is applied here UNCHANGED. Nothing in this class may be used for fitting.

    What is true of this dataset and must be carried into every claim made from it:
      * It is BULK, so a sample is a population average, not a cell. A single-cell model
        reads it as one pseudo-cell, which is a domain shift on top of the cell-type
        shift. This set tests whether the probe survives BOTH at once.
      * n is about 72 across all arms. With roughly 20-25 samples per arm, the 95% CI on
        an AUROC is on the order of +/-0.12, so only large effects are detectable. State
        the minimum detectable effect, not just the point estimate.
      * The cells are aortic and iPSC-derived endothelium (macrovascular), whereas the
        Sawant paper's mechanism is in HPMEC and HBMEC (microvascular). Different cells.
      * In this dataset carfilzomib was MORE cytotoxic than bortezomib, which is the
        opposite of the ordering the project premise assumes. Do not relabel it to fit
        the premise; the contradiction is the interesting part.

    OPEN QUESTIONS before wiring: the exact GEO supplementary matrix (counts vs TPM vs
    normalized), the sample-level metadata columns for drug, dose, time and cell source,
    and the gene identifier namespace.
    """

    name = "gse217898_bulk"
    is_bulk = True

    def gene_names(self):
        raise NotYetWiredError(self.__doc__)

    def load(self) -> CellBatch:
        raise NotYetWiredError(self.__doc__)


# Verified 2026-12-08 from the HF datasets server. Both drugs sit on the SAME three
# plates at the SAME three doses, so the same cell-line pool and the same DMSO control
# wells serve both arms: dose and control are matched by construction, which is the
# cleanest pairing this project can get.
TAHOE_SAMPLES: dict[str, dict] = {
    "smp_1555": {"drug": "bortezomib", "plate": "plate1", "dose_uM": 0.05, "n_cells": 41157},
    "smp_1651": {"drug": "bortezomib", "plate": "plate2", "dose_uM": 0.50, "n_cells": 79185},
    "smp_1747": {"drug": "bortezomib", "plate": "plate3", "dose_uM": 5.00, "n_cells": 15674},
    "smp_1569": {"drug": "ixazomib", "plate": "plate1", "dose_uM": 0.05, "n_cells": 37046},
    "smp_1665": {"drug": "ixazomib", "plate": "plate2", "dose_uM": 0.50, "n_cells": 117404},
    "smp_1761": {"drug": "ixazomib", "plate": "plate3", "dose_uM": 5.00, "n_cells": 29444},
    # Free batch control: ixazomib citrate, same active moiety, different salt and plates.
    "smp_2438": {"drug": "ixazomib-citrate", "plate": "plate10", "dose_uM": 0.05, "n_cells": None},
    "smp_2534": {"drug": "ixazomib-citrate", "plate": "plate11", "dose_uM": 0.50, "n_cells": None},
    "smp_2630": {"drug": "ixazomib-citrate", "plate": "plate12", "dose_uM": 5.00, "n_cells": None},
}

# 10 exactly matched (cell line, dose, time) LINCS pairs at 10 uM. Do NOT pair at modal
# doses: bortezomib is overwhelmingly 20 uM/24h while ixazomib tops out at 10 uM, so the
# modal arms are a dose contrast wearing a drug contrast's clothes.
LINCS_MATCHED_PAIRS: list[dict] = [
    {"cell_line": "A549", "dose_uM": 10.0, "time_h": 6},
    {"cell_line": "MCF7", "dose_uM": 10.0, "time_h": 6},
    {"cell_line": "MCF7", "dose_uM": 10.0, "time_h": 24},
    {"cell_line": "PC3", "dose_uM": 10.0, "time_h": 6},
    {"cell_line": "PC3", "dose_uM": 10.0, "time_h": 24},
    {"cell_line": "HCC515", "dose_uM": 10.0, "time_h": 6},
    {"cell_line": "HELA", "dose_uM": 10.0, "time_h": 24},
    {"cell_line": "HT29", "dose_uM": 10.0, "time_h": 24},
    {"cell_line": "YAPC", "dose_uM": 10.0, "time_h": 24},
    # The only non-cancer line in either resource (immortalized normal kidney
    # epithelium). With no endothelium in the matched data, this is the closest proxy
    # for "healthy tissue the drug is not meant to kill".
    {"cell_line": "HA1E", "dose_uM": 10.0, "time_h": 24, "healthy_proxy": True},
]


class Tahoe100MAdapter(PerturbationDataset):
    """Tahoe-100M, the primary single-cell source: 319,910 cells across the six drug
    samples in TAHOE_SAMPLES.

    Join path (verified): `obs_metadata` is 100,648,790 rows, one per cell, and is the
    join table. Filter on `sample` for a drug/dose arm, then on `cell_name` or
    `cell_line` for tissue of origin. `pass_filter` and `pcnt_mito` are the QC gates;
    `phase`, `S_score` and `G2M_score` are carried as covariates because proteasome
    inhibition arrests the cell cycle, so phase leaks into any stress probe that does
    not balance or regress it out.

    Two things this adapter does not do, by design: it ignores
    `pseudobulk_differential_expression` (only A549, COLO 205 and HT-29 for these drugs,
    so any other line needs local pseudobulking), and it does not download -- point it
    at local parquet, because streaming a 100M-row table per experiment is not a
    pipeline.

    IMPORTANT: there is no endothelial arm here. Everything in Tahoe is a cancer line,
    so the Tahoe "cross-cell-type" axis is tissue-of-origin across cancer lines. Say
    that in the write-up rather than borrowing the vascular framing.
    """

    name = "tahoe_100m"

    def __init__(self, obs_metadata_path: str | None = None,
                 expression_data_path: str | None = None,
                 samples: Sequence[str] = ("smp_1555", "smp_1651", "smp_1747",
                                           "smp_1569", "smp_1665", "smp_1761"),
                 cell_names: Sequence[str] | None = None,
                 min_genes: int = 200, max_pcnt_mito: float = 20.0):
        self.obs_path, self.expr_path = obs_metadata_path, expression_data_path
        self.samples, self.cell_names = list(samples), cell_names
        self.min_genes, self.max_pcnt_mito = min_genes, max_pcnt_mito

    def _require_paths(self) -> None:
        if not (self.obs_path and self.expr_path):
            raise NotYetWiredError(
                "Tahoe needs local parquet: pass obs_metadata_path and "
                "expression_data_path. Pull only the six samples in TAHOE_SAMPLES "
                "(319,910 cells), never the whole 100M-row table.")

    def gene_names(self):
        self._require_paths()
        import pyarrow.parquet as pq

        return [f.name for f in pq.ParquetFile(self.expr_path).schema_arrow
                if f.name not in {"sample", "BARCODE_SUB_LIB_ID"}]

    def load(self) -> CellBatch:
        self._require_paths()
        import pandas as pd

        obs = pd.read_parquet(self.obs_path)
        obs = obs[obs["sample"].isin(self.samples)]
        if "pass_filter" in obs:
            obs = obs[obs["pass_filter"].astype(bool)]
        if "gene_count" in obs:
            obs = obs[obs["gene_count"] >= self.min_genes]
        if "pcnt_mito" in obs:
            obs = obs[obs["pcnt_mito"] <= self.max_pcnt_mito]
        if self.cell_names is not None:
            obs = obs[obs["cell_name"].isin(self.cell_names)]
        if obs.empty:
            raise ValueError("no cells survived the sample/QC filters")
        expr = pd.read_parquet(self.expr_path)
        key = "BARCODE_SUB_LIB_ID"
        expr = expr.set_index(key).loc[obs[key]]
        genes = [c for c in expr.columns if c != "sample"]
        meta = {s: TAHOE_SAMPLES[s] for s in self.samples if s in TAHOE_SAMPLES}
        return CellBatch(
            expr=expr[genes].to_numpy(dtype="float32"),
            gene_names=list(genes),
            cell_type=obs["cell_name"].to_numpy().astype(str),
            drug=np.array([meta[s]["drug"] if s in meta else str(s) for s in obs["sample"]]),
            dose=np.array([meta[s]["dose_uM"] if s in meta else np.nan
                           for s in obs["sample"]], dtype="float32"),
            time_h=np.full(len(obs), np.nan, dtype="float32"),  # single timepoint
            plate=obs["plate"].to_numpy().astype(str),
            dose_units="uM",
            covariates={k: obs[k].to_numpy() for k in
                        ("phase", "S_score", "G2M_score", "pcnt_mito", "gene_count")
                        if k in obs},
            meta={"source": "Tahoe-100M", "samples": meta,
                  "warning": "cancer lines only; no endothelial arm"},
        )


def build_dataset(cfg):
    """Factory used by every experiment script, so the adapter is a one-line config change."""
    d = cfg.data
    if d.adapter == "synthetic":
        from .synthetic import SyntheticPerturbation

        return SyntheticPerturbation(
            tumor_cell_types=d.tumor_cell_types,
            vascular_cell_types=d.vascular_cell_types,
            seed=cfg.seed,
        )
    if d.adapter == "h5ad":
        if not d.path:
            raise ValueError("data.path is required for the h5ad adapter")
        return H5ADAdapter(d.path, obs_map={
            "cell_type": "cell_type", "drug": "drug", "dose": "dose",
            "time_h": "time_h", "plate": "plate"})
    if d.adapter == "tahoe":
        # The real parquet layout is sparse, so this goes through TahoeSparseAdapter.
        # Tahoe100MAdapter above assumed a wide dense table joined on barcode and would
        # have been wrong on the real files in three ways; it is kept only as a record
        # of the verified sample ids.
        from .tahoe_real import TahoeSelection, TahoeSparseAdapter

        expr = d.expression_path or (d.path and f"{d.path}/expression_data.parquet")
        obs = d.obs_path or (d.path and f"{d.path}/obs_metadata.parquet")
        gmeta = d.gene_meta_path or (d.path and f"{d.path}/gene_metadata.parquet")
        if not (expr and obs and gmeta):
            raise NotYetWiredError(
                "the tahoe adapter needs data.expression_path, data.obs_path and "
                "data.gene_meta_path (or data.path holding all three). Pull only the "
                "samples in TAHOE_SAMPLES; never stream the 100M-row table per run.")
        samples = list(TAHOE_SAMPLES) + list(d.replication_arm_samples())
        return TahoeSparseAdapter(expr, obs, gmeta, TahoeSelection(
            samples=sorted(set(samples)),
            cell_names=list(d.cell_names) if d.cell_names else None,
            max_cells_per_group=d.max_cells_per_group, seed=cfg.seed))
    if d.adapter == "gse217898":
        return GSE217898BulkAdapter()
    if d.adapter == "lincs":
        return LINCSL1000Adapter()
    raise ValueError(f"unknown adapter {d.adapter!r}")
