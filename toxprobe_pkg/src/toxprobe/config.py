"""Run configuration. One YAML -> one frozen dataclass tree, so every number in a result
is traceable to a file. Nothing here touches the GPU."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import json
import pathlib

import yaml


def _sub(cls, d: dict | None):
    return cls(**(d or {}))


@dataclass
class DataCfg:
    adapter: str = "synthetic"
    path: str | None = None
    tumor_cell_types: list[str] = field(default_factory=lambda: ["MM1S"])
    vascular_cell_types: list[str] = field(default_factory=lambda: ["HUVEC"])
    # Tahoe has NO endothelial arm, so vascular_cell_types is empty there and every
    # cross-cell mask built from it would be empty -- experiment one would run, report
    # nothing, and not complain. cross_cell_cell_types is the held-out axis actually
    # used: for Tahoe a pre-registered list of cancer cell lines held out of probe
    # training, which makes the claim "across tissue of origin", not "tumour to
    # vasculature". Left empty it falls back to vascular_cell_types, so the synthetic
    # and transfer-test paths are unchanged.
    cross_cell_cell_types: list[str] = field(default_factory=list)
    # "explicit" uses the list above. "auto_holdout" takes a deterministic slice of the
    # cell lines present, which is fine for a first pass but must be frozen into an
    # explicit list before any reported number, or the held-out set moves with the data.
    cross_cell_mode: str = "explicit"
    cross_cell_frac: float = 0.3
    probe_train_drugs: list[str] = field(default_factory=list)
    twin_drugs: list[str] = field(default_factory=lambda: ["bortezomib", "ixazomib"])
    secondary_twin_drugs: list[str] = field(default_factory=lambda: ["bortezomib", "carfilzomib"])
    controls: list[str] = field(default_factory=lambda: ["DMSO"])
    match_on: list[str] = field(default_factory=lambda: ["cell_type", "dose_bin", "time_h", "plate"])
    n_hvg: int = 2048
    # Tahoe-specific paths and selection. Kept here so a run is still one YAML.
    expression_path: str | None = None
    obs_path: str | None = None
    gene_meta_path: str | None = None
    max_cells_per_group: int | None = None
    # Which cell lines to READ from Tahoe. None means all of them. Kept separate from
    # tumor_cell_types / cross_cell_cell_types on purpose: inferring the row filter from
    # those lists made an unset list silently load zero cells.
    cell_names: list[str] | None = None
    # The cross-plate REPLICATION arm (ixazomib citrate, plates 10-12). Named
    # `replication_samples` because `batch_control_samples` overstated it: that arm
    # changes plate AND formulation together, so it replicates the dose axis on disjoint
    # wells rather than controlling for batch. `batch_control_samples` is kept as a
    # deprecated alias so existing configs keep working.
    replication_samples: list[str] = field(default_factory=list)
    batch_control_samples: list[str] = field(default_factory=list)
    split_by: str = "well"

    def replication_arm_samples(self) -> list[str]:
        """Resolved replication-arm sample ids, preferring the new field."""
        return list(self.replication_samples or self.batch_control_samples)


@dataclass
class GeneSetCfg:
    source: str = "builtin_placeholder"
    gmt_path: str | None = None
    terms: dict[str, str] = field(default_factory=dict)
    z_high: float = 1.5   # robust z vs vehicle for 'axis elevated'
    z_low: float = 0.5    # robust z below which an axis counts as not elevated
    mask_label_genes: bool = False
    # Gate thresholds. The gate refuses to extract activations when the coupled label is
    # not realisable; smoke runs lower these because their datasets are tiny by design,
    # which is different from switching the gate off.
    min_coupled_positives: int = 200
    min_cell_lines_with_positives: int = 4


@dataclass
class ModelCfg:
    backbone: str = "toy"
    checkpoint: str | None = None
    random_init: bool = False
    n_input_genes: int = 2048
    fp16: bool = True
    batch_size: int = 8
    layers: Any = "all"


@dataclass
class ProbeCfg:
    pooling: str = "mean"
    l2: float = 1.0
    epochs: int = 200
    lr: float = 1e-2
    standardize: bool = True


@dataclass
class PatchCfg:
    align: str = "gene_matched"
    components: list[str] = field(default_factory=lambda: ["resid"])
    top_k_frac: float = 0.05
    # Joint patching is the primary measurement: single-site patching cannot establish
    # an interaction between components (arXiv:2611.39166). joint_top_k bounds the
    # quadratic pair search -- a forward pass per cell is the budget.
    joint_top_k: int = 6
    n_boot: int = 1000


@dataclass
class SteerCfg:
    alphas: list[float] = field(default_factory=lambda: [0.0, 0.5, 1.0, 2.0])
    layer: Any = "best_probe_layer"
    controls: list[str] = field(default_factory=list)


@dataclass
class Config:
    seed: int = 0
    device: str = "cuda"
    out_dir: str = "runs/default"
    data: DataCfg = field(default_factory=DataCfg)
    gene_sets: GeneSetCfg = field(default_factory=GeneSetCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    probe: ProbeCfg = field(default_factory=ProbeCfg)
    patching: PatchCfg = field(default_factory=PatchCfg)
    steering: SteerCfg = field(default_factory=SteerCfg)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Config":
        raw = yaml.safe_load(pathlib.Path(path).read_text()) or {}
        return cls(
            seed=raw.get("seed", 0),
            device=raw.get("device", "cuda"),
            out_dir=raw.get("out_dir", "runs/default"),
            data=_sub(DataCfg, raw.get("data")),
            gene_sets=_sub(GeneSetCfg, raw.get("gene_sets")),
            model=_sub(ModelCfg, raw.get("model")),
            probe=_sub(ProbeCfg, raw.get("probe")),
            patching=_sub(PatchCfg, raw.get("patching")),
            steering=_sub(SteerCfg, raw.get("steering")),
        )

    def resolved_device(self) -> str:
        import torch

        return self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"

    def save(self, path: str | pathlib.Path) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2))
