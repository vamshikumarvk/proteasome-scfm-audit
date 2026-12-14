"""Shared setup so the three experiments cannot drift apart on splits or labels."""
from __future__ import annotations

import json
import pathlib
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

from ..config import Config
from ..data.gene_sets import coupled_stress_labels, load_gene_sets, mask_label_genes
from ..data.label_feasibility import auto_holdout_cell_types
from ..data.interface import CellBatch
from ..data.real_adapters import build_dataset
from ..models.backbone import build_backbone
from ..models.extract import extract
from ..models.hooks import all_points
from ..models.recipe import PreprocessingRecipe


def assert_zero_shared_wells(wells_train, wells_eval, label: str = "split") -> dict:
    """Hard leakage guard: no well may appear on both sides of an evaluation.

    This is a GUARD, not the primary split. Cell line is nested inside the well in
    Tahoe, so the primary cell-line hold-out shares wells with training by construction
    and that is correct -- the cells are different cells of the same pooled well. What
    must never happen is the same well being counted as independent on both sides of a
    reported comparison, because cell lines sharing a well are not independent
    observations: about 35% of what two halves of a well share is not reproduced by a
    replicate well (Huang, arXiv:2611.01604, verified). Raises rather than warns.
    """
    a = {str(x) for x in np.asarray(wells_train).tolist()}
    b = {str(x) for x in np.asarray(wells_eval).tolist()}
    shared = sorted(a & b)
    if shared:
        raise ValueError(
            f"{label}: {len(shared)} well(s) appear on both sides of the evaluation "
            f"({shared[:5]}{' ...' if len(shared) > 5 else ''}). Cells from one well "
            "are not independent observations, so this comparison would be inflated. "
            "Fix the split rather than the threshold.")
    return {"check": label, "zero_shared_wells": True,
            "n_wells_train": len(a), "n_wells_eval": len(b),
            "wells_train": sorted(a), "wells_eval": sorted(b),
            "why": ("strict leakage guard. ~35% of what two halves of a well share is "
                    "not reproduced by a replicate well (arXiv:2611.01604), so a shared "
                    "well between train and eval inflates the number.")}


@dataclass
class Setup:
    cfg: Config
    batch: CellBatch          # raw data (labels come from this)
    model_input: CellBatch    # what the model sees (may have label genes masked)
    labels: object
    backbone: object
    device: str
    gene_sets: dict = field(default_factory=dict)  # the resolved axis sets, for the gate
    controls: tuple = ()      # vehicle spellings as they appear in THIS dataset
    recipe: object = None     # PreprocessingRecipe: pinned, and asserted before reuse

    def held_out_cell_types(self) -> list[str]:
        """The cell lines the probe never trains on -- experiment one's transfer axis.

        Tahoe has no endothelium, so `vascular_cell_types` is empty there and every mask
        built from it would be empty: the experiment would run, report nothing and not
        complain. The transfer axis is therefore a held-out set of CELL LINES, and the
        claim is "across tissue of origin", not "tumour to vasculature".

        `explicit` is the only mode that may produce a reported number. `auto_holdout`
        is for a first pass and is deterministic, but the held-out set moves with the
        data, so freeze it into the config before reporting anything.
        """
        d, b = self.cfg.data, self.batch
        if d.cross_cell_cell_types:
            return list(d.cross_cell_cell_types)
        if d.cross_cell_mode == "auto_holdout":
            return auto_holdout_cell_types(sorted(set(b.cell_type.tolist())),
                                           d.cross_cell_frac)
        return list(d.vascular_cell_types)

    def masks(self) -> dict[str, np.ndarray]:
        d, b, y = self.cfg.data, self.batch, self.labels.y
        keep = y >= 0
        stressors = list(d.probe_train_drugs) + list(d.controls)
        twins = list(d.twin_drugs)
        held = self.held_out_cell_types()
        cross = np.isin(b.cell_type, held)
        seen = ~cross
        # `probe_train_drugs: []` now means "every drug except the evaluated pair", which
        # is what the Tahoe path needs: Tahoe has no proteasome inhibitor outside the
        # pair, so positives are selected by module score across all other compounds
        # rather than sourced from one named inducer. The pair is still excluded, so the
        # twin evaluation stays out of distribution.
        if not d.probe_train_drugs:
            train_drugs = ~np.isin(b.drug, twins)
        else:
            train_drugs = np.isin(b.drug, stressors)
        m = {
            # Probe and readout training: SEEN cell lines, non-evaluated drugs only.
            "train": keep & seen & train_drugs,
            "indist_test": keep & seen & train_drugs,
            # The transfer test: same drugs, cell lines the probe never saw.
            "cross_cell": keep & cross & train_drugs,
            "twin_vascular": keep & cross & np.isin(b.drug, twins + list(d.controls)),
            "twin_contrast": cross & np.isin(b.drug, twins),
            "tumor_task": keep & seen & np.isin(b.drug, twins + list(d.controls)),
        }
        empty = [k for k, v in m.items() if not v.any()]
        # The twin masks carry the evaluation the project exists for. Empty, they do not
        # crash -- the metrics just come out nan -- so say so loudly rather than let a
        # nan be read as a weak result.
        twin_empty = [k for k in ("twin_vascular", "twin_contrast", "tumor_task")
                      if k in empty]
        if twin_empty:
            warnings.warn(
                f"masks {twin_empty} are EMPTY, so the twin-drug metrics will be nan, "
                "not weak. Usual cause: every cell of the evaluated pair in the "
                "held-out cell lines fell in the dropped middle band of the label, or "
                "the pair is absent from those lines. Check the gate's per_drug counts "
                "before reading any twin number.", RuntimeWarning)
        if "train" in empty or "cross_cell" in empty:
            raise ValueError(
                f"masks {empty} are empty, so the experiment would report nothing. "
                f"held-out cell types = {held}; cell types present = "
                f"{sorted(set(b.cell_type.tolist()))[:20]}; drugs present = "
                f"{sorted(set(b.drug.tolist()))[:20]}. Set data.cross_cell_cell_types "
                "to lines that exist in the data, or data.cross_cell_mode to "
                "'auto_holdout' for a first pass.")
        return m

    def replication_arm_masks(self) -> dict:
        """The primary evaluated arm and the cross-plate REPLICATION arm.

        Primary pair: bortezomib and plain ixazomib, both on plates 1/2/3 at the same
        three doses, so plate, vehicle and cell-line pool are matched by construction.

        Replication arm: ixazomib citrate on plates 10/11/12. It is a REPLICATION, not a
        control: it changes plate AND formulation (salt) at the same time, so a
        difference between the arms cannot be attributed to either one. Its value is
        that it is the only truly well-disjoint repeat of the dose axis available, which
        is what the zero-shared-well check needs.
        """
        d, b = self.cfg.data, self.batch
        rep_samples = [str(x) for x in d.replication_arm_samples()]
        well = np.asarray(b.well).astype(str)
        rep = np.isin(well, rep_samples) if rep_samples else np.zeros(len(b), bool)
        ixa = d.twin_drugs[1] if len(d.twin_drugs) > 1 else d.twin_drugs[0]
        primary = (b.drug == ixa) & ~rep
        out = {
            "primary_same_plate": primary,
            "replication_cross_plate": rep,
            "replication_samples_configured": rep_samples,
            "available": bool(rep.any() and primary.any()),
        }
        if not out["available"]:
            out["why_unavailable"] = (
                "the cross-plate replication arm is not in this batch: "
                f"{int(rep.sum())} cells matched samples {rep_samples} and "
                f"{int(primary.sum())} cells matched {ixa!r} on the primary plates. The "
                "plate-restricted download excludes plates 10-12, so this is expected "
                "until a wider fetch is run -- report it as not measured, never as a "
                "null result.")
        return out

    def well_split(self, mask: np.ndarray, frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Split by WELL, never by cell.

        The well explains 30-35% of reproducible variance in Tahoe and that component is
        shared by every cell in it, so same-well evaluation inflates AUROC by 0.2-0.4.
        Plate-level splitting is coarser and also fine; cell-level splitting leaks.
        """
        return self._group_split(mask, np.asarray(self.batch.well), frac)

    def plate_split(self, mask: np.ndarray, frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Coarser split by plate. Prefer `well_split`."""
        return self._group_split(mask, np.asarray(self.batch.plate), frac)

    def leave_one_cell_line_out(self, mask: np.ndarray):
        """Yield (line, train, test) per held-out cell line.

        Use this to CHOOSE the probe layer, so the layer is not selected on the number
        being reported -- layer-selection bias is the easiest way to manufacture a
        result here.
        """
        for line in np.unique(self.batch.cell_type[mask]):
            held = self.batch.cell_type == line
            yield str(line), mask & ~held, mask & held

    def _group_split(self, mask: np.ndarray, groups: np.ndarray,
                     frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        g = np.unique(groups[mask])
        rng = np.random.default_rng(self.cfg.seed)
        g = rng.permutation(g)
        n = max(1, int(len(g) * frac))
        tr_g, te_g = set(g[:n].tolist()), set(g[n:].tolist()) or set(g[:n].tolist())
        in_tr = np.array([x in tr_g for x in groups])
        in_te = np.array([x in te_g for x in groups])
        return mask & in_tr, mask & in_te


def resolve_control_drugs(batch: CellBatch, configured) -> tuple[str, ...]:
    """Map the configured vehicle names onto the spellings present in the data.

    Raises rather than warns when nothing matches: a missing vehicle arm does not
    degrade the label, it replaces it with a different one.
    """
    from ..data.tahoe_real import DRUG_ALIASES, _norm

    present = {str(d) for d in np.unique(batch.drug)}
    by_norm: dict[str, list[str]] = {}
    for d in present:
        by_norm.setdefault(_norm(d), []).append(d)
    hits: set[str] = set()
    for name in list(configured) or ["DMSO"]:
        for alias in DRUG_ALIASES.get(name, [name]):
            na = _norm(alias)
            hits.update(by_norm.get(na, []))
            hits.update(x for k, v in by_norm.items() if na and na in k for x in v)
    if not hits:
        raise ValueError(
            f"no vehicle arm found. Configured controls {list(configured)} matched none "
            f"of the drugs present: {sorted(present)[:30]}. The robust-z thresholds are "
            "defined against vehicle cells, so without them the label silently becomes "
            "a whole-stratum z -- a different label. Add the real spelling to "
            "data.controls or to DRUG_ALIASES.")
    return tuple(sorted(hits))


def setup(cfg: Config) -> Setup:
    ds = build_dataset(cfg)
    batch = ds.load()
    gene_sets = load_gene_sets(cfg, ds)
    # Resolve the vehicle arm to the spellings actually in THIS dataset before
    # labelling. This used to be skipped entirely -- coupled_stress_labels fell back to
    # its default ("DMSO", "untreated", "vehicle") while Tahoe spells it "DMSO_TF", so
    # no stratum had a vehicle arm, every stratum silently used ITSELF as the reference,
    # and the label became a whole-stratum z. That is the exact definition the design
    # rejected for being unstable, substituted without a word in the output.
    controls = resolve_control_drugs(batch, cfg.data.controls)
    labels = coupled_stress_labels(batch, gene_sets, cfg.gene_sets.z_high,
                                   cfg.gene_sets.z_low, control_drugs=controls,
                                   seed=cfg.seed)
    model_input = mask_label_genes(batch, labels.label_genes) if cfg.gene_sets.mask_label_genes else batch
    backbone = build_backbone(cfg, n_genes=len(batch.gene_names))
    recipe = PreprocessingRecipe.from_config(
        cfg,
        gene_id_namespace=("ensembl" if cfg.model.backbone == "geneformer" else "symbol"),
        n_cells=len(batch), n_genes=len(batch.gene_names),
        adapter=getattr(ds, "name", "unknown"),
        vehicle_spellings=list(controls),
    )
    recipe = replace(recipe, n_label_genes_masked=(
        len(labels.label_genes) if cfg.gene_sets.mask_label_genes else 0))
    return Setup(cfg=cfg, batch=batch, model_input=model_input, labels=labels,
                 backbone=backbone, device=cfg.resolved_device(), gene_sets=gene_sets,
                 controls=controls, recipe=recipe)


def residual_activations(s: Setup) -> dict:
    points = all_points(s.backbone, "resid")
    return extract(s.backbone, s.model_input, points, device=s.device,
                   batch_size=s.cfg.model.batch_size, pooling=s.cfg.probe.pooling)


def write_json(obj, path: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    p.write_text(json.dumps(obj, indent=2, default=default))
    return p
