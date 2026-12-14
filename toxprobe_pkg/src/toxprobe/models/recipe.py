"""Pin the preprocessing recipe, and refuse to apply a probe across a mismatch.

Why. "The Effect of Preprocessing Choices on Single-Cell Foundation Models"
(ICBINB-Bio, NeurIPS 2026) finds that changing any ONE preprocessing step -- denoising,
normalisation, HVG selection, value encoding, neighbour graph -- replaces 86% of a
cell's nearest neighbours, that normalisation alone can cost 13 accuracy points, and
that a mismatch between the fitting recipe and the inference recipe drops accuracy TO
CHANCE. Relabelled cells are over-represented in rare populations, which is exactly
where our held-out-cell-line arm lives.

So the recipe is not a comment in a config. It is a fingerprint, stored beside every
probe and every activation cache, and `assert_same` is called before a probe fitted
under one recipe is applied under another. Without it, a transfer result at chance is
indistinguishable from a preprocessing mismatch -- and the mismatch is the more likely
of the two.

What goes in the fingerprint is everything that changes which token lands at which
position, or what value a gene has: the normalisation, the gene-id namespace, the
sequence length, the vocabulary and median dictionaries (by content hash, not filename),
and the sentinel handling in the sparse reader.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


def _hash_file(path: str | None) -> str | None:
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _hash_obj(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class PreprocessingRecipe:
    """Everything that decides what the model actually reads."""

    # Expression side
    normalization: str = "log1p_cp10k"      # what CellBatch.expr holds
    encoding: str = "geneformer_rank_value"  # how the model input is built
    gene_id_namespace: str = "ensembl"       # "ensembl" | "symbol"
    seq_len: int = 2048
    n_input_genes: int = 2048
    sentinel_stripped: bool = True           # the Tahoe sparse leading-sentinel rule
    hvg_selection: str | None = None         # None = no HVG step
    # Model side
    backbone: str = "geneformer"
    checkpoint: str | None = None
    random_init: bool = False
    fp16: bool = True
    pooling: str = "mean"
    # Dictionary identity by CONTENT, so a renamed or re-released pickle is caught
    token_dictionary_sha: str | None = None
    gene_median_dictionary_sha: str | None = None
    # Label side: masking changes the input, so it belongs in the fingerprint
    mask_label_genes: bool = False
    n_label_genes_masked: int = 0
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg, token_dict_path: str | None = None,
                    gene_median_path: str | None = None,
                    gene_id_namespace: str = "ensembl", **extra) -> "PreprocessingRecipe":
        return cls(
            encoding=("geneformer_rank_value" if cfg.model.backbone == "geneformer"
                      else f"{cfg.model.backbone}_default"),
            gene_id_namespace=gene_id_namespace,
            seq_len=cfg.model.n_input_genes,
            n_input_genes=cfg.model.n_input_genes,
            backbone=cfg.model.backbone,
            checkpoint=cfg.model.checkpoint,
            random_init=cfg.model.random_init,
            fp16=cfg.model.fp16,
            pooling=cfg.probe.pooling,
            token_dictionary_sha=_hash_file(token_dict_path),
            gene_median_dictionary_sha=_hash_file(gene_median_path),
            mask_label_genes=cfg.gene_sets.mask_label_genes,
            extra=dict(extra),
        )

    @property
    def fingerprint(self) -> str:
        d = asdict(self)
        d.pop("extra", None)   # extra is provenance, not identity
        return _hash_obj(d)

    def to_dict(self) -> dict:
        return {**asdict(self), "fingerprint": self.fingerprint}

    def differences(self, other: "PreprocessingRecipe") -> dict:
        a, b = asdict(self), asdict(other)
        return {k: (a[k], b[k]) for k in a if k != "extra" and a[k] != b[k]}

    def assert_same(self, other: "PreprocessingRecipe", what: str = "transfer") -> None:
        """Raise unless the recipes are identical.

        Deliberately an error and not a warning. A recipe mismatch drops accuracy to
        chance, so a warning here would let the most likely cause of a null result pass
        as the result itself.

        `random_init` and `mask_label_genes` are the two fields that legitimately differ
        between a run and its control, so those comparisons are made by the caller
        against the matching control run, never across it.
        """
        diff = self.differences(other)
        if diff:
            lines = "\n".join(f"    {k}: {v[0]!r} (fitted) vs {v[1]!r} ({what})"
                              for k, v in diff.items())
            raise ValueError(
                f"PREPROCESSING RECIPE MISMATCH between probe fitting and {what}:\n"
                f"{lines}\n"
                "A mismatch of even one step drops accuracy to chance (ICBINB-Bio, "
                "NeurIPS 2026: one changed step replaces 86% of a cell's nearest "
                "neighbours), so this is refused rather than warned about -- otherwise "
                "a null transfer result cannot be distinguished from a pipeline bug. "
                "Re-extract under one recipe, or state the comparison as "
                "cross-recipe on purpose.")


# Evidence levels used by this project. The distinction between decodability and causal
# accessibility follows Srivastava et al., "Probing isn't Causality in Molecular Models"
# (AI4DD at NeurIPS 2026), which studies molecular encoders, not single-cell models.
# The four levels below are defined here and are not a published standard.
LADDER = {
    0: "not decodable",
    1: "linearly recoverable",
    2: "causally accessible",
    3: "pretraining-specific causal",
}


def causal_rung(*, probe_auroc: float, baseline_auroc: float, random_init_auroc: float,
                edit_effect: float | None = None,
                random_direction_effect: float | None = None,
                auroc_floor: float = 0.6, margin: float = 0.02) -> dict:
    """Which evidence level is actually reached. Never claims more than it has.

    Level 1 needs the probe to beat chance, beat the simple baseline, and beat the
    random-init backbone -- all three, because a probe that beats chance but not PCA is
    a statement about the label, not the model.

    Levels 2 and 3 need an INTERVENTION, which experiment one does not perform. Pass
    `edit_effect` and `random_direction_effect` only from experiment two or three.
    """
    beats_chance = probe_auroc > auroc_floor
    beats_baseline = probe_auroc > baseline_auroc + margin
    beats_random_init = probe_auroc > random_init_auroc + margin
    rung, why = 0, []
    if not beats_chance:
        why.append(f"probe AUROC {probe_auroc:.3f} <= floor {auroc_floor}")
    elif not beats_baseline:
        why.append(f"probe {probe_auroc:.3f} does not beat the simple baseline "
                   f"{baseline_auroc:.3f} by {margin}: the result is about the label, "
                   "not the model")
    elif not beats_random_init:
        why.append(f"probe {probe_auroc:.3f} does not beat random-init "
                   f"{random_init_auroc:.3f} by {margin}: the signal is architecture "
                   "and gene identity, not pretraining")
    else:
        rung = 1
    if rung == 1 and edit_effect is not None and random_direction_effect is not None:
        if edit_effect > random_direction_effect:
            rung = 2
            why.append("an edit along the direction moves the readout more than "
                       "matched random directions")
        else:
            why.append(f"edit effect {edit_effect:.3f} does not exceed matched random "
                       f"{random_direction_effect:.3f}: decodable but not causally used")
    elif rung == 1:
        why.append("no intervention was run here, so levels 2 and 3 are not addressable "
                   "by this experiment -- they need experiment two or three")
    return {
        "rung": rung,
        "name": LADDER[rung],
        "checks": {"beats_chance": beats_chance, "beats_simple_baseline": beats_baseline,
                   "beats_random_init": beats_random_init},
        "reasoning": why,
        "ladder": LADDER,
        "source": ("four evidence levels defined in this project, not a published standard; "
                   "inspired by Srivastava et al., 'Probing isn't Causality in Molecular "
                   "Models' (AI4DD NeurIPS 2026)"),
        "statement": (f"Evidence reaches level {rung} ({LADDER[rung]}). "
                      "Do not describe this as causal unless the level is 2 or 3."),
    }
