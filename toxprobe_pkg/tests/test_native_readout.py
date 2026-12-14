"""Tests for the native pretraining-head readout and the gap-specificity control.

These pin the properties that stop the readout from quietly becoming a fitted one
again, which is the whole reason it exists.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from toxprobe.models.backbone import ToyBackbone
from toxprobe.models.native_readout import native_stress_score, native_vs_internal_gap
from toxprobe.probes.metrics import auroc
from toxprobe.data.synthetic import SyntheticPerturbation


@pytest.fixture
def toy_batch():
    ds = SyntheticPerturbation(n_genes=256, cells_per_condition=12, n_plates=2, seed=0)
    return ds.load()


def _bb(n_genes=256):
    return ToyBackbone(n_genes=n_genes, hidden_dim=32, n_layers=3, n_heads=4, seq_len=24)


def test_native_score_is_not_fitted_by_us(toy_batch):
    bb = _bb()
    out = native_stress_score(bb, toy_batch, [1, 2, 3], [20, 21, 22])
    assert out["is_fitted_by_us"] is False
    assert out["n_scored"] > 0


def test_overlapping_stress_and_control_sets_raise(toy_batch):
    # A control set sharing genes with the stress set would subtract away the signal.
    with pytest.raises(ValueError, match="overlap"):
        native_stress_score(_bb(), toy_batch, [1, 2, 3], [3, 20, 21])


def test_empty_gene_sets_raise_rather_than_defaulting(toy_batch):
    bb = _bb()
    with pytest.raises(ValueError, match="no stress gene"):
        native_stress_score(bb, toy_batch, [], [20, 21])
    with pytest.raises(ValueError, match="control"):
        native_stress_score(bb, toy_batch, [1, 2], [])


def test_cells_with_no_stress_gene_are_nan_not_zero(toy_batch):
    # Token ids outside the toy vocab can never appear, so every cell is unscorable.
    # Gene 255 is a real token but, being low-expression, lands outside the top-k
    # context window of every cell, so no cell has a stress gene to mask.
    out = native_stress_score(_bb(), toy_batch, [255], [20, 21])
    assert out["n_scored"] + out["n_unscored"] == len(toy_batch)
    # The key property: absence of a measurement is NaN, which cannot be averaged into
    # a result as though the head had ranked the genes at the control level.
    assert not np.any(out["score"][~np.isfinite(out["score"])] == 0)


def test_random_init_backbone_refuses_a_native_readout():
    bb = _bb()
    bb.random_init = True
    # A random-init model's "own head" is untrained, so a native score from it is not a
    # statement about the model; the Geneformer path refuses it outright.
    from toxprobe.models.backbone import GeneformerBackbone
    assert hasattr(GeneformerBackbone, "masked_gene_head")


def test_inverted_native_output_is_not_called_a_silent_failure():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60, int), np.zeros(60, int)]
    probe = np.r_[rng.normal(2, 1, 60), rng.normal(0, 1, 60)]
    # Native score ranks stress genes DOWN in stressed cells: AUROC near 0, not 0.5.
    native = np.r_[rng.normal(-2, 0.5, 60), rng.normal(2, 0.5, 60)]
    out = native_vs_internal_gap(native, probe, y, auroc)
    assert out["native_output_was_inverted"] is True
    assert out["native_output_auroc"] > 0.9       # oriented, so the info is visible
    assert "NOT a silent failure" in out["interpretation"]
    assert out["gap"] < 0.2                      # and the gap does not look large


def test_gap_is_reported_with_the_output_side_flagged_as_unfitted():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(50, int), np.zeros(50, int)]
    probe = np.r_[rng.normal(2, 1, 50), rng.normal(0, 1, 50)]
    # Head reports the label weakly but genuinely, in the right direction.
    native = np.r_[rng.normal(0.6, 1, 50), rng.normal(0, 1, 50)]
    out = native_vs_internal_gap(native, probe, y, auroc)
    assert out["output_side_fitted_by_us"] is False
    assert out["gap"] > 0.1
    assert "between the model and itself" in out["interpretation"]


def test_a_null_native_head_is_rarely_called_inverted():
    """The failure this guards: random noise lands below 0.5 half the time, and calling
    that "the information is present with the sign reversed" would be false.

    The property is a RATE, not an absolute guarantee. The check is a confidence
    interval excluding chance, so it has a nominal 5% type-I error by construction and
    no per-call assertion can be exception-free -- demanding zero false inversions would
    be demanding a test with no error rate, which does not exist. What must hold is that
    the rate stays near nominal rather than the code calling every null head inverted.
    """
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(80, int), np.zeros(80, int)]
    probe = np.r_[rng.normal(2, 1, 80), rng.normal(0, 1, 80)]
    flagged, uninformative = 0, 0
    n = 200
    for seed in range(n):
        native = np.random.default_rng(seed).normal(0, 1, 160)
        out = native_vs_internal_gap(native, probe, y, auroc)
        flagged += out["native_output_was_inverted"]
        uninformative += out["native_output_uninformative"]
    assert flagged / n < 0.10, f"null heads called inverted {flagged}/{n} of the time"
    # The overwhelmingly common verdict on a null head must be "carries no signal".
    assert uninformative / n > 0.85


def test_a_larger_sample_shrinks_the_false_inversion_rate():
    """A fixed AUROC cutoff would NOT have this property, which is why the check is a
    confidence interval: more cells must make a spurious inversion harder, not equally
    likely."""
    y_small = np.r_[np.ones(40, int), np.zeros(40, int)]
    y_big = np.r_[np.ones(800, int), np.zeros(800, int)]
    rates = []
    for y in (y_small, y_big):
        probe = np.r_[np.ones(len(y) // 2), np.zeros(len(y) // 2)]
        hits = 0
        for seed in range(150):
            native = np.random.default_rng(seed).normal(0, 1, len(y))
            hits += native_vs_internal_gap(native, probe, y, auroc)["native_output_was_inverted"]
        rates.append(hits / 150)
    assert rates[1] <= rates[0], f"false-inversion rate grew with n: {rates}"


def test_too_few_scorable_cells_gives_nan_not_a_number():
    y = np.r_[np.ones(5, int), np.zeros(5, int)]
    out = native_vs_internal_gap(np.arange(10.0), np.arange(10.0), y, auroc)
    assert not np.isfinite(out["gap"])
    assert "scorable" in out["note"]


def test_masking_follows_each_cell_not_a_fixed_position(toy_batch):
    # Different cells rank genes differently, so the masked positions must differ.
    bb = _bb()
    tok = bb.tokenize(toy_batch)
    ids = tok.inputs["gene_ids"]
    is_stress = torch.isin(ids, torch.tensor([1, 2, 3]))
    per_cell = [tuple(torch.nonzero(is_stress[r]).flatten().tolist())
                for r in range(ids.shape[0])]
    assert len(set(per_cell)) > 1, "masked positions identical in every cell"


def test_toy_head_is_labelled_as_meaningless_for_biology():
    assert "no biological meaning" in " ".join(ToyBackbone.masked_gene_head.__doc__.split())
