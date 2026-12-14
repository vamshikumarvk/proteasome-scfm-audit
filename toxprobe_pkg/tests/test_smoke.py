"""Smoke + correctness tests. Everything here runs on CPU in well under a minute, and
each test checks a property with a known answer rather than just 'it ran'.

    pip install pytest && PYTHONPATH=src pytest -q
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from toxprobe.config import Config
from toxprobe.data.gene_sets import coupled_stress_labels, mask_label_genes
from toxprobe.data.synthetic import SyntheticPerturbation
from toxprobe.models.backbone import Point, ToyBackbone
from toxprobe.models.extract import extract
from toxprobe.models.hooks import HookManager, gene_matched_positions
from toxprobe.probes.linear import fit_linear_probe
from toxprobe.probes.metrics import auroc


@pytest.fixture(scope="module")
def data():
    ds = SyntheticPerturbation(n_genes=256, cells_per_condition=30, n_plates=2, seed=0)
    return ds, ds.load()


def test_auroc_matches_known_values():
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.4, 0.3, 0.2, 0.1])) == 0.0
    assert auroc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5  # ties -> chance


def test_labels_are_two_sided_and_stratified(data):
    ds, batch = data
    labels = coupled_stress_labels(batch, ds.label_gene_sets())
    assert set(np.unique(labels.y)) <= {-1, 0, 1}
    assert (labels.y == -1).sum() > 0, "the ambiguous middle band should drop cells"
    # The synthetic generator makes vascular bortezomib coupled and DMSO not.
    huvec = batch.cell_type == "HUVEC"
    bort = labels.y[huvec & (batch.drug == "bortezomib")]
    carf = labels.y[huvec & (batch.drug == "ixazomib")]
    dmso = labels.y[huvec & (batch.drug == "DMSO")]
    # Not ~1.0 by design: requiring all three axes above the vehicle 90th percentile
    # costs recall when per-cell latent noise is non-trivial, which is the honest
    # trade for a label that means "coupled" rather than "stressed".
    assert (bort == 1).mean() > 0.3, "coupled label should fire on vascular bortezomib"
    # the comparator twin is single-axis in vascular cells, so it must NOT be coupled
    assert (carf == 1).mean() < 0.05
    assert (bort == 1).mean() > 10 * (carf == 1).mean()
    assert (dmso == 1).mean() < 0.1 and (dmso == 0).mean() > 0.2


def test_masking_removes_label_genes(data):
    ds, batch = data
    labels = coupled_stress_labels(batch, ds.label_gene_sets())
    masked = mask_label_genes(batch, labels.label_genes)
    cols = [i for i, g in enumerate(batch.gene_names) if g in set(labels.label_genes)]
    assert np.allclose(masked.expr[:, cols], 0.0)
    assert np.allclose(masked.expr[:, [i for i in range(batch.expr.shape[1]) if i not in cols]],
                       batch.expr[:, [i for i in range(batch.expr.shape[1]) if i not in cols]])


def test_hook_capture_shapes(data):
    _, batch = data
    sub = batch.select(np.arange(8))
    bb = ToyBackbone(n_genes=len(batch.gene_names), seq_len=32)
    pooled = extract(bb, sub, [Point("resid", 0), Point("attn_preout", 1)], keep_tokens=False)
    assert pooled[Point("resid", 0)].shape == (8, bb.hidden_dim)
    assert pooled[Point("attn_preout", 1)].shape == (8, bb.hidden_dim)


def test_patching_source_into_itself_is_identity(data):
    """A patch from a run into the same run must not change the output. This is the test
    that catches position-misalignment bugs, which otherwise look like real effects."""
    _, batch = data
    sub = batch.select(np.arange(4))
    bb = ToyBackbone(n_genes=len(batch.gene_names), seq_len=32).eval()
    tok = bb.tokenize(sub)
    last = Point("resid", bb.n_layers - 1)
    with HookManager(bb).capture(Point("resid", 1), last) as hm:
        bb(**tok.inputs, pad_mask=tok.pad_mask)
    src, clean = hm.cache[Point("resid", 1)], hm.cache[last]
    sp, tp, pm = gene_matched_positions(tok.gene_at_position, tok.gene_at_position)
    hm2 = HookManager(bb).capture(last)
    hm2.patch(Point("resid", 1), src, tgt_positions=tp, src_positions=sp, mask=pm)
    with hm2:
        bb(**tok.inputs, pad_mask=tok.pad_mask)
    assert torch.allclose(clean, hm2.cache[last], atol=1e-5)


def test_full_patch_transfers_the_source_output(data):
    """Patching the whole residual stream at layer L makes the target's downstream
    activations equal the source's, which bounds NPE at 1 by construction."""
    _, batch = data
    a = batch.where(drugs=["bortezomib"]).select(np.arange(4))
    b = batch.where(drugs=["DMSO"]).select(np.arange(4))
    bb = ToyBackbone(n_genes=len(batch.gene_names), seq_len=32).eval()
    tok_a, tok_b = bb.tokenize(a), bb.tokenize(b)
    mid, last = Point("resid", 1), Point("resid", bb.n_layers - 1)
    with HookManager(bb).capture(mid, last) as hm:
        bb(**tok_a.inputs, pad_mask=tok_a.pad_mask)
    src_mid, src_last = hm.cache[mid], hm.cache[last]
    hm2 = HookManager(bb).capture(last)
    hm2.patch(mid, src_mid)  # every position
    with hm2:
        bb(**tok_b.inputs, pad_mask=tok_b.pad_mask)
    assert torch.allclose(src_last, hm2.cache[last], atol=1e-4)


def test_steering_changes_output_proportionally(data):
    _, batch = data
    sub = batch.select(np.arange(4))
    bb = ToyBackbone(n_genes=len(batch.gene_names), seq_len=32).eval()
    tok = bb.tokenize(sub)
    last = Point("resid", bb.n_layers - 1)
    outs = {}
    for alpha in (0.0, 1.0, 2.0):
        hm = HookManager(bb).capture(last)
        if alpha:
            hm.steer(Point("resid", 0), torch.ones(bb.hidden_dim), alpha)
        with hm:
            bb(**tok.inputs, pad_mask=tok.pad_mask)
        outs[alpha] = hm.cache[last]
    d1 = (outs[1.0] - outs[0.0]).norm()
    d2 = (outs[2.0] - outs[0.0]).norm()
    assert d1 > 1e-6 and d2 > d1


def test_probe_recovers_a_planted_signal(data):
    """Sanity check on the probe itself: on features that linearly encode the label it
    must reach high AUROC, so a low AUROC later is about the model, not the probe."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    X = rng.normal(size=(400, 16)).astype(np.float32)
    X[:, 3] += 3.0 * y  # Bayes-optimal AUROC ~0.98, so 0.9 is a fair floor
    fit = fit_linear_probe(X[:300], y[:300], epochs=300)
    assert auroc(y[300:], fit.decision(X[300:])) > 0.9


def test_config_roundtrip(tmp_path):
    cfg = Config.load("configs/default.yaml")
    assert cfg.data.adapter in {"synthetic", "lincs", "tahoe", "h5ad"}
    cfg.save(tmp_path / "cfg.json")
    assert (tmp_path / "cfg.json").exists()


def test_gene_matching_is_batch_size_invariant(data):
    """Regression test. The first implementation truncated every row to the batch's
    smallest overlap, so the headline patching metric shrank as batch size grew. The
    per-row match count must be identical however the cells are batched."""
    _, batch = data
    bb = ToyBackbone(n_genes=len(batch.gene_names), seq_len=32)
    a = batch.where(drugs=["bortezomib"]).select(np.arange(16))
    b = batch.where(drugs=["carfilzomib"]).select(np.arange(16))
    counts = {}
    for bs in (2, 4, 16):
        got = []
        for i in range(0, 16, bs):
            sl = np.arange(i, i + bs)
            ta, tb = bb.tokenize(a.select(sl)), bb.tokenize(b.select(sl))
            _, _, m = gene_matched_positions(ta.gene_at_position, tb.gene_at_position)
            got.extend(m.sum(1).tolist())
        counts[bs] = got
    assert counts[2] == counts[4] == counts[16]
