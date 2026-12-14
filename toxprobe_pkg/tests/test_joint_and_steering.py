"""Properties of joint patching and of the two steering directions.

Each pins a specific way the exp2/exp3 claims could come out wrong-but-plausible:

  * a joint patch written as two separate forward passes measures the additive
    assumption it exists to test, so the sites must be written in ONE pass;
  * "joint beats the best single site" and "the sites interact" are different claims
    and can disagree, so reporting one as the other is a real misreading risk;
  * the probe's discriminant and the mean difference are different directions, and
    steering along the probe alone produces nulls that are artefacts.
"""
from __future__ import annotations

import numpy as np
import pytest

from toxprobe.data.interface import CellBatch
from toxprobe.models.backbone import Point, ToyBackbone
from toxprobe.patching.joint import (dominates, joint_scan, non_nested_pairs,
                                     reporting_checklist, run_joint_patch,
                                     transport_contrast)
from toxprobe.patching.patch import make_pairs, run_patch
from toxprobe.steering.steer import (candidate_directions, mean_difference_direction,
                                     sweep_directions)


def _batch(n=16, n_genes=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.gamma(2.0, 1.0, size=(n * 2, n_genes)).astype(np.float32)
    X[:n, :8] += 5.0                       # the "source" arm carries a program
    drug = np.array(["A"] * n + ["B"] * n)
    return CellBatch(expr=X, gene_names=[f"G{i}" for i in range(n_genes)],
                     cell_type=np.array(["L1"] * (2 * n)), drug=drug,
                     dose=np.ones(2 * n, np.float32),
                     time_h=np.full(2 * n, 24.0, np.float32),
                     plate=np.array(["p1"] * (2 * n)))


def _setup(seed=0):
    b = _batch(seed=seed)
    bb = ToyBackbone(n_genes=len(b.gene_names), hidden_dim=32, n_layers=4, n_heads=4,
                     seq_len=24, seed=seed)
    pairs = make_pairs(b, "A", "B", match_on=("cell_type", "plate"), seed=seed)
    v = np.random.default_rng(seed).normal(size=32).astype(np.float32)
    return b, bb, pairs, (lambda pooled: pooled @ v)


# ------------------------------------------------------------ joint patching


def test_single_site_joint_patch_matches_run_patch():
    """run_joint_patch generalises run_patch rather than replacing it; if these drift,
    every single-site number in the layer scan stops being comparable to the joint one."""
    _, bb, pairs, ro = _setup()
    p = Point("resid", 2)
    a = run_patch(bb, pairs, p, ro, align="pooled", pooling="mean")
    b = run_joint_patch(bb, pairs, [p], ro, align="pooled", pooling="mean")
    assert a["npe"] == pytest.approx(b["npe"], rel=1e-5)
    assert a["m_patched"] == pytest.approx(b["m_patched"], rel=1e-5)


def test_joint_patch_writes_both_sites_in_one_pass():
    """Two NON-NESTED sites patched together must not equal either alone. If it does,
    only one hook fired and the interaction test measures nothing."""
    _, bb, pairs, ro = _setup()
    a, b = Point("mlp_out", 1), Point("mlp_out", 3)
    assert not dominates(a, b) and not dominates(b, a)
    kw = dict(align="pooled", pooling="mean")
    r_a = run_joint_patch(bb, pairs, [a], ro, **kw)
    r_b = run_joint_patch(bb, pairs, [b], ro, **kw)
    r_ab = run_joint_patch(bb, pairs, [a, b], ro, **kw)
    assert r_ab["n_sites"] == 2
    assert r_ab["m_patched"] != pytest.approx(r_a["m_patched"], rel=1e-6)
    assert r_ab["m_patched"] != pytest.approx(r_b["m_patched"], rel=1e-6)


def test_an_upstream_residual_patch_makes_a_downstream_patch_a_no_op():
    """The reason joint pairs must be non-nested. A full residual write at layer L
    reproduces the source pass from there on, so a later patch writes values already
    present -- and the pair would report 'no interaction' for architectural reasons."""
    _, bb, pairs, ro = _setup()
    up, down = Point("resid", 1), Point("mlp_out", 2)
    assert dominates(up, down)
    kw = dict(align="pooled", pooling="mean")
    r_up = run_joint_patch(bb, pairs, [up], ro, **kw)
    r_both = run_joint_patch(bb, pairs, [up, down], ro, **kw)
    assert r_both["m_patched"] == pytest.approx(r_up["m_patched"], rel=1e-6)


def test_joint_scan_excludes_nested_pairs_and_says_so():
    _, bb, pairs, ro = _setup()
    cands = [Point("resid", 0), Point("resid", 1), Point("mlp_out", 2)]
    r = joint_scan(bb, pairs, cands, ro, top_k=3, align="pooled", pooling="mean")
    formed = {tuple(j["points"]) for j in r["joints"]}
    assert ("resid@0", "resid@1") not in formed
    assert r["pairs_skipped_as_nested"], "nested pairs were silently included"


def test_patching_the_last_residual_transports_everything():
    """Sanity anchor for NPE: patching the final residual stream under pooled alignment
    must reach NPE ~1, because it writes the readout's own input."""
    _, bb, pairs, ro = _setup()
    r = run_joint_patch(bb, pairs, [Point("resid", bb.n_layers - 1)], ro,
                        align="pooled", pooling="mean")
    assert r["npe"] == pytest.approx(1.0, abs=0.05), r["npe"]


def test_heads_must_line_up_with_points():
    _, bb, pairs, ro = _setup()
    with pytest.raises(ValueError, match="heads has"):
        run_joint_patch(bb, pairs, [Point("resid", 1), Point("resid", 2)], ro,
                        heads=[0], align="pooled")


def test_transport_contrast_returns_the_four_points():
    _, bb, pairs, ro = _setup()
    c = transport_contrast(bb, pairs, Point("resid", 1), Point("mlp_out", 2), ro,
                           n_boot=200, align="pooled", pooling="mean")
    for k in ("npe_target", "npe_a", "npe_b", "npe_joint"):
        assert k in c
    assert c["npe_target"] == 0.0
    assert len(c["interaction_ci"]) == 2
    assert c["n_pairs"] == len(pairs.target)


def test_joint_beats_single_and_interaction_are_reported_separately():
    """They are different claims and can both be true at once -- a joint patch can beat
    the better single site while still being sub-additive. An either/or verdict reported
    only the flattering half, which is the bug this pins."""
    _, bb, pairs, ro = _setup()
    c = transport_contrast(bb, pairs, Point("resid", 1), Point("resid", 2), ro,
                           n_boot=200, align="pooled", pooling="mean")
    assert "joint_beats_single" in c and "super_additive" in c and "sub_additive" in c
    assert not (c["super_additive"] and c["sub_additive"])
    # Whichever additivity verdict holds must appear in the text, not just the flags.
    if c["sub_additive"]:
        assert "SUB-ADDITIVE" in c["verdict"]
    if c["super_additive"]:
        assert "SUPER-ADDITIVE" in c["verdict"]
    if c["joint_beats_single"]:
        assert "JOINT BEATS SINGLE" in c["verdict"]


def test_near_zero_clean_gap_is_called_out_rather_than_divided_through():
    """NPE divides by the source-target gap, so a near-zero gap makes every number a
    ratio over noise."""
    b = _batch()
    b.expr[:] = b.expr[:len(b) // 2].mean(0)      # both arms identical
    bb = ToyBackbone(n_genes=len(b.gene_names), hidden_dim=32, n_layers=3, n_heads=4,
                     seq_len=24, seed=0)
    pairs = make_pairs(b, "A", "B", match_on=("cell_type", "plate"))
    v = np.ones(32, dtype=np.float32)
    c = transport_contrast(bb, pairs, Point("resid", 0), Point("resid", 1),
                           lambda p: p @ v, n_boot=50, align="pooled", pooling="mean")
    assert "NO CONTRAST" in c["verdict"]


def test_joint_scan_states_its_own_search_limit():
    """The staged top-k search can miss a pair that is weak at both sites and strong
    together -- the same failure as a single-site scan, so it must be stated."""
    _, bb, pairs, ro = _setup()
    r = joint_scan(bb, pairs, [Point("mlp_out", l) for l in range(3)], ro, top_k=2,
                   align="pooled", pooling="mean")
    assert r["joints"], "no joint pairs were formed"
    assert "can be missed" in r["search_limit"]
    assert "per_cell" not in r["singles"][0]        # kept out of the JSON payload


def test_reporting_checklist_flags_a_missing_random_control():
    ok = reporting_checklist({"clean_gap": 0.8, "matched_fraction": 0.3, "n_sites": 2,
                              "random_control_npe": 0.02, "interaction_ci": [0.1, 0.3],
                              "npe_relative_to_ceiling": 0.5})
    assert ok["all_met"], ok["missing"]
    bad = reporting_checklist({"clean_gap": 0.8, "matched_fraction": 0.3, "n_sites": 1})
    assert not bad["all_met"]
    assert "random_component_control" in bad["missing"]
    assert "joint_tested_not_only_single" in bad["missing"]


# ----------------------------------------------------------------- steering


def test_mean_difference_is_the_difference_of_class_means():
    X = np.vstack([np.zeros((10, 4)), np.ones((10, 4))])
    y = np.array([0] * 10 + [1] * 10)
    v = mean_difference_direction(X, y)
    assert np.allclose(v, np.full(4, 0.5), atol=1e-6)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_mean_difference_needs_both_classes():
    X = np.ones((10, 4)); y = np.ones(10, dtype=int)
    with pytest.raises(ValueError, match="both classes"):
        mean_difference_direction(X, y)


def test_coincident_class_means_raise_rather_than_return_a_degenerate_direction():
    """A silently zero steering direction produces a clean-looking null."""
    X = np.vstack([np.ones((5, 3)), np.ones((5, 3))])
    y = np.array([0] * 5 + [1] * 5)
    with pytest.raises(ValueError, match="no mean-difference direction"):
        mean_difference_direction(X, y)


def test_candidate_directions_carries_both_and_labels_them():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6)); y = (rng.random(40) > 0.5).astype(int)
    X[y == 1] += 2.0
    d = candidate_directions(X, y, probe_direction=rng.normal(size=6))
    assert set(d) == {"probe_discriminant", "mean_difference"}
    for v in d.values():
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-5)


def test_probe_and_mean_difference_genuinely_differ_under_anisotropic_covariance():
    """The reason the finding exists: with correlated within-class noise the separating
    direction and the mean-difference direction are not the same, so steering along the
    probe is steering along the wrong axis."""
    from toxprobe.probes.linear import fit_linear_probe
    rng = np.random.default_rng(0)
    n = 400
    # Strong nuisance variance along axis 0; the class signal is along axis 1.
    noise = rng.normal(size=(n, 2)) * np.array([6.0, 0.3])
    y = (rng.random(n) > 0.5).astype(int)
    X = noise + np.outer(y, np.array([0.0, 1.0]))
    probe = fit_linear_probe(X, y, l2=1e-3, epochs=300, lr=0.05, standardize=False)
    md = mean_difference_direction(X, y)
    pv = probe.direction / (np.linalg.norm(probe.direction) + 1e-12)
    # The mean difference lies essentially along the signal axis.
    assert abs(md[1]) > 0.9, md
    # And the two directions are not the same vector.
    assert abs(float(np.dot(pv, md))) < 0.999


def test_sweep_directions_reports_which_direction_steered_best():
    _, bb, pairs, _ = _setup()
    batch = pairs.target
    rng = np.random.default_rng(0)
    y = (rng.random(len(batch)) > 0.5).astype(int)
    X = rng.normal(size=(len(batch), 32)); X[y == 1] += 1.0
    dirs = candidate_directions(X, y, probe_direction=rng.normal(size=32))
    out = sweep_directions(bb, batch, 1, dirs, [0.0, 1.0],
                           {"score": lambda a: float(a.mean())},
                           device="cpu", batch_size=8, pooling="mean")
    assert set(out["by_direction"]) == set(dirs)
    assert out["best_by"] in dirs
    assert out["probe_direction_was_best"] is not None
    assert out["cosine_probe_vs_mean_difference"] is not None
    # Every row must say which direction produced it.
    for name, rows in out["by_direction"].items():
        assert all(r["direction"] == name for r in rows)


def test_null_is_only_reportable_when_every_direction_fails():
    _, bb, pairs, _ = _setup()
    batch = pairs.target
    rng = np.random.default_rng(1)
    y = (rng.random(len(batch)) > 0.5).astype(int)
    X = rng.normal(size=(len(batch), 32)); X[y == 1] += 1.0
    dirs = candidate_directions(X, y, probe_direction=rng.normal(size=32))
    # A score that rises with alpha for every direction: not a null.
    out = sweep_directions(bb, batch, 1, dirs, [0.0, 1.0],
                           {"score": lambda a: float(np.abs(a).mean())},
                           device="cpu", batch_size=8, pooling="mean")
    assert out["null_is_reportable"] is False
    assert "known artefact" in out["note"]


def test_all_residual_candidates_yield_no_joint_pairs_and_say_why():
    """Every resid pair is nested, so a resid-only component list cannot support a joint
    claim at all. That must be stated rather than returning an empty list silently."""
    _, bb, pairs, ro = _setup()
    r = joint_scan(bb, pairs, [Point("resid", l) for l in range(3)], ro, top_k=3,
                   align="pooled", pooling="mean")
    assert r["joints"] == []
    assert r["pairs_skipped_as_nested"]
    assert np.isnan(r["best_joint_npe"])
    assert "no_joint_pairs_possible" in r and r["no_joint_pairs_possible"]


def test_non_nested_pairs_keeps_cross_component_pairs():
    pts = [Point("resid", 0), Point("mlp_out", 1), Point("attn_preout", 1)]
    ok = non_nested_pairs(pts)
    assert (Point("mlp_out", 1), Point("attn_preout", 1)) in ok
    assert all(not (a.kind == "resid" and a.layer < b.layer) for a, b in ok)
