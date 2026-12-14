"""Properties of the three controls added after the NeurIPS 2026 workshop sweep.

Each pins a way a result could be wrong in a way that looks right:

  * escapers: a cell the drug did nothing to cannot be in coupled stress, so if most
    treated cells are escapers the positives are noise -- and because escape is
    cell-line specific, a transfer failure has an explanation with nothing to do with
    the model. The detector must be calibrated on vehicle cells, not on a guessed
    distance, or the fraction means nothing.
  * recipe: one changed preprocessing step drops transfer accuracy to chance, so a
    mismatch must be an error, not a warning, and must be caught by CONTENT of the
    dictionaries rather than their filenames.
  * causal ladder: the rung must never exceed what the evidence supports, and
    experiment one, which performs no intervention, must never reach a causal rung.
"""
from __future__ import annotations

import numpy as np
import pytest

from toxprobe.data.escapers import escaper_report, responder_mask, response_magnitude
from toxprobe.data.interface import CellBatch
from toxprobe.models.recipe import LADDER, PreprocessingRecipe, causal_rung


def _batch(n_per=200, effect=3.0, frac_responding=0.5, seed=0, n_genes=50,
           lines=("A549", "HT-29")):
    """Vehicle cells plus a treated arm where only `frac_responding` actually respond."""
    rng = np.random.default_rng(seed)
    X, drug, ct, plate = [], [], [], []
    for line in lines:
        base = rng.normal(0, 1, size=(n_per, n_genes))
        X.append(base); drug += ["DMSO"] * n_per; ct += [line] * n_per
        plate += ["plate1"] * n_per
        t = rng.normal(0, 1, size=(n_per, n_genes))
        k = int(n_per * frac_responding)
        t[:k, :10] += effect          # responders move; the rest are escapers
        X.append(t); drug += ["Drug"] * n_per; ct += [line] * n_per
        plate += ["plate1"] * n_per
    X = np.vstack(X).astype(np.float32)
    n = X.shape[0]
    return CellBatch(expr=X, gene_names=[f"G{i}" for i in range(n_genes)],
                     cell_type=np.array(ct), drug=np.array(drug),
                     dose=np.ones(n, np.float32), time_h=np.full(n, 24, np.float32),
                     plate=np.array(plate))


# ------------------------------------------------------------------ escapers


def test_escaper_fraction_recovers_the_true_non_responding_share():
    b = _batch(frac_responding=0.3, effect=6.0)
    r = escaper_report(b, control_drugs=("DMSO",))
    # 70% of treated cells were built not to respond; allow slack for the 5% false
    # responder rate the threshold admits by construction.
    assert 0.6 < r["overall_escaper_fraction"] < 0.8, r["overall_escaper_fraction"]


def test_threshold_is_calibrated_on_vehicle_cells_so_vehicle_is_mostly_non_responding():
    """A vehicle cell must not read as a responder beyond the stated false rate: that is
    what makes the fraction a measurement rather than a guess."""
    b = _batch(frac_responding=0.5)
    resp, scored = responder_mask(b, control_drugs=("DMSO",), false_responder_rate=0.05)
    veh = (b.drug == "DMSO") & scored
    assert resp[veh].mean() < 0.12, resp[veh].mean()


def test_no_response_at_all_reads_as_almost_all_escapers():
    b = _batch(frac_responding=0.0, effect=0.0)
    r = escaper_report(b, control_drugs=("DMSO",))
    assert r["overall_escaper_fraction"] > 0.85
    assert "ESCAPER-DOMINATED" in r["verdict"] or "HIGH ESCAPE" in r["verdict"]


def test_cells_with_no_vehicle_arm_are_not_scored_rather_than_called_either_way():
    """Silently treating an unscorable cell as a responder or an escaper would bias the
    fraction by whichever default was picked."""
    b = _batch(lines=("A549",))
    b.drug[b.drug == "DMSO"] = "Drug"          # destroy the vehicle arm
    r = escaper_report(b, control_drugs=("DMSO",))
    assert r["n_cells_not_scorable"] == len(b)
    assert not np.isfinite(r["overall_escaper_fraction"])
    assert "NOT SCORED" in r["verdict"]


def test_per_cell_line_fractions_are_reported_separately():
    """The confound is that escape is CELL-LINE SPECIFIC, so a pooled number hides it."""
    b = _batch(lines=("A549", "HT-29"))
    r = escaper_report(b, control_drugs=("DMSO",))
    assert set(r["per_cell_line"]) == {"A549", "HT-29"}
    assert all(v["n_treated_scored"] > 0 for v in r["per_cell_line"].values())


def test_response_magnitude_is_scaled_so_lines_are_comparable():
    b = _batch()
    mag = response_magnitude(b, control_drugs=("DMSO",))
    veh = b.drug == "DMSO"
    # Scaled by the vehicle median, so vehicle cells sit near 1 in every stratum.
    assert 0.5 < float(np.median(mag[veh])) < 1.5


# -------------------------------------------------------------------- recipe


def test_identical_recipes_pass_and_differing_ones_raise():
    a = PreprocessingRecipe(seq_len=2048)
    a.assert_same(PreprocessingRecipe(seq_len=2048))
    with pytest.raises(ValueError, match="RECIPE MISMATCH"):
        a.assert_same(PreprocessingRecipe(seq_len=512))


def test_mismatch_message_names_the_fields_that_differ():
    a = PreprocessingRecipe(normalization="log1p_cp10k", seq_len=2048)
    b = PreprocessingRecipe(normalization="raw_counts", seq_len=512)
    with pytest.raises(ValueError) as ei:
        a.assert_same(b)
    msg = str(ei.value)
    assert "normalization" in msg and "seq_len" in msg


def test_dictionary_identity_is_by_content_not_filename(tmp_path):
    """A re-released pickle under the same name must change the fingerprint."""
    p1 = tmp_path / "token.pkl"; p1.write_bytes(b"version-one")
    r1 = PreprocessingRecipe(token_dictionary_sha=None)
    from toxprobe.models.recipe import _hash_file
    h1 = _hash_file(str(p1))
    p1.write_bytes(b"version-two")
    h2 = _hash_file(str(p1))
    assert h1 != h2
    assert PreprocessingRecipe(token_dictionary_sha=h1).fingerprint != \
           PreprocessingRecipe(token_dictionary_sha=h2).fingerprint
    assert r1.fingerprint != PreprocessingRecipe(token_dictionary_sha=h1).fingerprint


def test_fingerprint_ignores_provenance_but_not_substance():
    a = PreprocessingRecipe(extra={"n_cells": 100})
    b = PreprocessingRecipe(extra={"n_cells": 999})
    assert a.fingerprint == b.fingerprint          # extra is provenance
    c = PreprocessingRecipe(pooling="cls")
    assert a.fingerprint != c.fingerprint          # pooling changes what is read


def test_masking_changes_the_recipe_because_it_changes_the_input():
    a = PreprocessingRecipe(mask_label_genes=False)
    b = PreprocessingRecipe(mask_label_genes=True)
    assert a.fingerprint != b.fingerprint


# -------------------------------------------------------------- causal ladder


def test_probe_that_loses_to_the_baseline_does_not_reach_rung_one():
    r = causal_rung(probe_auroc=0.80, baseline_auroc=0.82, random_init_auroc=0.5)
    assert r["rung"] == 0
    assert "about the label" in " ".join(r["reasoning"])


def test_probe_that_loses_to_random_init_does_not_reach_rung_one():
    r = causal_rung(probe_auroc=0.80, baseline_auroc=0.6, random_init_auroc=0.79)
    assert r["rung"] == 0
    assert "not pretraining" in " ".join(r["reasoning"])


def test_chance_level_probe_is_not_decodable():
    r = causal_rung(probe_auroc=0.52, baseline_auroc=0.5, random_init_auroc=0.5)
    assert r["rung"] == 0 and r["name"] == "not decodable"


def test_rung_one_needs_all_three_checks():
    r = causal_rung(probe_auroc=0.85, baseline_auroc=0.60, random_init_auroc=0.55)
    assert r["rung"] == 1 and r["name"] == "linearly recoverable"
    assert all(r["checks"].values())


def test_no_intervention_can_never_reach_a_causal_rung():
    """Experiment one performs no edit, so it must stop at rung 1 whatever the AUROC."""
    r = causal_rung(probe_auroc=0.99, baseline_auroc=0.5, random_init_auroc=0.5)
    assert r["rung"] == 1
    assert "no intervention was run here" in " ".join(r["reasoning"])


def test_edit_beating_random_directions_reaches_rung_two():
    r = causal_rung(probe_auroc=0.85, baseline_auroc=0.6, random_init_auroc=0.55,
                    edit_effect=0.5, random_direction_effect=0.1)
    assert r["rung"] == 2 and r["name"] == "causally accessible"


def test_edit_matching_random_directions_stays_at_rung_one():
    r = causal_rung(probe_auroc=0.85, baseline_auroc=0.6, random_init_auroc=0.55,
                    edit_effect=0.1, random_direction_effect=0.12)
    assert r["rung"] == 1
    assert "not causally used" in " ".join(r["reasoning"])


def test_statement_never_says_causal_below_rung_two():
    for probe, base, rnd in [(0.52, 0.5, 0.5), (0.85, 0.6, 0.55)]:
        r = causal_rung(probe_auroc=probe, baseline_auroc=base, random_init_auroc=rnd)
        assert r["rung"] < 2
        assert "Do not describe this as causal" in r["statement"]
        assert r["name"] in LADDER.values()


# --------------------------------------------------------------- sample planning


def _rows():
    """Tahoe-shaped (sample, drug, plate) triples, including off-plate distractors."""
    r = [{"sample": s, "drug": d, "plate": p} for s, (d, p, _) in
         __import__("sys").modules["fetch_tahoe"].PAIR_SAMPLES.items()] if False else []
    from fetch_tahoe import PAIR_SAMPLES
    r = [{"sample": s, "drug": d.capitalize(), "plate": p}
         for s, (d, p, _) in PAIR_SAMPLES.items()]
    r += [{"sample": f"smp_v{i}", "drug": "DMSO_TF", "plate": p}
          for i, p in enumerate(("plate1", "plate2", "plate3"))]
    r += [{"sample": "smp_p1", "drug": "Pimitespib", "plate": "plate1"},
          {"sample": "smp_p2", "drug": "Tunicamycin", "plate": "plate2"},
          # off-plate: must be excluded, or the batch confound comes back
          {"sample": "smp_off", "drug": "Pimitespib", "plate": "plate9"}]
    return r


def test_plan_finds_vehicle_positives_and_pair_on_the_pair_plates():
    from fetch_tahoe import plan_samples
    p = plan_samples(_rows(), ["pimitespib", "tunicamycin"])
    assert p["ok"], p["missing"]
    assert set(p["vehicle_samples"]) == {"smp_v0", "smp_v1", "smp_v2"}
    assert set(p["positive_drugs"]) == {"pimitespib", "tunicamycin"}
    assert len(p["pair_samples"]) == 6


def test_plan_excludes_samples_from_other_plates():
    """A positive-supplying drug from another plate would reintroduce the batch
    confound the plate-matched design exists to remove."""
    from fetch_tahoe import plan_samples
    p = plan_samples(_rows(), ["pimitespib"])
    assert "smp_off" not in p["samples"]


def test_plan_reports_a_missing_vehicle_arm_rather_than_proceeding():
    from fetch_tahoe import plan_samples
    rows = [r for r in _rows() if "DMSO" not in r["drug"]]
    p = plan_samples(rows, ["pimitespib"])
    assert not p["ok"]
    assert any("NO VEHICLE ARM" in m for m in p["missing"])


def test_plan_reports_when_nothing_can_supply_positives():
    from fetch_tahoe import plan_samples
    rows = [r for r in _rows() if r["drug"] in ("DMSO_TF", "Bortezomib", "Ixazomib")]
    p = plan_samples(rows, ["pimitespib", "tunicamycin"])
    assert not p["ok"]
    assert any("reportable dataset finding" in m for m in p["missing"])


def test_shard_classification_picks_subset_when_names_carry_plates():
    from fetch_tahoe import classify_shards
    c = classify_shards(["data/plate1-00000.parquet", "data/plate7-00000.parquet",
                         "data/plate2-00001.parquet"])
    assert c["strategy"] == "shard_subset"
    assert all("plate7" not in f for f in c["matched_shards"])


def test_shard_classification_falls_back_to_streaming_when_names_are_opaque():
    from fetch_tahoe import classify_shards
    c = classify_shards(["data/train-00000-of-00400.parquet",
                         "data/train-00001-of-00400.parquet"])
    assert c["strategy"] == "filtered_stream"


def test_stream_plan_has_a_hard_cap_and_says_not_to_raise_it():
    from fetch_tahoe import stream_plan
    s = stream_plan(["a", "b"], per_sample=500)
    assert s["n_cells_target"] == 1000
    assert s["hard_cap_rows"] > 0
    assert "Do not raise the cap" in s["on_cap"]


# ------------------------------------- the replication arm brings its own vehicle


def _rows_with_replication(with_vehicle=True):
    from fetch_tahoe import REPLICATION_SAMPLES
    r = _rows()
    r += [{"sample": s, "drug": "Ixazomib citrate", "plate": p}
          for s, (_d, p, _c) in REPLICATION_SAMPLES.items()]
    if with_vehicle:
        r += [{"sample": f"smp_vr{i}", "drug": "DMSO_TF", "plate": p}
              for i, p in enumerate(("plate10", "plate11", "plate12"))]
    return r


def test_plan_fetches_the_replication_arm_with_the_vehicle_wells_of_its_own_plates():
    """Without plate 10-12 vehicle cells the arm cannot be scored at all: the DMSO floor
    and the responder test are both defined against vehicle cells of the same cell line
    AND plate."""
    from fetch_tahoe import plan_samples
    p = plan_samples(_rows_with_replication(), ["pimitespib"])
    assert p["ok"], p["missing"]
    assert set(p["replication_samples"]) == {"smp_2438", "smp_2534", "smp_2630"}
    assert set(p["replication_vehicle_samples"]) == {"smp_vr0", "smp_vr1", "smp_vr2"}
    assert p["replication_scorable"]
    # both the arm and its vehicle are in the download list
    assert set(p["replication_samples"]) | set(p["replication_vehicle_samples"]) \
        <= set(p["samples"])
    # and the arm is NOT merged into the matched primary comparison
    assert not set(p["replication_samples"]) & set(p["pair_samples"])


def test_missing_replication_vehicle_warns_but_does_not_stop_the_primary_run():
    from fetch_tahoe import plan_samples
    p = plan_samples(_rows_with_replication(with_vehicle=False), ["pimitespib"])
    assert p["ok"], "the primary experiment does not need the replication arm"
    assert not p["replication_scorable"]
    assert any("REPLICATION ARM WITHOUT ITS VEHICLE" in w for w in p["warnings"])


def test_replication_can_be_switched_off_without_touching_the_primary_plan():
    from fetch_tahoe import plan_samples
    on = plan_samples(_rows_with_replication(), ["pimitespib"])
    off = plan_samples(_rows_with_replication(), ["pimitespib"], include_replication=False)
    assert off["replication_samples"] == [] and not off["replication_scorable"]
    assert set(off["pair_samples"]) == set(on["pair_samples"])
    assert set(off["samples"]) < set(on["samples"])
