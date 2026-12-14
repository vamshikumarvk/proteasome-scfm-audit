"""Correctness properties for the real-data path, checked against mock files.

These are not "it ran" tests. Each one pins a way the real run could produce a
believable wrong number:

  * the sparse-to-dense reconstruction could silently shift every gene by one position
    (the sentinel), which would make every gene-set score meaningless while leaving the
    pipeline green;
  * the Geneformer encoding could rank by raw abundance instead of median-normalized
    value, which is a different encoding -- the model would be fed out-of-distribution
    input and the probe would not be a probe on Geneformer;
  * gene_at_position could drift from the data's gene axis, which would make
    gene-matched patching splice unrelated genes while reporting a healthy
    matched_fraction;
  * the well could be derived rather than read, hiding that Tahoe has no replicate
    wells.

No network and no checkpoint: the vocabulary and the parquet are built here.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from toxprobe.data.real_adapters import NotYetWiredError
from toxprobe.data.tahoe_real import (DRUG_ALIASES, TahoeSelection, TahoeSparseAdapter,
                                      describe_schema, resolve_drug_names)
from toxprobe.models.geneformer_tokenize import GeneformerVocab, rank_encode

GENES = ["AAA", "BBB", "CCC", "DDD", "EEE"]
ENSG = [f"ENSG{i:05d}" for i in range(len(GENES))]


def _write_mock(tmp_path, with_sentinel: bool, n_per_sample: int = 12):
    """Mock files in Tahoe's documented layout: sparse expression + obs join table."""
    samples = {"smp_1555": ("Bortezomib", "plate1"), "smp_1569": ("Ixazomib", "plate1"),
               "smp_0001": ("Pimitespib", "plate1"), "smp_0002": ("DMSO_TF", "plate1")}
    keys, genes_col, expr_col, samp_col = [], [], [], []
    obs = {k: [] for k in ("plate", "sample", "drug", "cell_name", "gene_count",
                           "tscp_count", "pcnt_mito", "S_score", "G2M_score", "phase",
                           "pass_filter", "BARCODE_SUB_LIB_ID")}
    rng = np.random.default_rng(0)
    for s, (drug, plate) in samples.items():
        for i in range(n_per_sample):
            key = f"{s}_cell{i}"
            keys.append(key)
            # Deterministic, distinguishable counts per cell.
            idx = [0, 1, 2, 3, 4]
            vals = [float(10 + i), 5.0, 100.0, 1.0, 50.0]
            if with_sentinel:
                idx = [0] + idx
                vals = [-1.0] + vals
            genes_col.append(idx)
            expr_col.append(vals)
            samp_col.append(s)
            obs["plate"].append(plate)
            obs["sample"].append(s)
            obs["drug"].append(drug)
            obs["cell_name"].append(["A549", "HT-29", "COLO 205", "MCF7"][i % 4])
            obs["gene_count"].append(500 + i)
            obs["tscp_count"].append(2000 + i)
            obs["pcnt_mito"].append(5.0 if i else 50.0)  # cell 0 fails the mito gate
            obs["S_score"].append(float(rng.normal()))
            obs["G2M_score"].append(float(rng.normal()))
            obs["phase"].append("G1")
            obs["pass_filter"].append(True)
            obs["BARCODE_SUB_LIB_ID"].append(key)

    exp_path = tmp_path / "expression_data.parquet"
    pq.write_table(pa.table({"genes": genes_col, "expressions": expr_col,
                             "sample": samp_col, "BARCODE_SUB_LIB_ID": keys}), exp_path)
    obs_path = tmp_path / "obs_metadata.parquet"
    pq.write_table(pa.table(obs), obs_path)
    gm_path = tmp_path / "gene_metadata.parquet"
    pq.write_table(pa.table({"gene_symbol": GENES, "ensembl_id": ENSG,
                             "token_id": list(range(len(GENES)))}), gm_path)
    return str(exp_path), str(obs_path), str(gm_path)


def _adapter(tmp_path, with_sentinel=True, **sel):
    tmp_path = pathlib.Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    e, o, g = _write_mock(tmp_path, with_sentinel)
    return TahoeSparseAdapter(e, o, g, TahoeSelection(
        samples=["smp_1555", "smp_1569", "smp_0001", "smp_0002"], **sel))


# --------------------------------------------------------------------------- data


def test_sparse_values_land_on_the_right_genes(tmp_path):
    """The whole run rests on this: a one-column shift would be invisible downstream."""
    b = _adapter(tmp_path).load()
    raw = b.meta["raw_counts"]
    i = {g: j for j, g in enumerate(b.gene_names)}
    # CCC was written as 100 and EEE as 50 for every cell; AAA varies.
    assert np.allclose(raw[:, i["CCC"]], 100.0)
    assert np.allclose(raw[:, i["EEE"]], 50.0)
    assert np.allclose(raw[:, i["DDD"]], 1.0)
    assert raw[:, i["AAA"]].min() >= 10.0


def test_leading_sentinel_is_stripped_and_counted(tmp_path):
    """With and without the sentinel must give identical counts, and say which it saw."""
    with_s = _adapter(tmp_path / "a", with_sentinel=True).load()
    without = _adapter(tmp_path / "b", with_sentinel=False).load()
    assert with_s.meta["sentinel_rows_stripped"] == len(with_s)
    assert without.meta["sentinel_rows_stripped"] == 0
    np.testing.assert_allclose(with_s.meta["raw_counts"], without.meta["raw_counts"])


def test_well_is_the_sample_not_a_derived_string(tmp_path):
    """Tahoe has no replicate wells; the well must say so by being the sample id."""
    b = _adapter(tmp_path).load()
    assert set(np.unique(b.well)) <= {"smp_1555", "smp_1569", "smp_0001", "smp_0002"}
    # The adapter must document the semantics, not just set the column: the whole
    # "hold out wells" rule changes meaning when the well is the sample.
    sem = " ".join(b.meta["well_semantics"].split())
    assert "no second independent well of the same drug-dose" in sem
    assert "Cell line is nested INSIDE the well" in sem


def test_qc_gates_drop_cells(tmp_path):
    loose = _adapter(tmp_path / "a", max_pcnt_mito=100.0).load()
    tight = _adapter(tmp_path / "b", max_pcnt_mito=20.0).load()
    assert len(tight) < len(loose)
    assert tight.covariates["pcnt_mito"].max() <= 20.0


def test_subsampling_balances_groups_not_cells(tmp_path):
    """Per (sample, cell_name), so one big arm cannot reweight the cell-line mix."""
    b = _adapter(tmp_path, max_cells_per_group=1, max_pcnt_mito=100.0).load()
    pairs = list(zip(b.well.tolist(), b.cell_type.tolist()))
    assert len(pairs) == len(set(pairs))


def test_normalization_is_log1p_cp10k_and_raw_is_kept_separately(tmp_path):
    b = _adapter(tmp_path).load()
    raw = b.meta["raw_counts"]
    expected = np.log1p(raw / raw.sum(1, keepdims=True) * 1e4)
    np.testing.assert_allclose(b.expr, expected, rtol=1e-5)
    # Raw counts must survive: Geneformer's encoding needs them, and ranking log1p-CP10K
    # values is a different and wrong encoding.
    assert raw.max() > 10.0


def test_unknown_schema_raises_with_the_observed_columns(tmp_path):
    """A detection failure must name what it found, not fail somewhere downstream."""
    e, o, g = _write_mock(tmp_path, True)
    bad = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"nope": [1], "also_nope": [2]}), bad)
    with pytest.raises(NotYetWiredError) as ei:
        TahoeSparseAdapter(str(bad), o, g).load()
    assert "nope" in str(ei.value)


def test_describe_schema_reports_rows_and_a_row_preview(tmp_path):
    e, o, g = _write_mock(tmp_path, True)
    d = describe_schema(e, o, g)
    assert d["obs_metadata"]["n_rows"] > 0
    assert "first_row_preview" in d["expression_data"]


def test_drug_resolution_finds_real_spellings_and_reports_absences(tmp_path):
    """The thing that actually caught MG-132's absence. Must not silently return []."""
    e, o, g = _write_mock(tmp_path, True)
    r = resolve_drug_names(o, ["bortezomib", "ixazomib", "MG-132", "epoxomicin"],
                           aliases=DRUG_ALIASES)
    assert r["resolved"]["bortezomib"] == ["Bortezomib"]      # case-insensitive match
    assert r["resolved"]["ixazomib"] == ["Ixazomib"]
    assert r["resolved"]["MG-132"] == []
    assert set(r["missing"]) == {"MG-132", "epoxomicin"}


# --------------------------------------------------- Geneformer rank encoding


def _vocab(medians):
    return GeneformerVocab(
        token_of={e: 100 + i for i, e in enumerate(ENSG)},
        median_of=dict(zip(ENSG, medians)),
        pad_token=0, cls_token=1, eos_token=2)


def test_rank_is_by_median_normalized_value_not_raw_abundance():
    """THE correctness property for the encoding.

    CCC is the most abundant gene (100) but is abundant everywhere, so its corpus median
    is high; DDD is nearly absent (1) but is near-zero everywhere, so its median is tiny.
    Geneformer ranks by count/total divided by that median, so DDD must outrank CCC.
    An argsort on expression would put CCC first -- and would be a different model's
    input distribution.
    """
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = _vocab([1e-3, 1e-3, 1.0, 1e-6, 1e-3])  # CCC common, DDD rare
    enc = rank_encode(counts, ENSG, v, seq_len=8)
    order = [int(g) for g in enc.gene_at_position[0] if g >= 0]
    assert GENES[order[0]] == "DDD", f"ranked {[GENES[i] for i in order]}"
    assert order.index(GENES.index("DDD")) < order.index(GENES.index("CCC"))
    # Sanity: raw abundance would have given the opposite answer.
    assert int(np.argmax(counts[0])) == GENES.index("CCC")


def test_cls_and_eos_wrap_the_sequence_and_gene_at_position_is_minus_one_there():
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = _vocab([1e-3] * 5)
    enc = rank_encode(counts, ENSG, v, seq_len=8)
    assert enc.input_ids[0, 0] == v.cls_token
    assert enc.gene_at_position[0, 0] == -1
    eos_at = int(np.flatnonzero(enc.input_ids[0] == v.eos_token)[0])
    assert enc.gene_at_position[0, eos_at] == -1
    assert enc.attention_mask[0, :eos_at + 1].all()
    assert not enc.attention_mask[0, eos_at + 1:].any()


def test_gene_at_position_indexes_the_data_axis():
    """Gene-matched patching reads this. If it indexed the model vocab instead, patching
    would splice unrelated genes and still report a healthy matched_fraction."""
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = _vocab([1e-3] * 5)
    enc = rank_encode(counts, ENSG, v, seq_len=8)
    for pos, col in enumerate(enc.gene_at_position[0]):
        if col < 0:
            continue
        assert enc.input_ids[0, pos] == v.token_of[ENSG[int(col)]]


def test_genes_outside_the_model_vocabulary_are_dropped_not_mapped_to_zero():
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = GeneformerVocab(token_of={ENSG[0]: 100, ENSG[1]: 101},
                        median_of={ENSG[0]: 1e-3, ENSG[1]: 1e-3},
                        pad_token=0, cls_token=1, eos_token=2)
    enc = rank_encode(counts, ENSG, v, seq_len=8)
    cols = {int(g) for g in enc.gene_at_position[0] if g >= 0}
    assert cols == {0, 1}
    cov = v.coverage(ENSG)
    assert cov["n_in_model_vocab"] == 2 and cov["frac_in_model_vocab"] == pytest.approx(0.4)


def test_truncation_respects_seq_len_including_special_tokens():
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = _vocab([1e-3] * 5)
    enc = rank_encode(counts, ENSG, v, seq_len=4)
    assert enc.input_ids.shape[1] == 4
    assert enc.n_tokens[0] == 4            # cls + 2 genes + eos
    assert int((enc.gene_at_position[0] >= 0).sum()) == 2


def test_symbol_gene_axis_fails_loudly_rather_than_producing_an_empty_encoding():
    """Symbols against an Ensembl vocabulary is the realistic mistake, and silently
    losing the whole gene axis looks exactly like a weak result."""
    counts = np.array([[10.0, 5.0, 100.0, 1.0, 50.0]])
    v = _vocab([1e-3] * 5)
    with pytest.raises(ValueError, match="Ensembl"):
        rank_encode(counts, GENES, v, seq_len=8)


def test_all_zero_cell_yields_no_tokens_rather_than_a_fake_sequence():
    counts = np.zeros((1, 5))
    v = _vocab([1e-3] * 5)
    enc = rank_encode(counts, ENSG, v, seq_len=8)
    assert enc.n_tokens[0] == 0
    assert not enc.attention_mask[0].any()
