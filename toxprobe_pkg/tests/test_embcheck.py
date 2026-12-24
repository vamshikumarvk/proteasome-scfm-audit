"""Regression tests for scripts/runs/embcheck_20261224.py (flat embedding files must be verified against the right layer)."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "runs"))
import embcheck_20261224 as E  # noqa: E402

LAYERS = [0, 17, 18]


def make_run(tmp_path, n=40, d=8, seed=0):
    rng = np.random.default_rng(seed)
    per_layer = {L: rng.normal(size=(n, d)).astype(np.float16) for L in LAYERS}
    sd = tmp_path / "shards"; sd.mkdir()
    for k, idx in enumerate(np.array_split(np.arange(n), 4)):
        np.savez(sd / f"s{k}.npz", emb=np.stack([per_layer[L][idx] for L in LAYERS], 1), cell_index=idx, layers=np.array(LAYERS), fingerprint="fp")
    return sd, per_layer


def flat(tmp_path, name, arr, **extra):
    f = tmp_path / name; np.savez(f, ci=np.arange(len(arr)), emb=arr, fp="fp", **extra); return f


def test_right_layer_passes(tmp_path):
    sd, pl = make_run(tmp_path)
    out = E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), sd, 17)
    assert out["layer"] == 17 and out["rows_checked"] > 0


def test_layer_18_passed_as_17_fails(tmp_path):
    sd, pl = make_run(tmp_path)
    with pytest.raises(SystemExit, match="wrong layer"):
        E.check_flat_layer(flat(tmp_path, "l18.npz", pl[18]), sd, 17)


def test_declared_layer_mismatch_fails(tmp_path):
    sd, pl = make_run(tmp_path)
    with pytest.raises(SystemExit, match="declares layer 18"):
        E.check_flat_layer(flat(tmp_path, "x.npz", pl[17], layer=18), sd, 17)


def test_no_shards_fails_closed(tmp_path):
    _, pl = make_run(tmp_path)
    with pytest.raises(SystemExit, match="cannot be verified"):
        E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), tmp_path / "missing", 17)


def test_max_shards_none_checks_every_shard(tmp_path):
    sd, pl = make_run(tmp_path)
    out = E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), sd, 17, max_shards=None)
    assert out["full"] and out["shards_checked"] == out["shards_total"] == 4


# ---- integrity: missing, duplicated and zero-filled data must never pass ----
def flat_with(tmp_path, name, arr, ci):
    f = tmp_path / name; np.savez(f, ci=np.asarray(ci), emb=arr, fp="fp"); return f


def test_duplicate_flat_indices_fail(tmp_path):
    sd, pl = make_run(tmp_path)
    ci = np.arange(len(pl[17])); ci[5] = ci[4]      # two rows claim the same cell
    with pytest.raises(SystemExit, match="duplicate"):
        E.check_flat_layer(flat_with(tmp_path, "d.npz", pl[17], ci), sd, 17)


def test_zero_filled_row_fails_even_when_sampling(tmp_path):
    sd, pl = make_run(tmp_path)
    arr = pl[17].copy(); arr[7] = 0                  # a missing row filled with zeros
    with pytest.raises(SystemExit, match="all-zero"):
        E.check_flat_layer(flat(tmp_path, "z.npz", arr), sd, 17, max_shards=1)


def test_missing_cells_fail_with_n_cells(tmp_path):
    sd, pl = make_run(tmp_path)
    with pytest.raises(SystemExit, match="embedding rows for"):
        E.check_flat_layer(flat_with(tmp_path, "m.npz", pl[17][:-3], np.arange(len(pl[17]) - 3)), sd, 17, n_cells=len(pl[17]))


def test_same_cell_in_two_shards_fails(tmp_path):
    sd, pl = make_run(tmp_path)
    s0 = np.load(sd / "s0.npz")
    np.savez(sd / "s9.npz", emb=s0["emb"], cell_index=s0["cell_index"], layers=s0["layers"], fingerprint="fp")   # shard 0 copied under another name
    with pytest.raises(SystemExit, match="duplicate data"):
        E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), sd, 17, max_shards=None)


def test_full_check_requires_shards_to_cover_the_flat_file(tmp_path):
    sd, pl = make_run(tmp_path)
    (sd / "s3.npz").unlink()                          # a shard is missing: the flat file has cells no shard can vouch for
    E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), sd, 17, max_shards=2)             # a 2-of-3 sample cannot notice
    with pytest.raises(SystemExit, match="missing or extra"):
        E.check_flat_layer(flat(tmp_path, "l17b.npz", pl[17]), sd, 17, max_shards=None)     # the full check must


def test_check_coverage_and_rows_helpers():
    with pytest.raises(SystemExit): E.check_coverage([0, 1, 1], 3, "x")
    with pytest.raises(SystemExit): E.check_coverage([0, 1, 5], 3, "x")
    with pytest.raises(SystemExit): E.check_coverage([0, 1], 3, "x")
    with pytest.raises(SystemExit): E.check_rows(np.array([[1.0, 2.0], [0.0, 0.0]]), "x")
    with pytest.raises(SystemExit): E.check_rows(np.array([[1.0, np.nan]]), "x")
    E.check_coverage([2, 0, 1], 3, "x"); E.check_rows(np.ones((2, 2)), "x")


# ---- dimensions ----
def test_wrong_embedding_width_fails(tmp_path):
    sd, pl = make_run(tmp_path, d=8)
    with pytest.raises(SystemExit, match="width 8, expected 1152"):
        E.check_flat_layer(flat(tmp_path, "l17.npz", pl[17]), sd, 17, expected_dim=1152)
    assert E.check_flat_layer(flat(tmp_path, "l17b.npz", pl[17]), sd, 17, expected_dim=8)["layer"] == 17


def test_flat_and_shard_widths_must_agree(tmp_path):
    sd, pl = make_run(tmp_path, d=8)
    wider = np.concatenate([pl[17], pl[17]], axis=1)                         # (n, 16) against shards of width 8
    with pytest.raises(SystemExit, match="width 8, expected 16"):
        E.check_flat_layer(flat(tmp_path, "w.npz", wider), sd, 17)


def test_wrong_number_of_axes_fails(tmp_path):
    sd, pl = make_run(tmp_path)
    with pytest.raises(SystemExit, match="axes"):
        E.check_flat_layer(flat(tmp_path, "a.npz", pl[17][:, None, :]), sd, 17)
    with pytest.raises(SystemExit, match="axes"):
        E.check_dim(np.zeros((3, 4)), 3, None, "x")


def test_preloaded_arrays_are_not_reloaded(tmp_path):
    sd, pl = make_run(tmp_path)
    f = flat(tmp_path, "l17.npz", pl[17])
    with np.load(f) as z: ci, emb = z["ci"].copy(), z["emb"].copy()
    f.unlink()                                                               # the file is gone: only the passed arrays can be used
    out = E.check_flat_layer(f, sd, 17, flat_arrays=(ci, emb))
    assert out["layer"] == 17
