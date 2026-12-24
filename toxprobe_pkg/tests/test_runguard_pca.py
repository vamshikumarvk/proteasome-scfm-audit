"""Regression tests: sensitivity/partial runs must not overwrite results; the PCA baseline must never be an uncentred SVD."""
import pathlib
import re
import sys

import numpy as np
import pytest
import scipy.sparse as sp

RUNS = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "runs"
sys.path.insert(0, str(RUNS))
import pcautil_20261224 as PU  # noqa: E402
import runguard_20261224 as RG  # noqa: E402


# ---------------------------------------------------------------- output guard
def test_every_mode_gets_a_distinct_run_id():
    ids = {RG.run_id("audit-repro-20261224-r02"), RG.run_id("audit-repro-20261224-r02", only_ab=True), RG.run_id("audit-repro-20261224-r02", include_inert=True),
           RG.run_id("audit-repro-20261224-r02", include_inert=True, only_ab=True)}
    assert len(ids) == 3 and "audit-repro-20261224-r03-ixazomib-included" in ids       # the last two modes share one sensitivity id (always partial)
    assert RG.run_id("audit-repro-20261224-r02") == "audit-repro-20261224-r02"


def test_existing_results_are_not_overwritten(tmp_path):
    out = tmp_path / "audit-repro-20261224-r02"; out.mkdir(); (out / "results.json").write_text("{\"headline\": 1}")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        RG.prepare_out(out)
    assert (out / "results.json").read_text() == "{\"headline\": 1}"                    # untouched
    assert RG.prepare_out(out, overwrite=True) == out                                  # only on purpose


def test_fresh_and_empty_folders_are_fine(tmp_path):
    assert RG.prepare_out(tmp_path / "new" / "run").is_dir()
    (tmp_path / "empty").mkdir(); assert RG.prepare_out(tmp_path / "empty").is_dir()


def test_a_file_is_not_a_run_folder(tmp_path):
    f = tmp_path / "f"; f.write_text("x")
    with pytest.raises(SystemExit): RG.prepare_out(f)


def test_scripts_use_the_guard():
    for name in ("audit_repro_20261224_r02.py", "gf_analysis.py"):
        src = (RUNS / name).read_text(encoding="utf-8")
        assert "prepare_out" in src, name
        assert "mkdir(parents=True, exist_ok=True)" not in src.replace("OUT = RG.prepare_out", ""), name


# ---------------------------------------------------------------- PCA is centred or nothing
def sparse_with_big_mean(n=300, d=40, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, d)) + 25.0 * np.arange(1, d + 1)       # large column offsets: uncentred SVD would be dominated by the mean
    dense[dense < 0] = 0
    return sp.csr_matrix(dense), dense


def test_centered_pca_matches_dense_pca():
    from sklearn.decomposition import PCA
    X, dense = sparse_with_big_mean()
    Z, note = PU.centered_pca(X, 5, seed=0)
    ref = PCA(5, svd_solver="full").fit_transform(dense)
    assert "centred" in note and Z.dtype == np.float32
    for k in range(5):
        assert abs(np.corrcoef(Z[:, k], ref[:, k])[0, 1]) > 0.999


def test_uncentred_svd_is_not_pca():
    from sklearn.decomposition import TruncatedSVD
    X, _ = sparse_with_big_mean()
    Zs = TruncatedSVD(5, random_state=0).fit_transform(X)
    assert (np.abs(Zs.mean(0)) > 1e-2 * Zs.std(0)).any()               # the thing the guard exists to catch


def test_pca_failure_stops_instead_of_falling_back(monkeypatch):
    import sklearn.decomposition as D

    class NoSparse:
        def __init__(self, *a, **k): pass
        def fit_transform(self, X): raise TypeError("PCA does not support sparse input")
    monkeypatch.setattr(D, "PCA", NoSparse)
    X, _ = sparse_with_big_mean()
    with pytest.raises(SystemExit, match="no uncentred fallback"):
        PU.centered_pca(X, 5)


def test_uncentred_fit_masquerading_as_pca_is_rejected(monkeypatch):
    import sklearn.decomposition as D
    from sklearn.decomposition import TruncatedSVD

    class FakePCA:                                                    # same API, but secretly uncentred, with a zero mean_
        def __init__(self, n, **k): self.n = n
        def fit_transform(self, X):
            self.mean_ = np.zeros(X.shape[1]); return TruncatedSVD(self.n, random_state=0).fit_transform(X)
    monkeypatch.setattr(D, "PCA", FakePCA)
    X, _ = sparse_with_big_mean()
    with pytest.raises(SystemExit, match="did not centre"):
        PU.centered_pca(X, 5)


def test_no_active_script_can_produce_uncentred_svd():
    """Static guard: no non-archived script may call TruncatedSVD or carry an uncentred-SVD override switch."""
    bad = []
    for f in RUNS.glob("*.py"):
        src = f.read_text(encoding="utf-8")
        if re.search(r"TruncatedSVD\s*\(", src) or re.search(r"ALLOW_UNCENTERED", src):
            bad.append(f.name)
    assert not bad, f"uncentred SVD path present in: {bad}"


# ---------------------------------------------------------------- simultaneous runs
def test_simultaneous_claims_have_exactly_one_winner(tmp_path):
    import threading
    out = tmp_path / "shared"; n = 12; barrier = threading.Barrier(n); wins, losses = [], []

    def worker():
        barrier.wait()
        try: RG.prepare_out(out); wins.append(1)
        except SystemExit: losses.append(1)
    ts = [threading.Thread(target=worker) for _ in range(n)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(wins) == 1 and len(losses) == n - 1
    RG.release_out(out)


def test_a_running_claim_blocks_even_overwrite(tmp_path):
    out = tmp_path / "run"; RG.prepare_out(out)
    with pytest.raises(SystemExit, match="claimed by another run"):
        RG.prepare_out(out, overwrite=True)          # overwrite means "reuse results", never "share a folder with a live run"
    RG.release_out(out)
    assert RG.prepare_out(out) == out                 # empty apart from the lock: fine after release
    RG.release_out(out)


def test_refusal_does_not_leave_its_lock(tmp_path):
    out = tmp_path / "done"; out.mkdir(); (out / "results.json").write_text("{}")
    with pytest.raises(SystemExit): RG.prepare_out(out)
    assert not (out / RG.LOCK).exists()


def test_atomic_write_never_leaves_partial_or_tmp_files(tmp_path):
    f = tmp_path / "results.json"; RG.atomic_write_text(f, "{\"a\": 1}"); RG.atomic_write_text(f, "{\"a\": 2}")
    assert f.read_text() == "{\"a\": 2}" and [p.name for p in tmp_path.iterdir()] == ["results.json"]
