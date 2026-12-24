"""PCA-50 baseline. There is deliberately NO uncentred fallback: TruncatedSVD does not centre, so it is a different benchmark and any result
stored under a "PCA-50" key from it would be mislabelled. If centred sparse PCA is unavailable the run stops."""
import numpy as np


def centered_pca(X, n_components=50, seed=0):
    """Centred PCA of a (sparse or dense) matrix via ARPACK. Verifies that the fit really centred the data. Returns (scores float32, note)."""
    from sklearn.decomposition import PCA
    model = PCA(n_components, svd_solver="arpack", random_state=seed)
    try:
        Z = model.fit_transform(X)
    except (TypeError, ValueError) as e:
        raise SystemExit(f"centred PCA of this input is unavailable in this scikit-learn ({e}); upgrade scikit-learn. There is no uncentred fallback.")
    col_mean = np.asarray(X.mean(axis=0)).ravel()
    if not np.allclose(model.mean_, col_mean, rtol=1e-4, atol=1e-5):
        raise SystemExit("PCA did not centre the input (mean_ differs from the column means); refusing to report it as PCA")
    Z = np.asarray(Z)
    if (np.abs(Z.mean(0)) > 1e-2 * (Z.std(0) + 1e-12)).any():
        raise SystemExit("PCA scores are not mean-zero: input was not centred; refusing to report it as PCA")
    return Z.astype(np.float32), f"PCA-{n_components} arpack, centred (mean_ verified against column means)"
