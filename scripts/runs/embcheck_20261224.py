"""Layer check for flat embedding files (keys ci, emb, fp). A flat file carries a recipe fingerprint but NO layer tag, and every layer of one
run shares that fingerprint, so a layer-18 file is indistinguishable from layer 17 by fingerprint alone. This module verifies the layer by
comparing the flat rows against the layer-indexed shards (`layers`, `cell_index`, `emb`) of the same run."""
from pathlib import Path
import numpy as np


def check_flat_layer(flat_path, shard_dir, layer, max_shards=12, atol=2e-3, rtol=2e-3, n_cells=None, expected_dim=None, flat_arrays=None):
    """Raise SystemExit unless the flat file (keys ci, emb, fp) holds `layer` of the layer-indexed shards in shard_dir, with intact coverage.
    Always: flat indices unique (and exactly range(n_cells) when n_cells is given), emb rows == indices, finite, no all-zero rows; checked shards
    have unique cells across shards, matching shapes, and every shard cell present in the flat file with equal values. max_shards=None checks every
    shard and additionally requires the shards' cells to equal the flat file's cells exactly (nothing missing, nothing extra); a sample is a
    spot check only. Fails closed: no shards means the layer cannot be verified."""
    name = Path(flat_path).name
    if flat_arrays is not None:            # caller already loaded the file: do not decompress it a second time
        ci, emb = np.asarray(flat_arrays[0]).ravel(), flat_arrays[1]
    else:
        z = np.load(flat_path)
        if "layer" in z.files and int(z["layer"]) != int(layer):
            raise SystemExit(f"{name}: file declares layer {int(z['layer'])}, expected {layer}")
        ci = np.asarray(z["ci"]).ravel(); emb = z["emb"]
    check_dim(emb, 2, expected_dim, name)
    check_shape(ci, emb, name)
    if n_cells is not None:
        check_coverage(ci, n_cells, name)
    elif np.unique(ci).size != ci.size:
        raise SystemExit(f"{name}: duplicate cell indices")
    check_rows(emb, name)
    shards = sorted(p for p in Path(shard_dir).glob("*.npz") if not p.name.endswith(".tmp.npz")) if Path(shard_dir).is_dir() else []
    if not shards:
        raise SystemExit(f"{name}: layer {layer} cannot be verified (no layer-indexed shards in {shard_dir}); flat files carry no layer tag")
    flat = {int(c): i for i, c in enumerate(ci)}
    # max_shards=None checks every shard; otherwise shards are sampled evenly across the sorted list (a spot check, not a full verification)
    pick = list(range(len(shards))) if max_shards is None else sorted(set(np.linspace(0, len(shards) - 1, min(max_shards, len(shards))).round().astype(int)))
    seen = set(); n_rows = 0
    for k in pick:
        s = np.load(shards[k]); layers = [int(x) for x in s["layers"]]
        if layer not in layers:
            raise SystemExit(f"{shards[k].name}: layer {layer} not stored (has {layers})")
        sci = np.asarray(s["cell_index"]).ravel(); semb = s["emb"]          # one decompression per shard
        check_dim(semb, 3, emb.shape[1], shards[k].name)
        if semb.shape[1] != len(layers):
            raise SystemExit(f"{shards[k].name}: {semb.shape[1]} layer slots for {len(layers)} listed layers")
        check_shape(sci, semb, shards[k].name)
        if np.unique(sci).size != sci.size:
            raise SystemExit(f"{shards[k].name}: duplicate cell indices inside the shard")
        dup = seen.intersection(sci.tolist())
        if dup:
            raise SystemExit(f"{shards[k].name}: {len(dup)} cells already present in another shard (duplicate data)")
        seen.update(sci.tolist())
        ref = np.asarray(semb[:, layers.index(layer)], dtype=np.float32)
        check_rows(ref, shards[k].name)
        rows = np.array([flat.get(int(c), -1) for c in sci])
        if (rows < 0).any():
            raise SystemExit(f"{shards[k].name}: shard cells missing from the flat file")
        if not np.allclose(np.asarray(emb[rows], dtype=np.float32), ref, atol=atol, rtol=rtol):
            raise SystemExit(f"{name} does not match layer {layer} of {shards[k].name}: wrong layer or wrong run")
        n_rows += len(rows)
    full = len(pick) == len(shards)
    if full and seen != set(flat):
        raise SystemExit(f"{name}: shards cover {len(seen)} cells but the flat file has {len(flat)} (missing or extra cells)")
    return {"layer": int(layer), "shards_checked": len(pick), "shards_total": len(shards), "rows_checked": int(n_rows), "full": full}


# ---- cell-level integrity checks shared by the loaders (each raises SystemExit; none can pass with missing, duplicated or filled-in data) ----
def check_dim(emb, ndim, last_dim, what):
    """Embeddings must have the expected number of axes and, when known, the expected hidden size (1152 for Geneformer V2-316M); a wrong width would
    otherwise broadcast or truncate silently."""
    a = np.asarray(emb) if not hasattr(emb, "shape") else emb
    if a.ndim != ndim:
        raise SystemExit(f"{what}: embedding array has {a.ndim} axes, expected {ndim}")
    if last_dim is not None and a.shape[-1] != last_dim:
        raise SystemExit(f"{what}: embedding width {a.shape[-1]}, expected {last_dim}")


def check_shape(idx, emb, what):
    idx = np.asarray(idx).ravel()
    if np.asarray(emb).shape[0] != idx.size:
        raise SystemExit(f"{what}: {np.asarray(emb).shape[0]} embedding rows for {idx.size} cell indices")


def check_coverage(idx, n, what):
    """Every cell index in range(n) present exactly once: nothing missing, nothing duplicated, nothing out of range."""
    idx = np.asarray(idx).ravel()
    if idx.size != n:
        raise SystemExit(f"{what}: {idx.size} embedding rows for {n} cells")
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise SystemExit(f"{what}: cell index out of range")
    if np.unique(idx).size != idx.size:
        raise SystemExit(f"{what}: duplicate cell indices")


def check_rows(emb, what):
    """No non-finite values and no all-zero rows (a zero row is how missing data looks after a zero-initialised fill)."""
    a = np.asarray(emb)
    if not np.isfinite(a).all():
        raise SystemExit(f"{what}: non-finite embedding values")
    if (~a.astype(bool).any(axis=1)).any():
        raise SystemExit(f"{what}: all-zero embedding rows (missing or zero-filled data)")
