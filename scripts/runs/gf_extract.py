"""Geneformer V2-316M embedding extraction (COLAB, GPU). Resumable, one file per stratum.

  python gf_extract.py --data DATA_DIR --out EMB_DIR --model trained
  python gf_extract.py --data DATA_DIR --out EMB_DIR --model random

Reads the token ids written by step33 (nothing is re-tokenized here), runs the frozen
encoder, and saves per-cell mean-pooled hidden states (gene tokens only; <cls>/<eos>
excluded) at a fixed set of layers. Each cell_type|plate stratum is written to its own
file the moment it finishes, with the run's recipe fingerprint inside it, so a free
session that disconnects resumes where it stopped, and a file from a different recipe is
refused rather than mixed in.

Exact-input guarantees:
  * the model reads exactly the tokenized sequence (seq_len 4096, nothing truncated);
  * batching only sorts cells by length and pads to the batch's longest cell. Padding is
    masked, so it changes no cell's output; it only saves compute;
  * trained and random-init runs must share dtype: the recipe carries `fp16`, and
    gf_analysis refuses a pair whose recipes differ in anything but `random_init`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe import PreprocessingRecipe  # noqa: E402  (copied from toxprobe/models/recipe.py)

REPO = "ctheodoris/Geneformer"
SUBFOLDER = "Geneformer-V2-316M"
DEFAULT_LAYERS = "0,4,8,12,16,17,18"   # 0 = embeddings; 17 = penultimate = the HEADLINE layer


def sha16(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_recipe(data: Path) -> PreprocessingRecipe:
    d = json.loads((data / "recipe.json").read_text())
    fp = d.pop("fingerprint")
    r = PreprocessingRecipe(**d)
    if r.fingerprint != fp:
        raise SystemExit("recipe.json fingerprint does not match its contents: edited by hand?")
    return r


def pick_dtype(flag: str) -> torch.dtype:
    if flag == "fp16":
        return torch.float16
    if flag == "fp32":
        return torch.float32
    # auto: fp16 only where it is fast (tensor cores, sm_70+). On a Pascal card such as the
    # GTX 1060 fp16 was measured SLOWER than fp32 (step32), so auto picks fp32 there.
    major, _ = torch.cuda.get_device_capability()
    return torch.float16 if major >= 7 else torch.float32


def build_model(kind: str, revision: str | None, dtype, seed: int):
    from transformers import AutoConfig, BertModel
    kw = dict(subfolder=SUBFOLDER, revision=revision)
    if kind == "trained":
        model, info = BertModel.from_pretrained(REPO, add_pooling_layer=False,
                                                attn_implementation="sdpa",
                                                output_loading_info=True, **kw)
        # The checkpoint is BertForMaskedLM; the MLM head being unused is expected. Any
        # MISSING encoder weight would be silently random-initialised, which would turn the
        # "trained" arm into a partial random-init control without any error.
        if info["missing_keys"]:
            raise SystemExit(f"encoder weights missing from checkpoint: {info['missing_keys'][:5]}")
    else:
        cfg = AutoConfig.from_pretrained(REPO, **kw)
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(seed)                     # random-init is reproducible from seed
        model = BertModel(cfg, add_pooling_layer=False)
    return model.to("cuda", dtype=dtype).eval()


def verify_dictionaries(recipe: PreprocessingRecipe, revision: str | None):
    """The vocab/median files at this revision must be the ones the tokens were built with."""
    from huggingface_hub import hf_hub_download
    for fname, want in [("geneformer/token_dictionary_gc104M.pkl", recipe.token_dictionary_sha),
                        ("geneformer/gene_median_dictionary_gc104M.pkl",
                         recipe.gene_median_dictionary_sha)]:
        got = sha16(hf_hub_download(REPO, fname, revision=revision))
        if got != want:
            raise SystemExit(f"{fname} at {revision} hashes {got}, tokens were built with {want}")


def shard_ok(f: Path, fingerprint: str, expected_idx: np.ndarray, layers: list) -> bool:
    """A finished shard must open, carry THIS recipe, and cover exactly its stratum's cells.
    Drive is a network mount: a session that dies mid-sync can leave a truncated file under
    the final name, which a bare exists() check would count as done."""
    try:
        z = np.load(f)
        return (str(z["fingerprint"]) == fingerprint
                and list(z["layers"]) == list(layers)
                and np.array_equal(z["cell_index"], expected_idx)
                and z["emb"].shape[0] == len(expected_idx))
    except Exception:  # noqa: BLE001 - any read failure means: redo it
        return False


def batches(lengths: np.ndarray, max_tokens: int):
    """Length-sorted batches whose PADDED size (n_cells x longest) stays under max_tokens."""
    order = np.argsort(-lengths, kind="stable")
    i = 0
    while i < len(order):
        longest = int(lengths[order[i]])
        n = max(1, max_tokens // longest)
        yield order[i:i + n]
        i += n


@torch.inference_mode()
def embed(model, ids_list, layers, specials, dtype):
    """Mean over gene tokens of hidden_states[L] for L in layers -> (n, len(layers), d) fp32."""
    L = max(x.size for x in ids_list)
    pad, cls_, eos = specials["pad"], specials["cls"], specials["eos"]
    ids = torch.full((len(ids_list), L), pad, dtype=torch.long)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for i, x in enumerate(ids_list):
        ids[i, : x.size] = torch.from_numpy(x.astype(np.int64))
        att[i, : x.size] = 1
    dev = next(model.parameters()).device
    ids, att = ids.to(dev), att.to(dev)
    out = model(input_ids=ids, attention_mask=att, output_hidden_states=True)
    gene = (att.bool() & (ids != cls_) & (ids != eos)).unsqueeze(-1).float()
    denom = gene.sum(1)
    pooled = torch.stack([(out.hidden_states[l].float() * gene).sum(1) / denom for l in layers], 1)
    if not torch.isfinite(pooled).all():
        raise FloatingPointError(
            f"non-finite embedding in {dtype}. Do not mix dtypes to rescue it: rerun BOTH "
            "trained and random-init with --dtype fp32 so the controls stay comparable.")
    return pooled.cpu().numpy()


def fp16_sanity(model_fp16, kind, revision, seed, ids_list, layers, specials):
    """One-time check that fp16 reproduces fp32 on real cells (cosine per cell, per layer)."""
    ref = build_model(kind, revision, torch.float32, seed)
    a = embed(model_fp16, ids_list, layers, specials, torch.float16)
    b = embed(ref, ids_list, layers, specials, torch.float32)
    del ref
    torch.cuda.empty_cache()
    num = (a * b).sum(-1)
    cos = num / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    worst = float(cos.min())
    print(f"fp16 vs fp32 on {len(ids_list)} cells: min cosine {worst:.5f} "
          f"(per layer min: {np.round(cos.min(0), 5).tolist()})")
    if worst < 0.999:
        raise SystemExit("fp16 drifts from fp32 by more than 1e-3 cosine: use --dtype fp32")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", required=True, choices=["trained", "random"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"])
    ap.add_argument("--layers", default=DEFAULT_LAYERS)
    ap.add_argument("--max-tokens", type=int, default=16384,
                    help="padded tokens per batch; halves automatically on OOM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-strata", type=int, default=0, help="debug: stop after N strata")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no GPU: Runtime > Change runtime type > T4 GPU")
    tok_recipe = load_recipe(a.data)
    revision = tok_recipe.checkpoint.split("@")[-1]
    revision = None if revision in ("None", "") else revision
    specials = tok_recipe.extra["specials"]
    layers = [int(x) for x in a.layers.split(",")]
    dtype = pick_dtype(a.dtype)
    run_recipe = replace(tok_recipe, random_init=(a.model == "random"),
                         fp16=(dtype == torch.float16),
                         extra={**tok_recipe.extra, "layers": layers, "seed": a.seed})
    outdir = a.out / a.model
    outdir.mkdir(parents=True, exist_ok=True)
    rpath = outdir / "run_recipe.json"
    if rpath.exists():   # resuming: the recipe must not have changed between sessions
        prev = json.loads(rpath.read_text())
        if (prev["fingerprint"] != run_recipe.fingerprint or prev["extra"]["layers"] != layers
                or prev["extra"].get("seed") != a.seed):
            raise SystemExit(f"{rpath} was written by a different recipe or layer set; use a new --out")
    else:
        rpath.write_text(json.dumps(run_recipe.to_dict(), indent=1, default=str))

    verify_dictionaries(tok_recipe, revision)
    z = np.load(a.data / "tokens.npz")
    ids_all, offsets = z["ids"], z["offsets"]
    cells = pd.read_parquet(a.data / "cells.parquet")
    if len(cells) + 1 != len(offsets):
        raise SystemExit("cells.parquet and tokens.npz disagree on the number of cells")
    lengths = np.diff(offsets)

    model = build_model(a.model, revision, dtype, a.seed)
    import transformers
    print(f"{a.model} | {torch.cuda.get_device_name(0)} | {dtype} | torch {torch.__version__} | "
          f"transformers {transformers.__version__} | layers {layers} | "
          f"attn={model.config._attn_implementation} | recipe {run_recipe.fingerprint}")

    strata = sorted(cells.stratum.unique())
    todo, n_bad = [], 0
    for s in strata:
        f = outdir / f"{s.replace('|', '__')}.npz"
        if f.exists() and shard_ok(f, run_recipe.fingerprint,
                                   np.flatnonzero(cells.stratum.values == s), layers):
            continue
        if f.exists():
            n_bad += 1
            f.unlink()
        todo.append(s)
    print(f"{len(strata) - len(todo)} of {len(strata)} strata already done; {len(todo)} to go"
          + (f" ({n_bad} unreadable or stale shards deleted and redone)" if n_bad else ""))
    if a.limit_strata:
        todo = todo[: a.limit_strata]

    sanity_done = (outdir / "fp16_check.json").exists() or dtype == torch.float32
    tok_done, t_start = 0, time.time()
    tok_todo = int(sum(lengths[cells.stratum.values == s].sum() for s in todo))
    max_tokens = a.max_tokens
    for si, s in enumerate(todo):
        idx = np.flatnonzero(cells.stratum.values == s)
        seqs = [ids_all[offsets[i]:offsets[i + 1]] for i in idx]
        if not sanity_done:
            worst = fp16_sanity(model, a.model, revision, a.seed, seqs[:8], layers, specials)
            (outdir / "fp16_check.json").write_text(json.dumps({"min_cosine": worst}))
            sanity_done = True
        emb = np.zeros((len(idx), len(layers), model.config.hidden_size), dtype=np.float16)
        pending = list(batches(lengths[idx], max_tokens))
        while pending:
            b = pending.pop(0)
            try:
                emb[b] = embed(model, [seqs[j] for j in b], layers, specials, dtype)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(b) == 1:
                    raise
                max_tokens = max(4096, max_tokens // 2)
                print(f"  OOM: max_tokens -> {max_tokens}")
                pending = [b[: len(b) // 2], b[len(b) // 2:]] + pending
        f = outdir / f"{s.replace('|', '__')}.npz"
        tmp = f.with_name(f.stem + ".tmp.npz")
        np.savez(tmp, emb=emb, cell_index=idx, layers=np.asarray(layers),
                 fingerprint=np.asarray(run_recipe.fingerprint))
        os.replace(tmp, f)                          # a killed session never leaves half a file
        os.sync()
        tok_done += int(lengths[idx].sum())
        el = time.time() - t_start
        rate = tok_done / el
        print(f"[{si + 1}/{len(todo)}] {s}: {len(idx)} cells | {1e6 / rate:.1f} us/token measured | "
              f"ETA {(tok_todo - tok_done) / rate / 3600:.2f} h", flush=True)
    print("done:", outdir)


if __name__ == "__main__":
    main()
