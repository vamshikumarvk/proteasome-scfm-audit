"""Activation patching between a vascular-toxic and a vascular-spared run.

The measured quantity is the NORMALIZED PATCHING EFFECT:

    NPE = (m_patched - m_target) / (m_source - m_target)

where m is a scalar readout (by default the coupled-stress probe's decision value).
NPE = 0 means the patch did nothing; NPE = 1 means the patched components alone move
the readout all the way to the source run's value. The denominator is the clean-run
gap, so NPE is meaningless when that gap is near zero -- which is checked and reported
rather than divided through.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from ..data.interface import CellBatch
from ..models.backbone import Backbone, Point
from ..models.extract import _pool
from ..models.hooks import HookManager, gene_matched_positions

Readout = Callable[[np.ndarray], np.ndarray]  # pooled activations -> scalar per cell


@dataclass
class PairedRuns:
    source: CellBatch   # e.g. bortezomib (vascular-toxic)
    target: CellBatch   # e.g. carfilzomib (vascular-spared)
    keys: list[str]


def make_pairs(batch: CellBatch, source_drug: str, target_drug: str,
               match_on: Sequence[str] = ("cell_type", "time_h", "plate"),
               max_pairs: int | None = None, seed: int = 0) -> PairedRuns:
    """Pair cells one-to-one on the matching keys. Unmatched pairs turn a patching
    effect into a batch effect, so a key that does not exist in the data is an error,
    not a warning."""
    rng = np.random.default_rng(seed)

    def key_of(b: CellBatch) -> np.ndarray:
        cols = []
        for k in match_on:
            if k == "dose_bin":
                cols.append(b.dose_bin().astype(str))
            elif hasattr(b, k):
                cols.append(np.asarray(getattr(b, k)).astype(str))
            else:
                raise KeyError(f"match key {k!r} is not a CellBatch field")
        return np.array(["|".join(t) for t in zip(*cols)])

    a, b = batch.where(drugs=[source_drug]), batch.where(drugs=[target_drug])
    ka, kb = key_of(a), key_of(b)
    src_idx, tgt_idx = [], []
    for k in np.intersect1d(ka, kb):
        ia, ib = np.flatnonzero(ka == k), np.flatnonzero(kb == k)
        n = min(len(ia), len(ib))
        src_idx.extend(rng.permutation(ia)[:n])
        tgt_idx.extend(rng.permutation(ib)[:n])
    if not src_idx:
        raise ValueError(
            f"no matched pairs for {source_drug} vs {target_drug} on {list(match_on)}; "
            "the dataset does not support this counterfactual"
        )
    if max_pairs:
        sel = rng.permutation(len(src_idx))[:max_pairs]
        src_idx = [src_idx[i] for i in sel]
        tgt_idx = [tgt_idx[i] for i in sel]
    return PairedRuns(source=a.select(np.array(src_idx)), target=b.select(np.array(tgt_idx)),
                      keys=list(match_on))


@torch.no_grad()
def run_patch(backbone: Backbone, pairs: PairedRuns, point: Point, readout: Readout,
              head: int | None = None, align: str = "gene_matched",
              device: str = "cpu", batch_size: int = 8, pooling: str = "mean",
              final_point: Point | None = None) -> dict:
    """One patching measurement: patch `point` (optionally one head) from source into
    target, and read the final pooled activation through `readout`."""
    backbone.eval().to(device)
    final = final_point or Point("resid", backbone.n_layers - 1)
    m_src, m_tgt, m_patched, matched = [], [], [], []
    for i in range(0, len(pairs.target), batch_size):
        sl = np.arange(i, min(i + batch_size, len(pairs.target)))
        s, t = pairs.source.select(sl), pairs.target.select(sl)
        tok_s = backbone.tokenize(s, device=device)
        tok_t = backbone.tokenize(t, device=device)

        with HookManager(backbone).capture(point, final) as hm:
            backbone(**tok_s.inputs, pad_mask=tok_s.pad_mask)
        src_act = hm.cache[point]
        m_src.append(readout(_pool(hm.cache[final], tok_s.pad_mask.cpu(), pooling).float().numpy()))

        with HookManager(backbone).capture(final) as hm:
            backbone(**tok_t.inputs, pad_mask=tok_t.pad_mask)
        m_tgt.append(readout(_pool(hm.cache[final], tok_t.pad_mask.cpu(), pooling).float().numpy()))

        if align == "gene_matched":
            sp, tp, pos_mask = gene_matched_positions(tok_s.gene_at_position,
                                                      tok_t.gene_at_position)
            matched.append(float(pos_mask.float().sum(1).mean() / tok_t.pad_mask.shape[1]))
        elif align == "positional":
            n = min(src_act.shape[1], tok_t.pad_mask.shape[1])
            sp = tp = torch.arange(n).expand(len(sl), n)
            pos_mask = None
            matched.append(1.0)
        elif align == "pooled":
            sp = tp = pos_mask = None
            matched.append(1.0)
        else:
            raise ValueError(f"unknown align {align!r}")

        hm = HookManager(backbone).capture(final)
        hm.patch(point, src_act, tgt_positions=tp, src_positions=sp, mask=pos_mask, head=head)
        with hm:
            backbone(**tok_t.inputs, pad_mask=tok_t.pad_mask)
        m_patched.append(readout(_pool(hm.cache[final], tok_t.pad_mask.cpu(), pooling).float().numpy()))

    ms, mt, mp = (np.concatenate(x) for x in (m_src, m_tgt, m_patched))
    gap = float(np.mean(ms) - np.mean(mt))
    npe = float("nan") if abs(gap) < 1e-6 else float((np.mean(mp) - np.mean(mt)) / gap)
    return {
        "point": str(point), "head": head, "align": align,
        "m_source": float(np.mean(ms)), "m_target": float(np.mean(mt)),
        "m_patched": float(np.mean(mp)), "clean_gap": gap, "npe": npe,
        # Fraction of the sequence that could be written at all under this alignment.
        # Raw NPE is capped by it, so it is reported with every measurement.
        "matched_fraction": float(np.mean(matched)),
        "n_pairs": int(len(mt)),
        "per_cell": {"source": ms, "target": mt, "patched": mp},
    }


def npe_bootstrap(result: dict, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """CI over pairs. Pairs are the unit here because source and target are matched."""
    rng = np.random.default_rng(seed)
    ms, mt, mp = (result["per_cell"][k] for k in ("source", "target", "patched"))
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(mt), len(mt))
        gap = ms[i].mean() - mt[i].mean()
        if abs(gap) > 1e-6:
            vals.append((mp[i].mean() - mt[i].mean()) / gap)
    v = np.asarray(vals)
    return (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if v.size else (float("nan"),) * 2


def scan_layers(backbone: Backbone, pairs: PairedRuns, readout: Readout,
                kinds: Sequence[str] = ("resid", "attn_preout", "mlp_out"), **kw) -> list[dict]:
    out = []
    for kind in kinds:
        for layer in range(backbone.n_layers):
            out.append(run_patch(backbone, pairs, Point(kind, layer), readout, **kw))
    return out


def scan_heads(backbone: Backbone, pairs: PairedRuns, readout: Readout,
               layers: Sequence[int] | None = None, **kw) -> list[dict]:
    out = []
    for layer in (layers if layers is not None else range(backbone.n_layers)):
        for head in range(backbone.n_heads):
            out.append(run_patch(backbone, pairs, Point("attn_preout", layer), readout,
                                 head=head, **kw))
    return out


def random_component_control(backbone: Backbone, pairs: PairedRuns, readout: Readout,
                             n_components: int, n_draws: int = 5, seed: int = 0, **kw) -> list[dict]:
    """Size-matched random heads. If these reach the same NPE, the localization claim
    is dead -- this control is not optional."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_draws):
        for layer, head in zip(rng.integers(0, backbone.n_layers, n_components),
                               rng.integers(0, backbone.n_heads, n_components)):
            r = run_patch(backbone, pairs, Point("attn_preout", int(layer)), readout,
                          head=int(head), **kw)
            r["control_draw"] = d
            out.append(r)
    return out
