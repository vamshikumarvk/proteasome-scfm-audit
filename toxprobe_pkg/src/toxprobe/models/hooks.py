"""Forward hooks: capture, patch and steer. One mechanism for all three, so a patch and
a steer cannot disagree about where a component lives.

A hook site is a (module, mode) pair from `Backbone.resolve`. mode="output" edits what
the module returns; mode="input" edits what it receives, which is how per-head
attention activations are reached (the input of the out-projection is the concatenation
of the heads).
"""
from __future__ import annotations

from contextlib import ExitStack
from typing import Callable

import numpy as np
import torch

from .backbone import Backbone, Point

Edit = Callable[[torch.Tensor], torch.Tensor]


class HookManager:
    """Use as a context manager. Nothing is registered outside the `with` block, so a
    crashed experiment cannot leave a model silently patched -- the bug that makes
    patching results irreproducible."""

    def __init__(self, backbone: Backbone, store_on_cpu: bool = True):
        self.backbone = backbone
        self.store_on_cpu = store_on_cpu
        self.cache: dict[Point, torch.Tensor] = {}
        self._capture: list[Point] = []
        self._edits: dict[Point, list[Edit]] = {}
        self._stack: ExitStack | None = None

    # -- registration ------------------------------------------------------
    def capture(self, *points: Point) -> "HookManager":
        self._capture.extend(points)
        return self

    def edit(self, point: Point, fn: Edit) -> "HookManager":
        self._edits.setdefault(point, []).append(fn)
        return self

    def patch(self, point: Point, source: torch.Tensor,
              tgt_positions: torch.Tensor | None = None,
              src_positions: torch.Tensor | None = None,
              mask: torch.Tensor | None = None,
              head: int | None = None) -> "HookManager":
        """Replace activations at `point` in the running (target) pass with values from
        a cached source pass.

        tgt_positions / src_positions: (B, P) long tensors -- read the source at
            `src_positions`, write the target at `tgt_positions`. They differ whenever
            positions are not comparable across runs, which is the normal case for a
            rank-value-encoded model; build them with `gene_matched_positions`.
        mask: (B, P) bool, False where a row has no match at that slot (rows differ in
            how many genes they share, so the index tensors are padded).
        head: restrict the write to one attention head (attn_preout only).
        """
        hd = self.backbone.head_dim
        if tgt_positions is None and src_positions is not None:
            tgt_positions = src_positions
        if src_positions is None and tgt_positions is not None:
            src_positions = tgt_positions

        def fn(t: torch.Tensor) -> torch.Tensor:
            out = t.clone()
            src = source.to(t.device, t.dtype)
            sl = slice(None) if head is None else slice(head * hd, (head + 1) * hd)
            if tgt_positions is None:
                out[..., sl] = src[..., sl]
                return out
            tp = tgt_positions.to(t.device)
            sp = src_positions.to(t.device)
            if mask is None:
                rows = torch.arange(out.shape[0], device=t.device)[:, None].expand_as(tp).reshape(-1)
                tpos, spos = tp.reshape(-1), sp.reshape(-1)
            else:
                rows, cols = mask.to(t.device).nonzero(as_tuple=True)
                tpos, spos = tp[rows, cols], sp[rows, cols]
            out[rows, tpos, sl] = src[rows, spos, sl]
            return out

        return self.edit(point, fn)

    def steer(self, point: Point, direction: torch.Tensor, alpha: float,
              positions: torch.Tensor | None = None) -> "HookManager":
        """Add alpha * unit(direction) to the activation. Returns the norm ratio through
        `self.last_norm_ratio` so the size of the intervention is always reported."""
        v = direction / (direction.norm() + 1e-8)

        def fn(t: torch.Tensor) -> torch.Tensor:
            vv = (alpha * v).to(t.device, t.dtype)
            self.last_norm_ratio = float((vv.norm() / (t.norm(dim=-1).mean() + 1e-8)).detach())
            if positions is None:
                return t + vv
            out = t.clone()
            pos = positions.to(t.device)
            b = torch.arange(out.shape[0], device=t.device)[:, None].expand_as(pos)
            out[b, pos] = out[b, pos] + vv
            return out

        return self.edit(point, fn)

    # -- plumbing ----------------------------------------------------------
    def _make_output_hook(self, point: Point):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            for fn in self._edits.get(point, []):
                t = fn(t)
            if point in self._capture:
                self.cache[point] = t.detach().cpu() if self.store_on_cpu else t.detach()
            return (t,) + out[1:] if isinstance(out, tuple) else t

        return hook

    def _make_input_hook(self, point: Point):
        def hook(_mod, args):
            t = args[0]
            for fn in self._edits.get(point, []):
                t = fn(t)
            if point in self._capture:
                self.cache[point] = t.detach().cpu() if self.store_on_cpu else t.detach()
            return (t,) + tuple(args[1:])

        return hook

    def __enter__(self) -> "HookManager":
        self._stack = ExitStack()
        for point in set(self._capture) | set(self._edits):
            module, mode = self.backbone.resolve(point)
            if mode == "output":
                h = module.register_forward_hook(self._make_output_hook(point))
            else:
                h = module.register_forward_pre_hook(self._make_input_hook(point))
            self._stack.callback(h.remove)
        return self

    def __exit__(self, *exc) -> None:
        assert self._stack is not None
        self._stack.close()
        self._stack = None


def all_points(backbone: Backbone, kind: str = "resid") -> list[Point]:
    return [Point(kind, i) for i in range(backbone.n_layers)]


def split_heads(t: torch.Tensor, n_heads: int) -> torch.Tensor:
    """(B, S, D) concatenated heads -> (B, S, H, D/H)."""
    B, S, D = t.shape
    return t.view(B, S, n_heads, D // n_heads)


def gene_matched_positions(src_gap: np.ndarray, tgt_gap: np.ndarray,
                           max_genes: int | None = None
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions holding the same gene in a source run and a target run.

    This is what makes patching sound on a rank-value-encoded model: position i is a
    different gene in a different cell, so positions are matched by gene identity.
    Returns (src_pos, tgt_pos, mask), each (B, P) with P = the LARGEST overlap in the
    batch; rows with fewer matches are padded and masked off.

    An earlier version truncated every row to the batch's SMALLEST overlap, which made
    the measured effect shrink as batch size grew -- a silent, batch-size-dependent bug
    in the headline metric. Rows are padded now; never reintroduce the truncation.

    Caveat for the write-up: only genes tokenized in BOTH runs can be patched, so the
    components you localize are those acting on the shared vocabulary, and the
    achievable patching effect is bounded by how much of the sequence is shared. Report
    `matched_fraction` alongside any NPE.
    """
    if src_gap.shape[0] != tgt_gap.shape[0]:
        raise ValueError("source and target batches must be paired row-for-row")
    pairs = []
    for s_row, t_row in zip(src_gap, tgt_gap):
        s_map = {g: i for i, g in enumerate(s_row) if g >= 0}
        matched = [(s_map[g], j) for j, g in enumerate(t_row) if g >= 0 and g in s_map]
        if max_genes:
            matched = matched[:max_genes]
        pairs.append(matched)
    p = max((len(x) for x in pairs), default=0)
    if p == 0:
        raise ValueError("no shared genes between paired runs; patching is not defined here")
    B = len(pairs)
    src = torch.zeros((B, p), dtype=torch.long)
    tgt = torch.zeros((B, p), dtype=torch.long)
    mask = torch.zeros((B, p), dtype=torch.bool)
    for r, row in enumerate(pairs):
        for c, (i, j) in enumerate(row):
            src[r, c], tgt[r, c], mask[r, c] = i, j, True
    return src, tgt, mask
