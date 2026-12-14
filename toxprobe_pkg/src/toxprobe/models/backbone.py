"""Backbone wrappers.

Every backbone exposes the same three things the interpretability code needs:
  1. a tokenizer that returns, alongside the model inputs, `gene_at_position`
     -- which gene each sequence position holds, or -1 for a special token. This is
     what makes gene-matched activation patching possible;
  2. named module handles for the residual stream, the pre-out-projection attention
     activations (concatenated heads) and the MLP output, per layer;
  3. shape metadata (n_layers, n_heads, hidden_dim).

ASSUMPTION, stated loudly: Geneformer uses rank-value encoding, so position i means
"the i-th most expressed gene in THIS cell". Positions are therefore NOT comparable
across cells, and positional patching is unsound on it. scGPT indexes positions by
gene identity, which is why it is the recommended backbone for the patching objective.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.interface import CellBatch

Mode = Literal["output", "input"]


@dataclass(frozen=True)
class Point:
    """An activation site: a component at a layer."""

    kind: str  # "resid" | "attn_preout" | "mlp_out"
    layer: int

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.kind}@{self.layer}"


@dataclass
class TokenizedBatch:
    inputs: dict[str, torch.Tensor]
    gene_at_position: np.ndarray  # (n_cells, seq_len) int, -1 for special tokens
    pad_mask: torch.Tensor        # (n_cells, seq_len) bool, True where real token


class Backbone(nn.Module):
    """Base class. `forward` must return (last_hidden, dict) and must route every layer
    through the modules returned by `resolve`, or hooks will see nothing."""

    n_layers: int
    n_heads: int
    hidden_dim: int

    def tokenize(self, batch: CellBatch, device: str = "cpu") -> TokenizedBatch:
        raise NotImplementedError

    @property
    def mask_token_id(self) -> int:
        return self.cls_id  # the toy vocab has no separate mask row

    def masked_gene_head(self):
        """A toy stand-in so the native-readout code path is exercised by tests without
        a network. It is NOT pretrained, so a toy native score carries no biological
        meaning -- it only proves the plumbing, masking and control subtraction work."""
        if getattr(self, "_toy_head", None) is None:
            self._toy_head = nn.Linear(self.hidden_dim, self.gene_emb.num_embeddings)
        return self._toy_head

    def mask_and_predict(self, tok, is_masked: torch.Tensor) -> torch.Tensor:
        ids = tok.inputs["gene_ids"].masked_fill(is_masked, self.mask_token_id)
        vals = tok.inputs["values"].masked_fill(is_masked, 0.0)
        with torch.no_grad():
            h = self(gene_ids=ids, values=vals, pad_mask=tok.pad_mask)
            return torch.log_softmax(self.masked_gene_head()(h).float(), dim=-1)

    def token_ids_for(self, gene_indices) -> list[int]:
        return [int(i) for i in gene_indices if 0 <= int(i) < self.cls_id]

    def resolve(self, point: Point) -> tuple[nn.Module, Mode]:
        raise NotImplementedError

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.n_heads


# ---------------------------------------------------------------------------
# Toy backbone: runs on CPU in seconds. Used by the tests and by every smoke run,
# so the pipeline is exercised without a checkpoint download.
# ---------------------------------------------------------------------------


class _ToyAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads, self.d = n_heads, d
        self.qkv = nn.Linear(d, 3 * d)
        # The input to out_proj is the CONCATENATION of head outputs, which is exactly
        # where BERT-family models put it too (attention.output.dense). Hooking the
        # INPUT of this module gives per-head activations with no model surgery.
        self.out_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, S, D = x.shape
        H = self.n_heads
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = lambda t: t.view(B, S, H, D // H).transpose(1, 2)
        att = (shape(q) @ shape(k).transpose(-1, -2)) / math.sqrt(D // H)
        if pad_mask is not None:
            att = att.masked_fill(~pad_mask[:, None, None, :], float("-inf"))
        z = (att.softmax(-1) @ shape(v)).transpose(1, 2).reshape(B, S, D)
        return self.out_proj(z)


class _ToyLayer(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.attn = _ToyAttention(d, n_heads)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff_in = nn.Linear(d, 4 * d)
        self.ff_out = nn.Linear(4 * d, d)  # hook target for "mlp_out"

    def forward(self, x, pad_mask=None):
        x = x + self.attn(self.ln1(x), pad_mask)
        x = x + self.ff_out(F.gelu(self.ff_in(self.ln2(x))))
        return x


class _Resid(nn.Module):
    """Identity module placed after each layer purely as a hook site, so the residual
    stream has a stable address (`resid@L`) in every backbone."""

    def forward(self, x):
        return x


class ToyBackbone(Backbone):
    def __init__(self, n_genes: int, hidden_dim: int = 64, n_layers: int = 4,
                 n_heads: int = 4, seq_len: int = 64, random_init: bool = False, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.n_layers, self.n_heads, self.hidden_dim = n_layers, n_heads, hidden_dim
        self.seq_len = seq_len
        self.gene_emb = nn.Embedding(n_genes + 1, hidden_dim)   # last row = [CLS]
        self.value_proj = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList([_ToyLayer(hidden_dim, n_heads) for _ in range(n_layers)])
        self.resid_sites = nn.ModuleList([_Resid() for _ in range(n_layers)])
        self.cls_id = n_genes
        self.random_init = random_init

    def tokenize(self, batch: CellBatch, device: str = "cpu") -> TokenizedBatch:
        """scGPT-style: take the top-`seq_len` expressed genes per cell but keep the
        gene id at each position, so positions are alignable by gene."""
        k = min(self.seq_len - 1, batch.expr.shape[1])
        order = np.argsort(-batch.expr, axis=1)[:, :k]
        vals = np.take_along_axis(batch.expr, order, axis=1)
        gap = np.concatenate([np.full((len(batch), 1), -1, dtype=int), order], axis=1)
        ids = np.concatenate([np.full((len(batch), 1), self.cls_id, dtype=int), order], axis=1)
        values = np.concatenate([np.zeros((len(batch), 1), dtype=np.float32), vals], axis=1)
        return TokenizedBatch(
            inputs={
                "gene_ids": torch.as_tensor(ids, device=device),
                "values": torch.as_tensor(values, device=device),
            },
            gene_at_position=gap,
            pad_mask=torch.ones(ids.shape, dtype=torch.bool, device=device),
        )

    def forward(self, gene_ids: torch.Tensor, values: torch.Tensor,
                pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.gene_emb(gene_ids) + self.value_proj(values.unsqueeze(-1))
        for layer, site in zip(self.layers, self.resid_sites):
            h = site(layer(h, pad_mask))
        return h

    def resolve(self, point: Point) -> tuple[nn.Module, Mode]:
        if point.kind == "resid":
            return self.resid_sites[point.layer], "output"
        if point.kind == "attn_preout":
            return self.layers[point.layer].attn.out_proj, "input"
        if point.kind == "mlp_out":
            return self.layers[point.layer].ff_out, "output"
        raise KeyError(point.kind)


# ---------------------------------------------------------------------------
# Real backbones
# ---------------------------------------------------------------------------


class GeneformerBackbone(Backbone):
    """HuggingFace BERT-family wrapper.

    UNVERIFIED and must be confirmed before use:
      * the checkpoint id and whether V2-316M is public under that id;
      * the token vocabulary (Ensembl ids, not HGNC symbols) and the exact median-
        expression normalization file Geneformer expects. Rank-value encoding is only
        correct relative to THAT normalization -- ranking raw CP10K values is a
        different (and wrong) encoding;
      * whether 316M inference fits a T4 at the sequence length you need. Fine-tuning
        it will not; use a linear head on frozen features or LoRA.
    """

    def __init__(self, checkpoint: str, random_init: bool = False, fp16: bool = True,
                 seq_len: int = 2048, gene_median_path: str | None = None):
        super().__init__()
        from transformers import AutoConfig, AutoModel  # imported lazily

        cfg = AutoConfig.from_pretrained(checkpoint)
        self.model = AutoModel.from_config(cfg) if random_init else AutoModel.from_pretrained(checkpoint)
        self.checkpoint, self.random_init, self._mlm = checkpoint, random_init, None
        if fp16:
            self.model = self.model.half()
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.hidden_dim = cfg.hidden_size
        self.seq_len = seq_len
        self.gene_median_path = gene_median_path
        self.resid_sites = nn.ModuleList([_Resid() for _ in range(self.n_layers)])
        self._wrap_layers()

    def masked_gene_head(self):
        """The checkpoint's OWN masked-gene-prediction head, loaded lazily.

        This exists so that "the model's output" can mean something the model shipped
        with rather than something we fitted. Geneformer has no toxicity head, so the
        probe-versus-output comparison would otherwise be a comparison between two
        linear readouts we trained ourselves -- and a reviewer is right to say that is a
        gap between two of our own constructs, not a property of the model.

        Masked gene prediction IS the pretraining objective, so the rank this head
        assigns a gene is the model's own statement about that cell. If the internal
        state separates coupled stress while this head does not rank the stress genes
        up, the dissociation is between the model and itself.

        Raises rather than falling back to the bare encoder: a silent fallback would
        turn the native readout back into a fitted one while still being reported as
        native, which is the exact failure this function exists to prevent.
        """
        if getattr(self, "_mlm", None) is not None:
            return self._mlm
        if self.random_init:
            raise ValueError(
                "a random-init backbone has no meaningful pretraining head; the native "
                "readout is only defined for the trained checkpoint")
        from transformers import AutoModelForMaskedLM
        try:
            self._mlm = AutoModelForMaskedLM.from_pretrained(self.checkpoint)
        except Exception as e:  # noqa: BLE001 - the reason matters more than the type
            raise RuntimeError(
                f"{self.checkpoint} would not load with a masked-LM head ({e}). The "
                "native-output readout needs the checkpoint's own pretraining head. Do "
                "NOT substitute the fitted linear readout and report it as native -- "
                "report that the native readout is unavailable for this checkpoint.") from e
        self._mlm.eval()
        return self._mlm

    @property
    def mask_token_id(self) -> int:
        tok_id = getattr(self, "_mask_token_id", None)
        if tok_id is not None:
            return tok_id
        import pickle
        # Geneformer ships a token dictionary rather than a HF tokenizer, and the mask
        # token must come from THAT file: guessing an id feeds the head a token it never
        # saw during pretraining, which makes every native score meaningless while still
        # producing numbers.
        with open(self.token_dictionary_path, "rb") as fh:
            d = pickle.load(fh)
        for k in ("<mask>", "<pad>"):
            if k == "<mask>" and k in d:
                self._mask_token_id = int(d[k])
                return self._mask_token_id
        raise ValueError(
            f"no '<mask>' entry in {self.token_dictionary_path}; the pretraining head "
            "cannot be queried as it was trained, so the native readout is unavailable")

    def mask_and_predict(self, tok, is_masked: torch.Tensor) -> torch.Tensor:
        """Log-probabilities over the gene vocabulary at every position, with the
        positions in `is_masked` replaced by the mask token first."""
        ids = tok.inputs["input_ids"].masked_fill(is_masked, self.mask_token_id)
        head = self.masked_gene_head()
        with torch.no_grad():
            out = head(input_ids=ids, attention_mask=tok.pad_mask.long())
        return torch.log_softmax(out.logits.float(), dim=-1)

    def token_ids_for(self, gene_indices) -> list[int]:
        return [int(self.vocab.ids[i]) for i in gene_indices
                if 0 <= int(i) < len(self.vocab.ids)]

    def _wrap_layers(self) -> None:
        """Put a _Resid site after every encoder layer so `resid@L` exists here too."""
        enc = self.model.encoder
        for i, layer in enumerate(enc.layer):
            site = self.resid_sites[i]
            orig = layer.forward

            def fwd(*a, _orig=orig, _site=site, **kw):
                out = _orig(*a, **kw)
                if isinstance(out, tuple):
                    return (_site(out[0]),) + out[1:]
                return _site(out)

            layer.forward = fwd  # type: ignore[method-assign]

    def tokenize(self, batch: CellBatch, device: str = "cpu") -> TokenizedBatch:
        raise NotImplementedError(
            "Geneformer rank-value encoding needs its gene-median normalization file and "
            "its Ensembl token vocabulary. Wire it only after both are confirmed; see the "
            "class docstring. Positions are rank-ordered, so use align='gene_matched' for "
            "any patching."
        )

    def resolve(self, point: Point) -> tuple[nn.Module, Mode]:
        layer = self.model.encoder.layer[point.layer]
        if point.kind == "resid":
            return self.resid_sites[point.layer], "output"
        if point.kind == "attn_preout":
            return layer.attention.output.dense, "input"
        if point.kind == "mlp_out":
            return layer.output.dense, "output"
        raise KeyError(point.kind)


class ScGPTBackbone(Backbone):
    """scGPT wrapper -- recommended for the patching objective because a position is a
    gene, so counterfactual runs align natively.

    NOT WIRED: scGPT ships as a research package rather than a HF model class, so the
    module paths for its transformer blocks have to be read off the actual checkpoint.
    Fill `resolve` once the checkpoint is in hand; everything downstream is unchanged.
    """

    def __init__(self, *_, **__):
        raise NotImplementedError(self.__doc__)


def build_backbone(cfg, n_genes: int) -> Backbone:
    m = cfg.model
    if m.backbone == "toy":
        return ToyBackbone(n_genes=n_genes, random_init=m.random_init, seed=cfg.seed)
    if m.backbone == "geneformer":
        if not m.checkpoint:
            raise ValueError("model.checkpoint is required for the geneformer backbone")
        return GeneformerBackbone(m.checkpoint, random_init=m.random_init, fp16=m.fp16)
    if m.backbone == "scgpt":
        return ScGPTBackbone()
    raise ValueError(f"unknown backbone {m.backbone!r}")
