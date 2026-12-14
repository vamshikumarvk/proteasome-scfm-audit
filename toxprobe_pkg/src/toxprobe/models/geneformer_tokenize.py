"""Geneformer rank-value encoding, done the way Geneformer does it.

Why this file exists rather than a one-line `argsort(expr)`: Geneformer's encoding is a
rank over *median-normalized* expression, not over expression. The normalization is

    x_ij = (count_ij / total_count_i) / gene_median_j

where gene_median_j is gene j's non-zero median of (count/total) across the pretraining
corpus, shipped with the checkpoint as a pickle keyed by Ensembl id. Ranking raw or
CP10K values instead gives a DIFFERENT ordering -- it ranks genes by absolute abundance,
so ribosomal and mitochondrial genes dominate every cell and the ranking carries almost
no cell-specific information. A probe trained on activations from the wrong encoding is
not a probe on Geneformer; it is a probe on a model being fed out-of-distribution input.
So this is not a detail to approximate.

Inputs needed from the checkpoint repo (both ship with Geneformer, Apache-2.0):
  * token_dictionary_gc95M.pkl   -- {ensembl_id: token_id}, plus <pad>/<mask>/<cls>/<eos>
  * gene_median_dictionary_gc95M.pkl -- {ensembl_id: float}

V2 checkpoints wrap the sequence in <cls> ... <eos>; V1 does not. `special_tokens` is
read from the token dictionary rather than assumed, and `has_cls` follows from it.

Everything here operates on RAW COUNTS, which is why the Tahoe adapter keeps them in
`meta["raw_counts"]` instead of only handing on log1p-CP10K.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np


@dataclass
class GeneformerVocab:
    token_of: dict[str, int]          # ensembl id -> token id
    median_of: dict[str, float]       # ensembl id -> non-zero median
    pad_token: int
    cls_token: int | None
    eos_token: int | None

    @property
    def has_cls(self) -> bool:
        return self.cls_token is not None

    @classmethod
    def load(cls, token_dict_path: str, gene_median_path: str) -> "GeneformerVocab":
        with open(token_dict_path, "rb") as fh:
            tok = pickle.load(fh)
        with open(gene_median_path, "rb") as fh:
            med = pickle.load(fh)
        specials = {k: v for k, v in tok.items() if str(k).startswith("<")}
        missing_pad = "<pad>" not in specials
        if missing_pad:
            raise ValueError(
                f"token dictionary has no <pad>; special tokens present: {sorted(specials)}")
        return cls(
            token_of={k: int(v) for k, v in tok.items() if not str(k).startswith("<")},
            median_of={k: float(v) for k, v in med.items()},
            pad_token=int(specials["<pad>"]),
            cls_token=int(specials["<cls>"]) if "<cls>" in specials else None,
            eos_token=int(specials["<eos>"]) if "<eos>" in specials else None,
        )

    def coverage(self, ensembl_ids) -> dict:
        """How much of the dataset's gene axis the model can actually see.

        Report this. A dataset whose symbols failed to map to Ensembl ids will show up
        here as near-zero coverage rather than as a mysteriously weak probe.
        """
        ids = [i for i in ensembl_ids if i]
        inv = [i for i in ids if i in self.token_of and i in self.median_of]
        return {
            "n_dataset_genes": len(list(ensembl_ids)),
            "n_with_ensembl_id": len(ids),
            "n_in_model_vocab": len(inv),
            "frac_in_model_vocab": (len(inv) / len(ids)) if ids else 0.0,
        }


@dataclass
class RankEncoding:
    input_ids: np.ndarray        # (n_cells, seq_len) int64, padded
    attention_mask: np.ndarray   # (n_cells, seq_len) int64
    gene_at_position: np.ndarray # (n_cells, seq_len) int64 column index into the data's
                                 # gene axis, -1 for special and pad tokens
    n_tokens: np.ndarray         # (n_cells,) real token count before padding


def rank_encode(raw_counts: np.ndarray, ensembl_ids, vocab: GeneformerVocab,
                seq_len: int = 2048) -> RankEncoding:
    """Encode each cell as Geneformer's rank-ordered token sequence.

    `raw_counts` is (n_cells, n_genes) RAW counts; `ensembl_ids` is the gene axis as
    Ensembl ids, aligned to its columns. Genes absent from the model vocabulary or from
    the median dictionary are dropped, which is correct -- Geneformer cannot represent
    them -- and the loss is reported by `vocab.coverage`.

    `gene_at_position` is what makes gene-matched patching possible: it says which
    DATA column sits at each sequence position, so two cells' positions can be aligned
    by gene identity even though position means rank.
    """
    ids = list(ensembl_ids)
    usable = [(j, g) for j, g in enumerate(ids)
              if g and g in vocab.token_of and g in vocab.median_of]
    if not usable:
        raise ValueError(
            "no gene on the data's axis is in Geneformer's vocabulary. The usual cause "
            "is that the gene axis is HGNC symbols and the vocabulary is Ensembl ids: "
            "map symbols to Ensembl ids first, and check with vocab.coverage().")
    cols = np.array([j for j, _ in usable])
    tokens = np.array([vocab.token_of[g] for _, g in usable], dtype=np.int64)
    medians = np.array([vocab.median_of[g] for _, g in usable], dtype=np.float64)
    medians[medians <= 0] = np.nan  # a zero median would make the ratio infinite

    X = np.asarray(raw_counts, dtype=np.float64)[:, cols]
    total = X.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    norm = (X / total) / medians[None, :]
    norm[~np.isfinite(norm)] = 0.0

    n_special = int(vocab.has_cls) + int(vocab.eos_token is not None)
    budget = seq_len - n_special
    n_cells = X.shape[0]
    out_ids = np.full((n_cells, seq_len), vocab.pad_token, dtype=np.int64)
    out_gap = np.full((n_cells, seq_len), -1, dtype=np.int64)
    out_mask = np.zeros((n_cells, seq_len), dtype=np.int64)
    n_tok = np.zeros(n_cells, dtype=np.int64)

    for i in range(n_cells):
        nz = np.flatnonzero(norm[i] > 0)
        if nz.size == 0:
            # An all-zero cell is a QC failure upstream, not something to encode.
            n_tok[i] = 0
            continue
        # Descending rank. Ties broken by vocabulary order so the encoding is
        # deterministic across runs and machines -- argsort kind matters here.
        order = nz[np.argsort(-norm[i][nz], kind="stable")][:budget]
        seq = tokens[order]
        gap = cols[order]
        p = 0
        if vocab.has_cls:
            out_ids[i, 0] = vocab.cls_token
            p = 1
        out_ids[i, p:p + seq.size] = seq
        out_gap[i, p:p + seq.size] = gap
        p += seq.size
        if vocab.eos_token is not None:
            out_ids[i, p] = vocab.eos_token
            p += 1
        out_mask[i, :p] = 1
        n_tok[i] = p
    return RankEncoding(input_ids=out_ids, attention_mask=out_mask,
                        gene_at_position=out_gap, n_tokens=n_tok)


def symbols_to_ensembl(symbols, mapping: dict[str, str]) -> list[str | None]:
    """Map HGNC symbols onto Ensembl ids with an explicit mapping, no guessing.

    Tahoe's gene_metadata carries both, so the mapping comes from there. Kept separate
    so it is obvious when a run had to fall back to symbol matching, which it should
    not: an unmapped gene is invisible to the model, and silently losing 40% of the
    gene axis looks exactly like a weak result.
    """
    return [mapping.get(str(s)) for s in symbols]
