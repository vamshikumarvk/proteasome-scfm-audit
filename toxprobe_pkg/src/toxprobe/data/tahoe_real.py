"""Tahoe-100M adapter that reads the real parquet layout.

This replaces the wide-dense-table assumption in `real_adapters.Tahoe100MAdapter`, which
would have been wrong in three ways on the real files: `expression_data` is stored
SPARSE (one row per cell, carrying a list of gene indices and a list of counts), it is
far too large to `read_parquet` whole, and the gene axis lives in a separate
`gene_metadata` table rather than in the column names.

WHAT IS VERIFIED (HF datasets server, 2026-12-08, see
/mnt/project-files/verification/data-interface-btz-vs-ixz.md):
  * `obs_metadata` is 100,648,790 rows, one per cell, and is the join table.
  * Its columns are: plate, BARCODE_SUB_LIB_ID, sample, gene_count, tscp_count,
    mread_count, drugname_drugconc, drug, cell_line, sublibrary, BARCODE, pcnt_mito,
    S_score, G2M_score, phase, pass_filter, cell_name, __index_level_0__.
  * There is NO `well` column. See `WELL_IS_SAMPLE` below -- this has consequences for
    the splitting rule that the design doc assumes.
  * The six drug samples and their plates/doses are in `real_adapters.TAHOE_SAMPLES`.

WHAT IS NOT VERIFIED, and is therefore DETECTED AT RUNTIME rather than assumed:
  * the column names inside `expression_data` (the sparse pair, and the join key);
  * whether the sparse rows carry a leading sentinel element;
  * the column names inside `gene_metadata` (symbol, Ensembl id, vocab index);
  * the exact spelling of every drug in the `drug` column.
`describe_schema` prints what is actually there and `resolve_drug_names` resolves
spellings, so first contact with the data checks these rather than trusting this file.
Every detection failure raises with the observed schema in the message; nothing here
falls back to a guess.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from .interface import CellBatch, PerturbationDataset
from .real_adapters import TAHOE_SAMPLES, NotYetWiredError

# ---------------------------------------------------------------------------
# The well problem, stated once, here, because it changes what a split can mean.
# ---------------------------------------------------------------------------
WELL_IS_SAMPLE = """\
Tahoe has no `well` column, and for these six samples the well is the sample: one
drug at one dose on one plate, with ~50 cell lines POOLED inside that single well.

Two consequences the design doc's "splits hold out whole wells" rule does not survive
unchanged:

  1. Holding out a well holds out a whole (drug, dose) arm, because there is no second
     independent well of the same drug-dose on the same plate. A well-held-out split is
     therefore automatically a dose-held-out and plate-held-out split. `well_inflation`
     measures drug-dose-arm inflation, not replicate-well inflation, and should be
     reported under that name.
  2. Cell line is nested INSIDE the well, not crossed with it, so cross-cell-line
     transfer is orthogonal to the well split and both can be done at once. This is the
     one piece of luck in the layout: the cross-cell axis costs no wells.

The ixazomib-citrate arm on plates 10-12 (smp_2438/2534/2630) is the only true
plate-disjoint replication of the dose axis available, which is why it is in the Tahoe
config as a batch control rather than as an optional extra."""

# Canonical stressors the probe label needs, with the spellings a free-text `drug`
# column plausibly uses. PRESENCE IN TAHOE IS UNVERIFIED -- `resolve_drug_names` is
# what checks it, and `require` makes absence fatal rather than silent.
#
# This matters more than it looks: the design holds bortezomib and ixazomib out of
# probe training, so the coupled-stress positives must come from a DIFFERENT proteasome
# inhibitor. Single-axis stressors cannot produce a coupled label by construction. If
# neither MG-132 nor epoxomicin is in Tahoe, experiment one is untrainable as designed.
DRUG_ALIASES: dict[str, list[str]] = {
    "MG-132": ["mg-132", "mg132", "z-leu-leu-leu-al", "carbobenzoxy-leu-leu-leucinal"],
    "epoxomicin": ["epoxomicin", "epoxomycin"],
    "lactacystin": ["lactacystin", "clasto-lactacystin", "omuralide"],
    "oprozomib": ["oprozomib", "onx-0912", "onx 0912"],
    "delanzomib": ["delanzomib", "cep-18770"],
    "tunicamycin": ["tunicamycin"],
    "thapsigargin": ["thapsigargin"],
    "rotenone": ["rotenone"],
    "antimycin-a": ["antimycin a", "antimycin-a", "antimycin"],
    "menadione": ["menadione", "vitamin k3", "vitamin k-3"],
    "bortezomib": ["bortezomib", "ps-341", "velcade"],
    "ixazomib": ["ixazomib", "mln9708", "mln-9708", "ninlaro"],
    "ixazomib-citrate": ["ixazomib citrate", "ixazomib-citrate", "mln9708 citrate"],
    "DMSO": ["dmso", "dmso_tf", "vehicle", "control", "untreated"],
}

# Any of these alone is enough to train coupled positives; all are proteasome
# inhibitors outside the evaluated pair.
COUPLED_POSITIVE_DRUGS = ("MG-132", "epoxomicin", "lactacystin", "oprozomib", "delanzomib")

_SPARSE_GENE_COLS = ("genes", "gene_idx", "gene_indices", "gene_index", "indices", "idx")
_SPARSE_VALUE_COLS = ("expressions", "expression", "counts", "values", "data")
_JOIN_KEYS = ("BARCODE_SUB_LIB_ID", "barcode_sub_lib_id", "cell_id", "__index_level_0__")
_GENE_SYMBOL_COLS = ("gene_symbol", "gene_name", "symbol", "hgnc_symbol", "feature_name")
_GENE_ENSEMBL_COLS = ("ensembl_id", "gene_id", "ensembl", "gene_ensembl_id", "feature_id")
_GENE_INDEX_COLS = ("token_id", "gene_vocab_idx", "vocab_idx", "gene_idx", "index", "idx")


def _pick(present: list[str], candidates, what: str, where: str) -> str:
    lower = {c.lower(): c for c in present}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    raise NotYetWiredError(
        f"could not find the {what} column in {where}. Tried {list(candidates)}; "
        f"the table actually has {present}. Add the real name to the candidate list in "
        f"tahoe_real.py rather than guessing downstream.")


# ---------------------------------------------------------------------------
# Schema discovery and drug-name resolution: run these BEFORE a long extraction.
# ---------------------------------------------------------------------------


def describe_schema(expression_path: str, obs_path: str,
                    gene_meta_path: str | None = None) -> dict:
    """Print and return what the files actually contain. Run this first, always.

    Costs one metadata read per file and no row scans, so it is cheap even on the full
    100M-row table.
    """
    import os

    import pyarrow.dataset as pads
    import pyarrow.parquet as pq

    def _probe(path):
        """Describe a single parquet file OR a directory of them.

        `TahoeSparseAdapter.load` already opens expression_path with pyarrow.dataset,
        which reads a directory as one table. Fetching a dataset in stages leaves it as
        exactly that -- a directory -- and concatenating it into one file just to be
        describable costs a full rewrite of every byte. So accept both here rather than
        raise IsADirectoryError on an input the loader itself is happy with.

        Still metadata-only: a directory costs one footer read per file and no row scan.
        """
        if os.path.isdir(path):
            d = pads.dataset(path, format="parquet")
            info = {"n_rows": d.count_rows(),
                    "n_files": len(d.files),
                    "columns": [(f.name, str(f.type)) for f in d.schema]}
            return info, d
        pf = pq.ParquetFile(path)
        info = {"n_rows": pf.metadata.num_rows,
                "n_row_groups": pf.metadata.num_row_groups,
                "columns": [(f.name, str(f.type)) for f in pf.schema_arrow]}
        return info, pf

    out: dict = {}
    expr_handle = None
    for name, path in (("expression_data", expression_path), ("obs_metadata", obs_path),
                       ("gene_metadata", gene_meta_path)):
        if not path:
            continue
        out[name], handle = _probe(path)
        if name == "expression_data":
            expr_handle = handle
    # One row of expression_data, so the sparse layout and any sentinel are visible.
    batches = expr_handle.to_batches(batch_size=1) if isinstance(expr_handle, pads.Dataset) \
        else expr_handle.iter_batches(batch_size=1)
    head = next(iter(batches)).to_pylist()
    if head:
        row = head[0]
        out["expression_data"]["first_row_preview"] = {
            k: (f"list[{len(v)}] head={v[:8]}" if isinstance(v, list) else v)
            for k, v in row.items()}
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def resolve_drug_names(obs_path: str, wanted: list[str], samples=None,
                       aliases: dict | None = None) -> dict:
    """Map each canonical drug name onto the spelling(s) actually in Tahoe's `drug`.

    Returns {"resolved": {canonical: [real spellings]}, "missing": [canonical, ...],
             "all_drugs_seen": n}. A canonical name with an empty list is MISSING, and
    the caller decides whether that is fatal -- `require_coupled_positive` does for the
    one case where it has to be.
    """
    import pyarrow.parquet as pq

    aliases = aliases or DRUG_ALIASES
    seen: set[str] = set()
    pf = pq.ParquetFile(obs_path)
    cols = [f.name for f in pf.schema_arrow]
    drug_col = _pick(cols, ("drug", "drugname_drugconc"), "drug", "obs_metadata")
    read = [drug_col] + (["sample"] if samples and "sample" in cols else [])
    for b in pf.iter_batches(batch_size=200_000, columns=read):
        d = b.to_pydict()
        vals = d[drug_col]
        if samples and "sample" in d:
            vals = [v for v, s in zip(vals, d["sample"]) if s in set(samples)]
        seen.update(str(v) for v in vals if v is not None)
    by_norm: dict[str, list[str]] = {}
    for s in seen:
        by_norm.setdefault(_norm(s), []).append(s)
    resolved: dict[str, list[str]] = {}
    for canon in wanted:
        hits: list[str] = []
        for alias in aliases.get(canon, [canon]):
            hits.extend(by_norm.get(_norm(alias), []))
            # substring fallback: Tahoe sometimes carries "drug (conc)" style strings
            na = _norm(alias)
            hits.extend(s for k, v in by_norm.items() if na and na in k and k != na
                        for s in v)
        resolved[canon] = sorted(set(hits))
    return {"resolved": resolved,
            "missing": [k for k, v in resolved.items() if not v],
            "all_drugs_seen": len(seen),
            "sample_of_drugs_seen": sorted(seen)[:50]}


def require_coupled_positive(resolution: dict) -> str:
    """Fail loudly if no proteasome inhibitor outside the evaluated pair is available.

    This is the single assumption experiment one cannot proceed without: the probe's
    positives must be coupled stress induced by a proteasome inhibitor that is NOT
    bortezomib or ixazomib, because both of those are held out for the evaluation. A
    single-axis stressor can never satisfy an all-three-axes-elevated label.
    """
    have = [d for d in COUPLED_POSITIVE_DRUGS if resolution["resolved"].get(d)]
    if not have:
        raise NotYetWiredError(
            "No proteasome inhibitor outside the evaluated pair was found in this data: "
            f"looked for {list(COUPLED_POSITIVE_DRUGS)} and found none among "
            f"{resolution['all_drugs_seen']} drug spellings. Experiment one is "
            "UNTRAINABLE as designed, because the coupled-stress positives would have "
            "to come from bortezomib or ixazomib, which are the thing being evaluated. "
            "Do not substitute a single-axis stressor: it cannot produce an "
            "all-three-axes label. Escalate this rather than working around it.")
    return have[0]


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


@dataclass
class TahoeSelection:
    """Which cells to pull. Keep this small: a forward pass per cell is the budget."""

    samples: list[str] = field(default_factory=lambda: list(TAHOE_SAMPLES))
    drugs: list[str] | None = None          # real spellings, from resolve_drug_names
    cell_names: list[str] | None = None
    max_cells_per_group: int | None = None  # per (sample, cell_name), after QC
    # Keep a second, un-normalized copy of the dense matrix for Geneformer's rank-value
    # encoding. Its only reader is models/geneformer_tokenize.rank_encode, so a caller
    # that runs no backbone can set this False and halve the resident matrix. Default
    # True, so existing callers are unchanged.
    keep_raw_counts: bool = True
    # Back the dense matrix with a file instead of RAM. Tahoe rows are 97.7% zeros
    # (1,427 expressed genes a cell of 62,710), so the dense matrix is almost entirely
    # padding: 9.6 GB at the floor cap where the real numbers are 0.44 GB. With a
    # memmap the padding lives on disk and only the pages a computation touches are
    # resident, which is what lets the gate run at the config's own cap on an ordinary
    # machine. None keeps the old in-RAM behaviour, so existing callers are unchanged.
    memmap_dir: str | None = None
    min_genes: int = 200
    max_pcnt_mito: float = 20.0
    require_pass_filter: bool = True
    seed: int = 0


class TahoeSparseAdapter(PerturbationDataset):
    """Reads the six drug samples plus their vehicle arm out of local parquet.

    Normalization: counts -> CP10K -> log1p, which is what `CellBatch` documents and
    what the gene-set scores assume. Geneformer's own rank-value encoding is applied
    later, in the backbone, from the RAW counts kept in `meta["raw_counts"]` -- ranking
    log1p-CP10K values is a different and wrong encoding, and the two must not be
    conflated.
    """

    name = "tahoe_sparse"

    def __init__(self, expression_path: str, obs_path: str, gene_meta_path: str,
                 selection: TahoeSelection | None = None, gene_id: str = "symbol"):
        self.expression_path = expression_path
        self.obs_path = obs_path
        self.gene_meta_path = gene_meta_path
        self.sel = selection or TahoeSelection()
        self.gene_id = gene_id
        self._genes: dict | None = None

    # -- gene axis ---------------------------------------------------------
    def _gene_axis(self) -> dict:
        if self._genes is not None:
            return self._genes
        import pyarrow.parquet as pq

        tbl = pq.read_table(self.gene_meta_path)
        cols = [f.name for f in tbl.schema]
        sym = _pick(cols, _GENE_SYMBOL_COLS, "gene symbol", "gene_metadata")
        ens = None
        try:
            ens = _pick(cols, _GENE_ENSEMBL_COLS, "ensembl id", "gene_metadata")
        except NotYetWiredError:
            warnings.warn("gene_metadata has no Ensembl column; Geneformer tokenization "
                          "needs Ensembl ids, so that path will fail until one is found",
                          RuntimeWarning)
        d = tbl.to_pydict()
        n = len(d[sym])
        # The vocab index may be an explicit column or just the row order. Prefer the
        # explicit one; fall back to row order but say so.
        try:
            idx_col = _pick(cols, _GENE_INDEX_COLS, "vocab index", "gene_metadata")
            index = [int(v) for v in d[idx_col]]
            index_source = idx_col
        except NotYetWiredError:
            index = list(range(n))
            index_source = "row order (NO explicit index column found)"
        self._genes = {
            "symbol": [str(x) for x in d[sym]],
            "ensembl": [str(x) for x in d[ens]] if ens else [None] * n,
            "index": index,
            "index_source": index_source,
            "n": n,
        }
        return self._genes

    def gene_names(self) -> list[str]:
        g = self._gene_axis()
        return g["symbol"] if self.gene_id == "symbol" else g["ensembl"]

    # -- obs ---------------------------------------------------------------
    def _load_obs(self):
        import pyarrow.parquet as pq
        import pyarrow.compute as pc
        import pandas as pd

        cols = [f.name for f in pq.ParquetFile(self.obs_path).schema_arrow]
        join = _pick(cols, _JOIN_KEYS, "join key", "obs_metadata")
        want = [c for c in ("plate", "sample", "drug", "drugname_drugconc", "cell_name",
                            "cell_line", "gene_count", "tscp_count", "pcnt_mito",
                            "S_score", "G2M_score", "phase", "pass_filter", join)
                if c in cols]
        # Row-group level pushdown on `sample`: this is what makes reading a slice of a
        # 100M-row table affordable. Never read it whole.
        filt = pc.field("sample").isin(self.sel.samples) if "sample" in cols else None
        tbl = pq.read_table(self.obs_path, columns=want, filters=filt)
        obs = tbl.to_pandas()
        if obs.empty:
            raise ValueError(
                f"no rows for samples {self.sel.samples}. Check the sample ids against "
                "real_adapters.TAHOE_SAMPLES and that this file covers those plates.")
        obs = obs.rename(columns={join: "_cell_key"})
        if self.sel.require_pass_filter and "pass_filter" in obs:
            obs = obs[obs["pass_filter"].astype(bool)]
        if "gene_count" in obs:
            obs = obs[obs["gene_count"] >= self.sel.min_genes]
        if "pcnt_mito" in obs:
            obs = obs[obs["pcnt_mito"] <= self.sel.max_pcnt_mito]
        if self.sel.drugs is not None and "drug" in obs:
            obs = obs[obs["drug"].isin(self.sel.drugs)]
        if self.sel.cell_names is not None and "cell_name" in obs:
            obs = obs[obs["cell_name"].isin(self.sel.cell_names)]
        if obs.empty:
            raise ValueError("no cells survived QC and selection; loosen TahoeSelection")
        # Balanced subsample per (sample, cell_name) so one huge arm cannot dominate
        # the probe. Done on wells x lines, never on cells at random across the whole
        # set, which would silently reweight the cell-line mix between runs.
        if self.sel.max_cells_per_group:
            rng = np.random.default_rng(self.sel.seed)
            keep = []
            gcols = [c for c in ("sample", "cell_name") if c in obs]
            for _, g in obs.groupby(gcols, sort=True):
                n = min(len(g), self.sel.max_cells_per_group)
                keep.append(g.iloc[rng.choice(len(g), size=n, replace=False)])
            obs = pd.concat(keep).sort_index()
        return obs

    # -- expression --------------------------------------------------------
    def _dense_memmap(self, keys, staged, n_genes, block_bytes: int = 128 << 20):
        """Write the normalized dense matrix to a file and return it as an array.

        GENE-MAJOR on disk, returned as its transpose, so `expr` still has shape
        (n_cells, n_genes) and every reader keeps working -- np.memmap is an ndarray
        subclass, so .mean(axis=0), .var(axis=0), column slices and np.ix_ all behave.

        Why gene-major. `label_feasibility.expression_direction` walks the matrix in
        GENE blocks and is called once per arm, and the other heavy readers are per-gene
        reductions; both are contiguous in a gene-major file. Cell-major would make each
        gene block touch every page of the file, so five arms would mean hundreds of
        full passes over it. Cell-row slices (escapers) become the strided case instead,
        and those are read once each.

        The arithmetic is element-wise and in the same order as the in-RAM path
        (/tot, *1e4, log1p), so the values are identical, not merely close. One
        exception worth knowing: `tot` is summed over each row's stored values rather
        than over 62,710 slots mostly holding zero, and numpy sums pairwise, so the
        grouping differs and the total can land a bit away from the in-RAM one.
        """
        import pathlib

        import scipy.sparse as sp

        n_cells = len(keys)
        d = pathlib.Path(self.sel.memmap_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"expr_{n_cells}x{n_genes}_f32.memmap"

        # Sparse first. nnz is ~1,427 a cell, so this is a couple of percent of the
        # dense size and fits where the dense matrix never would.
        nnz = sum(int(staged[k][0].size) for k in keys)
        rows = np.empty(nnz, dtype=np.int32)
        cols = np.empty(nnz, dtype=np.int32)
        vals = np.empty(nnz, dtype=np.float32)
        tot = np.zeros((1, n_cells), dtype=np.float32)
        o = 0
        for r, k in enumerate(keys):
            c, v = staged[k]
            n = int(c.size)
            rows[o:o + n] = r
            cols[o:o + n] = c
            vals[o:o + n] = v
            tot[0, r] = v.sum()
            o += n
        csc = sp.csc_matrix((vals, (rows, cols)), shape=(n_cells, n_genes))
        del rows, cols, vals
        tot[tot == 0] = 1.0

        mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(n_genes, n_cells))
        block = max(1, int(block_bytes // max(1, n_cells * 4)))
        for j0 in range(0, n_genes, block):
            j1 = min(j0 + block, n_genes)
            b = np.ascontiguousarray(csc[:, j0:j1].toarray().T)
            b /= tot
            b *= 1e4
            np.log1p(b, out=b)
            mm[j0:j1] = b
            del b
        mm.flush()
        self.memmap_path = str(path)
        return mm.T

    def load(self) -> CellBatch:
        import pyarrow.parquet as pq
        import pyarrow.compute as pc

        obs = self._load_obs()
        genes = self._gene_axis()
        wanted_keys = set(obs["_cell_key"].tolist())
        n_genes = genes["n"]
        vocab_to_col = {v: i for i, v in enumerate(genes["index"])}

        # pyarrow.dataset, not ParquetFile.iter_batches: only the dataset scanner
        # supports a pushdown filter together with streaming batches, and reading the
        # 100M-row table without pushdown is not an option.
        import pyarrow.dataset as pads

        dset = pads.dataset(self.expression_path, format="parquet")
        ecols = [f.name for f in dset.schema]
        gcol = _pick(ecols, _SPARSE_GENE_COLS, "sparse gene-index", "expression_data")
        vcol = _pick(ecols, _SPARSE_VALUE_COLS, "sparse value", "expression_data")
        ekey = _pick(ecols, _JOIN_KEYS, "join key", "expression_data")
        read = [gcol, vcol, ekey] + (["sample"] if "sample" in ecols else [])
        filt = (pc.field("sample").isin(self.sel.samples) if "sample" in ecols else None)

        # MEMORY. This used to hold one DENSE n_genes float32 array per cell in a dict,
        # np.stack them, .copy() that for raw_counts, then build expr through two more
        # full-size temporaries -- about five live copies of an (n_cells, 62710) float32
        # matrix at the peak. At the cap of 150 cells per (sample, cell line)
        # that is ~170k cells, so ~170-210 GB, and the gate cannot start on any ordinary
        # machine. Nothing about the arithmetic required it.
        #
        # So the scan now stages the SPARSE pair per cell (~16-24 KB a cell instead of
        # 250.8 KB), the dense matrix is allocated ONCE at its final size, rows are
        # written straight into it, and the CP10K + log1p normalization is done in
        # place. Same values, same float32 dtype, same row order as before: the only
        # thing that changes is how many copies exist at once.
        #
        # `raw_counts` is kept for Geneformer's rank-value encoding, which ranks RAW
        # counts and must not be handed log1p-CP10K. Its only reader is
        # models/geneformer_tokenize.rank_encode, so a caller that runs no backbone --
        # scripts/preflight_tahoe.py is the one that matters -- can set
        # TahoeSelection.keep_raw_counts False and save a further full copy. It stays
        # True by default, so every existing caller is unaffected.
        # The token id -> column map as a dense lookup table, so the per-cell mapping is
        # one vectorised fancy-index instead of a Python dict lookup per expressed gene.
        # The dict cost ~4,000 boxed-int lookups a cell (~168M over a full gate run) and
        # was the scan's real time sink. -1 means "not in our gene axis", as before.
        _vmax = max(int(v) for v in vocab_to_col) if vocab_to_col else -1
        vocab_lut = np.full(_vmax + 2, -1, dtype=np.int32)
        for _v, _i in vocab_to_col.items():
            vocab_lut[int(_v)] = _i

        staged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        sentinel_stripped = 0
        # Arrow's scanner prefetches: batch_readahead defaults to 16 and
        # fragment_readahead to 4, with threads on, so up to ~320,000 sparse rows can be
        # decoded and held in flight at once -- gigabytes, and invisible in the Python
        # heap. This selection keeps only a few cells per (sample, cell line), so the
        # scan is latency-insensitive and nothing is gained by that prefetch. Bounded
        # readahead and a smaller batch cap the scanner's own buffers; the rows produced,
        # their order and their values are unchanged.
        for b in dset.to_batches(columns=read, filter=filt, batch_size=4_096,
                                 batch_readahead=2, fragment_readahead=1):
            # MEMORY. `b.to_pydict()` used to convert the whole batch here, which turns
            # each sparse row's gene indices into PYTHON ints: ~36 bytes apiece once the
            # object and the list slot are counted, so a 20,000-row batch of ~4,000
            # expressed genes a cell cost on the order of 2-3 GB of interpreter objects
            # -- to keep only the few hundred rows this selection actually wants. That,
            # not the dense output matrix, is what made the gate exhaust a 16 GB machine
            # even at the floor cap: measured 21 GB of private bytes at cap 20.
            #
            # Arrow already holds the batch as flat buffers, so read those instead. Only
            # the key column becomes Python (one string a row), and a row that misses
            # `wanted_keys` is skipped before its values are ever touched.
            kcol = b.column(ekey).to_pylist()
            g_arr, v_arr = b.column(gcol), b.column(vcol)
            # ListArray.offsets are absolute indices into .values, which is the whole
            # child buffer, so these slices are views and copy nothing.
            g_off = g_arr.offsets.to_numpy(zero_copy_only=False)
            g_val = g_arr.values.to_numpy(zero_copy_only=False)
            v_off = v_arr.offsets.to_numpy(zero_copy_only=False)
            v_val = v_arr.values.to_numpy(zero_copy_only=False)
            for i, k in enumerate(kcol):
                if k not in wanted_keys or k in staged:
                    continue
                gi = g_val[g_off[i]:g_off[i + 1]]
                vv = v_val[v_off[i]:v_off[i + 1]]
                # Tahoe's sparse rows are documented to carry a leading sentinel in
                # some releases (genes[0] == 0 with a negative value). Strip it only
                # when it is unambiguously there, and count how often, so a wrong
                # assumption shows up in meta instead of shifting every gene by one.
                if gi.size and vv.size and gi[0] == 0 and vv[0] < 0:
                    gi, vv = gi[1:], vv[1:]
                    sentinel_stripped += 1
                # Out-of-range token ids cannot index the table, so they are masked
                # first; they mapped to -1 through dict.get before, and still do.
                gi64 = gi.astype(np.int64, copy=False)
                inb = (gi64 >= 0) & (gi64 < vocab_lut.size)
                cols_ = np.full(gi64.size, -1, dtype=np.int32)
                cols_[inb] = vocab_lut[gi64[inb]]
                ok = cols_ >= 0
                staged[k] = (cols_[ok], vv[ok].astype(np.float32, copy=False))
            if len(staged) >= len(wanted_keys):
                break

        missing = len(wanted_keys) - len(staged)
        if missing:
            warnings.warn(f"{missing} of {len(wanted_keys)} selected cells had no "
                          "expression row and were dropped", RuntimeWarning)
            obs = obs[obs["_cell_key"].isin(staged)]
        if obs.empty:
            raise ValueError(
                "the join between obs_metadata and expression_data produced no cells. "
                f"obs key column and expression key column were both resolved to "
                f"{ekey!r}; run describe_schema and check they are the same namespace.")

        keys = obs["_cell_key"].tolist()
        if self.sel.memmap_dir:
            if self.sel.keep_raw_counts:
                raise ValueError(
                    "memmap_dir with keep_raw_counts=True is not implemented: it would "
                    "need a second file the same size. The gate sets keep_raw_counts "
                    "False, and a backbone run wants the matrix resident anyway.")
            expr = self._dense_memmap(keys, staged, n_genes)
            staged.clear()
            raw_counts = None
        else:
            counts = np.zeros((len(keys), n_genes), dtype=np.float32)
            for r, k in enumerate(keys):
                c, v = staged[k]
                counts[r, c] = v
            staged.clear()
            raw_counts = counts.copy() if self.sel.keep_raw_counts else None
            tot = counts.sum(axis=1, keepdims=True)
            tot[tot == 0] = 1.0
            # In place, so no full-size temporary: counts -> CP10K -> log1p, and
            # `counts` IS `expr` afterwards. Identical to np.log1p(counts/tot*1e4).
            counts /= tot
            counts *= 1e4
            expr = np.log1p(counts, out=counts)

        smeta = {s: TAHOE_SAMPLES.get(s, {}) for s in obs["sample"].unique()} \
            if "sample" in obs else {}
        drug = (obs["drug"].to_numpy().astype(str) if "drug" in obs
                else np.array([smeta.get(s, {}).get("drug", s) for s in obs["sample"]]))
        dose = np.array([smeta.get(s, {}).get("dose_uM", np.nan)
                         for s in obs["sample"]], dtype=np.float32) \
            if "sample" in obs else np.full(len(obs), np.nan, dtype=np.float32)
        cov = {k: obs[k].to_numpy() for k in
               ("phase", "S_score", "G2M_score", "pcnt_mito", "gene_count", "tscp_count")
               if k in obs}
        return CellBatch(
            expr=expr,
            gene_names=list(self.gene_names()),
            cell_type=obs["cell_name"].to_numpy().astype(str),
            drug=drug,
            dose=dose,
            time_h=np.full(len(obs), 24.0, dtype=np.float32),  # Tahoe is a single 24 h readout
            plate=obs["plate"].to_numpy().astype(str),
            # The well IS the sample here; see WELL_IS_SAMPLE. Naming it explicitly
            # beats deriving drug|dose|plate, which happens to be the same thing but
            # hides that there are no replicate wells.
            well=obs["sample"].to_numpy().astype(str) if "sample" in obs
            else obs["plate"].to_numpy().astype(str),
            dose_units="uM",
            covariates=cov,
            meta={
                "source": "Tahoe-100M",
                "samples": smeta,
                "raw_counts": raw_counts,
                "gene_index_source": genes["index_source"],
                "sentinel_rows_stripped": sentinel_stripped,
                "n_cells_dropped_no_expression": int(missing),
                "well_semantics": WELL_IS_SAMPLE,
                "warning": "cancer lines only; no endothelial arm; one timepoint",
            },
        )
