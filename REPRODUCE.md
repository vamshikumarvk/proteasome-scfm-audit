# Reproduce

Exploratory research · Not peer-reviewed.

## Level 1: headline numbers from committed outputs (about 5 s, CPU)
```bash
pip install -r requirements-lock-20261224.txt -r toxprobe_pkg/requirements.txt   # the second file adds pytest, pyarrow, torch, scipy and scikit-learn for the test suite
python scripts/repro/reproduce_headline_20261224_r01.py      # checks the README numbers against results/, exit 1 on mismatch
python scripts/figures/make_summary_figure_20261224_r01.py   # rebuilds figures/summary.png from results/
PYTHONPATH=toxprobe_pkg/src python -m pytest toxprobe_pkg/tests
```
`results/gf_run_20261212/` (gap_resid and bootstrap intervals), `results/audit_repro/` (DMSO leakage) and `results/marker-catalogue-20261213-r01/` (proteasome module, CDH5) are the inputs.

## Level 2: rerun the analyses (needs raw data and embeddings, not in this repo)
| Step | Script | Needs |
|---|---|---|
| Embeddings | `scripts/runs/gf_extract.py` | Tahoe-100M cells, Geneformer checkpoint, a GPU (T4 fp16 was used) |
| Geneformer audit | `scripts/runs/gf_analysis.py` | embeddings from the step above |
| Audit reproduction, well-level statistics (shared-well aware) | `scripts/runs/audit_repro_20261224_r02.py` | cells.parquet, embeddings, activity table; paths via `AUDIT_REPRO_*` environment variables |
| Well-level comparison | `scripts/runs/detfloor_wells_20261224_r02.py` | as above, run on Colab (paths hardcoded; copy inputs to local disk first) |
| Endothelial markers | `scripts/runs/marker_catalogue_20261213_r01.py` | GSE217898 count matrix |

`audit_repro_20261224_r02.py` was run on the real embeddings (`results/audit-repro-20261224-r02/results.json`) before its integrity checks were added; rerun to confirm. `detfloor_wells_20261224_r02.py` no longer computes a detection floor and has not been rerun. Sensitivity: `AUDIT_REPRO_INCLUDE_INERT=1` runs the ixazomib-included design (blocks A/B/B2); `AUDIT_REPRO_ONLY_AB=1` stops the default design after those blocks. The pinned recipes the embeddings are checked against are `metadata/trained_run_recipe.json` and `metadata/random_run_recipe.json`. See [`AUDIT_LOG.md`](AUDIT_LOG.md#reanalysis-status). Earlier versions are in `scripts/runs/superseded/`.

## Data and model
- **Tahoe-100M** (single-cell drug perturbation atlas, 50 cancer lines). Hugging Face dataset `tahoebio/Tahoe-100M` (the id is not recorded in the repo's code; confirm before citing). Vehicle is `DMSO_TF`; analysis uses a 20-cell cap (`scores_cap20`), see `configs/tahoe100m.yaml`.
- **GSE217898** (GEO): bulk RNA-seq, 8 drugs, aortic and iPSC-derived endothelial lines, 24 h and 72 h; `configs/gse217898_endothelial.yaml`.
- **Model:** `ctheodoris/Geneformer`, variant Geneformer-V2-316M, revision `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5` (`metadata/recipe.json`; 18 layers, d = 1152, 4096 tokens, mean pooling excluding CLS/EOS). Layer 17 was fixed before results. Token dictionary hash `67c445f4385127ad`, median dictionary hash `a51c53f6a771d645`.
- Random-init control: same architecture, seeded random weights. PCA-50 baseline: 50 components of log1p CP10k expression over the tokenized genes.

**Provenance.** New `results.json` files carry a `provenance` block: git commit, dirty flag and changed paths, a hash of the tracked diff, SHA-256 of the script and every helper module it imported, the command line (path values reduced to file names, values of secret-looking flags redacted), the configuration variables on an exact allowlist (`ALLOWED_ENV` in `provenance_20261224.py`; any other variable, including anything named like a key or token, is never recorded, not even its name; paths reduced to file names), Python and package versions. `code_sha256` pins the exact code even when the working tree is dirty. Results committed before 2026-12-24 (`audit-repro-20261224-r02`, `...-r03-ixazomib-included`) predate this block; their `RUN.md` files state the missing provenance explicitly, and rerunning from a committed revision into a fresh folder attaches it.

**Embedding shape.** Embeddings must be 2-D (flat) or 3-D (shards) with hidden size 1152 (Geneformer V2-316M), and flat and shard widths must agree.

## Environment (and known path issues)
The full test suite needs more than the Level 1 lock (it also imports scipy, scikit-learn and pyarrow); install `toxprobe_pkg/requirements.txt` plus pytest for `pytest toxprobe_pkg/tests`. The r02 scripts read inputs from `AUDIT_REPRO_*` environment variables (base, scores, audit, activity table, `AUDIT_REPRO_L17_TRAINED` / `AUDIT_REPRO_L17_RANDOM`, fresh `AUDIT_REPRO_OUT`); several older scripts and `detfloor_wells_20261224_r02.py` still default to Colab Drive paths (`/content/drive/...`). Flat embedding files (`AUDIT_REPRO_L17_*`) carry no layer tag and all layers of a run share one fingerprint, so their layer is verified against the layer-indexed shards in `BASE/emb/` (`scripts/runs/embcheck_20261224.py`). By default this is a spot check of 12 evenly spaced shards (about 3,300 of 83,969 rows per model), not a full verification; set `AUDIT_REPRO_LAYER_CHECK_ALL=1` to compare every shard. No shards means no run. Flat files must also have unique, complete cell indices with no all-zero rows; the full check (`AUDIT_REPRO_LAYER_CHECK_ALL=1`) additionally requires the shards to cover exactly the flat file's cells, with no cell in two shards.

**Output folders.** Each mode has its own run id and default folder under `results/` (`audit-repro-20261224-r02`, `...-r02-partial-ab`, `audit-repro-20261224-r03-ixazomib-included`). A run refuses any output folder that already holds results (also `gf_analysis.py`, unless `--overwrite`); set `AUDIT_REPRO_OVERWRITE=1` only on purpose. A run also claims its folder with an exclusive `.run.lock`, so two runs started at once cannot share one (the second stops); a crashed run leaves the lock behind, delete it by hand. Results files are written atomically. Colab runs that stage `scripts/runs` to a code folder must copy the helper modules too (`pcautil_`, `runguard_`, `embcheck_`, `wellstats_`, `recipe`). The embedding loaders now stop on missing, duplicated or non-finite rows or mixed fingerprints, and PCA-50 stops if centred sparse PCA is unavailable (there is no uncentred-SVD override: `scripts/runs/pcautil_20261224.py` raises, and a test fails if any active script reintroduces `TruncatedSVD`).
`requirements-lock-20261224.txt` pins what Level 1 was run with. Versions for Level 2 (torch, transformers, scikit-learn) were not recorded for the Colab runs and are listed there as unpinned. The 2026-12-24 local reruns used `gf_gpu_venv`: Python 3.13.8, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, pyarrow 26.0.1, torch 2.7.1+cu118, transformers 4.57.6 (recorded in each new `provenance` block).
