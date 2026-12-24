# Reproduce

Exploratory research · Not peer-reviewed.

## Level 1: headline numbers from committed outputs (about 5 s, CPU)
```bash
pip install -r requirements-lock-20261224.txt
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

The r02 well-level scripts have not been run on the real data yet; see [`AUDIT_LOG.md`](AUDIT_LOG.md#reanalysis-status). Earlier versions are in `scripts/runs/superseded/`.

## Data and model
- **Tahoe-100M** (single-cell drug perturbation atlas, 50 cancer lines). Hugging Face dataset `tahoebio/Tahoe-100M` (the id is not recorded in the repo's code; confirm before citing). Vehicle is `DMSO_TF`; analysis uses a 20-cell cap (`scores_cap20`), see `configs/tahoe100m.yaml`.
- **GSE217898** (GEO): bulk RNA-seq, 8 drugs, aortic and iPSC-derived endothelial lines, 24 h and 72 h; `configs/gse217898_endothelial.yaml`.
- **Model:** `ctheodoris/Geneformer`, variant Geneformer-V2-316M, revision `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5` (`metadata/recipe.json`; 18 layers, d = 1152, 4096 tokens, mean pooling excluding CLS/EOS). Layer 17 was fixed before results. Token dictionary hash `67c445f4385127ad`, median dictionary hash `a51c53f6a771d645`.
- Random-init control: same architecture, seeded random weights. PCA-50 baseline: 50 components of log1p CP10k expression over the tokenized genes.

## Environment
`requirements-lock-20261224.txt` pins what Level 1 was run with. Versions for Level 2 (torch, transformers, scikit-learn) were not recorded at the time and are listed there as unpinned.
