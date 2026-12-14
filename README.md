# proteasome-scfm-audit

Can a single-cell foundation model (Geneformer V2-316M) tell *drug mechanism* from generic *cell distress*, tested on Tahoe-100M (50 cancer lines; same-target drug pairs at matched severity) and endothelial GSE217898? A mechanistic reliability audit, not a safety claim; see [`DESIGN_NOTE.md`](DESIGN_NOTE.md) for the follow-up design and [`AUDIT_LOG.md`](AUDIT_LOG.md) for the full record (run ids, retractions, known issues).

## Key Findings
- **Endothelium:** the 34-subunit proteasome module rises under bortezomib (BTZ) and carfilzomib (CFZ), beyond six comparator drugs.
- **Model:** PCA-50 matches or beats Geneformer V2-316M.
- **Leakage:** two empty (DMSO) wells are already separable (AUROC 0.746).

## Part 1: Proteasome Inhibitor Biology

A screen, not a test: n = 1 per condition. A readout is called proteasome-inhibitor-specific only if it moves the same way in at least 3 of 4 endothelial lines **and** falls outside the range of six non-proteasome drugs.

| Finding | Key numbers | Caveat |
|---|---|---|
| **No inflammatory signature** | 22-gene panel (ours); per-cell r with severity, \|r\| < 0.1 | Monoculture cancer-line mRNA: no TNF synergy or paracrine crosstalk |
| **Proteasome module up** (Nrf1/`NFE2L1` bounce-back); `CDH5` down in 4 of 4 lines, BTZ-only by the rule; 12 generic stress genes fail | Module log2: BTZ **+0.838**, CFZ **+0.954**; best comparator +0.138 | `iPSC_EC1` BTZ non-response (3 of 4 lines). `CASP8`, `MLKL`, `PERK`, `IRE1α`, `LC3B` are post-translational: bulk mRNA ceiling. `DDIT3`/`RIPK1`/`RIPK3` pass for CFZ only, at 12.5x the dose |
| **BTZ and ixazomib citrate agree in direction, not magnitude** (Tahoe) | BTZ **+0.396 z** above citrate (proteotoxic) | Different plates; ixazomib concordance is a hypothesis generator, not endothelial proof |

A LonP1/UPRmt module is **not** higher under BTZ than CFZ (mean BTZ-minus-CFZ -0.260; detection floor 0.26 log2). The barrier module is lower under BTZ (-0.575) than doxorubicin (-0.301) at matched severity, thinly, carried by `iPSC_EC2`. Per-gene results: [summary](results/marker-catalogue-20261213-r01/table.md), [24 h table](results/marker-catalogue-20261213-r01/effects_long_24h.csv).

## Part 2: Geneformer V2-316M Audit

Layer 17 fixed before results; raw space; 1,000 cell-line bootstraps. Point estimates are reproduced from raw embeddings to four decimals.

| Representation | `gap_resid` (same- minus cross-mechanism cosine, distress axis removed) | 95% CI |
|---|---|---|
| Geneformer V2-316M trained | **+0.329** | 0.286 to 0.372 |
| Same architecture, random-init | **-0.017** | -0.040 to +0.008 |
| PCA-50 of the expression | **+0.455** | 0.414 to 0.496 |

Mechanism structure needs the pretrained weights, but a 50-dimensional PCA of the expression does as well or better. The "same" side is only two pairs, one of them the near-null binimetinib/trametinib pair.

- **Well as unit:** permutation p = 0.0062 trained, 0.0004 PCA-50, 0.109 random-init. PCA over trained is detectable (-0.218 vs floor 0.185); trained over random (+0.220) is below its floor (0.295), so "from pretraining" is directional only.
- **DMSO-vs-DMSO leakage:** AUROC 0.746 trained, 0.671 PCA-50, so pairwise separability cannot be read as drug-specific.
- **Independent vehicles:** gap +0.243 trained, +0.011 random-init, +0.300 PCA-50.

## Limitations
- Single 24 h endpoint in Tahoe-100M (GSE217898: 24 h and 72 h); no early time course.
- Well is the unit: one drug and dose per well, lines pooled, no replicate wells; plate and dose are collinear.
- The distress axis is not out-of-sample, and no intervention was run: the evidence is observational.
- Negatives mean "not detected", not "absent". Tahoe has no endothelium; the GSE217898 cells are aortic and iPSC endothelium, not the lung/brain microvascular cells of Sawant et al.

## Reproduce & Layout
```bash
pip install -r toxprobe_pkg/requirements.txt pytest
PYTHONPATH=toxprobe_pkg/src python -m pytest toxprobe_pkg/tests
python scripts/runs/audit_repro_20261213_r01.py  # set AUDIT_REPRO_BASE, _SCORES, _AUDIT, _OUT
```
Raw data and weights are not included.

- `scripts/`, `configs/`: analysis code and configs
- `results/<run_id>/`: outputs
- `toxprobe_pkg/`: pipeline and tests
- `notes/`, `metadata/`, `literature/`
- Complete working tree (per-pair CSVs, exploratory and superseded scripts, per-cell scores): branch [`archive/full-tree`](https://github.com/vamshikumarvk/proteasome-scfm-audit/tree/archive/full-tree)

## References
Sawant P, Wolf H, Mathew A, Bensalel J, Gallego-Delgado J, Mandal P (2026). Proteasomal inhibition compromises microvascular integrity via distinct effects on non-immune endothelial cells and immune cells. *Front. Immunol.* 17:1759368. [doi:10.3389/fimmu.2026.1759368](https://doi.org/10.3389/fimmu.2026.1759368)

Phan 2026 (Tahoe-100M well position); Huang, arXiv:2611.01604 (well non-independence); DenAdel et al. 2026, Kedzierska et al. 2025 and Miller et al. 2026 (foundation models against baselines); Qiu & Zhao 2026 (detection floors); Steffen et al. 2010 (proteasome feedback). Full entries in [`literature/bibliography.md`](literature/bibliography.md); DOIs in [`AUDIT_LOG.md`](AUDIT_LOG.md#citations).

`LICENSE`: MIT (code only).
