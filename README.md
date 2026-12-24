# Proteasome-scfm-audit

Can a single-cell foundation model (Geneformer V2-316M) tell *drug mechanism* from generic *cell distress*, tested on Tahoe-100M (50 cancer lines; same-target drug pairs at matched nominal dose or plate, with activity filtering) and endothelial GSE217898? A mechanistic reliability audit, not a safety claim. **Exploratory research · Not peer-reviewed.** Earlier well-level significance claims are **withdrawn** (see [`AUDIT_LOG.md`](AUDIT_LOG.md#reanalysis-status)); see [`AUDIT_LOG.md`](AUDIT_LOG.md) for the full record (run ids, retractions, known issues).

![Summary: (A) Geneformer vs PCA-50 vs random-init; (B) DMSO leakage AUROC; (C) proteasome module heatmap; (D) CDH5 across endothelial lines](figures/summary.png)

*Panel D is descriptive only: CDH5 also falls under carfilzomib and most comparator drugs, and the two drugs' doses differ 12.5x.*

## Key Findings
- **Endothelium:** the 34-subunit proteasome module rises under bortezomib (BTZ, 3 of 4 lines; `iPSC_EC1` did not respond) and carfilzomib (CFZ, 4 of 4), beyond six comparator drugs. n = 1 per condition.
- **Model:** PCA-50 achieved a higher residual mechanism gap than Geneformer V2-316M on this benchmark.
- **Leakage:** two empty (DMSO) wells are already separable (AUROC 0.746).

## Part 1: Proteasome Inhibitor Biology

A screen, not a test: n = 1 per condition. A readout is called proteasome-inhibitor-specific only if it moves the same way in at least 3 of 4 endothelial lines **and** falls outside the range of six non-proteasome drugs.

| Finding | Key numbers | Caveat |
|---|---|---|
| **Limited inflammatory transcriptional response detected in Tahoe cancer lines** | 22-gene panel (ours); per-cell r with severity, \|r\| < 0.1 | Monoculture cancer-line mRNA: no TNF synergy or paracrine crosstalk |
| **Proteasome module up** (Nrf1/`NFE2L1` bounce-back); `CDH5` down in 4 of 4 lines, BTZ-only by the rule; 12 generic stress genes fail | Module log2: BTZ **+0.838**, CFZ **+0.954**; best comparator +0.138 | `iPSC_EC1` BTZ non-response (3 of 4 lines). `CASP8`, `MLKL`, `PERK`, `IRE1α`, `LC3B` are post-translational: bulk mRNA ceiling. `DDIT3`/`RIPK1`/`RIPK3` pass for CFZ only, at 12.5x the dose |
| **BTZ and ixazomib citrate agree in direction, not magnitude** (Tahoe) | BTZ **+0.396 z** above citrate (proteotoxic) | Different plates; ixazomib concordance is a hypothesis generator, not endothelial proof |

A LonP1/UPRmt module was not found higher under BTZ than CFZ (mean BTZ-minus-CFZ -0.260). The barrier module is lower under BTZ (-0.575) than doxorubicin (-0.301) at similar overall response, thinly, carried by `iPSC_EC2`. Per-gene results: [summary](results/marker-catalogue-20261213-r01/table.md), [24 h table](results/marker-catalogue-20261213-r01/effects_long_24h.csv).

## Part 2: Geneformer V2-316M Audit

Layer 17 fixed before results; raw space; 1,000 cell-line bootstraps. Point estimates are reproduced from raw embeddings to four decimals.

| Representation | `gap_resid` (same- minus cross-mechanism cosine, distress axis removed) | 95% CI |
|---|---|---|
| Geneformer V2-316M trained | **+0.329** | 0.286 to 0.372 |
| Same architecture, random-init | **-0.017** | -0.040 to +0.008 |
| PCA-50 of the expression | **+0.455** | 0.414 to 0.496 |

Random-init shows no mechanism structure in the row-level gap at this layer (this does not show that pretraining is necessary), and PCA-50 of the expression achieved a higher residual mechanism gap than the trained model on this benchmark. The "same" side is only two drug pairs, and the binimetinib/trametinib pair, flagged in the code as a weak (cytostatic) case, supplies 274 of the 408 same-class rows (`results/audit-repro-20261224-r02/results.json`, `inputs.units`).

- **Well-level inference: withdrawn.** The earlier well-level p-values (0.0062, 0.0004, 0.109) and detection floors were invalid (shared wells) and must not be quoted. The corrected drug-level test (`audit-repro-20261224-r02`, five drugs, 15 label assignments) gives p = 0.0667 for both trained Geneformer and PCA-50 (0.1333 random-init), which is the smallest value the design can produce; no well-level significance is claimed. Plate and dose are confounded and drugs may not be exchangeable ([`AUDIT_LOG.md`](AUDIT_LOG.md#reanalysis-status)). Cell-line bootstrap intervals above vary cell lines only, not wells or drugs.
- **DMSO-vs-DMSO leakage:** AUROC 0.746 trained, 0.671 PCA-50, so pairwise separability cannot be read as drug-specific.
- **Independent vehicles** (metric `mech_gap`, no distress-axis removal, so not comparable with `gap_resid` above): +0.243 trained, +0.011 random-init, +0.300 PCA-50.

## Limitations
- Five drugs in the Geneformer audit; well-level labels cannot be permuted into a test that reaches p < 0.05. Plain ixazomib is excluded as inert; counting it as a proteasome inhibitor roughly halves the trained and PCA-50 residual gaps (+0.159 and +0.243) while random-init stays near zero (-0.057), and keeps the order PCA-50 > trained > random-init (`results/audit-repro-20261224-r03-ixazomib-included/`).
- Single 24 h endpoint in Tahoe-100M (GSE217898: 24 h and 72 h); no early time course.
- Well is the unit: one drug and dose per well, lines pooled, no replicate wells; plate and dose are collinear.
- The distress axis is not out-of-sample, and no intervention was run: the evidence is observational.
- Negatives mean "not detected", not "absent"; detection floors are under reanalysis. Tahoe has no endothelium; the GSE217898 cells are aortic and iPSC endothelium, not the lung/brain microvascular cells of Sawant et al.

## Reproduce & Layout
See [`REPRODUCE.md`](REPRODUCE.md): headline numbers and the figure regenerate from committed outputs with `scripts/repro/reproduce_headline_20261224_r01.py`; full reruns need raw data and weights, which are not included.

- `scripts/`, `configs/`: analysis code and configs
- `results/<run_id>/`: outputs
- `toxprobe_pkg/`: pipeline and tests
- `notes/`, `metadata/`, `literature/`
- Complete working tree (per-pair CSVs, exploratory and superseded scripts, per-cell scores): branch [`archive/full-tree`](https://github.com/vamshikumarvk/proteasome-scfm-audit/tree/archive/full-tree)

## References
Sawant P, Wolf H, Mathew A, Bensalel J, Gallego-Delgado J, Mandal P (2026). Proteasomal inhibition compromises microvascular integrity via distinct effects on non-immune endothelial cells and immune cells. *Front. Immunol.* 17:1759368. [doi:10.3389/fimmu.2026.1759368](https://doi.org/10.3389/fimmu.2026.1759368)

Phan 2026 (Tahoe-100M well position); Huang, arXiv:2611.01604 (well non-independence); DenAdel et al. 2026, Kedzierska et al. 2025 and Miller et al. 2026 (foundation models against baselines); Qiu & Zhao 2026 (detection floors); Steffen et al. 2010 (proteasome feedback). Full entries in [`literature/bibliography.md`](literature/bibliography.md); DOIs in [`AUDIT_LOG.md`](AUDIT_LOG.md#citations).

`LICENSE`: MIT (code only).
