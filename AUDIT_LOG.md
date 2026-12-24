# Audit log

The full record behind the [README](README.md): run ids, detailed results with their caveats, comparisons with an earlier cloud run, retracted claims, reproducibility notes, known issues and citations. The text is carried over from the earlier long README. Some files it mentions are only on the [`archive/full-tree` branch](https://github.com/vamshikumarvk/proteasome-scfm-audit/tree/archive/full-tree).

## Scope and run ids

**Question:** can a single-cell foundation model (Geneformer V2-316M) tell *drug mechanism* from generic *cell distress*? Test bed: Tahoe-100M (50 cancer lines, same-target drug pairs at matched severity: bortezomib vs ixazomib citrate) plus an independent endothelial check, GSE217898. This is a mechanistic reliability audit, not a safety claim. Every number carries a run id or a file; numbers that exist only in a note are labelled.

Release: 2026-12-14. Run ids: `gf_run_20261212` (retroactive id for the Geneformer run), `audit-repro-20261213-r01`, `marker-catalogue-20261213-r01`, `psm-robust-20261213-r01`, `barrier-dox-20261213-r01`, `lonp1-uprmt-20261213-r01`, `detfloor-20261213-r01`, `detfloor-wells-20261213-r01`, `studydesign-20261213-r02`, `t1r01`.

## Proteasome inhibitor biology: full record

Cell-line terms: *proteasome inhibitor (PI)* = bortezomib (BTZ), carfilzomib (CFZ), ixazomib. *Severity* = how sick the cell is, whatever the drug. A readout is **PI-specific** here only if it moves the same way in at least 3 of 4 endothelial lines **and** lies outside the range of six non-PI drugs (aspirin, cyclophosphamide, chloroquine, doxorubicin, lapatinib, sunitinib) in those lines. Unit = cell line, n = 1 per condition, a screen and not a test.

| # | Observation | Numbers | What it does not show |
|---|---|---|---|
| 1 | **Proteasome inhibitors do not turn on inflammation, and inflammation does not track severity** (Tahoe cancer lines) | 22-gene NF-kB/TNF panel (ours, not a published signature), shift vs DMSO: BTZ -0.0004, ixazomib citrate +0.0212, plain ixazomib +0.0212, homoharringtonine **+0.3535**. Per-cell r(inflammation, severity): BTZ +0.0893, citrate +0.0681, plain ixazomib -0.0331, homoharringtonine -0.0726, all \|r\| < 0.1. Across 6 drugs r(severity shift, inflammation shift) = -0.1366. Reproduced from the cached per-cell scores: `results/audit_repro/results.json` block E | Cancer lines, not endothelium; Tahoe-100M is monoculture cancer-line mRNA, so it cannot capture TNF synergy or conditioned-media paracrine crosstalk in primary endothelium; gene panel defined here; one cap-20 cell subset |
| 2 | **Endothelial PI signature: the 34-subunit proteasome module (specific), `CDH5` down (BTZ-only by the rule), and 12 generic stress genes that fail it** (GSE217898, 24 h) | **Module** (all detected PSMA/B/C/D, chosen a priori; read as the canonical Nrf1 (`NFE2L1`) target-engagement bounce-back, i.e. proteasome-subunit upregulation after proteasome inhibition; log2 vs same-line DMSO): BTZ +0.918 / +1.280 / **-0.012** / +1.167 (mean **+0.838**), CFZ +0.702 / +0.683 / +1.168 / +1.263 (mean **+0.954**); best of six comparators +0.138; random-set percentile 1.00; leave-one-gene-out BTZ 0.823-0.866, CFZ 0.932-0.987 (`results/psm-robust-20261213-r01/`). Line order PAE1, PAE2, iPSC_EC1, iPSC_EC2. **`iPSC_EC1` BTZ is a global non-response** (severity 0.238, 264 genes with \|lfc\|>1 vs 2,733 for CFZ in the same line), so BTZ passes 3 of 4 lines = 3 of the 3 lines where it acted. **`CDH5`** BTZ -1.49 / -2.31 / -0.74 / -0.92 (4 of 4 lines; CFZ also down in all four but passes 2 of 4). **12 generic (fail the rule):** HSPA5, EIF2AK3, ERN1, ICAM1, CASP8, MLKL, BCL2, MAP1LC3B, TJP1 (BTZ 2 of 4), HMOX1, CLDN5, OCLN. `CLDN5` is not up under both drugs (BTZ line mean +0.90, CFZ -0.03). **`DDIT3` / `RIPK1` / `RIPK3` pass for CFZ only, and CFZ got 12.5x the dose** (CFZ 0.025 uM vs BTZ 0.002 uM), so that is not drug specificity (`DDIT3` BTZ passes 2 of 4). Browsable per-gene, per-line table: [`results/marker-catalogue-20261213-r01/effects_long_24h.csv`](results/marker-catalogue-20261213-r01/effects_long_24h.csv), summary [`table.md`](results/marker-catalogue-20261213-r01/table.md) | Aortic and iPSC endothelium, not the lung/brain microvascular cells of the motivating paper; `CASP8`, `MLKL`, `PERK`, `IRE1α` and `LC3B` are post-translational readouts (cleavage, phosphorylation, lipidation), so their failure on a 24 h bulk mRNA floor reflects the modality ceiling of bulk RNA-seq and is not a flaw in Sawant et al.'s protein panel; the module rises uniformly across PSMB1-7, so it reads engagement and not beta-5 vs beta-2 selectivity; "generic" means not detected as specific, with a detection floor of about 0.95 log2 up / 0.76 down (BTZ) and 1.22 / 0.92 (CFZ) per single gene (`results/detfloor-20261213-r01/`) |
| 3 | **Bortezomib and ixazomib citrate agree in direction, gene by gene, not in magnitude** (Tahoe) | Per-gene sign concordance 1.00 on all three axes (proteotoxic 5 of 5 genes, e.g. HSPH1 +1.676 / +1.092; integrated stress response 3 of 5; oxidative 1 of 3). Plain ixazomib is inert in Tahoe (HSPH1 -0.0009 vs BTZ +1.676; median responder fraction 0.271 vs 0.958). At matched severity BTZ sits **+0.396 z above citrate** on the proteotoxic axis (sd 0.156 over 50 lines; ISR +0.009, oxidative +0.019), reproduced in `results/audit_repro/results.json` block E | The oral ixazomib directional concordance is a hypothesis generator, not endothelial proof. The citrate arm lives on plates 10-12 and BTZ on 1-3, so the offset is matched on cell line only, with plate not held fixed; a measured same-drug plate offset is about +0.04 z, and plate dominates drug effect by 2.9x in the MEK control, so no cross-plate difference below about 0.1 z is claimable. Concordance logs: `step26.log`, `step28.log`, `step31.log` (no run id) |

Negative result, 2026-12-13: a LonP1/UPRmt module (10 genes) is **not** higher under BTZ than CFZ (`lonp1-uprmt-20261213-r01`: per-line BTZ-minus-CFZ +0.098, +0.170, -0.917, -0.392; mean -0.260; random-set percentile 0.002; detection floor 0.26 log2). Barrier module (`CDH5, CLDN5, OCLN, TJP1`) is lower under BTZ than doxorubicin at matched severity, thinly (`barrier-dox-20261213-r01`: BTZ -0.575, CFZ -0.756, doxorubicin -0.301; BTZ minus doxorubicin -0.274, percentile 0.031; carried by `iPSC_EC2`).

## Geneformer audit: full record

**Headline, `gf_run_20261212`, layer 17 fixed before results, raw space, 1,000 cell-line bootstraps** (`results/gf_run_20261212/results.json`; the point estimates are reproduced from raw embeddings by `audit-repro-20261213-r01` to four decimals):

| Representation | `gap_resid` (same-mechanism minus cross-mechanism cosine, distress axis removed) | 95% CI |
|---|---|---|
| Geneformer V2-316M trained | **+0.329** (repro +0.3294) | 0.286 to 0.372 |
| Same architecture, random-init | **-0.017** (repro -0.0167) | -0.040 to +0.008 |
| PCA-50 of the expression | **+0.455** (repro +0.4552) | 0.414 to 0.496 |

Reading: mechanism structure is in the model's drug-effect cosines, it needs the pretrained weights (random-init is about 0 at every layer), and **a 50-dimensional PCA of the expression matches or beats it**. No intervention experiments were run, so the evidence is observational. The "same" side is two pairs, one of them the near-null binimetinib/trametinib pair (drug effect 0.0086 vs noise sd 0.061).

**Well as the unit** (`results/audit_repro/results.json` block B; 9 same-mechanism vs 21 cross-mechanism well pairs, 20,000 label permutations, one-sided): trained p = 0.0062, PCA-50 p = 0.0004, random-init p = 0.109. PCA is at least as good as trained in 7 of 9 same-mechanism wells. An earlier cloud run, whose scripts were not archived, gave p = 0.004 / 0.0005 / 0.57; its permutation scheme was not saved, so those three numbers are superseded by the ones above (the random-init p differs most, both are non-significant).

**DMSO-vs-DMSO well leakage** (block C; two vehicle wells on one plate, no drug in either, folds held out by cell line, mean over 6 plates): AUROC trained **0.746** (per plate 0.731-0.771), PCA-50 **0.671**, random-init 0.596, gene-count 0.567. Same drug, same dose, twin plates (binimetinib/trametinib, plate 1 vs 10, 2 vs 11, 3 vs 12): trained 0.821-0.993 (mean 0.925), PCA-50 mean 0.859. The MEK pair under the same pipeline: trained **0.840**, PCA-50 **0.728**. So two empty wells are separable at 0.67-0.75 and the same drug on twin plates at 0.82-0.99, which brackets every cross-mechanism AUROC (0.92-0.98) in `results_boot1000/separability.csv` (not copied here, see Retracted). Trained-minus-PCA margin: +0.075 on pure vehicle vs +0.112 on the MEK pair. The earlier unarchived run gave 0.778 / 0.643 and "the same margin on vehicle (+0.135) as on the drug pair (+0.112)"; **that was not reproduced.** The supported statement is weaker and is the one the retraction rests on: wells separate far above chance with no drug present, in every representation, so a separability win on a pair cannot be read as drug-specific.

**Independent-vehicle control** (block D; drug A subtracts DMSO well 1, drug B subtracts DMSO well 2, 1,309 units): mechanism gap (mean cosine same minus cross) trained +0.256 shared -> **+0.243** independent, random-init -0.037 -> **+0.011**, PCA-50 +0.330 -> **+0.300**, raw expression +0.120 -> +0.134. Bortezomib vs citrate cosine 0.576 -> 0.542 (it already spans plates); MEK 0.574 -> 0.404. The three independent-vehicle gaps match the earlier run's `+0.243 / +0.011 / +0.300` exactly; its shared-vehicle baselines (`+0.215 / -0.097 / +0.298`) are not reproduced and are not used. The gap survives and random-init stays about 0.

**Well-level detection floor, the caveat that governs the headline** (`detfloor-wells-20261213-r01`, Colab, 30 well pairs, layer 17 raw, gaps averaged per well so larger than the cell-line numbers; output stored only on the author's Drive, not copied here; the three well-averaged gaps are reproduced locally in `results/audit_repro/results.json` block B: trained 0.488, PCA-50 0.706, random-init 0.268):
- **PCA > trained is detectable:** T = -0.218 against a floor (80% power) of **0.185**, permutation p 0.0002, well-bootstrap CI -0.32 to -0.14.
- **Trained > random-init is not clearly detectable:** T = +0.220 against a floor of **0.295**, permutation p 0.032, bootstrap CI 0.014 to 0.50. **The statement "the signal comes from pretraining" is directional only at the well level.** Pairs share wells, so the pair-level permutation is anti-conservative; the well bootstrap is the check.

## Limitations

**Limitations.** (1) Single 24 h endpoint in Tahoe-100M, and 24 h (primary) / 72 h (secondary, 3 lines) in GSE217898; no early time course, so ordering of events (ubiquitin accumulation, ER stress, caspase-9 at 15 h) and death mode are untestable. (2) `gap_resid` is not out-of-sample: the distress axis (`gf_analysis.py:321`) is the mean normalised delta over all active conditions including the scored pairs. (3) `gf_analysis.py:413` holds out cell lines, but every well contains every line. (4) One Tahoe well = one drug at one dose with about 50 lines pooled, no replicate wells; plate and dose are collinear. (5) Every negative is "not detected", not "absent"; detection floors exist for the LonP1 null, the marker verdicts and the cell-type protocol control (`results/detfloor-20261213-r01/`), and for the well-level PCA-vs-trained comparison (output on the author's Drive). (6) Tahoe has no endothelium and no chemical stress inducer.

## Retracted claims

**Retracted claims.**
1. *"Trained Geneformer beats PCA on separability, 0.84 vs 0.73."* The MEK pair is reproduced at 0.840 / 0.728 above, and it was reading wells, not drugs (empty-well and twin-plate controls above). Its source file `separability.csv` is deliberately **not** in this repo.
2. *"Bortezomib and ixazomib citrate are alike at matched severity (31st percentile)."* The null set contained the test pair (citrate has no target in `metadata/pair_audit.json`), and the proteotoxic offset is +0.396 z, not zero. Re-running the null from the cached scores gives 21% (original-style, 14 distinct pairs) and 25% (null that excludes the PI arms, 12 pairs), not 31; those percentiles average the +0.396 proteotoxic offset with two near-zero axes and are not evidence of alikeness. The supported statement is that they agree in direction, not in magnitude.
3. *Cell-type ranking (the sensitivity ordering in Sawant et al. as an answer key)*, run `t1r01`: abandoned. B_load brain 0.093, lung 0.113, PBMC -0.049 (brain below lung); detected-gene count alone gives the perfect ordering (Spearman 1.0). By-product kept: the protocol-confound control `scripts/runs/t1_04_protocol_confound_control_20261213.py` (lung-vs-PBMC gap 0.137 vs within-type assay shifts 0.482 / 0.230).
4. *"CLDN5 up under both drugs"*: CFZ line mean is -0.03.

## Reproducibility and earlier runs

**Reproducibility.** Numbers described as from an earlier unarchived run (`audit-20261213-r01..r06`) are superseded by `audit-repro-20261213-r01` or were not reproduced, as stated beside each. Where noted, an output exists only on the author's Drive. Everything else is regenerated from files in `results/`. The step22-step33 logs (concordance, plate effect, inflammatory panel) have no run id; block E of `audit_repro` re-derives the matched-offset and inflammatory numbers from the cached per-cell scores `tahoe_data/scores_cap20.npz`.

Raw data and model weights are not included; `scripts/fetch/` and `toxprobe_pkg/scripts/fetch_tahoe.py` download public inputs. Tests, from the repository root: `PYTHONPATH=toxprobe_pkg/src python -m pytest toxprobe_pkg/tests`. The headline numbers are re-derived by `scripts/runs/audit_repro_20261213_r01.py`; set `AUDIT_REPRO_BASE`, `AUDIT_REPRO_SCORES`, `AUDIT_REPRO_AUDIT` and `AUDIT_REPRO_OUT` to your local copies. The embeddings it reads are produced by `scripts/runs/gf_extract.py` (GPU). Some scripts default to the paths of the machine they ran on; edit those or use the environment variables they read.

## Expressed-gene filters

**Expressed-gene filters differ by run (GSE217898, 24 h), so the counts differ:** `marker-catalogue-20261213-r01` and `barrier-dox-20261213-r01`: CPM > 1 in at least half of samples, **13,184** genes; `psm-robust-20261213-r01`: mean DMSO CPM >= 1 across the 4 lines, **13,760**; `studydesign-20261213-r02`: CPM >= 1 in at least 36 samples, **13,248**. Module sizes follow: 34 detected proteasome subunits in the marker and psm-robust runs, 37 in the study-design run. Cell-line names are written `iPSC_EC1` / `iPSC_EC2` / `PAE1` / `PAE2` everywhere.

## Repository layout

`toxprobe_pkg/` original pipeline and tests (includes unused probe-and-steer experiments `exp1-3`, `patching/`, `steering/`) · `configs/` (7 YAML files, all loaded by `toxprobe_pkg/tests/test_all_configs.py`) · `scripts/{fetch,runs,figures}` (`scripts/superseded` on branch `archive/full-tree`) · `results/<run_id>/` · `notes/` · `literature/` · `metadata/`. Raw data and weights are never committed: fetch scripts only (Tahoe-100M, GSE217898, Wälchli GSE256493, CELLxGENE Census, Geneformer from Hugging Face). `.gitignore` excludes `*.npz *.parquet *.h5ad`.

## Known issues

- `results/gf_run_20261212/` (58 CSV + `results.json`, run 2026-12-12 on Colab; the per-pair and per-well CSVs are on branch `archive/full-tree`) has no original command or log; `PROVENANCE.md` records this.
- Older scripts (`gse217898_score.py`, `shortlist_*.py`, `prolif_*.py`, `make_summary_figure.py`; all but the last on branch `archive/full-tree`) and the step22-step33 logs have no run id.
- Older `results.json` files may carry earlier wording for the evidence levels.
- `toxprobe_pkg/` still contains probe-and-steer experiments that no reported result uses.
- The 22-gene inflammatory panel is ours.
- `LICENSE`: MIT (code only; data and model licences are those of their sources).

## Citations

**Citations.** Well-level non-independence in Tahoe-100M: Huang, arXiv:2611.01604 (the bibliography entry records no author list). Phan (DataXight blog, Dec 2026; hidden well-position effect in Tahoe-100M), DenAdel et al. (*Nature Methods* 2026; pretraining dataset size and diversity for scFMs, doi:10.1038/s41592-026-03120-y), Kedzierska et al. (*Genome Biology* 2025; zero-shot scFMs vs PCA, doi:10.1186/s13059-025-03574-x), Miller et al. (*Nature Biotechnology* 2026; perturbation models vs baselines on calibrated metrics, doi:10.1038/s41587-026-03307-w): full entries in `literature/bibliography.md` §9. Signal-injection detection floors: Qiu & Zhao 2026 (doi 10.64898/2026.08.04.732812). The distinction drawn here between what can be decoded and what has been shown causally is inspired by Srivastava, Krishna, Singh & Singh, *Probing isn't Causality in Molecular Models* (AI4DD at NeurIPS 2026), which studies molecular encoders (Uni-Mol, MolCLR) and uses no single-cell data. Static-embedding baselines on CRISPRi screens: Yanovsky & Chernomoretz (ICBINB-BIO, OpenReview FqezsO78Un). Proteasome feedback mechanism: Steffen et al. 2010 *Mol Cell* (PMID 20932482).

## Reanalysis status

Added 2026-12-24. Well-level inference is withdrawn from the README headline pending a rerun of the code below on the raw Tahoe-100M embeddings (not in this repo).

**Defects found in the well-level code** (`audit_repro_20261213_r01.py`, `detfloor_wells_20261213_r01.py`, `gf_analysis.py`):
1. A "well" was keyed by the plate label (plate-matched pairs) or `plateA/plateB` (dose-matched pairs). The physical well of each drug (drug on a plate) was not recorded, so the two drugs' wells were not identifiable.
2. The same physical well (e.g. bortezomib on plate 1) appears in several well pairs. The pair-level label permutation therefore permuted non-exchangeable units and is anti-conservative.
3. The well bootstrap in `detfloor_wells` resampled pair keys, not physical wells, so its interval does not reflect well-level sampling.

**Fixes:** `scripts/runs/wellstats_20261224_r01.py` (physical well id `drug@plate` for both drugs; bootstrap that resamples physical wells with pair weight = product of multiplicities; exact drug-level label permutation). With five drugs and classes of size 2/2/1 there are 15 distinct assignments, so the smallest attainable one-sided p is 1/15 = 0.067: this design cannot reach p < 0.05 at the well level, whatever the data. `gf_analysis.unit_table` now also returns `plate_a`, `plate_b`. New runs: `audit-repro-20261224-r02` (`audit_repro_20261224_r02.py`, block `B2_shared_well_statistics`) and `detfloor-wells-20261224-r02` (`detfloor_wells_20261224_r02.py`). Regression tests: `toxprobe_pkg/tests/test_wellstats.py`.

**Status of the rerun:** code and tests written; the two r02 scripts have **not** been run on the real embeddings yet, so no r02 numbers exist.

**Superseded results (kept for the record, not for citation):**
| Result | Source | Why superseded |
|---|---|---|
| Well permutation p: trained 0.0062, PCA-50 0.0004, random-init 0.109 | `audit-repro-20261213-r01` block B | pair-level permutation over wells that share physical wells |
| PCA over trained, T = -0.218 vs floor 0.185, p 0.0002, CI -0.32 to -0.14 | `detfloor-wells-20261213-r01` | same permutation scheme; bootstrap resampled pair keys |
| Trained over random-init, T = +0.220 vs floor 0.295, p 0.032, CI 0.014 to 0.50 | `detfloor-wells-20261213-r01` | same |
| Detection floors quoted for the well-level comparisons | same | depend on the superseded permutation null |

The previous script versions are in `scripts/runs/superseded/`. Point estimates (gap_resid, DMSO leakage AUROC, independent-vehicle gaps) and cell-line bootstrap intervals are unaffected by these defects. Earlier wording in this log that says "matched severity" refers to cell-line matching on dose or plate with the lenient activity filter, not to a measured severity match.
