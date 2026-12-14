# DESIGN_NOTE: does bortezomib differ from carfilzomib in endothelium by mechanism, or only by severity?

Run `studydesign-20261213-r02` (script `scripts/runs/studydesign_20261213_r02.py`, outputs `results/studydesign-20261213-r02/`; an earlier run, r01, was wrong and is not included). Design document, not evidence about the answer and not an analysis of anyone's data. The floor-effect reading (CFZ simply less potent, so its effect in the less sensitive cell type falls below detection) is our hypothesis. Numbers marked *run* are in `results/studydesign-20261213-r02/{results.json,power_mde.csv}`; every other number is stated as assumed.

## TLDR
- **Public data cannot settle it, and I can now say how badly.** Signal injection on GSE217898 (4 lines, n=1, BTZ vs CFZ doses 12.5x apart): the smallest crossover recoverable at 80% power is **0.42 log2 in a 34-gene module (0.77 for 10 genes)**. The measured line-to-line spread of the severity-adjusted BTZ-minus-CFZ contrast is 0.39-0.67 log2, bigger than that.
- **Needed:** a dose ladder of both drugs (6 doses each, 2-fold steps) in at least 2 primary cell types, with independent human donors as the replicate unit, bulk RNA-seq with spike-ins at 24 h, ATP viability on the same wells as the severity axis, and one pre-registered crossover test. Donors per cell type: **4 if donor variance is at its floor, about 12 if it is moderate, and no feasible n if it is as large as the line spread.** The first 3 donors per cell type are an internal pilot that measures which regime applies.
- **The one thing that is not identifiable from anything we hold is donor-to-donor variance of the drug contrast.** Everything else is measured or stated as assumed below.

## 0. Why crossover (ML version)
One severity scalar S means every readout is y = f_k(S), the same f for both drugs. Per cell type the drugs are then ordered by S alone, so the cell-type x drug table is rank-1 in ordering: if BTZ > CFZ in lung it must be BTZ > CFZ in brain. In the published figures BTZ > CFZ in both cell types and brain > lung for both, which one scalar reproduces. **A reversal (drug 1 above drug 2 in cell type A, below in B, at matched severity, on a readout that is not severity itself) cannot be produced by a monotone function of one scalar.** Donors are the grouped-CV unit: wells from one donor are not independent, same trap as well-as-unit in Tahoe.

## 1. Variance, from data we hold (GSE217898, 24 h unless stated; module score = mean log2 delta vs same-line DMSO)
| Quantity | Value | Status |
|---|---|---|
| Replicate sd, **random 34-gene baseline** | 0.061 log2 (`sigma_w_random_by_k[34].mean` 0.0606; p90 0.086) | *run*. This is the sd of a **random** 34-gene set, i.e. the noise floor for a module with no biology of its own. It is **not** an upper bound for the real modules |
| Replicate sd, **real modules, inert pair** (aspirin vs cyclophosphamide, same line x time, 7 df) | **PSM 0.107, barrier 0.120, UPRmt 0.092**, ER 0.061 | *run* (`sigma_w_inert_pair`). These are the actual modules the study would test; they are 1.5-2x the random baseline. n=1 per condition, so each also contains any true small difference between the two inert drugs |
| Random-set sd by size, 10-gene / 8-gene / 4-gene | 0.088 / 0.095 / 0.127 (p90 0.132 / 0.136 / 0.200) | *run* |
| Severity measurement sd (S = mean abs delta over expressed genes outside the modules) | 0.056 | measured, same method |
| Severity spread within line across 6 comparator drugs | var 0.0143; reliability 0.78 | measured |
| Generic coupling of a random module to severity | mean slope **-0.78 log2 per unit S** | measured. It is **compositional drift of CPM normalisation**: when many genes rise, the rest fall. Spike-ins remove it |
| Adjusted BTZ-minus-CFZ contrast, per line (PSM module) | +0.21, +0.49, -0.89, -0.03; sd 0.60 (80% CI 0.41-1.35, 3 df) | measured but **not donor variance**: includes the 12.5x dose gap, extrapolation (PI severities fall outside the comparator range in 3 of 4 lines) and the iPSC_EC1 bortezomib non-response |
| Donor x drug sd of the matched-severity offset, **sigma_d** | **unidentifiable at n=1** | scenarios: 0.06 (floor, assumed = replicate sd), 0.20 (assumed mid), 0.60 (line spread, upper) |
| Tahoe cross-line sd of the BTZ-vs-citrate contrast at matched severity | 0.16 z over 50 lines (audit, not recomputed here) | a cross-check on the **null heterogeneity of a same-target contrast across cell types**, in z units, not convertible to log2 |

The Tahoe number matters for design: even for two drugs of the same mechanism the contrast varies across cell types (transporters, subunit expression). A crossover with only 2 cell types is therefore not self-calibrating. Hence the ixazomib-citrate calibration arm in section 3.

## 2. What is detectable (simulation, 1,500 sims per cell, 6-dose ladder per arm, S measured with sd 0.056, arm placement error tau in {0, 0.05, 0.10} S units)
Minimum detectable crossover contrast Delta (log2; cell type A offset +Delta/2, B offset -Delta/2), 80% power, 34-gene module. Left value alpha 0.05 (one readout), right value alpha 0.05/3 (three pre-registered readouts).

| donors per cell type | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|
| sigma_d 0.06 (floor = random 34-gene baseline) | 0.30 / 0.40 | 0.23 / 0.30 | 0.18 / 0.23 | 0.15 / 0.18 | 0.13 / 0.15 |
| sigma_d 0.20 (mid) | 0.68 / 0.93 | 0.53 / 0.65 | 0.40 / 0.48 | 0.35 / 0.40 | 0.28 / 0.30 |
| sigma_d 0.60 (line spread) | 1.85 / 2.50 | 1.43 / 1.83 | 1.10 / 1.35 | 0.93 / 1.10 | 0.73 / 0.88 |

**The floor row uses 0.06, the random 34-gene baseline, as sigma_w. The inert-pair sds of the real modules are 0.092-0.120 (section 1), so the floor row is optimistic. It was not re-simulated at 0.107; by the rule of thumb below the floor-row minimum detectable Delta would grow by up to about 1.8x (0.107/0.06) if fit noise dominated at that n.** The mid and high rows are dominated by sigma_d and barely move.

Rule of thumb that matches the simulation: Delta_min ~ (t + 0.85) x sqrt(2/n) x sqrt(sigma_d^2 + fit noise). A 10-gene module costs about 10-15% more. The single-cell-type main effect (drug 1 vs 2 at matched severity) is more powerful (mid, n=6, alpha/3: 0.35) but is not a mechanism test by itself.

**Reference scale (our data):** the severity-matched barrier gap BTZ vs doxorubicin was 0.27 log2 (run barrier-dox-20261213-r01, thin pass). I use **Delta* = 0.30 log2 (1.23-fold) in a 34-gene module as the target. That is a judgement, not a measurement.**

## 3. Design
**Cell types.** Primary human lung and primary human brain microvascular EC (the two Sawant et al. studied), each from independent donors. Their HBMEC are SV40-immortalised and their HPMEC primary, so lung-vs-brain is confounded with primary-vs-immortalised (their ref 46 says EC proliferative state sets BTZ toxicity). An immortalised HBMEC arm can be added as a third stratum to measure that confound directly. Assumption (not verified): commercial primary lots are often pooled, which would make "replicate" = lot and underestimate sigma_d. Donor-level iPSC-EC lines are the fallback. Optional MM1.S as the on-target reference.

**Drugs and doses (item 2).** Sawant et al.'s 100 nM was chosen for beta-5 inhibition in myeloma cells, not matched toxicity. A ladder fixes that.
- BTZ 6.25, 12.5, 25, 50, 100, 200 nM. CFZ 25, 50, 100, 200, 400, 800 nM, plus 250 nM as the legacy anchor.
- CFZ shifted 2 doublings because the potency ratio is roughly 2.5-4x (their PK-scaling 250 vs 100 nM; MM LC50 13.3 vs 3.3 nM in Maneix 2021).
- **Placement gate, stage 0 (ATP only, 2 donors per cell type, cheap):** each arm must hit the same viability window (about 90% down to 25%) with at least 3 doses in the overlap. If CFZ cannot reach BTZ's severity in lung at 800 nM, that is itself the floor-effect question answered and the matched-severity contrast is not estimable there. Top-dose solubility and off-target limits are not checked here.
- Optional calibration arm: ixazomib citrate (same ladder), as the same-target contrast whose cross-cell-type heterogeneity sets the null for a crossover (the Tahoe point above). Not in their data, so it adds a column.
- DMSO x2 per donor x cell type x time, for independent vehicles (the audit showed shared vehicle inflates similarity).

**Readouts (item 3).** Their paper has protein/functional readouts only (TEER, ATP, SYTOX, LDH, immunoblots, cytokine array). A transcript arm is missing entirely. Here:
- **Severity axis (matching):** ATP viability on the same wells (assumed CV 5-10%, not measured) and transcriptomic S (mean abs delta outside all test modules, orthogonal by construction).
- **Pre-registered mechanism readouts, three:** (a) proteasome-subunit bounce-back module (PSM, a-priori 34 genes, engagement), (b) mitochondrial-protease / UPRmt module (the LonP1 hypothesis; the public test was NULL, so this is a fair test, not a hope), (c) junction/barrier module. Gene lists frozen before data, alpha 0.05/3.
- **Engagement, direct:** cell-based proteasome activity (chymotrypsin-, trypsin-, caspase-like = beta5, beta2, beta1) because nobody has measured beta5 occupancy in endothelium and their ref 56 says CFZ beta5/beta2 co-inhibition is the drug-specific candidate; transcript bounce-back is uniform across PSMB1-7 and cannot show it.
- Bulk RNA-seq with ERCC spike-ins at 24 h (the compositional drift above). Collect adherent and floating cells or record the split. Secondary 6 h on the 3 middle doses to see response before death. **Pair the 24 h endpoint with a 15 h readout** (the time point at which Sawant et al. see IRE1a-CHOP, cleaved caspase-9 and the mitochondrial changes peak): a 15 h read comes before the top of the 6-dose ladder is dominated by dead and floating cells, which avoids survivorship bias at the highest doses at 24 h.
- Exploratory only: ER module (DDIT3 etc.), TEER on the same donors.

**Crossover test (item 5).** Per donor, fit y = a + b x S_obs + m x 1[CFZ] on the 12-13 ladder points; m is that donor's drug offset at matched severity. Then Delta = mean(m, lung) - mean(m, brain), Welch t across donors. Same-sign offsets in both cell types is the "one scalar plus potency" outcome. A common bias from arm misplacement cancels in Delta (it enters both cell types with the same sign), which is why the crossover is the robust contrast and the main effect is not.

**Severity-matching precision (item 4).** With a ladder, arm placement error tau up to 0.10 S moved the minimum detectable Delta by at most 0.025 log2 (simulation, all scenarios). A single-dose-per-drug design (what the public data is) has bias beta x epsilon, and to keep it under a quarter of Delta needs |epsilon| <= 0.25 Delta / |beta|: for Delta 0.3 that is 0.24 (beta 0.31, PSM comparator slope), 0.10 (beta 0.78, generic drift), 0.06 (beta 1.26, barrier). The existing BTZ-minus-CFZ severity gaps were -0.09, +0.22, -0.41, -0.11. So a single-dose matched design must be matched to better than ~0.06-0.10 S units, 2-4x tighter than what exists; a ladder removes the requirement. Severity reliability 0.78 attenuates the fitted slope by about 0.2; the ladder spans a wide enough S range that this costs little.

**Sample size.** Sourcing 12 independent primary human brain microvascular endothelial donors is scarce and cost-prohibitive (which is why labs pair primary HPMECs with SV40-HBMECs), so the 12-donor row is a statistical upper bound, not a routine bench protocol. Libraries per donor per cell type per time: 6 BTZ + 6 CFZ + 1 anchor + 2 DMSO = 15. Two cell types, 24 h: 90 libraries per 3 donors, 180 at n=6, 360 at n=12 (plus the 6 h subset and the calibration arm if used).
- **Internal pilot:** run 3 donors per cell type, estimate sigma_d from the pooled within-cell-type variance of m (4 df, effect size untouched). 80% upper bound is 1.9x the estimate at 4 df, 1.65x at 6 df. Choose n from the table using that upper bound; the effect-blind re-estimate inflates type I error slightly.
- **Targets for Delta* = 0.30:** floor regime n=4, mid regime n=12 (0.30 at alpha/3, 0.28 at alpha 0.05), high regime not reachable at n<=12 (0.88 at n=12), meaning the study as designed cannot answer and the pilot says so after 90 libraries rather than 360.

## 4. What this design still cannot resolve
1. **A crossover rules out one scalar, not a low-dimensional distress.** Two latent axes with different cell-type loadings reproduce a reversal on a single readout. Partial guard: reversal on two independent readouts in opposite directions, and ixazomib calibration.
2. **Differential intracellular exposure looks like mechanism.** CFZ is a P-gp (ABCB1) substrate and BTZ a poor one (PMC3473138, not re-read here); brain EC express efflux transporters. A BTZ-over-CFZ offset in brain could be exposure, not target biology. Needs a plus/minus P-gp inhibitor arm in brain and ideally intracellular drug (LC-MS). Not in the base design.
3. **Transcript is not their phenotype.** A module crossover says the cell responds differently at equal severity. It does not say TEER loss or CASP8-dependent death differs. Linking needs TEER and death-mode readouts on the same donors.
4. **sigma_d is a scenario, not a number**, until the pilot. The 0.06-0.60 range moves the required n from 4 to infeasible. Replicate sd is an upper bound from inert drugs; with n=1 data it cannot be separated from donor variation.
5. **f(S) is assumed linear within the overlap window.** Curvature is not estimable from the 8 single-dose drugs we hold. Needs the ladder, and a quadratic term as a sensitivity fit.
6. **Matching on a severity that is itself readout-correlated** can absorb real mechanism (transcriptomic S overlaps biology); ATP is the cleaner axis but its noise is assumed.
7. **Multiplicity and module choice:** three modules fixed in advance; anything else is exploratory.
8. **Time and dying cells:** 24 h cells that are dying or floating bias bulk RNA; the 6 h arm helps, not fixes.
9. **Primary-vs-immortalised and donor availability** (section 3) may limit n before statistics do.
10. This design describes an experiment someone must run. Nothing here is evidence about the answer.
