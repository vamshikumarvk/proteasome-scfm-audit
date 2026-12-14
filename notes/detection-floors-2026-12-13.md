# Detection floors for the negative results (signal injection)

Run `detfloor-20261213-r01`. Script `scripts/runs/detfloor_20261213_r01.py`; numbers in `results/detfloor-20261213-r01/results.json`. Cloud CPU, ~2 s. Same idea as Qiu & Zhao 2026: inject a known effect, run the ORIGINAL pass rule, report the smallest effect passed with 80% power. Null world = random gene sets / random genes / unit bootstrap, so the floor already contains the data's own noise. Aortic/iPSC endothelium, n=1 per cell, our analysis, not Sawant et al.'s.

ML framing: a null result is only informative with a recall number. delta80 is the recall-at-80% effect size of the test that returned "no".

## Floors
| # | Negative | Floor (80% power) | What the real data needed | Safe wording |
|---|---|---|---|---|
| 1 | LonP1/UPRmt BTZ>CFZ (10-gene module, rule a,b,c) | **0.26 log2** (0.34 if BTZ acts in only 3 lines, since iPSC_EC1 is a BTZ non-responder). Power 0.64 at 0.2, 0.92 at 0.3 | observed mean D -0.26; the module would have needed +0.47 more to pass | "No BTZ-over-CFZ excess in the UPRmt module of >=~0.3 log2 (1.2-fold) beyond random gene sets, at 2 nM vs 25 nM, 4 lines, n=1." Smaller or dose-dependent effects are not excluded |
| 2 | Marker 'generic' verdicts, single gene, 24 h | BTZ **0.95 up / 0.76 down**; CFZ **1.22 up / 0.92 down** log2 *beyond the comparator ceiling* (about 1.7-2.3-fold). Similar across expression quartiles (0.84-1.32) | per gene in results.json (e.g. HSPA5 BTZ needs +0.40 up / 0.54 down; CASP8 +0.27 up; ICAM1 +0.40; MLKL +0.27; TJP1 BTZ down 0.77; CLDN5 up 1.81) | "No PI-specific excess of ~1 log2 or more over the non-PI comparators in >=3 of 4 lines." A single-gene 'generic' means only that a large specific effect is absent |
| 2b | Same, module-level | 10 genes: BTZ 0.40 up / 0.23 down, CFZ 0.54 / 0.26. 34 genes: BTZ 0.27 / 0.13, CFZ 0.38 / 0.12 | | A module reads out 3-8x smaller margins than a gene: this is why only the 34-subunit module could be called |
| 2c | 72 h, 3 lines | 0.83 up / 0.90 down (BTZ), 1.37 / 1.12 (CFZ) | | 72 h is weaker still |
| 3a | Cell-type ranking (3 types) | **Not an effect-size floor: p_min = 1/6 for any effect** (n=4 gives 1/24). Analytic | | "A 3-type ordinal key cannot reach p<0.05 whatever the effect" |
| 3b | Protocol-confound control t1_04, B_load | Smallest between-type gap that passes the control at 80%: **lung vs PBMC 0.44**, mixed brain vs PBMC 0.85, mixed brain vs lung 0.99. Observed gaps 0.137 / 0.18 / 0.046 | | "Between-type B_load gaps below ~0.4-1.0 cannot be separated from protocol shift; ours were 0.05-0.18." Sampling-only floor was 0.07-0.31, so protocol shift dominates by 3-10x |
| 3c | Same, Walchli brain | **Not computable**: one assay, within-type shift untestable | | Brain-vs-anything claims on Walchli cannot pass this control by construction |
| 3d | Other scores | B_ratio lung/PBMC 0.58, brain/lung 1.16; stress 0.94-1.27; gene count >1.5 (no gap in range passes) | | gene count and stress cannot support any ranking |
| 4 | PCA beats trained, well level | **Not computed.** Embeddings are 1.35 GB per arm plus tokens; this was the skippable item | the audit already measured the batch floor: DMSO-vs-DMSO trained-minus-PCA margin +0.135 vs +0.112 on the drug pair | Claim stays as the audit stated it: the margin is within the pure-batch floor |

## Method details and caveats
- Item 1: 5,000 random 10-gene sets from expressed genes; delta added to BTZ-minus-CFZ per line; rule = >=3/4 lines D>0, mean D>0, mean D >= 95th pct of random-set means (threshold 0.206). False pass rate at delta 0: 0.048 (calibrated). Agrees with the earlier sibling number (0.30 main-effect, k=10), which used a different severity-adjusted statistic. The 0.77 crossover number is a different test (needs a cross-line reversal) and is not the LonP1 floor.
- Item 2: for each expressed gene (13,184 at 24 h) the margin mu needed to pass in >=3 lines was computed from the observed data; delta80 is the 80th percentile of that distribution over all genes, treating genes as null. Genes truly moved by drugs inflate it slightly, so it is mildly conservative. Margin is applied uniformly to all lines.
- Item 3: group means here are cell-pooled with a unit (dataset|donor) cluster bootstrap, 1,000 draws; the original run used dataset-weighted means (lung 0.113 there, 0.043 here), so absolute gaps differ but the control's logic does not. The shift distribution is biased upward with small assays, so these floors are conservative. 'Assay' mixes assay, dataset and donor.
- Not done: dataset-cap rerun, Rule A, PCA-50 and random-init for the ranking (never run on purpose).

## Item 4 result (run detfloor-wells-20261213-r01, Colab, 2026-12-13 23:51 UTC; output stored only on the author's Drive)
Well level, layer 17 raw, 30 well pairs (9 same, 21 cross). Gap_resid: trained 0.488, PCA-50 0.706, random-init 0.268 (well-averaged, so higher than the cell-line-level +0.329/+0.455; not comparable in size).
- Trained minus PCA: T = -0.218, floor (80% power) 0.185, perm p 0.0002, well-bootstrap CI [-0.32, -0.14]. Observed exceeds the floor: PCA > trained is detectable and holds at the well level.
- Trained minus random-init: T = +0.220, floor 0.295, perm p 0.032, bootstrap CI [0.014, 0.50]. Observed is BELOW the floor: a trained-over-random edge of this size is borderline at 30 well pairs; "comes from pretraining" is supported in direction, not tightly.
- Caveat: pair-level permutation is anti-conservative (pairs share wells); the well bootstrap is the check and agrees for PCA.
