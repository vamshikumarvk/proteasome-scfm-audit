# toxprobe — white-box localization of coupled organelle stress in a single-cell foundation model

Audits whether a single-cell foundation model internally represents a drug-induced
**coupled** multi-organelle stress state (ER + mitochondrial ROS + proteotoxic together)
while its output-level readout misses it in a cell type the readout never saw.

Design doc, with the hypotheses, metrics, baselines, controls and refutation criteria:
**Silent bio-toxicity: experiment design**.

## Status

`pytest` is green (72 tests) and all four experiment scripts complete on CPU in seconds.
The **real Tahoe path is wired**: `data/tahoe_real.py` reads the actual sparse parquet
layout, `models/geneformer_tokenize.py` implements Geneformer's rank-value encoding, and
`scripts/preflight_tahoe.py` plus `notebooks/exp1_tahoe_colab.ipynb` run experiment one.
The whole path is validated against a schema-faithful mock; **no real run has happened
yet**, because it needs the Tahoe download and the Geneformer checkpoint.

The synthetic adapter is a generative model of the hypothesis, not evidence for it. A
positive result there proves the plumbing, nothing else.

## The label is not what the design said, and this is why

Tahoe-100M contains **no proteasome inhibitor other than bortezomib, ixazomib and
ixazomib citrate**. MG-132, epoxomicin and lactacystin are absent, and a search of the
target annotations for PSMB returns only those three compounds. The design required the
coupled-stress positives to come from a proteasome inhibitor *outside* the evaluated
pair, so that scheme cannot be run.

What replaces it: positives are selected by **module score across all non-evaluated
drugs**, and the data decides which compounds produce coupled cells. This is defensible
because experiment one's claim is cross-tissue generalisation, whose binding constraint
is that **cell lines** are held out, not drugs — the drug hold-out was protecting the
twin-drug contrast and the patching experiment, which are different claims. Bortezomib
and ixazomib still never enter probe training, so the twin evaluation stays out of
distribution.

Two costs travel with every number produced this way:

1. The positives are **mechanism-heterogeneous**, so the claim is "a coupled
   multi-organelle stress direction", *not* "the proteasome-inhibitor stress program".
2. "Elevated on all three axes" may simply mean **dying**. `exp1` reports
   `abs_cosine_with_severity_direction` against a label built from library-size collapse
   and mitochondrial fraction alone. If the coupled direction is collinear with it, the
   probe is a severity detector and the specificity claim is refuted. That is a result,
   not a problem to tune away.

## Three controls from the NeurIPS 2026 workshop sweep

Added after a review of NeurIPS 2026 workshop prior art. None of
them blocks a run; each one stops a result being misread.

**Escapers — `data/escapers.py`.** In sci-Plex, 84–85% of drug-treated cells mount no
measurable transcriptional response, and the baseline programs predicting which cells
escape are cell-line specific (cross-line signature correlation ≤ 0.19). Two
consequences: a cell the drug did nothing to cannot be in coupled stress, so a high
escaper fraction means the positives are mostly label noise; and worse, cell-line-
specific escape is a ready explanation for cross-cell-line transfer failure that has
nothing to do with the model's representation. So the escaper fraction **per cell line**
is reported in the cheap gate, before any AUROC, and transfer is reported twice — over
all cells and **within responders only**. If the two disagree, the responder-only number
is the one about representation. The responder test is calibrated on the vehicle cells'
own distances, which fixes the false-responder rate at a stated level instead of a
guessed distance.

**Preprocessing recipe — `models/recipe.py`.** Changing any one preprocessing step
replaces 86% of a cell's nearest neighbours, and a mismatch between the fitting recipe
and the inference recipe **drops accuracy to chance**. So the recipe is a content-hashed
fingerprint stored beside every probe, and `assert_same` raises — not warns — across a
mismatch. Without it a transfer result at chance cannot be distinguished from a pipeline
bug, and the bug is the more likely of the two. The vocabulary and median dictionaries
are identified by content, so a re-released pickle under the same filename is caught.

**Evidence levels (`models/recipe.causal_rung`).** Not decodable / linearly recoverable /
causally accessible / pretraining-specific causal. These four levels are defined in this
project and are not a published standard; the split between decodability and causal
accessibility follows Srivastava, Krishna, Singh & Singh, *Probing isn't Causality in
Molecular Models* (AI4DD at NeurIPS 2026), which studies molecular encoders, not
single-cell models. Level 1 needs the probe to beat chance **and** the simple baseline
**and** the random-init backbone. Experiment one performs no intervention, so it cannot
go above level 1 whatever the AUROC; levels 2 and 3 need experiments two and three.

## Two more method findings, folded into exp2 and exp3

**Joint patching is the headline, not single-site scans — `patching/joint.py`.** Single-site
patching cannot establish an interaction between components: the miss is ~30% of the
hypothesis class at two sites and ~71% at five, and joint two-site patching beat
single-site in 171 of 185 runs (arXiv:2611.39166). That matters concretely here, because
the coupled-stress story *is* an interaction claim — if the proteotoxic, ISR and oxidative
arms route through separate components, every single-site patch looks weak and the
mechanism reads as diffuse. `transport_contrast` returns the four measurements that
separate an additive effect from a real interaction (clean target, A, B, A+B) with
bootstrap CIs over pairs.

Two things that came out of building it:

- `joint_beats_single` and `super_additive` are **different claims and can disagree**. A
  joint patch can beat the better single site while still being sub-additive, meaning the
  sites are redundant rather than interacting. The first version reported only whichever
  fired first, which hid the sub-additivity; both are now reported separately and both
  appear in the verdict text.
- **A full residual write at layer L makes every downstream patch a no-op**, because the
  target pass reproduces the source pass from there on. So *every* pair of `resid` sites is
  degenerate and its joint NPE collapses to the earlier site's. Pairing them would
  manufacture a tidy "no interaction" result out of the architecture. `non_nested_pairs`
  excludes them and the scan reports what it skipped; a `resid`-only component list is
  flagged as unable to support a joint claim at all. Found by a test that expected a
  two-site patch to differ from its singles and got bit-identical numbers.

**The probe direction is not the steering direction — `steering/steer.py`.** The best
probing direction was not the best steering direction in 59 of 60 layer × model × concept
combinations, with steering favouring the **mean difference** over the probe's discriminant
(arXiv:2611.19499). The reason isn't mysterious: a discriminative probe may point along
whatever axis best *separates* the classes, including directions that suppress nuisance
variance, while steering needs the direction that *moves* the representation between
classes. They coincide only under isotropic within-class covariance, which a residual
stream is not. So exp3 sweeps both, picks the primary by which one actually steers, and
**a null is reportable only when every real direction fails** — a null along the probe
direction alone is a known artefact.

## The five gate controls added 2026-12-09

Folded into the modules that already covered the ground, not a new script.

**The pair is bortezomib versus PLAIN ixazomib, on plates 1/2/3.** Same three doses,
same vehicle, same pooled cell lines, so plate and dose are matched by construction.
Ixazomib **citrate** on plates 10/11/12 is a separate, labelled **cross-plate
replication arm** (`data.replication_samples`; `batch_control_samples` is the deprecated
alias). It is a replication, not a control: it changes plate **and** formulation at
once, so a difference between the arms cannot be attributed to either. What it does buy
is the only strictly well-disjoint evaluation available here, and `exp1` reports the
plates 1-3 ixazomib -> plates 10-12 citrate transfer number under
`cross_plate_replication`. **The arm is fetched together with the vehicle wells of its
own plates** (`plan_samples(..., include_replication=True)`, the default): the floor and
the escaper test are defined against vehicle cells of the same line *and* plate, so
citrate conditions without them come back `scorable: false` -- correct, but not the same
as "did not move". If those vehicle wells are absent the plan warns and
`replication_scorable` is False; the primary run is not blocked, because it does not need
the arm.

**The primary split stays the cell-line hold-out, with a zero-shared-well guard beside
it.** `experiments/common.assert_zero_shared_wells` raises -- never warns -- if a well
appears on both sides of an evaluation. It is a guard, not the split: cell line is nested
*inside* the well in Tahoe, so the primary hold-out shares wells with training by
construction and correctly so. The guard belongs on the cross-plate arm, which is the one
evaluation that can be well-disjoint. The reason it exists at all is that cell lines
sharing a well are not independent observations: ~35% of what two halves of a well share
is not reproduced by a replicate well (Huang, arXiv:2611.01604, checked).

**Four arms, scored separately, never summed** (`data/gene_sets.arm_sets`): ER/UPR,
NRF2 oxidative (`SOD2 HMOX1 NQO1 GCLM NFE2L2 TXNRD1`), mitochondrial (OXPHOS subunits,
with the mito *fraction* reported beside the arm rather than inside it), and generic HSP
as the control. No composite is computed, deliberately: HSPA5 goes up under bortezomib
and down under ixazomib in 7 of 9 matched conditions, so a sum partly cancels. The ER
list is the standard PERK/ATF6/IRE1 marker set -- it is **not** attributed to the
Sawant/Mandal paper, which contains no RNA-seq and so cannot supply a gene list. The
severity baseline's cosine against **each** arm comes with them, because "elevated
everywhere" may mean "dying".

**Escaper and responder fractions per cell line**, and now per cell line x drug too
(`escaper_report`). Escape is cell-line specific, so the pooled per-drug number can look
moderate while one line sits near 100%, and that line is where a transfer failure comes
from.

**The DMSO noise floor is derived from our own plates 1-3 vehicle wells**
(`label_feasibility.dmso_noise_floor`): split the vehicle cells of each (line, plate)
into random halves, take the absolute arm-score shift, and express every treated
condition as a ratio to the median of that null; the floor is the 95th percentile of the
null ratios. Two caveats travel with it. The vehicle cells being split share a well, so
this is a **within-well** floor and optimistic. And the **1.22 attributed to bioRxiv
2026.10.02.754788v1 is not in that preprint** -- the paper is real (Tran Thai Huu Loc and
Nguyen Thi Van, "How many cells resolve a perturbation direction?") but reports per-cell
noise variance near 1.0 and no 1.22, so nothing in the code or output cites it.

**ER versus mitochondrial correlation per lineage, partialling out the HSP arm**
(`arm_coupling_report`). A raw ER-mito correlation is partly just "this cell is
stressed"; holding the generic chaperone arm fixed is what makes the coupling claim
organelle-specific. One finding from building it: the **raw partial correlation
under-corrects**, because the 12-gene HSP arm is itself a noisy measure of the generic
factor. On purely generic simulated data the raw partial still came out at 0.66 against a
raw correlation of 0.99. So each arm's split-half reliability is estimated and the
reported verdict uses the **reliability-corrected** partial correlation, with the raw one
beside it.

Everything above prints as one table, `gate_summary_table`, from both
`scripts/preflight_tahoe.py` and `exp1_probe` -- cells and unique wells per drug and
split, per-cell-line escaper fractions, the floor and the fraction of conditions clearing
it, and the ER-mito correlations. `runs/mock_gate_summary.txt` is that table rendered on
**mock** data, to show its shape; no real Tahoe run has happened.

Plate 13 has no logic anywhere: it is not in the plates this project uses.

## Run the gate before spending any compute

`coupled_cell_census` is expression arithmetic — no model, no GPU — so it costs minutes
and can refute the experiment before a single activation is extracted. `exp1_probe`
refuses to extract unless it passes, and `--no-gate` exists only to inspect a known
failing dataset.

```bash
python scripts/preflight_tahoe.py --config configs/tahoe100m.yaml --out runs/tahoe
```

Three ways it says stop, each a reportable finding rather than a failure:

| Verdict | Meaning |
|---|---|
| `UNTRAINABLE` | No non-evaluated drug produces a coupled cell. The coupled label is not realisable in this dataset. |
| `UNDERPOWERED` | Too few positives; the CIs will not separate from the baselines. |
| `UNTRANSFERABLE` | Positives in too few cell lines to hold any out, so the transfer claim cannot be made even though a probe would fit. |

## The well is the sample, which changes what a split means

Tahoe has no `well` column. One sample is one drug at one dose on one plate, with ~50
cell lines **pooled inside that single well**. So:

- Holding out a well holds out a whole `(drug, dose)` arm, because no second independent
  well of the same drug-dose exists on the same plate. `well_inflation` therefore
  measures drug-dose-arm inflation, not replicate-well inflation, and should be reported
  under that name.
- Cell line is nested **inside** the well rather than crossed with it, so cross-cell-line
  transfer costs no wells and both splits can be done at once. This is the one piece of
  luck in the layout.
- The ixazomib-citrate arm on plates 10–12 is the only true plate-disjoint replication of
  the dose axis, which is why it is a batch control in the config rather than an extra.

## Two analyses

- **Tahoe-100M** — bortezomib vs ixazomib in Tahoe-100M (`configs/tahoe100m.yaml`).
  Both drugs sit on the same three plates at the same three doses (bortezomib
  `smp_1555/1651/1747`, ixazomib `smp_1569/1665/1761`, 319,910 cells), so dose and vehicle
  are matched by construction. Two caveats that belong in any write-up: ixazomib is a
  reversible boronate like bortezomib, so this pair does *not* reproduce the
  reversible-vs-irreversible contrast of the original premise; and Tahoe is cancer lines
  only, so the cross-cell axis is tissue of origin, not tumour-vs-vasculature. HA1E in the
  LINCS matched set (normal kidney epithelium) is the only non-cancer proxy available.
- **Endothelial transfer** — the Tahoe probe, frozen, applied to bortezomib vs carfilzomib in
  GSE217898 (`configs/gse217898_endothelial.yaml`). Bulk, ~72 samples, evaluation only. This is
  an extension test, not a replication of the Sawant experiment: that work produced no
  RNA-seq and used different (microvascular) cells.

The drug pair is a config field everywhere — loader, pairing, evaluation — so a new pair is
a one-line change and never a code change.

## Quick start

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -q                 # 10 tests, CPU, a few seconds

# the whole pipeline on synthetic data
PYTHONPATH=src python -m toxprobe.experiments.exp1_probe  --config configs/smoke.yaml
PYTHONPATH=src python -m toxprobe.experiments.exp2_patch  --config configs/smoke.yaml
PYTHONPATH=src python -m toxprobe.experiments.exp3_steer   --config configs/smoke.yaml
PYTHONPATH=src python -m toxprobe.experiments.exp4_transfer --config configs/smoke_transfer.yaml \
    --probe runs/smoke/frozen_probe.npz

# the two controls that decide whether a Tahoe result means anything
PYTHONPATH=src python -m toxprobe.experiments.exp1_probe --config configs/smoke_masked.yaml   # label genes masked
PYTHONPATH=src python -m toxprobe.experiments.exp1_probe --config configs/smoke_randinit.yaml # untrained backbone
```

## Layout

```
configs/                     one YAML per run; nothing is hardcoded in the scripts
  default.yaml               annotated reference config
  tahoe100m.yaml             Tahoe-100M analysis (needs the dataset fields filled in)
  gse217898_endothelial.yaml transfer test, evaluation only
  smoke*.yaml                synthetic runs, incl. the masked and random-init controls
src/toxprobe/
  config.py                  YAML -> frozen dataclasses
  data/
    interface.py             CellBatch + PerturbationDataset: the only data contract
    synthetic.py             runnable stand-in; bakes in the effect, so it proves plumbing
    real_adapters.py         h5ad (generic), LINCS, Tahoe, GSE217898 — stubs + open questions
    gene_sets.py             GO scoring, the coupled label, and the gene-masking control
  models/
    backbone.py              Geneformer / scGPT / toy wrappers; Point(kind, layer) hook sites
    hooks.py                 capture, patch and steer through one mechanism; gene matching
    extract.py               one forward pass, cached activations, GPU never touched again
  probes/
    linear.py                low-capacity probes; .direction is what steering adds
    metrics.py               AUROC, group bootstrap CIs, cosine, orthogonalization
    baselines.py             raw expression, PCA, gene-set score — the comparisons that matter
  patching/patch.py          counterfactual pairing, NPE, layer/head scans, random controls
    patching/joint.py         joint multi-site patching, the four-point transport contrast,
                              nesting detection and the reporting checklist
  steering/steer.py          alpha sweep, matched-norm random control, validation-chosen alpha
  experiments/
    exp1_probe.py            H1: internal vs output readout, + baselines and controls
    exp2_patch.py            H2: where the drug divergence is mediated
    exp3_steer.py            H3: does steering fix transfer, and what does it cost
    exp4_transfer.py         frozen probe applied to a second pair in a second dataset
tests/test_smoke.py          correctness properties, not just "it ran"
```

## Three things to know before trusting a number

1. **Gene-matched patching caps the effect.** Geneformer positions are expression ranks, so
   position *i* is a different gene in a different cell and positional patching is unsound.
   Patching is matched by gene, which means only the shared vocabulary can be written: in
   the synthetic run two paired cells shared ~30% of their top tokens, and patching the
   final residual stream — which must transfer everything — reached NPE 0.30, not 1.0.
   Compare `npe_relative_to_ceiling`, never raw NPE, and always report `matched_fraction`.
2. **The stress label is derived from the input the model reads.** There is no wet-lab
   transcriptomic ground truth for this mechanism, so a probe that does not survive
   `mask_label_genes: true` has shown nothing.
3. **The label is the data-derived consensus signature, not GO, and HSPA5 is not the
   signal.** BiP induction under proteasome inhibition is inconsistent, BiP is in neither
   cross-inhibitor consensus signature, and its sign is not the sign of ER stress — the
   observed bortezomib-up / ixazomib-down flip is most likely occupancy kinetics. Primary
   label: the 12-gene cross-PI and 11-gene bortezomib consensus sets, as *signed* module
   scores. GO sets are secondary with the Jaccard matrix reported; Hallmark UPR and
   Hallmark ROS are excluded for named reasons (see `data/gene_sets.py`).
   `data/direction_report.py` still runs first, to catch sign-discordant sets.
4. **Cell cycle is a specific confound here.** Proteasome inhibition arrests the cycle, so
   phase leaks into any stress probe; phase, S and G2M scores come through the loader as
   per-cell covariates.
5. **Splits hold out wells; CIs group over cell lines and plates.** The well explains
   30–35% of reproducible variance in Tahoe, so same-well evaluation inflates AUROC by
   0.2–0.4. `well_inflation` in the exp1 output reports within-well against across-well.
6. **Dose is perfectly confounded with plate** in the six Tahoe samples, so dose–response
   is also a plate claim. The ixazomib citrate arm on plates 10–12 is the free fix and is
   in `configs/tahoe100m.yaml` as `batch_control_samples`.
7. **The headline number is trained minus random-init**, not trained alone, and the probe
   must also beat the nuisance-covariate and perturbation-blind baselines.

## Four bugs worth not reintroducing

- Gene matching once truncated every pair to the batch's *smallest* overlap, so the headline
  patching effect shrank as batch size grew. Rows are padded and masked now, and
  `test_gene_matching_is_batch_size_invariant` pins it.
- Control-gene-matched scoring once drew control genes from the other stress axes, so a
  genuinely coupled cell had its signal subtracted away and the coupled label stopped
  firing. The union of all axis sets is excluded from the control pool.
- `load_gene_sets` had no `consensus` branch, so `configs/tahoe100m.yaml` — which sets
  `source: consensus` — fell through to the placeholder sets. The Tahoe analysis would have run on
  placeholder gene lists while reporting itself as the consensus label. Unknown sources
  now raise instead of falling back.
- The configured vehicle list was never passed to `coupled_stress_labels`, which fell
  back to its default `("DMSO", "untreated", "vehicle")` while Tahoe spells it `DMSO_TF`.
  No stratum had a vehicle arm, every stratum silently used *itself* as the reference,
  and the robust-z label became a whole-stratum z — the exact definition the design
  rejected as unstable, substituted without a word in the output. `resolve_control_drugs`
  now resolves the spelling and raises when nothing matches.
