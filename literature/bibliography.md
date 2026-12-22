# Consolidated bibliography

Compiled 2026-12-11 and extended 2026-12-14. Fields that were not recorded or checked are marked
`[unverified]`; the main gaps are collected in §8.

Project framing: **can single-cell foundation models tell mechanism from distress?** A mechanistic
reliability audit of Geneformer V2-316M on Tahoe-100M, not an AI-safety paper. Biology entries carry
an ML-side gloss.

---

## 1. Nearest prior art — the papers that constrain what we can claim is new

1. **Kendiukhov, I.** *Sparse autoencoders reveal organized biological knowledge but minimal
   regulatory logic in single-cell foundation models* `[title paraphrased]`.
   arXiv:2603.02952 (v1, 3 Mar 2026). Preprint.
   → The SAE atlas on the exact checkpoint we audit (Geneformer V2-316M, 18 layers, d=1152); supplies
   our null hypothesis (92% of CRISPRi knockdowns move some feature but only 6.2% of TRRUST TFs
   show target-specific response) and the fact that ER stress appears only as a supplementary label.

2. **Kendiukhov, I.** *Causal Circuit Tracing Reveals Distinct Computational Architectures in
   Single-Cell Foundation Models*. *Bioinformatics* 42(7):btag379, published 15 Jun 2026, corrected
   10 Jul 2026. arXiv:2603.01752.
   → The closest thing to causal intervention in an scFM, and explicitly *not* activation patching:
   it zero-ablates one SAE feature and re-encodes downstream, so cross-condition patching stays open;
   also our source for "65.5–89.4% of recovered edges are inhibitory, 80.5% unvalidated".

3. **Kendiukhov, I.** *Causal intervention validation of gene regulatory signals in scGPT*.
   *Journal of Biomedical Informatics* 180:105080, Aug 2026 (online 3 Jul 2026).
   doi:10.1016/j.jbi.2026.105080.
   → Peer-reviewed activation patching in an scFM, so the *technique* is no longer novel; its
   honest-negative structure (perturbation-transfer AUROC ≈ 0.50) is the template our results section
   should match.

4. **Kendiukhov, I.** *Multi-Dimensional Spectral Geometry of Biological Knowledge in Single-Cell
   Transformer Representations*. arXiv:2602.22247; PubMed 42527907.
   → Purely observational residual-stream geometry (no ablation, steering or patching) — cited to show
   that geometric claims about scFM states exist but carry no causal leg.

5. **Kendiukhov, I.** *Attention in single-cell foundation models reflects co-expression, not
   regulatory signal* `[paraphrased title]`. PMC13390336; arXiv:2602.17532; journal version likely
   *PLOS One* doi:10.1371/journal.pone.0352924 `[unverified link between the two]`.
   → The field's most consequential negative: attention edges add −0.0004 to −0.002 AUROC over
   gene-level baselines across 559,720 pairs, and it explicitly does **not** evaluate the
   residual stream — i.e. it covers the ground this audit works in.

6. **Zhang, Yang & Li** (Westlake Univ. / Shandong Univ.). *Do single-cell foundation models need 512
   dimensions for one number?* arXiv:2611.40040, Nov 2026. Preprint, read in full.
   → On Geneformer-V2 itself: a linear probe reaches R² = 0.87
   at layer 5 while swapping along probe directions transfers 0.23% of the output difference, less
   than a random 3-D subspace. Demotes our exp3 steering null to a replication, and sets the severity
   baseline we must report (log detected-gene count + coarse cell type reproduces 85% of the model's
   function beyond cohort means).

7. **Yanovsky & Chernomoretz.** *When perturbation queries fail: static gene and protein embeddings
   outperform simulated scFM perturbation responses*. ICBINB-Bio **and** AI4DD, NeurIPS 2026
   (cross-listed poster, 11 Dec 2026). <https://neurips.cc/virtual/2026/161171>.
   → "Hidden states know more than the output head" is already published for scFMs, so it is our
   cited premise, not our discovery; CRISPRi only, no drugs, no Tahoe, no patching.

8. **Srivastava, Krishna, Singh & Singh.** *Probing isn't Causality in Molecular Models*. AI4DD at
   NeurIPS 2026; bioRxiv, 13 Oct 2026. <https://neurips.cc/virtual/2026/161132>.
   → Publishes our exact experimental logic (probe → edit the scalar at an intermediate block →
   independent later readout, against matched random directions and architecture-matched random
   encoders) on molecular encoders, and motivates the split between decodability and causal accessibility (see §7).

9. **`[authors not recorded]`.** *Interpretable latents do not imply causal biosecurity use*.
   ICBINB-Bio at NeurIPS 2026. <https://openreview.net/forum?id=H6XBc2G01s>.
   → The same claim shape in another modality (SAE coordinates in METAGENE-1 hold in-distribution,
   go to near chance at a low-FPR operating point under taxonomic shift); source of the
   operating-point discipline we copy — report low-FPR performance, not only AUROC.

10. **Yanovsky & Chernomoretz.** *Dissecting and Steering Cell Identity in a Single-Cell Foundation
    Model Using Sparse Autoencoders*. ICLR 2026 workshop (Gen²).
    <https://iclr.cc/virtual/2026/10013713>.
    → Steering an scFM works — but for *cell identity*, via SAE features, in AIDO.Cell; cite for
    "steering works when the target is identity", which is why a stress-program direction is distinct.

11. **Pedrocchi et al.** `[author list unverified]`. ETH Zurich SAE/steering study on scFMs. bioRxiv
    10.1101/2025.10.22.681631 (v2). Preprint.
    → The only prior real steering result in scFMs (clamping batch-correlated features at layer 6);
    its authors call steering "not robust enough", and it reports that **pre-trained Geneformer was
    excluded for poor SAE reconstruction** — the reason we use probes, not SAEs, as the instrument.

12. **interpreTFM** `[authors not recorded; code: maiziezhoulab/interpreTFM]`. PMC13826332; bioRxiv
    10.64898/2026.11.16.767062 (v2, Nov 2026). Preprint.
    → Sets the re-init control bar: re-initialised scGPT and Geneformer SAEs label concepts about as
    well as trained ones, and held-out-gene concept F1 is 0.01–0.12 for every representation. This is
    the null our probe must out-argue.

13. **`[authors not recorded]`.** Residual-stream probing of scFMs for TF→target edges.
    *BMC Bioinformatics* 27:162, 24 Jul 2026. PMC13418759.
    → Closest existing "probe on residual streams" work; ΔAUROC +0.122 collapses to ~0–0.003 under
    leave-both-out CV, and it handles token alignment by averaging each gene's token vectors across
    cells — the design choice we must make explicitly.

14. **`[authors not recorded]`.** SAE features for immune cell types in scGPT. *J Biomed Inform*
    180:105056 (online 19 May 2026). <https://www.sciencedirect.com/science/article/pii/S1532046426000808>.
    → The SAE did **not** beat PCA (mean best AUROC 0.844 vs 0.863): direct evidence that a simple
    linear baseline on raw embeddings is the bar, not a formality.

15. **Li, Duan, Zha, Fang, Zhang, Zhang, Cao & Liu.** *scDrugPerturb-Bench*. bioRxiv
    10.64898/2026.08.19.745729, 2026. Preprint.
    → Nearest *behavioural* work and our best motivation: across 423 drug-response cases, expression
    similarity is only weakly coupled to mechanism fidelity (median Spearman 0.052) and
    signature-specificity failure occurs in 84.3–99.9% of cases — a benchmark can look fine while the
    mechanism is wrong, which is the project's whole premise.

16. **Mallen, A. & Belrose, N.** *Eliciting Latent Knowledge from Quirky Language Models*.
    arXiv:2312.01037 (v4).
    → Owns the claim structure we instantiate: context-independent knowledge, easy-to-hard transfer,
    middle-layer probes generalising best while later layers mimic the output, and the metric we
    borrow by name — **performance gap recovered (PGR)**.

17. **`[authors not recorded]`.** *Obscure or Invented? Auditing Gene Identifier Knowledge Across
    Twelve Language Models*. AgenticLS at NeurIPS 2026. <https://openreview.net/forum?id=whLwg62tk0>.
    → ELK-in-biology with linear probes, published; its surface-form-baseline trap is exactly our
    label-gene-masking control, so that control is expected here by analogy.

18. **Fang, Thoduguli, Fesser, Zhang, Kakade & Zitnik** (Harvard/MIT). *When Do Biological Reasoning
    Models Use Their Biological Inputs?* arXiv:2610.00898, 1 Oct 2026. Preprint (ICLR template).
    → "Decodable but unused", measured: shuffling the biological input leaves accuracy at 0.847 while
    probes on the same states beat text-only (0.736 vs 0.708). Source of the **evidence-conflict**
    control we may borrow.

19. **Kutluozen, Internò & Klindt.** *Is a Linear Probe Evidence of a Linear Representation?*
    NeurIPS 2026 main-track poster. arXiv:2610.22655.
    → The main-track statement of the epistemic hole exp1 sits in: any rich feature map, even random,
    admits a linear readout. Supplies reverse predictivity, spectral concentration and OOD
    generalisation as cheap diagnostics on embeddings we already have.

---

## 2. Must-cite benchmarks and critiques — the bar any scFM claim has to clear

20. **Kedzierska, K. et al.** *Zero-shot evaluation reveals limitations of single-cell foundation
    models*. *Genome Biology* 26:101, 18 Apr 2025. PMC12007350. (Preprint:
    bioRxiv 2023.10.16.561085, under a different title.)
    → Zero-shot Geneformer and scGPT lose to HVG/Harmony/scVI, with Geneformer last on every
    batch-mixing metric; also the leakage lesson that flipped its own scGPT conclusion.

21. **Ahlmann-Eltze, C., Huber, W. & Anders, S.** *Deep-learning-based gene perturbation effect
    prediction does not yet outperform simple linear baselines*. *Nature Methods* 22(8):1657–1661,
    4 Aug 2025. PMC12328236.
    → No scFM beats "no change" at detecting genetic interactions, and predictions barely vary across
    perturbations: the degeneracy result that justifies auditing representations instead of outputs.

22. **Csendes, G., Sanz, G., Szalay, K. & Szalai, B.** (Turbine Ltd.) *Benchmarking foundation cell
    models for post-perturbation RNA-seq prediction*. *BMC Genomics* 26:393, 2025.
    doi:10.1186/s12864-025-11600-2.
    → The most quantitatively usable critique: train-mean beats fine-tuned scGPT on all four standard
    datasets, and scGPT's top-20-DE win disappears once the CRISPR target gene is removed — the
    leakage pattern our label-gene masking is designed to catch.

23. **Alsabbagh, A. R. et al.** `[attribution uncertain]`. *Batch Effects Remain a
    Fundamental Barrier to Universal Embeddings in Single-Cell Foundation Models*. bioRxiv
    2025.12.19.695371, Dec 2025. Preprint.
    → Across eight scFMs, embeddings sometimes fall below PCA and **batch is more linearly decodable
    from scFM embeddings than from Harmony/scVI embeddings** — decisive for a probing study, because
    our probe can be reading the plate.

24. **Boiarsky, R. et al.** *A Deep Dive into Single-Cell RNA Sequencing Foundation Models*. bioRxiv
    10.1101/2023.10.19.563100, Oct 2023; also Ch. 4 of Boiarsky's MIT PhD thesis, May 2025. No journal
    version found.
    → L1 logistic regression matches fine-tuned scBERT/scGPT on annotation: the simple-baseline bar.

25. **Mao, Zhang, Wen et al.** (17 authors) *VCBench: Benchmarking virtual cell models for in-the-wild
    perturbation response*. arXiv:2604.27646 (v2, 23 Nov 2026). Preprint.
    → Metric hygiene: moving to embedding-guided context splits cuts top-50 DE overlap 21% and
    fold-change rank agreement 25% **while mean MSE improves** — MSE is anti-diagnostic under shift.

26. **`[authors not recorded]`.** *PerturBench*. arXiv:2408.10609 (v3).
    → Its Decoder(Cov) baseline ignores the perturbation entirely yet scores respectably on magnitude
    metrics and random on rank metrics (0.47/0.50): the ready-made degeneracy check we adopt.

27. **Liu et al.** `[authors not recorded]`. Critique of the perturbation-discrimination score.
    arXiv:2511.16954. Preprint.
    → PDS sits near 0.5 under ℓ1/ℓ2 for a mean-effect predictor but ~0.8 under cosine and inflates
    under global rescaling: norm-match or scale-control any discrimination-style metric.

28. **`[authors not recorded]`.** *Beyond Expression Prediction*. ICBINB-Bio at NeurIPS 2026.
    <https://openreview.net/forum?id=7coQ6Yhfzu>.
    → Legitimises the held-out-cell-line design and sets embedding nearest-neighbours as a baseline
    the probe has to beat.

29. **Brilli & Georgila** (Zo Labs). *Retrieval, not pretraining: Zo-1 sets the state of the art in
    single-cell perturbation prediction*. arXiv:2612.04139, 3 Dec 2026. Preprint.
    → A 0.52M-parameter CPU retrieval operator beats State in 86/92 comparisons and gets zero-shot
    Tahoe Pearson ∆ 0.756 vs 0.597. Intro citation: pretraining buys representation, not prediction
    accuracy — so what the representation encodes is the live question.

30. **`[authors not recorded]`.** *Toxicity Prediction Tools Do Not Generalize to Novel Chemistry*.
    ICBINB-Bio at NeurIPS 2026.
    → 35 models, 569 approved drugs; no learned representation beats a plain fingerprint and none beats
    approval year alone. Supports the premise that structure-only toxicity prediction is exhausted.

31. **`[authors not recorded]`.** *ToxiPred*. Research Square rs-9996365, 17 Jul 2026. Preprint.
    → The interpretable-by-design competitor (70-pathway bottleneck over fingerprints + ChEMBL +
    LINCS/Tahoe, AUROC ~0.85 on HepG2); cite to pre-empt "why not a bottleneck predictor?".

32. **`[authors not recorded]`.** *GENESIS*. bioRxiv, 1 Nov 2026. doi:10.64898/2026.10.30.763081.
    → Generative perturbation prediction on Tahoe-100M calibrated against experimental
    reproducibility: the precedent for stating a noise floor, and the "why not predict instead of
    audit?" question.

33. **`[authors not recorded]`.** *BioPert*. bioRxiv 10.64898/2026.09.28.755146, Sep 2026. Preprint.
    → The trivial cross-cell-line baseline we must beat: its margin over "copy the reference cell
    line's delta" shrinks to 0.078 Pearson for held-out lines and 0.042 for the joint hold-out.

34. **`[authors not recorded]`.** *IRIS* (Intracellular Response to Infer Signaling State).
    *Nature Methods*, 2026. doi:10.1038/s41592-026-03213-8.
    → The only published zero-shot cross-cell-type pathway-state classifier; it reports transfer
    qualitatively, so **there is no literature value for a cross-tissue AUROC drop** — we would be
    generating that number.

35. **Lietzén, N. et al.** `[first author uncertain]`. Evaluation of Connectivity Map
    reproducibility. *Scientific Reports* 11:17624, 2021.
    → CMap self-retrieval 83% vs 17% cross-dataset, replicate DE agreement below 0.14: why LINCS-based
    labels need stratification by DE count and dose.

36. **`[authors not recorded]`.** Virtual Cell Challenge 2025 wrap-up, Arc Institute.
    <https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up>.
    → Models "not yet consistently outperforming naive baselines"; almost all worse than baseline on
    MAE. Qualitative only — the numeric margin was not obtainable.

---

## 3. Design constraints — papers that changed the experiment, not the framing

37. **`[authors not recorded]`.** Well-level non-independence in Tahoe-100M. arXiv:2611.01604.
    Preprint.
    → The single most design-changing paper: the well explains 30–35% of reproducible variance,
    same-well advantage 0.32 for treated wells, and published scores drop 0.74→0.51 when inputs come
    from the scored well. **The well is the unit of independence; group-bootstrap over compounds and
    plates.**

38. **`[authors not recorded]`.** *Single-cell perturbation profiling reveals widespread
    transcriptional drug escape and its dependence on baseline cell state*. AI4DD + AI4Science at
    NeurIPS 2026. <https://neurips.cc/virtual/2026/161105>.
    → 84.1–85.3% of drug-treated cells show no measurable response, and the predisposing programs are
    cell-line-specific (cross-line correlation ≤ 0.19) — an explanation for cross-cell-type probe
    failure that has nothing to do with the model. We report the escaper fraction per line and the
    transfer result within responders.

39. **`[authors not recorded]`.** *The Effect of Preprocessing Choices on Single-Cell Foundation
    Models*. ICBINB-Bio at NeurIPS 2026. <https://openreview.net/forum?id=o9txjnNrin>.
    → Changing one preprocessing step replaces 86% of a cell's nearest neighbours, and a fit/inference
    recipe mismatch drops accuracy to chance: pin the Geneformer recipe and keep it identical between
    probe fitting and transfer.

40. **`[authors not recorded]`.** *What Can Activation Patching Actually Establish?* arXiv:2611.39166,
    1 Dec 2026. Preprint.
    → Single-site patching misses 30.0% of a two-site hypothesis class and 71.4% with five sites;
    joint two-site patching won 171/185 runs. Our patching centrepiece reports joint patches plus
    their four-point transport contrast and reporting checklist.

41. **`[authors not recorded]`.** Probing versus steering directions. arXiv:2611.19499, 14 Nov 2026.
    Preprint.
    → Best probe direction ≠ best steering direction in 59/60 combinations, with steering favouring
    the **mean-difference** direction: exp3 must steer along the mean-difference direction too, or a
    null reads as a known artefact.

42. **`[authors not recorded]`.** *The Curse of Multiple Mediators: Hidden Interaction Effects in
    Activation Patching*. arXiv:2606.27510. Preprint, abstract only.
    → Earlier statement of the multi-mediator problem; superseded for our purposes by
    arXiv:2611.39166.

43. **Hyland, S., Crawford, J., Coelho de Castro, D. et al.** (Microsoft Research)
    *Attribution-based diagnostics for single-cell foundation models*. arXiv:2611.02335, 2 Nov 2026.
    Preprint.
    → A resourced group working the same "performance ≠ uses biology" line with post-hoc attribution,
    whose conclusions depend on reference/baseline/null choice; our differentiator stays intervention.

44. **`[authors not recorded]`.** Escalated nulls for geometry claims. arXiv:2602.22289. Preprint.
    → Degree-preserving rewiring nulls killed 0/24 layer tests and a strict max-null audit gave a mean
    margin of −0.005: any structure claim goes feature-shuffle → coexpression-matched → max-over-nulls.

45. **`[authors not recorded]`.** scFM pretraining-scale study. bioRxiv 2025.11.04.686458. Preprint.
    → More pretraining data gave marginal classification gains and could degrade batch correction; a
    1M-cell model matched a 30M model on 2 of 3 benchmarks at 7.8–20% of the compute. Power the study
    to detect a null.

46. **`[authors not recorded]`.** *TopK Sparsity Costs Predictive Power and Overfits Its Own Selection
    Procedure at Low K*; *Same Proteins, Different Verdicts*; *Transfer without target: hidden failure
    in cross-cohort perturbation prediction*. ICBINB-Bio at NeurIPS 2026.
    → Respectively: dense latents match or beat SAE latents (supports probes over SAEs); AUROC 0.943 →
    0.529 across an easy/hard split (our failure shape in protein safety); direction transfers while
    magnitude is silently attenuated (the citation for the word "silent").

---

## 4. Methods borrowed from other biological foundation models

47. **Simon, E. & Zou, J.** `[author attribution unverified]` —
    **InterPLM**. arXiv:2412.12101; peer-reviewed in *Nature Methods* 2025.
    → Source of the randomised-backbone control that actually discriminates: SAEs on a randomised-weight
    ESM-2 gave **zero** bio-concept features but hundreds of amino-acid-identity features. The scFM
    analogue: gene-identity signal survives randomisation and therefore proves nothing.

48. **`[authors not recorded]`.** Boltz-1 probing and steering audit. arXiv:2608.11475; summarised at
    <https://pith.science/paper/2608.11475>.
    → The fullest published steering control set: 19 matched-norm random directions, dose k = 16 over
    n = 97 proteins, and a **failed strand direction despite held-out probe F1 0.78–0.82** — linear
    decodability did not imply causal influence. Our steering protocol copies this battery.

49. **Orlov, A. V., Makus, Y. V., Ashniev, G. A., Orlova, N. N. & Nikitin, P. I.** Review of
    interpretability in biological foundation models. bioRxiv 10.64898/2026.03.04.709491, 2026.
    Preprint.
    → The field review: SAE hyperparameter norms (BatchTopK, 8–32× expansion, ≥3–5 seeds), the
    statement that probing "establishes correlation, not causation", and the **circularity critique** —
    gene sets curated from the same annotation databases the models absorbed create "a closed
    evaluation loop". That is why we derive the stress axis from data and only check it against GO.

50. **`[authors not recorded]`.** ESM-2 layer-depth probing for kinase class. arXiv:2512.00376 (v1).
    Preprint.
    → The depth prior (layers 20–33 of 33 beat last-layer-only; accuracy 70.2% → 75.7%) and a reusable
    probe recipe: L2 multinomial logistic regression, balanced classes, StandardScaler, group-aware CV.

51. **`[authors not recorded]`.** SAEs on pathology foundation models (CONCH, UNI2-h).
    arXiv:2610.40905. Preprint.
    → The hardest baseline lesson: linear-probe macro-F1 on **raw** embeddings 0.948 vs 0.933 for SAE
    latents, and a naive random-direction baseline (0.425) versus a fair best-tail-signed baseline
    (0.749) decides whether SAEs look transformative or marginal.

52. **`[authors not recorded]`.** Causal dictionary learning in genomic LMs (Nucleotide Transformer,
    DNABERT-2). arXiv:2607.19618. Preprint.
    → Ablate dictionary directions during the forward pass and measure the shift in the predictive
    distribution; its scrambled-label and random-feature nulls gave "no detectable signal" — the form
    of our permutation null.

53. **Heimersheim, S. & Nanda, N.** *How to use and interpret activation patching*. arXiv:2404.15255.
    `[listed in search results, not opened]`.
    → Reference for patching conventions: denoising vs noising, logit difference, normalisation of the
    patching metric.

54. **Lindsey, J.** (Anthropic). *Interpretability priorities update*, 3 Dec 2026.
    <https://transformer-circuits.pub/2026/priorities-update/index.html>.
    → Calibration, cited only as such: the team shifts to native components, calls white-box methods
    "not yet reliable enough to serve as a primary line of defense", and **never mentions linear
    residual-stream probes**. This is not an endorsement of probing.

55. **Ratna** `[pseudonymous author]`. *Probing is not enough; a validity audit for any probe*.
    LessWrong, 2026. <https://www.lesswrong.com/posts/wASHN8guJag7NhhJJ/>.
    → A blog proposal, **not a venue standard** — cite as such. Source of the deleted-cue-span vs
    random-span-of-equal-length control and the dose-response criterion |ρ| ≥ 0.5, p ≤ 0.05.

56. **Theodoris, C. V. et al.** *Geneformer*. *Nature*, 2023. `[volume, pages, DOI not recorded]`.
    → The model under audit (V2-316M checkpoint; see §6 for the model card).

57. **Cui, H. et al.** *scGPT*. *Nature Methods*, 2024. `[volume, pages, DOI not recorded]`.
    → The comparison architecture throughout the critique literature; too heavy for the available T4 GPU, so it
    is a stated limitation rather than an arm.

---

## 5. Biology and drug papers — each with why it matters in ML terms

58. **Sawant, P., Wolf, H., Mathew, A., Bensalel, J., Gallego-Delgado, J. & Mandal, P.**
    *Proteasomal inhibition compromises microvascular integrity via distinct effects on non-immune
    endothelial cells and immune cells*. *Frontiers in Immunology* 17:1759368, e-pub 19 May 2026.
    PMID 42253955; PMCID PMC13238444. doi:10.3389/fimmu.2026.1759368.
    → The **external answer key**: labels measured by another lab, in another modality (TEER, LDH,
    immunoblot), in cell types no corpus has under a drug. ML uses: its iso-severity dose matching
    (equal death, markers still higher for bortezomib) defuses "your divergence is a severity
    artefact"; its inflammatory negatives are a cheap specificity test; its siRNA × drug arm maps onto
    Geneformer's in-silico knockdown API. Ordinal/sign-level only — the paper reports no source numbers.

59. **Sawant, P. et al.** *Cancer Drug Bortezomib, a Proteasomal Inhibitor, Triggers Cytotoxicity in
    Microvascular Endothelial Cells via Multi-Organelle Stress*. bioRxiv 2025.03.25.645304.
    PMID 40196627; PMCID PMC11974872.
    → The precursor; cite for the data-availability statement verified verbatim in both versions. **Its
    cytokine dot-blot interpretation reverses between preprint and paper ; that panel is not used here.**

60. **`[authors not recorded]`.** Cross-proteasome-inhibitor consensus signature from iLINCS/CMap.
    *Scientific Reports*, 2024. PMC11322189; <https://www.nature.com/articles/s41598-024-69465-6>.
    → **Supplies the label.** A 12-gene cross-PI set recurrently dysregulated across bortezomib (iLINCS), MG-132 and
    MLN-2238 = ixazomib (CMap), despite differences between the two datasets in drugs, time, concentration
    and cell lines; the paper does not claim invariance. Ixazomib is part of its derivation (up: BAG3, CXCL2, DDIT4, DNAJB1, GADD45A, HMOX1, KCTD5, MYC; down: IGFBP3, HMGA2, HOXA10,
    RRS1) plus an 11-gene bortezomib-only set. In ML terms: a fixed-weight linear probe whose weights
    were fitted by someone else on different data, which is why it can serve as a label at all. The paper reports the 12 genes as recurrently
    dysregulated across the three inhibitors; it does not test whether the inhibitors differ.

61. **`[authors not recorded]`.** *Spotlight on ixazomib* `[title partial]`. PMC4714737.
    → The pharmacology that reframes the contrast: bortezomib β5 IC50 2.4 nM, dissociation t½ ~110 min,
    Vd 4.3 L/kg; ixazomib 3.4 nM, ~18 min, 20.2 L/kg. ML analogy: comparing the two at equal nominal
    concentration is comparing two training runs at the same nominal learning rate under different
    schedules — the covariate that matters is time-integrated occupancy. Also the **contested** claim
    that ixazomib increases BiP and CHOP.

62. **Obeng, E. A. et al.** *Proteasome inhibitors induce a terminal unfolded protein response in
    multiple myeloma cells*. *Blood* 107:4907–4916, 2006.
    → The founding mechanism paper: PIs produce an irreversible pro-apoptotic UPR rather than an
    adaptive one. Why severity and mechanism are entangled in the first place.

63. **Li, G., Mongillo, M. et al.** *Role of ERO1-α-mediated stimulation of inositol
    1,4,5-trisphosphate receptor activity in endoplasmic reticulum stress-induced apoptosis*.
    *Journal of Cell Biology* 186(6):783, 2009.
    → One half of the structural reason our two labels are not separable classes: CHOP induces ERO1α,
    which releases ER calcium into mitochondria. **Label leakage through a shared confounder** — a probe
    scoring high on both labels is behaving correctly, not failing.

64. **`[authors not recorded]`.** OMA1–DELE1–HRI relay. *Nature* 579:427, 2020. PMC7147832.
    → The other half, in reverse: mitochondrial stress drives the cytosolic ISR via HRI (EIF2AK1). Since
    ATF4 can be driven by PERK, HRI or GCN2, an "ATF4 target" signature is **kinase-agnostic and cannot
    attribute stress to the ER** — the label cannot identify the organelle.

65. **Borjan, B. et al.** `[author list uncertain]`. *Frontiers in Oncology*, 2020. PMC6987373.
    → Why HSPA5/BiP is dropped as the ER anchor: bortezomib at 10 nM did not induce GRP78-mediated UPR,
    HSPA5 did not differ between responsive and refractory patients. A non-discriminating feature.

66. **Radhakrishnan, S. K. et al.** *Transcription factor Nrf1 mediates the proteasome recovery pathway
    after proteasome inhibition in mammalian cells*. *Molecular Cell*, 2010.
    → The NFE2L1/NRF1 "bounce-back": a near-rank-1 direction across PSMA/PSMB/PSMC/PSMD plus POMP, i.e.
    coherent low-amplitude structure that a regularised probe finds easily and per-gene DE cutoffs miss.
    It is **absent** from the data-driven consensus signature.

67. **`[authors not recorded]`.** *The molecular network of the proteasome machinery inhibition response
    is orchestrated by HSP70…*. *Cell Reports*, 2022. Preprint: bioRxiv 2021.11.16.468807.
    → Supports the HSF1/proteotoxic axis being the dominant, most reliable factor of the 2–3 we expect.

68. **Waxman, A. J. et al.** `[first author uncertain]`. Cardiovascular adverse events in modern myeloma
    therapy. PMC6119131.
    → The clinical contradiction to pre-register against: carfilzomib all-grade CVAE 18.1% (51% vs 17%
    head-to-head), bortezomib no significant excess, ixazomib heart failure 4% versus 4% placebo in
    TOURMALINE-MM1 — while the in-vitro endothelial result points the other way. Two opposed answer keys;
    declare which one the OOD test may speak to.

69. **`[authors not recorded]`.** Proteasome inhibitors and vascular toxicity. *Blood Cancer Journal*,
    2026. <https://www.nature.com/articles/s41408-026-01481-3>.
    → Reports stronger pro-inflammatory and oxidative endothelial responses for carfilzomib than
    bortezomib, and calls ixazomib "the least cardiotoxic PI" with no rate given. Direction-level only.

70. **Woodle, E. S. et al.** `[first author unverified]`. Carfilzomib resistance and proteasomal
    adaptation. *American Journal of Transplantation*, 2020. doi:10.1111/ajt.15634.
    → The nearest hit in `bortezomib AND ixazomib AND transcriptomic` (8 papers, no head-to-head): it
    shows cross-resistance differences but no transcriptional comparison. Evidence that our contrast is
    unpublished.

71. **`[authors not recorded]`.** *Bortezomib, carfilzomib and ixazomib do not mediate relevant
    transporter-based drug-drug interactions*. *Oncology Letters*, 2017. doi:10.3892/ol.2017.6560.
    → The only three-way PI comparison found, and it is about transporters, not transcriptomes.

---

## 6. Datasets, resources and gene sets

72. **Zhang, Y. et al.** `[first author unverified; full list not recorded]` *Tahoe-100M: Mapping
    drug-induced molecular phenotypes at single-cell resolution*. *Cell* 189(19):5945–5961.e8,
    17 Sep 2026. doi:10.1016/j.cell.2026.08.035. (Preprint: bioRxiv 2025.02.20.639398 — **cite the Cell
    version**.)
    → The dataset. Structural facts that keep mattering: one well = one drug at one dose with ~50 lines
    pooled, so **no replicate wells**; plate and dose are collinear; no endothelium and no chemical
    stress inducer. The paper never analyses proteasome inhibitors and never discusses ER, heat-shock or
    mitochondrial stress, so both our findings are open ground in its own data.

73. **Geneformer model card.** <https://huggingface.co/ctheodoris/Geneformer>.
    → V2 specifics that bite the pipeline: ~104M non-cancer human transcriptomes, 4096-token input,
    ~20K protein-coding vocabulary, V2-316M as repo default, a **corpus-specific rank-value
    normalisation dictionary** (V1 and V2 tokens are not interchangeable), and "no uniformly applicable
    default hyperparameters".

74. **GEO GSE217898.** *A transcriptomic atlas of drug-induced endothelial dysfunction in human
    endothelial cells*, deposited 21 Nov 2022. iPSC-EC and primary aortic EC, 72 bulk samples, 24/72 h.
    → Demoted to a secondary cross-tissue check: it has **bortezomib and carfilzomib but no ixazomib**,
    carfilzomib was the more cytotoxic there, and UPR was not among the enriched pathways — glutathione
    metabolism was. A negative transfer result must not be reinterpreted after the fact.

75. **GEO GSE217421** — *Nature Communications* 2024, multiscale mapping of transcriptomic signatures
    for cardiotoxic drugs. PMC11390749. hiPSC-CMs from 6 donors, 54 drugs at therapeutic doses, 48 h,
    266 bulk samples.
    → The proposed phase-two frozen-probe target: a non-tumour cell type with replication depth, and it
    carries bortezomib, carfilzomib and ponatinib. **Its per-sample drug/dose table is unverified.**

76. **GEO GSE186341** — discovery set in *Int J Mol Sci* 2026;27:4058, doi:10.3390/ijms27094058.
    PMC13164345. 11 cancer lines × 32 kinase inhibitors, bulk.
    → Cross-platform bulk arm for the ponatinib/asciminib (ABL1) pair.

77. **LINCS / CMap L1000.**
    → 10 matched (cell line, dose, time) bortezomib/ixazomib conditions at 10 µM across 8 cell lines,
    including HA1E (the only non-cancer line in the matched set). Do not pair at modal doses; prefer
    level-3 log fold-changes over level-5 MODZ, or justify otherwise.

78. **MSigDB gene sets.** `GOBP_RESPONSE_TO_ENDOPLASMIC_RETICULUM_STRESS` = **M10844**, GO:0034976,
    **272 genes** (verified); `HALLMARK_UNFOLDED_PROTEIN_RESPONSE` = **M5922**, 113 genes;
    `HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY` = **M5938**, 49 genes.
    → Use M10844 as the secondary label. **Avoid** M5922 (carries a translation/ribosome block that
    covaries with depth and cell size — the biggest trap for a probe label in scRNA-seq) and M5938
    (contains HMOX2, not HMOX1, so it under-detects the PI oxidative response). GO:0036473 is obsolete.

79. **Arc virtual cell atlas issue #33.**
    <https://github.com/ArcInstitute/arc-virtual-cell-atlas/issues/33>.
    → Tahoe artefacts to guard against: ~6–7% cross-line contamination, suspect replicate labels on
    plate 13, cell-cycle differences significant in 68% of 599 wells, and a 1-to-many Cell_ID join that
    inflates merges 9.5×.

---

## 7. Evidence levels

The four levels used in this project (*not decodable / linearly recoverable / causally accessible /
pretraining-specific causal*) are defined here; they are not a published standard. The split between
decodability and causal accessibility follows **Srivastava, Krishna, Singh & Singh, *Probing isn't
Causality in Molecular Models*** (AI4DD at NeurIPS 2026; entry 8), which studies molecular encoders
(Uni-Mol, MolCLR) with no single-cell data. Only its abstract was read.

---

## 8. Needs verification before anything is written up

Grouped by what is missing. Nothing here should be cited with invented detail.

**Author lists not recorded** (cited by URL, PMC id or arXiv id only):
entries 9, 13, 14, 17, 26, 27, 28, 30, 31, 32, 33, 34, 37, 38, 39, 40, 41, 42, 44, 45, 46, 51, 52,
60, 61, 64, 67, 69, 71, 72 (beyond "Zhang et al.").

**Uncertain attributions:**
- Entry 23 (*Batch Effects Remain a Fundamental Barrier*) — "Alsabbagh et al." is a
  guess; there is a separate earlier Alsabbagh line of work, so treat the attribution as
  unverified.
- Entry 11 (ETH SAE/steering) — "Pedrocchi et al." is recorded without a full author list.
- Entry 5 — whether PMC13390336, arXiv:2602.17532 and *PLOS One* 10.1371/journal.pone.0352924 are the
  same work is inferred, not confirmed; the PLOS One page was unreachable across three attempts.
- Entries 65, 68, 70, 72, 35 — first authors not checked against the paper's own
  byline.
- Entry 47 (InterPLM) — "Simon & Zou" is unverified; the source cites arXiv:2412.12101 /
  *Nature Methods* 2025 with no author list. Verify before using the names.

**Volume, pages or DOI missing:** entries 56 (Geneformer, *Nature* 2023), 57 (scGPT, *Nature Methods*
2024), 62 (Obeng, *Blood* 2006 — volume/pages recorded, DOI not), 66 (Radhakrishnan, *Mol Cell* 2010),
67 (*Cell Reports* 2022), 69 (*Blood Cancer J* 2026).

**Titles that are paraphrases, not verified strings:** entries 1 and 5.

**Read only at abstract or landing-page level, never in full** (OpenReview PDFs could not be fetched): entries 7, 8, 9, 10, 17, 28, 30, 38, 39, 46. The whole NeurIPS 2026 workshop layer is
title-and-abstract depth from committed JSON metadata, so an appendix in any of them could sit closer
to our experiment than its abstract shows.

**Seen in search but never opened:** *Exhaustive Circuit Mapping of a Single-Cell Foundation Model*
(arXiv:2603.11940); *Causal Attribution via Activation Patching* (arXiv:2603.13652); weight-space
programming in bio FMs (arXiv:2612.02470); black-box unseen-cell-type drug response transfer
(*Nat Comput Sci*, doi:10.1038/s43588-025-00887-6); AuditCell (chemRxiv
10.26434/chemrxiv.15013466); *Discovery of candidate therapeutic targets with Geneformer*
(*Nature Protocols*, s41596-026-01364-8); *Evaluating Foundation Models for In-Silico Perturbation*
(bioRxiv 2025.05.11.653338); scPerturb (Peidli et al.); the `Biodyn-AI/bio-sae*` repositories. Check
arXiv:2603.11940 in particular before claiming priority.

**Unverified factual claims that must not be asserted:** "first endothelial PI transcriptome" (GEO was
robots-blocked); the per-sample drug/dose table of GSE217421; the PSMB6/PSMB7 gene assignment for the
β1/β2 catalytic activities; the sizes of every GO set except M10844; the existence and size of
`GOBP_MITOCHONDRIAL_UNFOLDED_PROTEIN_RESPONSE`.

---

## 9. BibTeX

Entries carry only recorded fields. `note` fields flag what is unverified.

```bibtex
@article{kendiukhov2026saeatlas,
  author  = {Kendiukhov, Ihor},
  title   = {Sparse autoencoders reveal organized biological knowledge but minimal regulatory logic in single-cell foundation models},
  journal = {arXiv preprint arXiv:2603.02952},
  year    = {2026},
  note    = {Title is a paraphrase not a verified string. Geneformer V2-316M, 18 layers.}
}

@article{kendiukhov2026circuits,
  author  = {Kendiukhov, Ihor},
  title   = {Causal Circuit Tracing Reveals Distinct Computational Architectures in Single-Cell Foundation Models},
  journal = {Bioinformatics},
  volume  = {42},
  number  = {7},
  pages   = {btag379},
  year    = {2026},
  note    = {Published 15 Jun 2026, corrected 10 Jul 2026. Preprint arXiv:2603.01752.}
}

@article{kendiukhov2026scgpt,
  author  = {Kendiukhov, Ihor},
  title   = {Causal intervention validation of gene regulatory signals in scGPT},
  journal = {Journal of Biomedical Informatics},
  volume  = {180},
  pages   = {105080},
  year    = {2026},
  doi     = {10.1016/j.jbi.2026.105080}
}

@article{zhang2026dimensions,
  author  = {Zhang and Yang and Li},
  title   = {Do single-cell foundation models need 512 dimensions for one number?},
  journal = {arXiv preprint arXiv:2611.40040},
  year    = {2026},
  note    = {Westlake Univ. / Shandong Univ. Initials not recorded.}
}

@inproceedings{yanovsky2026queries,
  author    = {Yanovsky and Chernomoretz},
  title     = {When perturbation queries fail: static gene and protein embeddings outperform simulated scFM perturbation responses},
  booktitle = {NeurIPS 2026 Workshops (ICBINB-Bio and AI4DD)},
  year      = {2026},
  note      = {Abstract-level only; full text not reachable. Initials not recorded.}
}

@inproceedings{srivastava2026probing,
  author    = {Srivastava and Krishna and Singh and Singh},
  title     = {Probing isn't Causality in Molecular Models},
  booktitle = {NeurIPS 2026 Workshop on AI for Drug Discovery (AI4DD)},
  year      = {2026},
  note      = {bioRxiv 13 Oct 2026. Uni-Mol and MolCLR; no single-cell data. The four evidence levels in section 7 are defined by this project, not by this paper.}
}

@inproceedings{icbinb2026latents,
  title     = {Interpretable latents do not imply causal biosecurity use},
  booktitle = {NeurIPS 2026 Workshop ICBINB: Failure Modes of AI in Biology},
  year      = {2026},
  note      = {Authors not recorded. openreview.net/forum?id=H6XBc2G01s}
}

@inproceedings{yanovsky2026steering,
  author    = {Yanovsky and Chernomoretz},
  title     = {Dissecting and Steering Cell Identity in a Single-Cell Foundation Model Using Sparse Autoencoders},
  booktitle = {ICLR 2026 Workshop on Generative AI in Genomics (Gen2)},
  year      = {2026}
}

@article{eth2025sae,
  author  = {Pedrocchi and others},
  title   = {Sparse autoencoders and steering for single-cell foundation models},
  journal = {bioRxiv 10.1101/2025.10.22.681631},
  year    = {2025},
  note    = {Author list and exact title unverified. Pre-trained Geneformer excluded for poor SAE reconstruction.}
}

@article{interpretfm2026,
  title   = {interpreTFM},
  journal = {bioRxiv 10.64898/2026.11.16.767062; PMC13826332},
  year    = {2026},
  note    = {Authors not recorded. Sets the re-initialised-backbone control bar.}
}

@article{residualprobing2026,
  title   = {Residual-stream probing of single-cell foundation models for TF-target edges},
  journal = {BMC Bioinformatics},
  volume  = {27},
  pages   = {162},
  year    = {2026},
  note    = {Authors and exact title not recorded. PMC13418759.}
}

@article{drugperturbbench2026,
  author  = {Li and Duan and Zha and Fang and Zhang and Zhang and Cao and Liu},
  title   = {scDrugPerturb-Bench},
  journal = {bioRxiv 10.64898/2026.08.19.745729},
  year    = {2026}
}

@article{mallen2023elk,
  author  = {Mallen, Alex and Belrose, Nora},
  title   = {Eliciting Latent Knowledge from Quirky Language Models},
  journal = {arXiv preprint arXiv:2312.01037},
  year    = {2023}
}

@article{fang2026bioinputs,
  author  = {Fang and Thoduguli and Fesser and Zhang and Kakade and Zitnik},
  title   = {When Do Biological Reasoning Models Use Their Biological Inputs?},
  journal = {arXiv preprint arXiv:2610.00898},
  year    = {2026}
}

@inproceedings{kutluozen2026linearprobe,
  author    = {Kutluozen and Intern{\`o} and Klindt},
  title     = {Is a Linear Probe Evidence of a Linear Representation?},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {Main-track poster. arXiv:2610.22655.}
}

@article{kedzierska2025zeroshot,
  author  = {Kedzierska, Kasia Z. and others},
  title   = {Zero-shot evaluation reveals limitations of single-cell foundation models},
  journal = {Genome Biology},
  volume  = {26},
  pages   = {101},
  year    = {2025},
  note    = {Preprint bioRxiv 2023.10.16.561085 under a different title.}
}

@article{ahlmanneltze2025linear,
  author  = {Ahlmann-Eltze, Constantin and Huber, Wolfgang and Anders, Simon},
  title   = {Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines},
  journal = {Nature Methods},
  volume  = {22},
  number  = {8},
  pages   = {1657--1661},
  year    = {2025}
}

@article{csendes2025benchmarking,
  author  = {Csendes, G{\'a}bor and Sanz, Gergely and Szalay, Krist{\'o}f and Szalai, Bence},
  title   = {Benchmarking foundation cell models for post-perturbation RNA-seq prediction},
  journal = {BMC Genomics},
  volume  = {26},
  pages   = {393},
  year    = {2025},
  doi     = {10.1186/s12864-025-11600-2}
}

@article{batcheffects2025,
  author  = {Alsabbagh and others},
  title   = {Batch Effects Remain a Fundamental Barrier to Universal Embeddings in Single-Cell Foundation Models},
  journal = {bioRxiv 2025.12.19.695371},
  year    = {2025},
  note    = {Attribution uncertain.}
}

@article{boiarsky2023deepdive,
  author  = {Boiarsky, Rebecca and others},
  title   = {A Deep Dive into Single-Cell RNA Sequencing Foundation Models},
  journal = {bioRxiv 10.1101/2023.10.19.563100},
  year    = {2023}
}

@article{mao2026vcbench,
  author  = {Mao and Zhang and Wen and others},
  title   = {VCBench: Benchmarking virtual cell models for in-the-wild perturbation response},
  journal = {arXiv preprint arXiv:2604.27646},
  year    = {2026}
}

@article{perturbench2024,
  title   = {PerturBench},
  journal = {arXiv preprint arXiv:2408.10609},
  year    = {2024},
  note    = {Authors not recorded. Decoder(Cov) degeneracy baseline.}
}

@article{brilli2026zo1,
  author  = {Brilli and Georgila},
  title   = {Retrieval, not pretraining: Zo-1 sets the state of the art in single-cell perturbation prediction},
  journal = {arXiv preprint arXiv:2612.04139},
  year    = {2026}
}

@article{tahoewells2026,
  title   = {Well-level non-independence in Tahoe-100M},
  journal = {arXiv preprint arXiv:2611.01604},
  year    = {2026},
  note    = {Authors and exact title not recorded. The well explains 30-35% of reproducible variance.}
}

@inproceedings{escape2026,
  title     = {Single-cell perturbation profiling reveals widespread transcriptional drug escape and its dependence on baseline cell state},
  booktitle = {NeurIPS 2026 Workshops (AI4DD and AI4Science)},
  year      = {2026},
  note      = {Authors not recorded. 84.1-85.3% transcriptional escapers.}
}

@inproceedings{preprocessing2026,
  title     = {The Effect of Preprocessing Choices on Single-Cell Foundation Models},
  booktitle = {NeurIPS 2026 Workshop ICBINB: Failure Modes of AI in Biology},
  year      = {2026},
  note      = {Authors not recorded. openreview.net/forum?id=o9txjnNrin}
}

@article{patching2026establish,
  title   = {What Can Activation Patching Actually Establish?},
  journal = {arXiv preprint arXiv:2611.39166},
  year    = {2026},
  note    = {Authors not recorded. Joint two-site patching won 171/185 runs.}
}

@article{probevssteer2026,
  title   = {Probing directions are not steering directions},
  journal = {arXiv preprint arXiv:2611.19499},
  year    = {2026},
  note    = {Authors and exact title not recorded. Best probe direction differs from best steering direction in 59/60 cases.}
}

@article{hyland2026attribution,
  author  = {Hyland, Stephanie and Crawford, Joseph and Coelho de Castro, Daniel and others},
  title   = {Attribution-based diagnostics for single-cell foundation models},
  journal = {arXiv preprint arXiv:2611.02335},
  year    = {2026}
}

@article{interplm2024,
  title   = {InterPLM: sparse autoencoders on protein language models},
  journal = {arXiv preprint arXiv:2412.12101; Nature Methods},
  year    = {2025},
  note    = {Author list not recorded. Randomised-weight ESM-2 gave zero bio-concept features.}
}

@article{boltz1probe2026,
  title   = {Probing and steering Boltz-1},
  journal = {arXiv preprint arXiv:2608.11475},
  year    = {2026},
  note    = {Authors and exact title not recorded; read via pith.science review. 19 matched-norm random directions; strand steering failed despite probe F1 0.78-0.82.}
}

@article{orlov2026review,
  author  = {Orlov, Alexey V. and Makus, Yulia V. and Ashniev, German A. and Orlova, Natalia N. and Nikitin, Petr I.},
  title   = {Interpretability of biological foundation models},
  journal = {bioRxiv 10.64898/2026.03.04.709491},
  year    = {2026},
  note    = {Exact title not recorded. Source of the circularity critique.}
}

@article{esm2layers2025,
  title   = {Layer-depth probing of ESM-2 for kinase functional class},
  journal = {arXiv preprint arXiv:2512.00376},
  year    = {2025},
  note    = {Authors and exact title not recorded.}
}

@article{pathologysae2026,
  title   = {Sparse autoencoders on pathology foundation models},
  journal = {arXiv preprint arXiv:2610.40905},
  year    = {2026},
  note    = {Authors and exact title not recorded. Raw-embedding linear probe 0.948 vs SAE latents 0.933.}
}

@article{genomicdict2026,
  title   = {Causal dictionary learning in genomic language models},
  journal = {arXiv preprint arXiv:2607.19618},
  year    = {2026},
  note    = {Authors and exact title not recorded.}
}

@misc{lindsey2026priorities,
  author = {Lindsey, Jack},
  title  = {Interpretability priorities update},
  year   = {2026},
  note   = {Anthropic, transformer-circuits.pub, 3 Dec 2026. Does not mention linear residual-stream probes.}
}

@article{theodoris2023geneformer,
  author  = {Theodoris, Christina V. and others},
  title   = {Geneformer},
  journal = {Nature},
  year    = {2023},
  note    = {Volume, pages and DOI not recorded.}
}

@article{cui2024scgpt,
  author  = {Cui, Haotian and others},
  title   = {scGPT},
  journal = {Nature Methods},
  year    = {2024},
  note    = {Volume, pages and DOI not recorded.}
}

@article{sawant2026frontimmunol,
  author  = {Sawant, Prajakta and Wolf, Hannah and Mathew, Aleena and Bensalel, Johanna and Gallego-Delgado, Julio and Mandal, Pratyusha},
  title   = {Proteasomal inhibition compromises microvascular integrity via distinct effects on non-immune endothelial cells and immune cells},
  journal = {Frontiers in Immunology},
  volume  = {17},
  pages   = {1759368},
  year    = {2026},
  doi     = {10.3389/fimmu.2026.1759368},
  note    = {PMID 42253955; PMCID PMC13238444.}
}

@article{sawant2025biorxiv,
  author  = {Sawant, Prajakta and others},
  title   = {Cancer Drug Bortezomib, a Proteasomal Inhibitor, Triggers Cytotoxicity in Microvascular Endothelial Cells via Multi-Organelle Stress},
  journal = {bioRxiv 2025.03.25.645304},
  year    = {2025},
  doi     = {10.1101/2025.03.25.645304},
  note    = {PMID 40196627; PMCID PMC11974872. Cytokine dot-blot interpretation reverses versus the published version.}
}

@article{piconsensus2024,
  title   = {Cross-proteasome-inhibitor consensus transcriptional signature from iLINCS and CMap},
  journal = {Scientific Reports},
  year    = {2024},
  note    = {Authors and exact title not recorded. PMC11322189; s41598-024-69465-6. Source of the 12-gene cross-PI and 11-gene bortezomib label.}
}

@article{ixazomibpharm,
  title   = {Spotlight on ixazomib},
  journal = {PMC4714737},
  note    = {Authors, journal and year not recorded; title partial. Source of the beta5 IC50, dissociation half-life and Vd figures.}
}

@article{obeng2006terminal,
  author  = {Obeng, Esther A. and others},
  title   = {Proteasome inhibitors induce a terminal unfolded protein response in multiple myeloma cells},
  journal = {Blood},
  volume  = {107},
  pages   = {4907--4916},
  year    = {2006}
}

@article{li2009ero1,
  author  = {Li, G. and Mongillo, M. and others},
  title   = {Role of ERO1-alpha-mediated stimulation of inositol 1,4,5-trisphosphate receptor activity in endoplasmic reticulum stress-induced apoptosis},
  journal = {Journal of Cell Biology},
  volume  = {186},
  number  = {6},
  pages   = {783},
  year    = {2009}
}

@article{dele1hri2020,
  title   = {The OMA1-DELE1-HRI axis relays mitochondrial stress to the cytosolic integrated stress response},
  journal = {Nature},
  volume  = {579},
  pages   = {427},
  year    = {2020},
  note    = {Authors and exact title not recorded. PMC7147832.}
}

@article{borjan2020grp78,
  author  = {Borjan, B. and others},
  title   = {GRP78 and the unfolded protein response under bortezomib in multiple myeloma},
  journal = {Frontiers in Oncology},
  year    = {2020},
  note    = {Author list and exact title unverified. PMC6987373.}
}

@article{radhakrishnan2010nrf1,
  author  = {Radhakrishnan, Senthil K. and others},
  title   = {Transcription factor Nrf1 mediates the proteasome recovery pathway after proteasome inhibition in mammalian cells},
  journal = {Molecular Cell},
  year    = {2010},
  note    = {Volume, pages and DOI not recorded.}
}

@article{waxman_cvae,
  author  = {Waxman, Adam J. and others},
  title   = {Cardiovascular adverse events in modern myeloma therapy},
  journal = {PMC6119131},
  note    = {First author, journal and year not firmly recorded. Source of the carfilzomib 18.1% / 51-vs-17% and TOURMALINE-MM1 4%-vs-4% figures.}
}

@article{bcj2026vascular,
  title   = {Proteasome inhibitors and vascular toxicity},
  journal = {Blood Cancer Journal},
  year    = {2026},
  note    = {Authors and exact title not recorded. s41408-026-01481-3.}
}

@article{woodle2020carfilzomib,
  author  = {Woodle, E. Steve and others},
  title   = {Carfilzomib resistance and proteasomal adaptation},
  journal = {American Journal of Transplantation},
  year    = {2020},
  doi     = {10.1111/ajt.15634},
  note    = {Exact title unverified.}
}

@article{tahoe2026cell,
  author  = {Zhang and others},
  title   = {Tahoe-100M: Mapping drug-induced molecular phenotypes at single-cell resolution},
  journal = {Cell},
  volume  = {189},
  number  = {19},
  pages   = {5945--5961.e8},
  year    = {2026},
  doi     = {10.1016/j.cell.2026.08.035},
  note    = {Cite this, not the bioRxiv 2025.02.20.639398 preprint.}
}

@misc{geneformer_modelcard,
  title = {Geneformer model card},
  note  = {huggingface.co/ctheodoris/Geneformer. V2-316M default; corpus-specific rank-value dictionary; 4096-token input.}
}

@misc{gse217898,
  title = {GSE217898: A transcriptomic atlas of drug-induced endothelial dysfunction in human endothelial cells},
  year  = {2022},
  note  = {GEO series, deposited 21 Nov 2022. Bortezomib and carfilzomib, no ixazomib; 72 bulk samples.}
}

@article{gse217421,
  title   = {Multiscale mapping of transcriptomic signatures for cardiotoxic drugs},
  journal = {Nature Communications},
  year    = {2024},
  note    = {Authors not recorded. GEO GSE217421; PMC11390749. Per-sample drug/dose table unverified.}
}

@article{iris2026,
  title   = {IRIS: Intracellular Response to Infer Signaling State},
  journal = {Nature Methods},
  year    = {2026},
  doi     = {10.1038/s41592-026-03213-8},
  note    = {Authors not recorded. Publishes no numeric cross-cell-type transfer drop.}
}

@article{biopert2026,
  title   = {BioPert},
  journal = {bioRxiv 10.64898/2026.09.28.755146},
  year    = {2026},
  note    = {Authors not recorded. Margin over the reference-delta baseline: 0.078 and 0.042 Pearson.}
}

@article{cmap2021repro,
  author  = {Lietz{\'e}n and others},
  title   = {Evaluation of Connectivity Map shows limited reproducibility},
  journal = {Scientific Reports},
  volume  = {11},
  pages   = {17624},
  year    = {2021},
  note    = {First author uncertain.}
}
```


## 9. Added 2026-12-14

Checked 2026-12-13/14 against the pages named in each entry; what could not be checked is stated per entry.

- **Phan, T. (DataXight), Dec 2026.** *A Hidden Position Effect in Tahoe-100M.* DataXight Blog. https://www.dataxight.com/blogs/a-hidden-position-effect-in-tahoe-100m. Cited for well-position confounds in Tahoe-100M. Checked: page loads, title and author (Tan Phan, CTO of DataXight) match; page dates it 9 Dec 2026, not 8 Dec. Blog post, not peer reviewed.
- **DenAdel et al. (incl. Amini, A. P. & Crawford, L.), 2026.** *Evaluating the role of pretraining dataset size and diversity on single-cell foundation model performance.* Nature Methods. doi:10.1038/s41592-026-03120-y. Cited for scFM pretraining-scale context. Checked against the bioRxiv preprint (doi:10.1101/2024.12.13.628448, title spells it "pre-training"): authors DenAdel, Hughes, Thoutam, Gupta, Navia, Fusi, Raghavan, Winter, Amini, Crawford. The Nature Methods DOI and publication could NOT be confirmed (doi.org fetch failed).
- **Kedzierska, K. Z., Crawford, L., Amini, A. P. & Lu, A. X., 2025.** *Zero-shot evaluation reveals limitations of single-cell foundation models.* Genome Biology 26(1):101. doi:10.1186/s13059-025-03574-x. Cited for the PCA baseline. Verified on PMC12007350: authors, title, Genome Biology 26, article 101, 18 Apr 2025, DOI all match.
- **Miller, H. E., Mejia, G. M., Leblanc, F. J. A., Swain, B., Wang, B. & de Lima Camillo, L. P., 2026.** *Deep learning perturbation models can outperform baselines on calibrated metrics.* Nature Biotechnology. doi:10.1038/s41587-026-03307-w. Cited for perturbation-metric calibration. NOT verified: the Nature Biotechnology page/DOI could not be fetched, and the only matching preprint found (bioRxiv 10.1101/2025.10.20.683304) is titled "Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines on Well-Calibrated Metrics"; its authors could not be read, so the author list and title above are as supplied.
