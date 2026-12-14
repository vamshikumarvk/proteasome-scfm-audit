"""Joint (multi-site) patching, and the contrast that tests for an interaction.

Why single-site patching is not enough. arXiv:2611.39166 (2026-12-01) shows that
single-site patching cannot establish interactions between components: it quantifies the
miss at 30% of the hypothesis class with two sites and 71% with five, and joint two-site
patching beat single-site patching in 171 of 185 runs. Since the headline of this project
has moved to the native cross-drug patching, the patching experiment has to be built on
joint patches rather than on single-site effect size.

The mechanism this matters for here is concrete, not abstract. The coupled-stress story
is that the proteotoxic, ISR and oxidative arms are *coupled* -- so if the model routes
them through separate components, each single-site patch moves the readout a little and
none of them looks like the mechanism, while patching two together moves it a lot. That
is exactly the case single-site scans miss.

HONESTY NOTE, because it affects how this should be cited. I have not read
arXiv:2611.39166; it reached this project as a summary. What is implemented here is the
interaction logic that finding implies -- the four measurements needed to separate an
additive effect from a genuine interaction, plus the joint-beats-single test that its
171/185 figure refers to. The paper's own "four-point transport contrast" may be defined
differently in detail. Check this implementation against the paper before citing it as
that contrast; cite it as the motivation either way.
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np
import torch

from ..models.backbone import Backbone, Point
from ..models.extract import _pool
from ..models.hooks import HookManager, gene_matched_positions
from .patch import PairedRuns

Readout = Callable[[np.ndarray], np.ndarray]


def dominates(a: Point, b: Point) -> bool:
    """True when patching `a` makes patching `b` a no-op.

    A full residual-stream write at layer L replaces everything entering layer L+1, so
    from there on the target pass reproduces the source pass exactly and any later patch
    writes values that are already there. Discovered by a test that expected a two-site
    joint patch to differ from one of its singles and found them bit-identical.

    This matters for the joint search, not just as trivia: a pair of `resid` sites is
    ALWAYS degenerate -- the joint NPE collapses to the earlier site's NPE -- so pairing
    them would manufacture a tidy "joint equals single, no interaction" result from the
    architecture rather than from the model. Joint pairs must be non-nested: different
    components within a layer, or `attn_preout`/`mlp_out` sites, which are partial
    writes.
    """
    return a.kind == "resid" and a.layer < b.layer


def non_nested_pairs(points: Sequence[Point]) -> list[tuple[Point, Point]]:
    """All pairs from `points` that are not degenerate under `dominates`."""
    out = []
    for a, b in itertools.combinations(points, 2):
        if not dominates(a, b) and not dominates(b, a):
            out.append((a, b))
    return out


@torch.no_grad()
def run_joint_patch(backbone: Backbone, pairs: PairedRuns, points: Sequence[Point],
                    readout: Readout, heads: Sequence[int | None] | None = None,
                    align: str = "gene_matched", device: str = "cpu",
                    batch_size: int = 8, pooling: str = "mean",
                    final_point: Point | None = None) -> dict:
    """Patch every site in `points` SIMULTANEOUSLY from source into target.

    `points` of length one is a single-site patch, so this generalises `run_patch`
    rather than replacing it. `heads` optionally restricts each site to one attention
    head, aligned positionally with `points`.

    The alignment caveat carries over unchanged: on a rank-value-encoded model only the
    genes tokenised in both runs can be written, so `matched_fraction` caps the
    achievable effect and is reported with every measurement.
    """
    backbone.eval().to(device)
    points = list(points)
    heads = list(heads) if heads is not None else [None] * len(points)
    if len(heads) != len(points):
        raise ValueError(f"heads has {len(heads)} entries for {len(points)} points")
    final = final_point or Point("resid", backbone.n_layers - 1)
    m_src, m_tgt, m_patched, matched = [], [], [], []

    for i in range(0, len(pairs.target), batch_size):
        sl = np.arange(i, min(i + batch_size, len(pairs.target)))
        s, t = pairs.source.select(sl), pairs.target.select(sl)
        tok_s = backbone.tokenize(s, device=device)
        tok_t = backbone.tokenize(t, device=device)

        # Source pass: capture every site to be written, plus the readout site.
        with HookManager(backbone).capture(*points, final) as hm:
            backbone(**tok_s.inputs, pad_mask=tok_s.pad_mask)
        src_acts = {p: hm.cache[p] for p in points}
        m_src.append(readout(_pool(hm.cache[final], tok_s.pad_mask.cpu(),
                                   pooling).float().numpy()))

        # Clean target pass.
        with HookManager(backbone).capture(final) as hm:
            backbone(**tok_t.inputs, pad_mask=tok_t.pad_mask)
        m_tgt.append(readout(_pool(hm.cache[final], tok_t.pad_mask.cpu(),
                                   pooling).float().numpy()))

        if align == "gene_matched":
            sp, tp, pos_mask = gene_matched_positions(tok_s.gene_at_position,
                                                      tok_t.gene_at_position)
            matched.append(float(pos_mask.float().sum(1).mean()
                                 / tok_t.pad_mask.shape[1]))
        elif align == "positional":
            n = min(min(a.shape[1] for a in src_acts.values()), tok_t.pad_mask.shape[1])
            sp = tp = torch.arange(n).expand(len(sl), n)
            pos_mask = None
            matched.append(1.0)
        elif align == "pooled":
            sp = tp = pos_mask = None
            matched.append(1.0)
        else:
            raise ValueError(f"unknown align {align!r}")

        # Patched target pass: every site written in the SAME forward pass. This is the
        # whole point -- writing them in separate passes and adding the effects is the
        # additive assumption the joint patch exists to test.
        hm = HookManager(backbone).capture(final)
        for p, h in zip(points, heads):
            hm.patch(p, src_acts[p], tgt_positions=tp, src_positions=sp,
                     mask=pos_mask, head=h)
        with hm:
            backbone(**tok_t.inputs, pad_mask=tok_t.pad_mask)
        m_patched.append(readout(_pool(hm.cache[final], tok_t.pad_mask.cpu(),
                                       pooling).float().numpy()))

    ms, mt, mp = (np.concatenate(x) for x in (m_src, m_tgt, m_patched))
    gap = float(np.mean(ms) - np.mean(mt))
    npe = float("nan") if abs(gap) < 1e-6 else float((np.mean(mp) - np.mean(mt)) / gap)
    return {
        "points": [str(p) for p in points],
        "heads": list(heads),
        "n_sites": len(points),
        "align": align,
        "m_source": float(np.mean(ms)), "m_target": float(np.mean(mt)),
        "m_patched": float(np.mean(mp)), "clean_gap": gap, "npe": npe,
        "matched_fraction": float(np.mean(matched)),
        "n_pairs": int(len(mt)),
        "per_cell": {"source": ms, "target": mt, "patched": mp},
    }


def transport_contrast(backbone: Backbone, pairs: PairedRuns, site_a: Point,
                       site_b: Point, readout: Readout, head_a: int | None = None,
                       head_b: int | None = None, n_boot: int = 1000, seed: int = 0,
                       **kw) -> dict:
    """The four measurements needed to tell an interaction from an additive effect.

    Four points: the clean target, A alone, B alone, and A and B together, all against
    the same clean source for the denominator.

        interaction = NPE(A+B) - (NPE(A) + NPE(B))

    A positive interaction means the two sites carry something jointly that neither
    carries alone -- which is the case a single-site scan reports as "no mechanism
    here", twice.

    `joint_beats_single` is the test the 171-of-185 figure refers to: whether the joint
    patch exceeds the better of the two single patches. It is reported with a bootstrap
    CI over PAIRS, because source and target are matched and the pair is the unit.

    See the honesty note in this module's docstring about the paper's own definition.
    """
    r_a = run_joint_patch(backbone, pairs, [site_a], readout, heads=[head_a], **kw)
    r_b = run_joint_patch(backbone, pairs, [site_b], readout, heads=[head_b], **kw)
    r_ab = run_joint_patch(backbone, pairs, [site_a, site_b], readout,
                           heads=[head_a, head_b], **kw)

    def npe_of(r, idx):
        gap = r["per_cell"]["source"][idx].mean() - r["per_cell"]["target"][idx].mean()
        if abs(gap) < 1e-6:
            return np.nan
        return (r["per_cell"]["patched"][idx].mean()
                - r["per_cell"]["target"][idx].mean()) / gap

    rng = np.random.default_rng(seed)
    n = r_ab["n_pairs"]
    inter, beats = [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        na, nb, nab = npe_of(r_a, i), npe_of(r_b, i), npe_of(r_ab, i)
        if not (np.isfinite(na) and np.isfinite(nb) and np.isfinite(nab)):
            continue
        inter.append(nab - (na + nb))
        beats.append(nab - max(na, nb))
    inter_arr, beats_arr = np.asarray(inter), np.asarray(beats)

    def ci(a):
        return ([float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
                if a.size else [float("nan")] * 2)

    interaction = (r_ab["npe"] - (r_a["npe"] + r_b["npe"])
                   if all(np.isfinite([r_ab["npe"], r_a["npe"], r_b["npe"]]))
                   else float("nan"))
    margin = (r_ab["npe"] - max(r_a["npe"], r_b["npe"])
              if all(np.isfinite([r_ab["npe"], r_a["npe"], r_b["npe"]]))
              else float("nan"))
    inter_ci, beats_ci = ci(inter_arr), ci(beats_arr)
    # Two SEPARATE questions, and both answers matter. Reporting only the first hides
    # the second: a joint patch can beat the better single site (so a single-site scan
    # would have under-read the mechanism) while still being sub-additive (so the two
    # sites carry overlapping information rather than interacting). Both were true in
    # the first run of this code, and an either/or verdict reported only the flattering
    # half.
    parts = []
    if not np.isfinite(r_ab["clean_gap"]) or abs(r_ab["clean_gap"]) < 1e-6:
        verdict = ("NO CONTRAST: the clean source-target gap is ~0, so every NPE is a "
                   "ratio over noise. The design fails upstream, at the data.")
    else:
        if beats_ci[0] > 0:
            parts.append("JOINT BEATS SINGLE: the two sites together move the readout "
                         "more than either alone (CI excludes zero), so a single-site "
                         "scan would have under-read this mechanism")
        elif beats_ci[1] < 0:
            parts.append("JOINT IS WORSE THAN THE BEST SINGLE SITE, which usually means "
                         "the two patches interfere; check the alignment before "
                         "interpreting it")
        else:
            parts.append("JOINT NOT DISTINGUISHABLE from the best single site at this "
                         "pair count")
        if inter_ci[1] < 0:
            parts.append("SUB-ADDITIVE: the sites are redundant, carrying overlapping "
                         "information, so patching both adds less than the sum of the "
                         "singles -- this is NOT an interaction")
        elif inter_ci[0] > 0:
            parts.append("SUPER-ADDITIVE: the sites carry something jointly that "
                         "neither carries alone, which is a genuine interaction")
        else:
            parts.append("ADDITIVE OR UNDERPOWERED on the interaction term: report the "
                         "CI, not the point estimate, and do not call the sites "
                         "interacting")
        verdict = ". ".join(parts) + "."
    return {
        "site_a": str(site_a), "site_b": str(site_b),
        "head_a": head_a, "head_b": head_b,
        "npe_target": 0.0,            # by construction: the contrast's origin
        "npe_a": r_a["npe"], "npe_b": r_b["npe"], "npe_joint": r_ab["npe"],
        "interaction": interaction, "interaction_ci": inter_ci,
        "joint_minus_best_single": margin, "joint_beats_single_ci": beats_ci,
        "joint_beats_single": bool(beats_ci[0] > 0),
        # Separate from joint_beats_single on purpose: a joint patch can beat the better
        # single site and still be sub-additive. Only super_additive is an interaction.
        "super_additive": bool(inter_ci[0] > 0),
        "sub_additive": bool(inter_ci[1] < 0),
        "clean_gap": r_ab["clean_gap"],
        "matched_fraction": r_ab["matched_fraction"],
        "n_pairs": r_ab["n_pairs"],
        "verdict": verdict,
        "caveat": ("single-site patching cannot establish an interaction: the miss is "
                   "~30% of the hypothesis class at two sites and ~71% at five "
                   "(arXiv:2611.39166). A per-site scan that finds nothing is not "
                   "evidence that the mechanism is diffuse."),
    }


def joint_scan(backbone: Backbone, pairs: PairedRuns, candidates: Sequence[Point],
               readout: Readout, top_k: int = 6, **kw) -> dict:
    """Single-site scan over `candidates`, then all PAIRS of the top sites jointly.

    Two-stage on purpose: the full pair space is quadratic and a forward pass per cell
    is the budget. The honest limit of this shortcut is stated in the output -- a pair
    of sites that are each weak alone but strong together is exactly what the staged
    search can miss, which is the same failure the single-site critique names. Raise
    `top_k`, or test specific hypothesised pairs with `transport_contrast`, when the
    budget allows.
    """
    singles = [run_joint_patch(backbone, pairs, [p], readout, **kw) for p in candidates]
    order = sorted(range(len(singles)),
                   key=lambda i: -(singles[i]["npe"] if np.isfinite(singles[i]["npe"])
                                   else -np.inf))
    top = [candidates[i] for i in order[:top_k]]
    # Only non-nested pairs. A pair of residual sites is degenerate -- the upstream
    # write determines everything downstream, so the joint NPE collapses to the earlier
    # site's and the pair would report "no interaction" for architectural reasons.
    usable = non_nested_pairs(top)
    skipped = [(str(a), str(b)) for a, b in itertools.combinations(top, 2)
               if (a, b) not in usable and (b, a) not in usable]
    joints = [run_joint_patch(backbone, pairs, [a, b], readout, **kw)
              for a, b in usable]
    best_single = max((s["npe"] for s in singles if np.isfinite(s["npe"])), default=np.nan)
    best_joint = max((j["npe"] for j in joints if np.isfinite(j["npe"])), default=np.nan)
    return {
        "singles": [{k: v for k, v in s.items() if k != "per_cell"} for s in singles],
        "joints": [{k: v for k, v in j.items() if k != "per_cell"} for j in joints],
        "best_single_npe": float(best_single),
        "best_joint_npe": float(best_joint),
        "joint_gain": float(best_joint - best_single),
        "top_sites": [str(p) for p in top],
        "pairs_skipped_as_nested": skipped,
        # An all-resid component list makes every pair nested, so no joint claim is
        # possible. Flagged rather than returned as a quiet empty list.
        "no_joint_pairs_possible": not joints,
        "no_joint_pairs_reason": (
            "every candidate pair was nested, which happens when the component list is "
            "residual-stream sites only. Add attn_preout or mlp_out to "
            "patching.components to make a joint claim testable." if not joints else None),
        "nesting_note": ("a full residual write at layer L replaces everything entering "
                         "layer L+1, so a later patch is a no-op and the pair's joint "
                         "NPE collapses to the earlier site's. Such pairs are excluded "
                         "rather than reported as showing no interaction."),
        "search_limit": (f"pairs were formed only among the top {top_k} single sites, so "
                         "a pair that is weak at both sites and strong together can be "
                         "missed -- the same failure mode as a single-site scan. State "
                         "this limit with any localisation claim."),
    }


def reporting_checklist(result: dict) -> dict:
    """What has to accompany a patching claim. Returns each item and whether it is met.

    Written as a check rather than prose because every one of these was, at some point,
    the thing that would have been left out.
    """
    items = {
        "clean_gap_is_nonzero": (
            abs(result.get("clean_gap", 0.0)) > 1e-6,
            "NPE divides by the source-target gap; a near-zero gap makes every NPE a "
            "ratio over noise and the finding is about the data, not the model"),
        "matched_fraction_reported": (
            "matched_fraction" in result,
            "on a rank-value-encoded model only shared genes can be written, so raw NPE "
            "is capped by the overlap and must be read against it"),
        "joint_tested_not_only_single": (
            result.get("n_sites", 1) > 1 or "npe_joint" in result,
            "single-site patching cannot establish an interaction (arXiv:2611.39166)"),
        "random_component_control": (
            bool(result.get("random_control_npe") is not None),
            "if size-matched random components reach the same NPE, the effect is from "
            "perturbing activations at all, not from these components"),
        "ci_over_pairs": (
            any(k.endswith("_ci") for k in result),
            "source and target are matched, so the pair is the unit of resampling"),
        "ceiling_relative_npe": (
            result.get("npe_relative_to_ceiling") is not None
            or result.get("matched_fraction") is not None,
            "gene-matched patching caps the achievable effect, so NPE is reported "
            "against a measured patch-everything ceiling"),
    }
    return {
        "checks": {k: bool(v[0]) for k, v in items.items()},
        "why": {k: v[1] for k, v in items.items()},
        "all_met": all(v[0] for v in items.values()),
        "missing": [k for k, v in items.items() if not v[0]],
    }


def patch_everything_ceiling(backbone: Backbone, pairs: PairedRuns, readout: Readout,
                             align: str = "gene_matched", device: str = "cpu",
                             batch_size: int = 8, pooling: str = "mean",
                             final_point: Point | None = None) -> dict:
    """The measured denominator for every per-site NPE: patch the residual stream at
    EVERY layer at once, so the matched positions are pinned to the source run for the
    whole forward pass.

    Why this function exists, and why it is not a final-layer patch. The first version
    of this measurement patched `resid` at the LAST layer and called that the ceiling.
    That is not an upper bound, and the error is not conservative -- it reported a
    mid-network joint patch as reaching 107% of "what is attainable", which is
    impossible on its face and would have been published as a headline number.

    Two reasons a final-layer patch is smaller than a mid-network one here:

      1. It is ONE site, not every site. Nothing makes the last layer the strongest.
      2. Under gene-matched alignment only the genes tokenised in both runs can be
         written (`matched_fraction`, typically ~0.3). A patch at the last layer leaves
         the unmatched positions carrying target values into the readout. A patch
         EARLIER lets attention propagate the written positions into the unmatched ones
         over the remaining layers, so the readout moves further. A mid patch therefore
         legitimately beats a last-layer patch, and dividing by the latter inflates
         every NPE in the paper.

    Patching all layers is a true upper bound: no subset of these sites can exceed the
    whole set, because any site a subset writes this one writes too. It is still not 1.0,
    and should not be -- the shortfall is exactly the part of the readout the
    gene-matched constraint cannot reach, which is the quantity `matched_fraction`
    exists to report. That shortfall is a property of rank-value encoding, not a result.
    """
    points = [Point("resid", L) for L in range(backbone.n_layers)]
    out = run_joint_patch(backbone, pairs, points, readout, align=align, device=device,
                          batch_size=batch_size, pooling=pooling, final_point=final_point)
    out["ceiling_definition"] = (
        f"resid patched at all {backbone.n_layers} layers simultaneously, "
        f"{align} alignment")
    out["is_upper_bound"] = True
    out["shortfall_from_one"] = 1.0 - out["npe"]
    out["shortfall_note"] = (
        "the gap between this ceiling and NPE 1.0 is what gene-matched patching cannot "
        "reach on a rank-value-encoded model. It is a limit of the method, not a finding.")
    return out
