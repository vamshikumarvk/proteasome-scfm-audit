"""Work out which Tahoe samples are needed, then fetch only those.

Three reasons this is a module rather than a notebook cell.

**The six verified samples are not enough.** `smp_1555/1651/1747` and
`smp_1569/1665/1761` are bortezomib and ixazomib, and both are HELD OUT of probe
training. The probe's positives come from other compounds, and the robust-z label needs
the vehicle arm of the same plates. So the sample list has to be DISCOVERED: vehicle,
plus whichever candidate coupled-stress drugs are on plates 1-3, plus the evaluated pair
for evaluation only.

**Plate matching is the whole point of the design.** The primary comparison is
restricted to the plates the evaluated pair sits on, so the vehicle, the positives and
the pair share a cell-line pool and a control arm. Pulling a positive-supplying drug from
another plate would reintroduce the batch confound the design exists to avoid.

**The one exception is the replication arm, and it brings its own vehicle.** Ixazomib
citrate on plates 10-12 is fetched together with the VEHICLE wells of those plates, not
on its own: the empirical DMSO noise floor and the responder test are both defined
against vehicle cells of the same cell line AND plate, so citrate conditions without
them come back `scorable: false` -- correct, but not the same as "did not move". Three
extra wells make the only strictly well-disjoint evaluation here fully scorable.

**The download strategy depends on a file layout I could not inspect.** So it is
detected: if the expression shards are named by plate, only the relevant shards are
pulled; otherwise it falls back to a filtered stream with a hard cap. The chosen
strategy is printed, never assumed.
"""
from __future__ import annotations

import re

# Verified 2026-12-08. Both drugs on the same three plates at the same three doses, so
# dose and vehicle are matched by construction.
PAIR_SAMPLES = {
    "smp_1555": ("bortezomib", "plate1", 0.05),
    "smp_1651": ("bortezomib", "plate2", 0.50),
    "smp_1747": ("bortezomib", "plate3", 5.00),
    "smp_1569": ("ixazomib", "plate1", 0.05),
    "smp_1665": ("ixazomib", "plate2", 0.50),
    "smp_1761": ("ixazomib", "plate3", 5.00),
}
PAIR_PLATES = ("plate1", "plate2", "plate3")
# Plate-disjoint dose replication: same active moiety, different salt and plates. This
# REPLICATES the dose axis -- plate and formulation change together, so it does not
# control for either one on its own. Its value is that it is the only strictly
# well-disjoint evaluation available.
REPLICATION_PLATES = ("plate10", "plate11", "plate12")
REPLICATION_SAMPLES = {
    "smp_2438": ("ixazomib citrate", "plate10", 0.05),
    "smp_2534": ("ixazomib citrate", "plate11", 0.50),
    "smp_2630": ("ixazomib citrate", "plate12", 5.00),
}
CITRATE_SAMPLES = tuple(REPLICATION_SAMPLES)  # back-compat alias

_VEHICLE_PAT = re.compile(r"^(dmso|vehicle|untreated|control)", re.I)


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def plan_samples(sample_rows, candidate_drugs, plates=PAIR_PLATES,
                 max_candidate_drugs: int = 12,
                 replication_plates=REPLICATION_PLATES,
                 include_replication: bool = True) -> dict:
    """Decide the sample list from a table of (sample, drug, plate) rows.

    `sample_rows` is an iterable of mappings with at least `sample`, `drug` and `plate`
    — Tahoe's `sample_metadata`, or distinct triples out of `obs_metadata`.
    `candidate_drugs` is the ordered preference list of compounds that might supply
    coupled-stress positives.

    Returns the plan and, importantly, what it could NOT find, so the notebook can stop
    with a readable reason instead of downloading and failing later.
    """
    plates = set(plates)
    rows = [r for r in sample_rows if str(r.get("plate")) in plates]
    by_drug: dict[str, list[str]] = {}
    for r in rows:
        by_drug.setdefault(_norm(r.get("drug")), []).append(str(r.get("sample")))

    vehicle = sorted({s for r in rows if _VEHICLE_PAT.match(str(r.get("drug") or ""))
                      for s in [str(r.get("sample"))]})

    wanted_pair = [s for s in PAIR_SAMPLES if s in {str(r.get("sample")) for r in rows}]
    # Fall back to the verified ids if sample_metadata does not carry the pair rows.
    if not wanted_pair:
        wanted_pair = list(PAIR_SAMPLES)

    positives: dict[str, list[str]] = {}
    for d in candidate_drugs:
        hits = by_drug.get(_norm(d), [])
        if not hits:
            # Substring fallback: Tahoe sometimes carries "drug (conc)" style strings.
            nd = _norm(d)
            hits = [s for k, v in by_drug.items() if nd and nd in k for s in v]
        if hits:
            positives[d] = sorted(set(hits))
        if len(positives) >= max_candidate_drugs:
            break

    # THE REPLICATION ARM AND ITS OWN VEHICLE WELLS.
    # The arm is useless without them: the empirical DMSO noise floor and the responder
    # test are both defined against vehicle cells of the same cell line AND plate, so
    # citrate conditions with no plate 10-12 vehicle come back `scorable: false` -- which
    # is correct, and is not the same as "did not move". Three extra wells buy a fully
    # scorable, strictly well-disjoint replication arm, so they are fetched by default.
    rep_plates = set(replication_plates or ())
    rep_rows = [r for r in sample_rows if str(r.get("plate")) in rep_plates]
    rep_arm = sorted({str(r.get("sample")) for r in rep_rows
                      if _norm(r.get("drug")).startswith(_norm("ixazomib citrate"))}
                     | ({s for s in REPLICATION_SAMPLES
                         if s in {str(r.get("sample")) for r in rep_rows}}))
    if not rep_arm and rep_rows:
        # sample_metadata did not name the arm; fall back to the verified ids, but only
        # if those plates exist in the table at all.
        rep_arm = sorted(REPLICATION_SAMPLES)
    rep_vehicle = sorted({str(r.get("sample")) for r in rep_rows
                          if _VEHICLE_PAT.match(str(r.get("drug") or ""))})

    missing = []
    # NON-FATAL: the primary experiment does not need the replication arm, so a missing
    # plate 10-12 vehicle must not stop the run. It goes in `warnings`, and
    # `replication_scorable` is False so the arm is reported as not measured.
    warnings_: list[str] = []
    if include_replication and rep_arm and not rep_vehicle:
        warnings_.append(
            "REPLICATION ARM WITHOUT ITS VEHICLE: found the ixazomib-citrate samples on "
            + ", ".join(sorted(rep_plates)) + " but no vehicle arm on those plates. The "
            "DMSO noise floor and the responder test are defined against vehicle cells "
            "of the same cell line AND plate, so every citrate condition would come back "
            "scorable: false. Either fetch the plate 10-12 vehicle wells or pass "
            "include_replication=False and report the arm as not measured.")
    if not vehicle:
        missing.append(
            "NO VEHICLE ARM on plates " + ", ".join(sorted(plates)) +
            ". The robust-z stress label is defined against vehicle cells, so without "
            "it the label silently becomes a whole-stratum z, which is a different "
            "label. Check the spelling in the drug column (Tahoe uses DMSO_TF).")
    if not positives:
        missing.append(
            "NO CANDIDATE POSITIVE-SUPPLYING DRUG found on those plates. The evaluated "
            "pair is held out of probe training, so with no other compound there is "
            "nothing to train the probe on and experiment one cannot run. This is a "
            "reportable dataset finding, not a configuration error.")

    samples = sorted(set(vehicle) | set(wanted_pair)
                     | {s for v in positives.values() for s in v})
    if include_replication:
        samples = sorted(set(samples) | set(rep_arm) | set(rep_vehicle))
    return {
        "samples": samples,
        "vehicle_samples": vehicle,
        "pair_samples": wanted_pair,
        "positive_drugs": positives,
        "plates": sorted(plates),
        # The replication arm is kept as its own key, never merged into pair_samples:
        # it is a replication, not part of the matched primary comparison.
        "replication_samples": list(rep_arm) if include_replication else [],
        "replication_vehicle_samples": list(rep_vehicle) if include_replication else [],
        "replication_plates": sorted(rep_plates),
        "replication_scorable": bool(include_replication and rep_arm and rep_vehicle),
        "warnings": warnings_,
        "missing": missing,
        "ok": not missing,
        "n_samples": len(samples),
        "note": ("the PRIMARY comparison is restricted to the plates the evaluated pair "
                 "sits on, so vehicle, positives and pair share a cell-line pool and a "
                 "control arm. The replication arm and ITS OWN vehicle wells are listed "
                 "separately and fetched alongside, because the DMSO floor and the "
                 "responder test need vehicle cells of the same cell line AND plate"),
    }


def classify_shards(filenames, plates=PAIR_PLATES) -> dict:  # noqa: D401
    """Can the download be narrowed by filename, or must it be a filtered stream?

    Detected rather than assumed: the shard naming in the repo was not inspectable from
    the authoring environment.
    """
    pats = {p: re.compile(rf"(^|[^0-9a-z]){p}([^0-9]|$)", re.I) for p in plates}
    matched = sorted({f for f in filenames for p in pats.values() if p.search(f)})
    return {
        "strategy": "shard_subset" if matched else "filtered_stream",
        "matched_shards": matched,
        "n_total_shards": len(list(filenames)),
        "why": ("shard names carry plate identifiers, so only the relevant shards are "
                "downloaded" if matched else
                "shard names carry no plate identifier, so the rows are selected by a "
                "filtered stream with a hard cap instead"),
    }


def stream_plan(samples, per_sample: int, hard_cap_rows: int = 40_000_000) -> dict:
    """Budget for the fallback path, so a stream cannot run unbounded.

    `hard_cap_rows` is the number of rows read, not kept. Hitting it means the needed
    samples were not found in that many rows, which is a result to report rather than a
    reason to raise the cap: the layout is then not what this plan assumed.
    """
    return {
        "samples": list(samples),
        "per_sample_target": per_sample,
        "n_cells_target": len(list(samples)) * per_sample,
        "hard_cap_rows": hard_cap_rows,
        "on_cap": ("stop and report: the samples were not found within the cap, so the "
                   "file layout is not what this plan assumed. Do not raise the cap "
                   "blindly."),
    }
