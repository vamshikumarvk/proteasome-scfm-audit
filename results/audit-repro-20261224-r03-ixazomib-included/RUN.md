# audit-repro-20261224-r03-ixazomib-included

Sensitivity run, NOT the headline design. `AUDIT_REPRO_INCLUDE_INERT=1 python scripts/runs/audit_repro_20261224_r02.py` (same inputs, seed 0, layer 17, pinned recipes verified).
Plain ixazomib is treated as an ordinary proteasome-inhibitor arm: it enters the distress axis, is paired same-mechanism with bortezomib and ixazomib citrate, and cross-mechanism with the MEK and HSP90 drugs. Six drugs, classes 3/2/1: 14 pair types, 1,917 rows, 24 physical wells, 45 well pairs, 60 label assignments (minimum one-sided p = 1/60 = 0.0167).

Blocks A, B and B2 only. No cell-line bootstrap intervals were computed. P-values here are NOT comparable with the five-drug r02 values (different design, different number of assignments) and are not claims of significance: exchangeability is doubtful (AUDIT_LOG.md, Limitation 7).

**Provenance gap.** Exact code revision NOT recorded and not recoverable: produced 2026-12-24 by the r02 script after the `AUDIT_REPRO_INCLUDE_INERT` mode was added and before the later hardening (layer, coverage, run-guard and provenance changes), on top of commit `a4767b3` with uncommitted edits. No code hashes, command line or package versions were stored. The numbers do not depend on the later hardening (the default-design numbers were re-verified identical after it); to attach exact provenance, rerun `AUDIT_REPRO_INCLUDE_INERT=1` into a fresh folder from a committed revision.
