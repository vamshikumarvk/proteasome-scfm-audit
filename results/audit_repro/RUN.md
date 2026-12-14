Run id audit-repro-20261213-r01 (2026-12-14, cloud container, 4 CPU). Script: scripts/runs/audit_repro_20261213_r01.py (identical copy).
Inputs: a local copy of colab_upload/toxprobe_gf data/cells.parquet, tokens.npz (reassembled from audit_20261213/tokens.npz.part_aa/ab/ac), recipe.json,
audit_20261213/trained_L17.npz + random_L17.npz (flat layer-17 extracts; fingerprints ba544a3593b3f8f1 / 58e904eb4959ee8c, match the headline run),
results_boot1000/activity_and_escapers.csv, tahoe_data/scores_cap20.npz (step28 cache), metadata/pair_audit.json.
Command: AUDIT_REPRO_BASE=<dir> AUDIT_REPRO_L17_TRAINED=.. AUDIT_REPRO_L17_RANDOM=.. AUDIT_REPRO_SCORES=.. AUDIT_REPRO_AUDIT=.. AUDIT_REPRO_OUT=.. python -I audit_repro_20261213_r01.py   (about 6 minutes)
In the local run the script's defaults point at emb/trained and emb/random directly (per-line npz, layer index 17) instead of the flat files; not run that way here.
