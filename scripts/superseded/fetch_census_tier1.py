import os, json
import numpy as np
import cellxgene_census

WRITE = False  # count-only run; no h5ad is ever written by this script
import os
BASE = os.path.join(os.environ.get("AI_BIO_DIR", "."), "tier1_atlas")
OUT = os.path.join(BASE, "tier1_atlas")
os.makedirs(OUT, exist_ok=True)
CAP, FLOOR, SEED = 2000, 200, 0

GROUPS = {
    "lung_capillary_EC": (["lung"], ["lung microvascular endothelial cell", "capillary endothelial cell", "general capillary cell", "aerocyte"]),
    "brain_microvascular_EC": (["brain", "cerebral cortex", "cerebellum"], ["brain microvascular endothelial cell", "endothelial cell of brain", "capillary endothelial cell", "endothelial cell"]),
    "PBMC_T": (["blood"], ["T cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell"]),
    "PBMC_B": (["blood"], ["B cell", "naive B cell", "memory B cell"]),
    "PBMC_mono": (["blood"], ["classical monocyte", "monocyte", "non-classical monocyte"]),
    "plasma_cell": (["blood", "bone marrow"], ["plasma cell"]),
    "fibroblast": (["lung"], ["fibroblast"]),
    "hepatocyte": (["liver"], ["hepatocyte"]),
}

census = cellxgene_census.open_soma(census_version="stable")
obs_df = census["census_data"]["homo_sapiens"].obs
counts = {}
ids = {}
for name, (tissues, ctypes) in GROUPS.items():
    filt = ("is_primary_data == True and disease == 'normal' and "
            f"tissue_general in {tissues} and cell_type in {ctypes}")
    df = obs_df.read(value_filter=filt, column_names=["soma_joinid", "cell_type", "tissue", "dataset_id", "donor_id", "suspension_type"]).concat().to_pandas()
    counts[name] = {"n_total": int(len(df)), "n_datasets": int(df.dataset_id.nunique()), "n_donors": int(df.donor_id.nunique()),
                    "cell_types_hit": df.cell_type.value_counts().to_dict(), "tissues_hit": df.tissue.value_counts().head(5).to_dict()}
    rng = np.random.default_rng(SEED)
    j = df.soma_joinid.values
    ids[name] = rng.choice(j, size=min(CAP, len(j)), replace=False).tolist() if len(j) else []
    flag = "OK" if len(j) >= FLOOR else "UNDERPOWERED (<%d)" % FLOOR
    print(f"{name:26s} total={len(j):>8d} donors={counts[name]['n_donors']:>4d} datasets={counts[name]['n_datasets']:>3d}  {flag}")

json.dump(counts, open(os.path.join(OUT, "counts.json"), "w"), indent=1)
census.close()
