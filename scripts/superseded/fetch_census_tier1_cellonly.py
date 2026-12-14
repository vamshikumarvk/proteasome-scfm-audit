# Atlas fetch, cell-only version (amended 2026-12-13).
# Colab cell. No scoring here. Writes capped, donor-balanced CELL-ONLY (suspension_type == 'cell') subsamples to Drive.
# !pip -q install cellxgene-census   ;   from google.colab import drive; drive.mount('/content/drive')
import os, json
import numpy as np
import cellxgene_census

BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"
OUT = os.path.join(BASE, "tier1_atlas_v2")
os.makedirs(OUT, exist_ok=True)
PER_DONOR, CAP, SEED = 100, 3000, 0   # <=100 cells per donor x dataset, then <=3000 cells per group
WRITE = True
CENSUS = "2025-11-08"

GROUPS = {   # name: (tissue_general, cell_type)   -- all cell-only, primary data, normal disease
    "lung_capillary_EC": (["lung"], ["capillary endothelial cell", "lung microvascular endothelial cell"]),
    "brain_EC_mixed_vessel": (["brain", "cerebral cortex", "cerebellum"], ["endothelial cell", "capillary endothelial cell", "brain microvascular endothelial cell", "endothelial cell of brain"]),  # AMENDMENT: not microvascular-specific
    "PBMC_T": (["blood"], ["T cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell"]),
    "PBMC_B": (["blood"], ["B cell", "naive B cell", "memory B cell"]),
    "PBMC_mono": (["blood"], ["classical monocyte", "monocyte", "non-classical monocyte"]),
    "plasma_cell": (["blood", "bone marrow"], ["plasma cell"]),   # sanity check only
    "fibroblast": (["lung"], ["fibroblast"]),                      # sanity check only
    "hepatocyte": (["liver"], ["hepatocyte"]),                     # sanity check only
}

census = cellxgene_census.open_soma(census_version=CENSUS)
obs_df = census["census_data"]["homo_sapiens"].obs
summary = {}
for name, (tissues, ctypes) in GROUPS.items():
    filt = ("is_primary_data == True and disease == 'normal' and suspension_type == 'cell' and "
            f"tissue_general in {tissues} and cell_type in {ctypes}")
    df = obs_df.read(value_filter=filt, column_names=["soma_joinid", "cell_type", "tissue", "dataset_id", "donor_id", "assay"]).concat().to_pandas()
    df["cell_type"] = df["cell_type"].astype(str)
    sub = df.groupby(["dataset_id", "donor_id"], observed=True, group_keys=False).apply(
        lambda g: g.sample(min(len(g), PER_DONOR), random_state=SEED))
    if len(sub) > CAP:
        sub = sub.sample(CAP, random_state=SEED)
    summary[name] = {"n_available": int(len(df)), "n_available_donors": int(df.donor_id.nunique()),
                     "n_available_datasets": int(df.dataset_id.nunique()), "n_sampled": int(len(sub)),
                     "sampled_donors": int(sub.donor_id.nunique()), "sampled_datasets": int(sub.dataset_id.nunique()),
                     "sampled_by_dataset": sub.dataset_id.value_counts().head(10).to_dict(),
                     "sampled_labels": sub.cell_type.value_counts().to_dict(), "assays": sub.assay.astype(str).value_counts().to_dict()}
    print(name, "->", {k: v for k, v in summary[name].items() if k not in ("sampled_by_dataset",)})
    print("   top datasets:", summary[name]["sampled_by_dataset"])
    if WRITE and len(sub):
        a = cellxgene_census.get_anndata(census, organism="Homo sapiens", obs_coords=sorted(sub.soma_joinid.tolist()), measurement_name="RNA",
                                         column_names={"obs": ["soma_joinid", "cell_type", "tissue", "dataset_id", "donor_id", "assay", "suspension_type"]})
        a.obs["group"] = name
        a.write_h5ad(os.path.join(OUT, f"{name}.h5ad"))
        print("   wrote", name, a.shape)
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
census.close()
