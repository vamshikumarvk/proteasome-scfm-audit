# Tier 1 atlas fetch: run in a Colab cell (free T4 runtime is fine; no GPU needed).
# Pre-registered: see notes/tier1-pi-vulnerability-feasibility-2026-12-12.md
# Pulls a capped random subsample of RESTING cells (normal, primary data) per cell type from CELLxGENE Census.
# Prints cell counts per type BEFORE writing anything. No scoring happens here.
#
# Colab first:  !pip -q install cellxgene-census
import os, random, json
import numpy as np
import cellxgene_census

BASE = "/content/drive/MyDrive/ai_bio/toxprobe_gf"   # mount Drive first: from google.colab import drive; drive.mount('/content/drive')
OUT = os.path.join(BASE, "tier1_atlas")
os.makedirs(OUT, exist_ok=True)
CAP, FLOOR, SEED = 2000, 200, 0

# (label, tissue_general values, cell_type values). Edit ONLY by checking the printed counts, not results.
GROUPS = {
    "lung_capillary_EC": (["lung"], ["lung microvascular endothelial cell", "capillary endothelial cell"]),
    # PRE-REGISTERED 2026-12-13: primary brain group = capillary-labelled EC only; sensitivity = all brain EC (92% bare 'endothelial cell').
    "brain_capillary_EC": (["brain", "cerebral cortex", "cerebellum"], ["capillary endothelial cell"]),
    "brain_allEC_sensitivity": (["brain", "cerebral cortex", "cerebellum"], ["endothelial cell", "capillary endothelial cell", "brain microvascular endothelial cell", "endothelial cell of brain"]),
    "PBMC_T": (["blood"], ["T cell", "CD4-positive, alpha-beta T cell", "CD8-positive, alpha-beta T cell"]),
    "PBMC_B": (["blood"], ["B cell", "naive B cell", "memory B cell"]),
    "PBMC_mono": (["blood"], ["classical monocyte", "monocyte", "non-classical monocyte"]),
    "plasma_cell": (["blood", "bone marrow"], ["plasma cell"]),          # sanity check only
    "fibroblast": (["lung"], ["fibroblast"]),                              # sanity check only
    "hepatocyte": (["liver"], ["hepatocyte"]),                             # sanity check only
}

census = cellxgene_census.open_soma(census_version="2025-11-08")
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
    print("   labels:", {k: v for k, v in counts[name]["cell_types_hit"].items() if v > 0}, "| suspension:", df.suspension_type.value_counts().to_dict())
    print("   by suspension (cells/donors/datasets):", {k: (int(len(g)), int(g.donor_id.nunique()), int(g.dataset_id.nunique())) for k, g in df.groupby("suspension_type", observed=True)})
    flag = "OK" if len(j) >= FLOOR else "UNDERPOWERED (<%d)" % FLOOR
    print(f"{name:26s} total={len(j):>8d} donors={counts[name]['n_donors']:>4d} datasets={counts[name]['n_datasets']:>3d}  {flag}")

json.dump(counts, open(os.path.join(OUT, "counts.json"), "w"), indent=1)

# Only write cells if the user has reviewed the printed counts: set WRITE = True and rerun this cell.
WRITE = False
if WRITE:
    import anndata as ad
    for name, j in ids.items():
        if len(j) == 0: continue
        a = cellxgene_census.get_anndata(census, organism="Homo sapiens", obs_coords=sorted(j), measurement_name="RNA")
        a.obs["group"] = name
        a.write_h5ad(os.path.join(OUT, f"{name}.h5ad"))
        print("wrote", name, a.shape)
census.close()
