"""Squidpy spatial analysis: neighborhood enrichment + Moran's I (using the clean spatial env)."""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scanpy as sc
import squidpy as sq

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

LINEAGE_COLORS = {
    "Tumor": "#E69F00", "Macrophage": "#56B4E9", "T cell": "#0072B2",
    "B cell": "#F0E442", "NK": "#009E73", "Endothelial": "#D55E00",
    "Fibroblast": "#CC79A7", "Epithelial": "#8c8c8c", "Mast": "#000000",
    "Plasma": "#E69F00", "DC": "#56B4E9", "Monocyte": "#0072B2",
    "Neutrophil": "#F0E442", "Other": "#cccccc",
}


def collapse(ct):
    out = []
    for t in ct:
        tl = t.lower()
        if "tumor" in tl or "cancer" in tl: out.append("Tumor")
        elif "macrophage" in tl: out.append("Macrophage")
        elif "monocyte" in tl: out.append("Monocyte")
        elif "t cell" in tl or tl.startswith("cd4") or tl.startswith("cd8"): out.append("T cell")
        elif "b cell" in tl: out.append("B cell")
        elif "nk" in tl: out.append("NK")
        elif "endothelial" in tl: out.append("Endothelial")
        elif "fibroblast" in tl or "stromal" in tl: out.append("Fibroblast")
        elif "alveolar" in tl or "epithelial" in tl or "club" in tl or "ciliated" in tl or "basal" in tl or "secretory" in tl: out.append("Epithelial")
        elif "mast" in tl: out.append("Mast")
        elif "plasma" in tl: out.append("Plasma")
        elif "dc" in tl or "dendritic" in tl: out.append("DC")
        elif "neutrophil" in tl: out.append("Neutrophil")
        else: out.append("Other")
    return np.array(out)


def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    expr_r = expr[:, real]
    genes_r = [genes[i] for i in np.where(real)[0]]
    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    gt_l = collapse(gt)

    # build AnnData
    adata = sc.AnnData(X=expr_r)
    adata.var_names = genes_r
    adata.obs["lineage"] = pd.Categorical(gt_l)
    adata.obsm["spatial"] = coords.astype(np.float32)
    print("adata:", adata.shape)

    # spatial neighbors graph
    sq.gr.spatial_neighbors(adata, coord_type="generic", n_neighs=6)
    print("spatial graph built")

    # neighborhood enrichment (measured lineage)
    sq.gr.nhood_enrichment(adata, cluster_key="lineage")
    lineages = sorted(set(gt_l))
    z = adata.uns["lineage_nhood_enrichment"]["zscore"]
    z = pd.DataFrame(z, index=lineages, columns=lineages)
    z.to_csv(f"{OUT}/nhood_enrichment_zscore.csv")
    print("nhood enrichment saved")

    # Moran's I for key genes
    key_genes = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]
    sq.gr.spatial_autocorr(adata, mode="moran", genes=[g for g in key_genes if g in adata.var_names], n_perms=100)
    moran = adata.uns["moranI"]
    moran.to_csv(f"{OUT}/moransI.csv")
    print("Moran's I:")
    print(moran[["I", "pval_norm"]].round(4))

    # plot neighborhood enrichment
    fig, ax = plt.subplots(figsize=(6, 5))
    sq.pl.nhood_enrichment(adata, cluster_key="lineage", ax=ax, cmap="RdBu_r", vmin=-10, vmax=10)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_nhood_enrichment.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("saved fig_nhood_enrichment.png")


if __name__ == "__main__":
    main()
