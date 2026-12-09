"""CC-final: regenerate ALL figures correctly (correct coords + legend + pred/real distinction + expression table)."""
import numpy as np, tifffile, os, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.linewidth": 0.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 8, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
})

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/mnt/storage/bzhang/data/lung_cancer_model/takano_kero/Xenium_HE/XeniumHE_LUAD_No16.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

LINEAGE_COLORS = {
    "Tumor": "#E69F00", "Macrophage": "#56B4E9", "T cell": "#0072B2",
    "B cell": "#F0E442", "NK": "#009E73", "Endothelial": "#D55E00",
    "Fibroblast": "#CC79A7", "Epithelial": "#8c8c8c", "Mast": "#000000",
    "Plasma": "#E69F00", "DC": "#56B4E9", "Monocyte": "#0072B2",
    "Neutrophil": "#F0E442", "Other": "#cccccc",
}
KEY = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]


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


def lineage_legend(ax, lineages, colors):
    handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=7) for i, t in enumerate(lineages)]
    return handles


def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    expr_r = expr[:, real]
    genes_r = [genes[i] for i in np.where(real)[0]]
    gi = {g: i for i, g in enumerate(genes)}
    gi_r = {g: i for i, g in enumerate(genes_r)}
    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)

    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    H, W = he.shape[:2]
    step = max(1, H // 2000)
    he_ds = he[::step, ::step]

    ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)
    pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)

    # === 1. Spatial gene expression (3 rows x 4 genes) + comparison table ===
    table_rows = []
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for i, g in enumerate(KEY):
        gt_e = expr[:, gi[g]]; pd_e = pred[:, gi_r[g]]
        gt_z = (gt_e - gt_e.mean()) / (gt_e.std() + 1e-8)
        pd_z = (pd_e - pd_e.mean()) / (pd_e.std() + 1e-8)
        err = pd_z - gt_z
        r = np.corrcoef(gt_z, pd_z)[0, 1]
        table_rows.append({"gene": g, "measured_mean_z": round(float(gt_z.mean()), 3),
                           "predicted_mean_z": round(float(pd_z.mean()), 3),
                           "pearson_r": round(float(r), 3)})
        for j, (val, cmap, vmin, vmax) in enumerate([(gt_z, "viridis", -2, 2),
                                                       (pd_z, "viridis", -2, 2),
                                                       (err, "RdBu_r", -3, 3)]):
            ax = axes[j, i]
            ax.imshow(he_ds.astype(np.uint8))
            sc = ax.scatter(coords[:,0]/step, coords[:,1]/step, c=val, s=0.8,
                            cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax),
                            alpha=0.85, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_title(g, fontsize=9)
            if i == 0: ax.set_ylabel(["Measured", "Predicted", "Error"][j], fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_spatial_genes.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_spatial_genes.pdf")
    plt.close()
    pd.DataFrame(table_rows).to_csv(f"{OUT}/gene_expression_comparison.csv", index=False)
    print("saved fig_spatial_genes + gene_expression_comparison.csv")

    # === 2. Cell type annotation (legend side) ===
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
    gt_l = collapse(gt); pred_l = collapse(pred_ct)
    lineages = sorted(set(gt_l), key=lambda x: list(LINEAGE_COLORS).index(x) if x in LINEAGE_COLORS else 99)
    colors = [LINEAGE_COLORS.get(t, "#cccccc") for t in lineages]
    acc = float((gt_l == pred_l).mean())

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, ann, title in [(axes[0], gt_l, "Measured-derived reference annotation"),
                           (axes[1], pred_l, f"CellField-derived annotation (acc={acc:.2f})")]:
        ax.imshow(he_ds.astype(np.uint8))
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m,0]/step, coords[m,1]/step, s=1, c=[colors[i]], alpha=0.85, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    fig.legend(handles=lineage_legend(axes[1], lineages, colors), loc="center right",
               fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_annot_he_luca.pdf")
    plt.close()
    print("saved fig_annot_he_luca (legend)")

    # === 3. UMAP: single projection, measured | predicted panels + legend ===
    import umap
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit(ez)
    u_gt = reducer.transform(ez)
    u_pd = reducer.transform(pz)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, u, ann, title in [(axes[0], u_gt, gt_l, "a  Measured (reference)"),
                               (axes[1], u_pd, pred_l, "b  Predicted")]:
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m,0], u[m,1], s=1, c=[colors[i]], alpha=0.75, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
        ax.set_xlim(u_gt[:,0].min()-1, u_gt[:,0].max()+1)
        ax.set_ylim(u_gt[:,1].min()-1, u_gt[:,1].max()+1)
    fig.legend(handles=lineage_legend(axes[1], lineages, colors), loc="center right",
               fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_umap_luca.pdf")
    plt.close()
    print("saved fig_umap_luca (measured/predicted + legend)")

    # === 4. Multi-region (CORRECT coords + legend) ===
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    regions = [(0.25, 0.25, "Region 1 (upper-left)"), (0.75, 0.25, "Region 2 (upper-right)"),
               (0.25, 0.75, "Region 3 (lower-left)"), (0.75, 0.75, "Region 4 (lower-right)")]
    half = 800
    for ax, (fx, fy, title) in zip(axes.ravel(), regions):
        cx, cy = int(W*fx), int(H*fy)
        x0, x1 = max(0, cx-half), min(W, cx+half)
        y0, y1 = max(0, cy-half), min(H, cy+half)
        ax.imshow(he[y0:y1, x0:x1].astype(np.uint8))
        m = (coords[:,0] >= x0) & (coords[:,0] < x1) & (coords[:,1] >= y0) & (coords[:,1] < y1)
        for i, t in enumerate(lineages):
            mm = m & (gt_l == t)
            if mm.sum() > 0:
                ax.scatter(coords[mm,0]-x0, coords[mm,1]-y0, s=4, c=[colors[i]], alpha=0.85, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    fig.legend(handles=lineage_legend(axes[0,0], lineages, colors), loc="center right",
               fontsize=10, title="Cell lineage", title_fontsize=11, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_regions.png", dpi=300)
    plt.close()
    print("saved fig_annot_he_regions (correct coords + legend)")

    # === 5. tSNE/UMAP (measured | predicted panels + legend) ===
    from sklearn.manifold import TSNE
    rng = np.random.RandomState(0)
    sub = rng.choice(len(expr_r), 8000, replace=False)
    ts = TSNE(n_components=2, perplexity=30, random_state=0, n_jobs=-1).fit_transform(ez[sub])
    u_sub = reducer.transform(ez[sub])
    # two rows: tSNE (measured|pred), UMAP (measured|pred)
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for i, (u, ann, title) in enumerate([(ts, gt_l[sub], "a  tSNE Measured"),
                                          (ts, pred_l[sub], "b  tSNE Predicted")]):
        ax = axes[0, i]
        for j, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m,0], u[m,1], s=2, c=[colors[j]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    for i, (u, ann, title) in enumerate([(u_sub, gt_l[sub], "c  UMAP Measured"),
                                          (u_sub, pred_l[sub], "d  UMAP Predicted")]):
        ax = axes[1, i]
        for j, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m,0], u[m,1], s=2, c=[colors[j]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    fig.legend(handles=lineage_legend(axes[0,0], lineages, colors), loc="center right",
               fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_tsne_umap_celltype.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_tsne_umap_celltype.pdf")
    plt.close()
    print("saved fig_tsne_umap_celltype (measured/predicted + legend)")


if __name__ == "__main__":
    main()
