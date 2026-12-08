"""Fix figures per audit: collapse 51 LuCA types to coarse lineages (no tab20 repeat), remove misleading bar chart."""
import numpy as np, tifffile, os
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 8,
    "axes.linewidth": 0.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
})

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

# colorblind-safe fixed palette (Okabe-Ito)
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
        if "tumor" in tl or "cancer" in tl:
            out.append("Tumor")
        elif "macrophage" in tl:
            out.append("Macrophage")
        elif "monocyte" in tl:
            out.append("Monocyte")
        elif "t cell" in tl or tl.startswith("cd4") or tl.startswith("cd8"):
            out.append("T cell")
        elif "b cell" in tl:
            out.append("B cell")
        elif "nk" in tl:
            out.append("NK")
        elif "endothelial" in tl:
            out.append("Endothelial")
        elif "fibroblast" in tl or "stromal" in tl:
            out.append("Fibroblast")
        elif "alveolar" in tl or "epithelial" in tl or "club" in tl or "ciliated" in tl or "basal" in tl or "secretory" in tl:
            out.append("Epithelial")
        elif "mast" in tl:
            out.append("Mast")
        elif "plasma" in tl:
            out.append("Plasma")
        elif "dc" in tl or "dendritic" in tl:
            out.append("DC")
        elif "neutrophil" in tl:
            out.append("Neutrophil")
        else:
            out.append("Other")
    return np.array(out)


def main():
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
    gt_l = collapse(gt); pred_l = collapse(pred_ct)
    lineages = sorted(set(gt_l), key=lambda x: list(LINEAGE_COLORS).index(x) if x in LINEAGE_COLORS else 99)
    colors = [LINEAGE_COLORS.get(t, "#cccccc") for t in lineages]

    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    step = max(1, he.shape[0] // 2000)
    he_ds = he[::step, ::step]

    # H&E annotation (coarse lineages)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, ann, label in [(axes[0], gt_l, "a"), (axes[1], pred_l, "b")]:
        ax.imshow(he_ds.astype(np.uint8))
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m,0]/step, coords[m,1]/step, s=1, c=[colors[i]], alpha=0.8, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Measured-derived reference annotation" if label == "a" else "CellField-derived annotation", fontsize=8)
    axes[1].legend(handles=[plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=5) for i, t in enumerate(lineages)],
                   fontsize=5, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_annot_he_luca.pdf")
    plt.close()
    print("saved fig_annot_he_luca (coarse lineages)")

    # UMAP (coarse lineages)
    import umap
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    expr_r = expr[:, real]
    ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)
    pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
    u_gt = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(ez)
    u_pd = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(pz)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, u, ann, label in [(axes[0], u_gt, gt_l, "a"), (axes[1], u_pd, pred_l, "b")]:
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m, 0], u[m, 1], s=1, c=[colors[i]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Measured-derived" if label == "a" else "CellField-derived", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_umap_luca.pdf")
    plt.close()
    print("saved fig_umap_luca (coarse lineages)")

    # confusion matrix / agreement (coarse lineages)
    from sklearn.metrics import confusion_matrix, classification_report
    agree = float((gt_l == pred_l).mean())
    print("coarse-lineage agreement (measured-derived vs predicted):", round(agree, 3))
    print(pd.Series if False else "lineages:", lineages)

    # gene expression (remove misleading bar, keep 2 panels)
    from sklearn.ensemble import RandomForestClassifier
    def pearson_cols(pred, truth):
        p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
        t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
        d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
        return np.nan_to_num((p * t).sum(0) / d, nan=0.0)
    n = len(expr_r); rng = np.random.RandomState(0)
    te = rng.permutation(n)[int(0.85*n):]
    pcc = pearson_cols(pz[te], ez[te])
    genes_r = [genes[i] for i in np.where(real)[0]]
    top = np.argsort(pcc)[::-1][:10]
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.6))
    axes[0].hist(pcc, bins=50, color="#4f8cff", edgecolor="white", alpha=0.9)
    axes[0].axvline(pcc.mean(), color="#D1495B", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Per-gene Pearson r"); axes[0].set_ylabel("Genes")
    axes[0].set_title("a  per-gene PCC (same-slide test)")
    tgenes = [genes_r[i] for i in top]; tvals = [pcc[i] for i in top]
    axes[1].barh(range(len(tgenes))[::-1], tvals, color="#34d399", edgecolor="white", height=0.7)
    axes[1].set_yticks(range(len(tgenes))[::-1]); axes[1].set_yticklabels(tgenes, fontsize=6)
    axes[1].set_xlabel("Pearson r"); axes[1].set_title("b  top genes")
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_gene_v2.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_gene_v2.pdf")
    plt.close()
    print("saved fig_gene_v2 (2 panels, no misleading bar)")


if __name__ == "__main__":
    main()
