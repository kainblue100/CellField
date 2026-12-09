"""Fix: UMAP/tSNE use SAME coordinates (colored by measured vs predicted lineage), H&E semi-transparent, accuracy table."""
import numpy as np, tifffile, pandas as pd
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
    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
    gt_l = collapse(gt); pred_l = collapse(pred_ct)
    lineages = sorted(set(gt_l), key=lambda x: list(LINEAGE_COLORS).index(x) if x in LINEAGE_COLORS else 99)
    colors = [LINEAGE_COLORS.get(t, "#cccccc") for t in lineages]

    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    H, W = he.shape[:2]
    step = max(1, H // 2000)
    he_ds = he[::step, ::step]

    ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)

    # === accuracy table (per-lineage) ===
    from sklearn.metrics import classification_report
    report = classification_report(gt_l, pred_l, labels=lineages, output_dict=True, zero_division=0)
    acc = float((gt_l == pred_l).mean())
    acc_rows = []
    for t in lineages:
        r = report.get(t, {})
        acc_rows.append({"lineage": t, "precision": round(r.get("precision",0),3),
                         "recall": round(r.get("recall",0),3), "f1": round(r.get("f1-score",0),3),
                         "support": int(r.get("support",0))})
    acc_rows.append({"lineage": "OVERALL ACCURACY", "precision": "", "recall": "", "f1": round(acc,3), "support": len(gt_l)})
    pd.DataFrame(acc_rows).to_csv(f"{OUT}/celltype_accuracy_table.csv", index=False)
    print("saved celltype_accuracy_table.csv, overall acc =", round(acc, 3))

    # === UMAP: fit on measured, SAME coords for both panels, colored by gt_l vs pred_l ===
    import umap
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit(ez)
    u = reducer.transform(ez)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, ann, title in [(axes[0], gt_l, "a  Measured lineage (reference)"),
                           (axes[1], pred_l, "b  Predicted lineage (same UMAP)")]:
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m,0], u[m,1], s=1, c=[colors[i]], alpha=0.75, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    fig.legend(handles=[plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=7) for i, t in enumerate(lineages)],
               loc="center right", fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_umap_luca.pdf")
    plt.close()
    print("saved fig_umap_luca (same coords, colored by measured vs predicted)")

    # === tSNE/UMAP: same coords for both ===
    from sklearn.manifold import TSNE
    rng = np.random.RandomState(0)
    sub = rng.choice(len(expr_r), 8000, replace=False)
    ts = TSNE(n_components=2, perplexity=30, random_state=0, n_jobs=-1).fit_transform(ez[sub])
    u_sub = reducer.transform(ez[sub])
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for i, (coord, ann, title) in enumerate([(ts, gt_l[sub], "a  tSNE Measured lineage"),
                                              (ts, pred_l[sub], "b  tSNE Predicted lineage")]):
        ax = axes[0, i]
        for j, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coord[m,0], coord[m,1], s=2, c=[colors[j]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    for i, (coord, ann, title) in enumerate([(u_sub, gt_l[sub], "c  UMAP Measured lineage"),
                                              (u_sub, pred_l[sub], "d  UMAP Predicted lineage")]):
        ax = axes[1, i]
        for j, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coord[m,0], coord[m,1], s=2, c=[colors[j]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    fig.legend(handles=[plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=7) for i, t in enumerate(lineages)],
               loc="center right", fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_tsne_umap_celltype.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_tsne_umap_celltype.pdf")
    plt.close()
    print("saved fig_tsne_umap_celltype (same coords)")

    # === H&E annotation (semi-transparent H&E) ===
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, ann, title in [(axes[0], gt_l, "Measured-derived reference annotation"),
                           (axes[1], pred_l, f"CellField-derived annotation (acc={acc:.2f})")]:
        ax.imshow(he_ds.astype(np.uint8), alpha=0.5)  # semi-transparent H&E
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m,0]/step, coords[m,1]/step, s=1.5, c=[colors[i]], alpha=0.9, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    fig.legend(handles=[plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=7) for i, t in enumerate(lineages)],
               loc="center right", fontsize=8, title="Cell lineage", title_fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_annot_he_luca.pdf")
    plt.close()
    print("saved fig_annot_he_luca (semi-transparent H&E)")

    # === multi-region (semi-transparent H&E) ===
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    regions = [(0.25, 0.25, "Region 1"), (0.75, 0.25, "Region 2"), (0.25, 0.75, "Region 3"), (0.75, 0.75, "Region 4")]
    half = 800
    for ax, (fx, fy, title) in zip(axes.ravel(), regions):
        cx, cy = int(W*fx), int(H*fy)
        x0, x1 = max(0, cx-half), min(W, cx+half)
        y0, y1 = max(0, cy-half), min(H, cy+half)
        ax.imshow(he[y0:y1, x0:x1].astype(np.uint8), alpha=0.4)  # semi-transparent
        m = (coords[:,0] >= x0) & (coords[:,0] < x1) & (coords[:,1] >= y0) & (coords[:,1] < y1)
        for i, t in enumerate(lineages):
            mm = m & (gt_l == t)
            if mm.sum() > 0:
                ax.scatter(coords[mm,0]-x0, coords[mm,1]-y0, s=6, c=[colors[i]], alpha=0.9, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
    fig.legend(handles=[plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[i], label=t, markersize=9) for i, t in enumerate(lineages)],
               loc="center right", fontsize=10, title="Cell lineage", title_fontsize=11, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_regions.png", dpi=300)
    plt.close()
    print("saved fig_annot_he_regions (semi-transparent + bigger cells)")


if __name__ == "__main__":
    main()
