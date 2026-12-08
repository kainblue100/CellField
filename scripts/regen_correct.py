"""Regenerate ALL spatial figures with CORRECT H&E (XeniumHE) + CORRECT aligned coords, and fix UMAP to single shared projection."""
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
HE = "/mnt/storage/bzhang/data/lung_cancer_model/takano_kero/Xenium_HE/XeniumHE_LUAD_No16.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

KEY = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]


def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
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
    print("H&E:", H, W, "step", step)

    # === spatial gene expression (measured / predicted / error) ===
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4))
    for i, g in enumerate(KEY):
        gt_e = expr[:, gi[g]]; pd_e = pred[:, gi_r[g]]
        gt_z = (gt_e - gt_e.mean()) / (gt_e.std() + 1e-8)
        pd_z = (pd_e - pd_e.mean()) / (pd_e.std() + 1e-8)
        err = pd_z - gt_z
        for j, (val, cmap, vmin, vmax) in enumerate([(gt_z, "viridis", -2, 2),
                                                       (pd_z, "viridis", -2, 2),
                                                       (err, "RdBu_r", -3, 3)]):
            ax = axes[j, i]
            ax.imshow(he_ds.astype(np.uint8))
            sc = ax.scatter(coords[:,0]/step, coords[:,1]/step, c=val, s=0.8,
                            cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax),
                            alpha=0.85, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_title(g, fontsize=8)
            if i == 0: ax.set_ylabel(["Measured", "Predicted", "Error"][j], fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_spatial_genes.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_spatial_genes.pdf")
    plt.close()
    print("saved fig_spatial_genes.png (correct H&E)")

    # === H&E annotation (coarse lineages, single correct H&E) ===
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
    from fix_figures_audit import collapse, LINEAGE_COLORS
    gt_l = collapse(gt); pred_l = collapse(pred_ct)
    lineages = sorted(set(gt_l), key=lambda x: list(LINEAGE_COLORS).index(x) if x in LINEAGE_COLORS else 99)
    colors = [LINEAGE_COLORS.get(t, "#cccccc") for t in lineages]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, ann, title in [(axes[0], gt_l, "Measured-derived reference annotation"),
                           (axes[1], pred_l, "CellField-derived annotation")]:
        ax.imshow(he_ds.astype(np.uint8))
        for i, t in enumerate(lineages):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m,0]/step, coords[m,1]/step, s=1, c=[colors[i]], alpha=0.8, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_annot_he_luca.pdf")
    plt.close()
    print("saved fig_annot_he_luca.png (correct H&E)")

    # === UMAP single shared projection ===
    import umap
    ez = (expr[:, real] - expr[:, real].mean(0)) / (expr[:, real].std(0) + 1e-8)
    pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit(ez)
    u_gt = reducer.transform(ez)
    u_pd = reducer.transform(pz)
    # single panel: measured (filled) + predicted (open), same space
    fig, ax = plt.subplots(figsize=(6, 5))
    # plot measured first (light), predicted on top (dark) with same lineage colors
    for i, t in enumerate(lineages):
        m = gt_l == t
        if m.sum() > 0:
            ax.scatter(u_gt[m,0], u_gt[m,1], s=1, c=[colors[i]], alpha=0.4, linewidths=0, marker='o', label=f"{t} (meas)")
    for i, t in enumerate(lineages):
        m = pred_l == t
        if m.sum() > 0:
            ax.scatter(u_pd[m,0], u_pd[m,1], s=1, c=[colors[i]], alpha=0.8, linewidths=0, marker='x', label=f"{t} (pred)")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("UMAP (single shared projection: measured = o, predicted = x)")
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_umap_luca.pdf")
    plt.close()
    print("saved fig_umap_luca.png (single shared projection)")


if __name__ == "__main__":
    main()
