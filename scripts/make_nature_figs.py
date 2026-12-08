"""Regenerate all figures with Nature publication style (from nature-figure-skill + scipilot-figure-skill)."""
import numpy as np, tifffile, os
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

# === Nature-style rcParams ===
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 8,
    "axes.linewidth": 0.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "legend.fontsize": 7, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.edgecolor": "#333333",
})

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"


def panel_label(ax, label):
    ax.text(-0.02, 1.05, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="right")


def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)


def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    expr_r = expr[:, real]
    genes_r = [genes[i] for i in np.where(real)[0]]
    gi = {g: i for i, g in enumerate(genes)}
    gi_r = {g: i for i, g in enumerate(genes_r)}

    ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)
    pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
    n = len(expr_r)
    rng = np.random.RandomState(0)
    te = rng.permutation(n)[int(0.85*n):]
    pcc = pearson_cols(pz[te], ez[te])
    sc_mean = pcc.mean()
    top = np.argsort(pcc)[::-1][:10]

    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    step = max(1, he.shape[0] // 2000)
    he_ds = he[::step, ::step]

    # === Figure 2: gene expression (3 panels, double column 7.2in) ===
    fig = plt.figure(figsize=(7.2, 2.6))
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.hist(pcc, bins=50, color="#4f8cff", alpha=0.9, edgecolor="white")
    ax1.axvline(sc_mean, color="#D1495B", linestyle="--", linewidth=1)
    ax1.text(sc_mean, ax1.get_ylim()[1]*0.92, f" mean={sc_mean:.3f}", color="#D1495B", fontsize=7)
    ax1.set_xlabel("Per-gene Pearson r"); ax1.set_ylabel("Number of genes")
    panel_label(ax1, "a")

    ax2 = fig.add_subplot(1, 3, 2)
    tgenes = [genes_r[i] for i in top]; tvals = [pcc[i] for i in top]
    ax2.barh(range(len(tgenes))[::-1], tvals, color="#34d399", edgecolor="white", height=0.7)
    ax2.set_yticks(range(len(tgenes))[::-1]); ax2.set_yticklabels(tgenes, fontsize=6)
    ax2.set_xlabel("Pearson r")
    panel_label(ax2, "b")

    ax3 = fig.add_subplot(1, 3, 3)
    bars = ["GHIST\n(spot)", "CellField\n(single-cell)", "CellField\n(spot)"]
    vals = [0.16, 0.133, 0.364]
    cols = ["#EDAE49", "#4C8DB8", "#2A9D8F"]
    ax3.bar(bars, vals, color=cols, edgecolor="white", width=0.6)
    for i, v in enumerate(vals):
        ax3.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, fontweight="bold")
    ax3.set_ylabel("Mean per-gene PCC"); ax3.set_ylim(0, 0.42)
    panel_label(ax3, "c")
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_gene_v2.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_gene_v2.pdf")
    plt.close()
    print("saved fig_gene_v2")

    # === Figure 3: spatial gene expression (2x4, double column) ===
    KEY = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
    for i, g in enumerate(KEY):
        gt = expr[:, gi[g]]; pd = pred[:, gi_r[g]]
        gt_z = (gt - gt.mean()) / (gt.std() + 1e-8)
        pd_z = (pd - pd.mean()) / (pd.std() + 1e-8)
        for j in range(2):
            ax = axes[j, i]
            val = gt_z if j == 0 else pd_z
            ax.imshow(he_ds.astype(np.uint8))
            sc = ax.scatter(coords[:,0]/step, coords[:,1]/step, c=val, s=1,
                            cmap="viridis", norm=Normalize(vmin=-2, vmax=2),
                            alpha=0.8, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(g, fontsize=8)
            if i == 0:
                ax.set_ylabel("Ground truth" if j == 0 else "Predicted", fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_spatial_genes.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_spatial_genes.pdf")
    plt.close()
    print("saved fig_spatial_genes")

    # === Figure 3b: UMAP (LuCA 51 types) ===
    gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
    pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
    ct_names = list(np.unique(gt))
    # colorblind-safe palette for 51 types (use tab20 but it's limited; use hsv for 51)
    colors = cm.tab20(np.linspace(0, 1, len(ct_names)))
    import umap
    u_gt = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(ez)
    u_pd = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(pz)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, u, ann, label in [(axes[0], u_gt, gt, "a"), (axes[1], u_pd, pred_ct, "b")]:
        for i, t in enumerate(ct_names):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m, 0], u[m, 1], s=1, c=[colors[i]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Ground truth (LuCA)" if label == "a" else "CellField predicted (LuCA)", fontsize=8)
        panel_label(ax, label)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_umap_luca.pdf")
    plt.close()
    print("saved fig_umap_luca")

    # === Figure 3c: H&E annotation (LuCA 51 types) ===
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, ann, label in [(axes[0], gt, "a"), (axes[1], pred_ct, "b")]:
        ax.imshow(he_ds.astype(np.uint8))
        for i, t in enumerate(ct_names):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m,0]/step, coords[m,1]/step, s=1, c=[colors[i]], alpha=0.8, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Ground truth on H&E" if label == "a" else "CellField predicted on H&E", fontsize=8)
        panel_label(ax, label)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he_luca.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_annot_he_luca.pdf")
    plt.close()
    print("saved fig_annot_he_luca")


if __name__ == "__main__":
    main()
