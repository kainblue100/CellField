"""Generate spatial gene expression maps (predicted vs ground truth) overlaid on H&E — the core GHIST Fig 3 content."""
import numpy as np, tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 12, "axes.titlesize": 13,
    "legend.fontsize": 10, "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

# key genes (from top predicted)
KEY_GENES = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]

def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)  # 541 genes
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)  # 302 real genes
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    genes_r = [genes[i] for i in np.where(real)[0]]
    gi = {g: i for i, g in enumerate(genes)}  # full gene index (541)
    gi_r = {g: i for i, g in enumerate(genes_r)}  # real gene index (302)

    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)

    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    step = max(1, he.shape[0] // 2000)
    he_ds = he[::step, ::step]

    for g in KEY_GENES:
        if g not in gi or g not in gi_r:
            continue
        gt = expr[:, gi[g]]  # measured (log1p)
        pd = pred[:, gi_r[g]]  # predicted (z-scored)
        gt_z = (gt - gt.mean()) / (gt.std() + 1e-8)
        pd_z = (pd - pd.mean()) / (pd.std() + 1e-8)

        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        for ax, val, title in [(axes[0], gt_z, f"{g} — Ground truth"),
                                (axes[1], pd_z, f"{g} — CellField predicted")]:
            ax.imshow(he_ds.astype(np.uint8))
            sc = ax.scatter(coords[:,0]/step, coords[:,1]/step, c=val, s=2,
                            cmap="viridis", norm=Normalize(vmin=-2, vmax=2),
                            alpha=0.8, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
            for s in ax.spines.values(): s.set_linewidth(0.7); s.set_color("#333333")
        cbar = fig.colorbar(sc, ax=axes, fraction=0.03, pad=0.02)
        cbar.set_label("Expression (z-score)")
        plt.tight_layout()
        plt.savefig(f"{DOCS}/fig_spatial_{g}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("saved", f"fig_spatial_{g}.png")

    # combined 2x2 figure
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for i, g in enumerate(KEY_GENES):
        if g not in gi or g not in gi_r:
            continue
        gt = expr[:, gi[g]]; pd = pred[:, gi_r[g]]
        gt_z = (gt - gt.mean()) / (gt.std() + 1e-8)
        pd_z = (pd - pd.mean()) / (pd.std() + 1e-8)
        for j, (ax, val) in enumerate([(axes[0, i], gt_z), (axes[1, i], pd_z)]):
            ax.imshow(he_ds.astype(np.uint8))
            ax.scatter(coords[:,0]/step, coords[:,1]/step, c=val, s=1,
                       cmap="viridis", norm=Normalize(vmin=-2, vmax=2), alpha=0.8, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_ylabel("Ground truth" if j == 0 else "Predicted", fontsize=12)
            ax.set_title(g, fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_spatial_genes.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("saved fig_spatial_genes.png")


if __name__ == "__main__":
    main()
