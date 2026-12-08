"""Regenerate H&E annotation + UMAP with LuCA 51 cell types + corrected (transpose+bbox) alignment."""
import numpy as np, tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)  # measured, 51 types
pred = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)  # predicted, 51 types
u_gt = np.load(f"{OUT}/umap_scclassify_luad_gt.npy") if __import__("os").path.exists(f"{OUT}/umap_scclassify_luad_gt.npy") else None
u_pd = np.load(f"{OUT}/umap_scclassify_luad_pred.npy") if __import__("os").path.exists(f"{OUT}/umap_scclassify_luad_pred.npy") else None

ct_names = list(np.unique(gt))
colors = cm.tab20(np.linspace(0, 1, len(ct_names)))
print("cell types:", len(ct_names))

# H&E annotation
he = tifffile.imread(HE)
if he.ndim == 3 and he.shape[0] == 3:
    he = np.transpose(he, (1, 2, 0))
step = max(1, he.shape[0] // 2000)
he_ds = he[::step, ::step]

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, ann, title in [(axes[0], gt, "Ground truth (LuCA 51 types)"),
                        (axes[1], pred, "CellField predicted (LuCA 51 types)")]:
    ax.imshow(he_ds.astype(np.uint8))
    for i, t in enumerate(ct_names):
        m = ann == t
        if m.sum() > 0:
            ax.scatter(coords[m, 0] / step, coords[m, 1] / step, s=2, c=[colors[i]], alpha=0.7, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)
axes[1].legend(markerscale=5, fontsize=5, loc="lower right", ncol=3)
plt.tight_layout()
plt.savefig(f"{DOCS}/fig_annot_he.png", dpi=150, bbox_inches="tight")
plt.close()
print("saved fig_annot_he.png (LuCA 51 types)")

# UMAP (if umap coords exist)
if u_gt is not None and u_pd is not None:
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, u, ann, title in [(axes[0], u_gt, gt, "Ground truth (LuCA 51 types)"),
                               (axes[1], u_pd, pred, "CellField predicted (LuCA 51 types)")]:
        for i, t in enumerate(ct_names):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m, 0], u[m, 1], s=2, c=[colors[i]], alpha=0.6, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)
    axes[1].legend(markerscale=4, fontsize=5, loc="center left", bbox_to_anchor=(1, 0.5), ncol=3)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_v2.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_umap_v2.png (LuCA 51 types)")
