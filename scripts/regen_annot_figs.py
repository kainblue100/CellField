"""Regenerate all annotation figures with coords_aligned."""
import numpy as np, tifffile, matplotlib, os
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)

he = tifffile.imread(HE)
if he.ndim == 3 and he.shape[0] == 3:
    he = np.transpose(he, (1, 2, 0))
step = max(1, he.shape[0] // 2000)
he_ds = he[::step, ::step]


def make_fig(gt, pred, types, outname):
    n = len(types)
    colors = cm.tab20(np.linspace(0, 1, n))
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, ann, title in [(axes[0], gt, "Ground truth on H&E"),
                            (axes[1], pred, "CellField predicted on H&E")]:
        ax.imshow(he_ds)
        for i, t in enumerate(types):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m, 0] / step, coords[m, 1] / step, s=2, c=[colors[i]], alpha=0.7, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)
    axes[1].legend(markerscale=5, fontsize=5, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/{outname}", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved", outname)


# HLCA (24 types)
gt = np.load(f"{OUT}/annotation_hlca_gt.npy", allow_pickle=True)
pred = np.load(f"{OUT}/annotation_hlca_pred.npy", allow_pickle=True)
types = list(np.unique(gt))
make_fig(gt, pred, types, "fig_annot_he_hlca.png")

# CosMx (22 types)
gt = np.load(f"{OUT}/scclassify_cosmx_gt.npy", allow_pickle=True)
pred = np.load(f"{OUT}/scclassify_cosmx_pred.npy", allow_pickle=True)
types = list(np.unique(gt))
make_fig(gt, pred, types, "fig_annot_he_cosmx.png")

# LuCA (51 types)
gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
pred = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
types = list(np.unique(gt))
make_fig(gt, pred, types, "fig_annot_he_scclassify_luad.png")

# CELLxGENE LUAD (21 types)
gt = np.load(f"{OUT}/scclassify_cxg_gt.npy", allow_pickle=True)
pred = np.load(f"{OUT}/scclassify_cxg_pred.npy", allow_pickle=True)
types = list(np.unique(gt))
make_fig(gt, pred, types, "fig_annot_he_scclassify_luad.png")

# UMAP figures use expression only (no coords), so they are fine. Skip.
print("done")
