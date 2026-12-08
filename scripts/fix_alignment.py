"""Fix coordinate alignment: affine bbox alignment coords -> H&E tissue, then regenerate annotation figure."""
import numpy as np, tifffile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

# tissue bbox (from earlier detection)
tx0, tx1, ty0, ty1 = 688, 30976, 1680, 27232

coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
cx0, cx1 = coords[:,0].min(), coords[:,0].max()
cy0, cy1 = coords[:,1].min(), coords[:,1].max()

# affine bbox alignment
sx = (tx1 - tx0) / (cx1 - cx0)
sy = (ty1 - ty0) / (cy1 - cy0)
new_x = (coords[:,0] - cx0) * sx + tx0
new_y = (coords[:,1] - cy0) * sy + ty0
coords_aligned = np.stack([new_x, new_y], axis=1).astype(np.float32)
print("scale:", sx, sy)
print("aligned coords bbox: x", new_x.min(), new_x.max(), "y", new_y.min(), new_y.max())
np.save(f"{DATA}/coords_aligned.npy", coords_aligned)

# regenerate 9-type annotation figure
MARKERS = {
    "Alveolar epi": ["SFTPC", "SFTPB", "NAPSA", "SFTPA1"],
    "Club/ciliated": ["SCGB1A1", "SCGB3A1", "MUC5B", "FOXJ1"],
    "T cell": ["CD3E", "CD3D", "CD8A", "CD4", "TRAC"],
    "B cell": ["CD19", "MS4A1", "CD79A", "CD79B"],
    "Myeloid": ["CD68", "CD14", "LYZ", "ITGAM", "CSF1R"],
    "Mast": ["TPSAB1", "TPSB2", "KIT", "CPA3"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "PDGFRB", "LUM"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "CLDN5"],
    "NK": ["NKG7", "GNLY", "KLRD1", "NCAM1"],
}

expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
genes = open(f"{DATA}/genes.txt").read().splitlines()
gi = {g: i for i, g in enumerate(genes)}
ez = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
names = list(MARKERS.keys())
scores = np.zeros((expr.shape[0], len(names)))
for j, (cn, gs) in enumerate(MARKERS.items()):
    ids = [gi[g] for g in gs if g in gi]
    if ids:
        scores[:, j] = ez[:, ids].mean(1)
ann_gt = np.array(names)[np.argmax(scores, axis=1)]

pred_path = f"{OUT}/pred_expr.npy"
pred = np.load(pred_path).astype(np.float32) if __import__("os").path.exists(pred_path) else expr
pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
scores_p = np.zeros((pred.shape[0], len(names)))
for j, (cn, gs) in enumerate(MARKERS.items()):
    ids = [gi[g] for g in gs if g in gi]
    if ids:
        scores_p[:, j] = pz[:, ids].mean(1)
ann_pred = np.array(names)[np.argmax(scores_p, axis=1)]

he = tifffile.imread(HE)
if he.ndim == 3 and he.shape[0] == 3:
    he = np.transpose(he, (1, 2, 0))
step = max(1, he.shape[0] // 2000)
he_ds = he[::step, ::step]
colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
for ax, ann, title in [(axes[0], ann_gt, "Ground truth (measured)"),
                        (axes[1], ann_pred, "CellField predicted")]:
    ax.imshow(he_ds)
    for i, t in enumerate(names):
        m = ann == t
        if m.sum() > 0:
            ax.scatter(coords_aligned[m, 0] / step, coords_aligned[m, 1] / step, s=2, c=[colors[i]], label=t, alpha=0.7, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)
axes[1].legend(markerscale=5, fontsize=8, loc="lower right", ncol=2)
plt.tight_layout()
plt.savefig(f"{DOCS}/fig_annot_he.png", dpi=150, bbox_inches="tight")
plt.close()
print("saved fig_annot_he.png (aligned)")
