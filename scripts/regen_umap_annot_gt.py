"""Regenerate UMAP + H&E annotation with GROUND-TRUTH 10 cell types (not old 9 marker types)."""
import numpy as np, tifffile, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.ensemble import RandomForestClassifier

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
HE = "/home/bzhang/GHIST/takano/data_processing_HEX/he_aligned.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)
    coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)

    # filter to real genes (302) to match pred_v7
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl")) for g in genes])
    expr = expr[:, real]

    # real genes (pred_v7 is 302 real genes already)
    ez = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)

    # train classifier measured -> gt, predict on predicted
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(expr))
    tr = idx[:int(0.7*len(expr))]
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=0)
    clf.fit(ez[tr], gt[tr])
    pred_ct = clf.predict(pz)
    acc = float((gt == pred_ct).mean())
    print("cell type accuracy (predicted vs ground truth):", round(acc, 3))

    ct_names = list(np.unique(gt))
    colors = cm.tab20(np.linspace(0, 1, len(ct_names)))

    # UMAP
    import umap
    u_gt = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(ez)
    u_pd = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(pz)
    np.save(f"{OUT}/umap_v3_gt.npy", u_gt.astype(np.float32))
    np.save(f"{OUT}/umap_v3_pred.npy", u_pd.astype(np.float32))

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, u, ann, title in [(axes[0], u_gt, gt, "Ground truth (10 cell types)"),
                               (axes[1], u_pd, pred_ct, "CellField predicted (10 cell types)")]:
        for i, t in enumerate(ct_names):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m, 0], u[m, 1], s=2, c=[colors[i]], label=t, alpha=0.6, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)
    axes[1].legend(markerscale=4, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5), ncol=2)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_umap_v2.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_umap_v2.png")

    # H&E annotation (aligned coords)
    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    step = max(1, he.shape[0] // 2000)
    he_ds = he[::step, ::step]

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, ann, title in [(axes[0], gt, "Ground truth on H&E"),
                            (axes[1], pred_ct, "CellField predicted on H&E")]:
        ax.imshow(he_ds)
        for i, t in enumerate(ct_names):
            m = ann == t
            if m.sum() > 0:
                ax.scatter(coords[m, 0] / step, coords[m, 1] / step, s=2, c=[colors[i]], alpha=0.7, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)
    axes[1].legend(markerscale=5, fontsize=7, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_annot_he.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_annot_he.png")

    # counts
    import pandas as pd
    print("gt counts:", pd.Series(gt).value_counts().to_dict())
    print("pred counts:", pd.Series(pred_ct).value_counts().to_dict())


if __name__ == "__main__":
    main()
