"""Breast figures (efficient, 30K subset): CellField prediction vs ground truth; GHIST published numbers as reference."""
import os
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.linear_model import LogisticRegression

mpl.rcParams.update({"font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
                     "axes.linewidth": 0.5, "xtick.labelsize": 5, "ytick.labelsize": 5,
                     "legend.fontsize": 6, "figure.dpi": 300, "savefig.bbox": "tight",
                     "figure.facecolor": "white", "axes.facecolor": "white"})

DATA = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni"
HE = "/mnt/storage/bzhang/breast3d/data/xenium/rep1/he.ome.tif"
OUT = "/mnt/storage/bzhang/CellField/data/breast_figures"
KEY = ["KRT7", "EPCAM", "ERBB2", "GATA3"]
UM_PER_PX = 0.363788
SCALE_UM = 500
SUBSET = 30000


def main():
    os.makedirs(OUT, exist_ok=True)
    X = np.load(f"{DATA}/X.npy").astype(np.float32)
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)
    pred = np.load(f"{DATA}/pred_combined.npy").astype(np.float32)

    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword")) for g in genes])
    expr = expr[:, real]
    genes_r = [genes[i] for i in np.where(real)[0]]
    gi = {g: i for i, g in enumerate(genes_r)}
    n = len(expr)

    # subset for speed
    rng = np.random.RandomState(0)
    sub = np.sort(rng.choice(n, SUBSET, replace=False))
    Xs, cs, es, gs, ps = X[sub], coords[sub], expr[sub], gt[sub], pred[sub]

    # un-z-score pred (for spatial display only; log1p common scale via full-slide mu/sd, NOT a claim of independent calibration)
    mu = expr.mean(0); sd = expr.std(0) + 1e-8
    pred_log1p = ps * sd + mu

    types = list(np.unique(gs))
    cmap = plt.cm.tab20
    colors = {t: cmap(i % 20) for i, t in enumerate(types)}

    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    H, W = he.shape[:2]
    step = max(1, H // 1600)
    he_ds = he[::step, ::step]
    c_disp = cs / step

    # predicted cell type (logistic regression, full data)
    ez_full = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    labeled = gt != "Unlabeled"
    tr = np.random.RandomState(0).permutation(n)[:int(0.7*n)]
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(ez_full[tr][labeled[tr]], gt[tr][labeled[tr]])
    pred_ct = lr.predict(pred)
    # honest test-set accuracy (holdout only, not training)
    te = np.random.RandomState(0).permutation(n)[int(0.85*n):]
    labeled_te = (gt[te] != "Unlabeled")
    acc = float((lr.predict(pred[te])[labeled_te] == gt[te][labeled_te]).mean())
    pred_ct_s = pred_ct[sub]

    # === 1. spatial gene expression ===
    fig, axes = plt.subplots(3, 4, figsize=(8.5, 6.4))
    for i, gname in enumerate(KEY):
        gi_ = gi[gname]
        m = es[:, gi_]; p = pred_log1p[:, gi_]; res = p - m
        vmax = max(np.percentile(m, 99), np.percentile(p, 99))
        for j, (val, cmapn, vmin, vmax_, lbl) in enumerate([
                (m, "viridis", 0, vmax, "Measured log1p"),
                (p, "viridis", 0, vmax, "Predicted log1p"),
                (res, "RdBu_r", -vmax, vmax, "Residual")]):
            ax = axes[j, i]
            ax.imshow(he_ds.astype(np.uint8))
            sc = ax.scatter(c_disp[:, 0], c_disp[:, 1], c=val, s=0.7, cmap=cmapn,
                            norm=Normalize(vmin=vmin, vmax=vmax_), alpha=0.85, rasterized=True, linewidths=0)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_title(gname, fontsize=9)
            if i == 0: ax.set_ylabel(lbl, fontsize=8)
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=5)
    ax0 = axes[0, 0]
    bar = SCALE_UM / UM_PER_PX / step
    ax0.plot([10, 10+bar], [he_ds.shape[0]-12, he_ds.shape[0]-12], color="white", linewidth=2.5)
    ax0.text(10+bar/2, he_ds.shape[0]-18, f"{SCALE_UM} µm", color="white", fontsize=6, ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_spatial_genes_breast.png", dpi=300)
    plt.close()
    print("saved fig_spatial_genes_breast.png")

    # === 2. UMAP (measured vs predicted, shared projection) ===
    import umap
    ez = (es - es.mean(0)) / (es.std(0) + 1e-8)
    pz = (ps - ps.mean(0)) / (ps.std(0) + 1e-8)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit(ez)
    u = reducer.transform(ez)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, ann, ttl in [(axes[0], gs, "a  Measured (ground-truth)"),
                          (axes[1], pred_ct_s, f"b  CellField predicted (acc={acc:.2f})")]:
        for t in types:
            m = ann == t
            if m.sum() > 0:
                ax.scatter(u[m, 0], u[m, 1], s=1, c=[colors[t]], alpha=0.7, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=9)
    handles = [plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=colors[t], label=t, markersize=6) for t in types]
    fig.legend(handles=handles, loc="center right", fontsize=6, title="Cell type", title_fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_umap_breast.png", dpi=300)
    plt.close()
    print("saved fig_umap_breast.png")

    # === 3. H&E annotation (measured vs predicted) ===
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, ann, ttl in [(axes[0], gs, "Measured (ground-truth)"),
                          (axes[1], pred_ct_s, f"CellField predicted (acc={acc:.2f})")]:
        ax.imshow(he_ds.astype(np.uint8), alpha=0.5)
        for t in types:
            m = ann == t
            if m.sum() > 0:
                ax.scatter(c_disp[m, 0], c_disp[m, 1], s=1.2, c=[colors[t]], alpha=0.85, rasterized=True, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=9)
    fig.legend(handles=handles, loc="center right", fontsize=6, title="Cell type", title_fontsize=7, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_annot_he_breast.png", dpi=300)
    plt.close()
    print("saved fig_annot_he_breast.png")

    print("=== summary ===")
    print(f"cell type acc (predicted expr, logistic): {acc:.4f}  (GHIST published ~0.66)")
    # per-gene PCC (full data, for table)
    pcc = []
    for gname in KEY:
        gi_ = gi[gname]
        pcc.append(float(np.corrcoef(expr[:, gi_], pred[:, gi_])[0, 1]))
    print("per-gene Pearson r:", dict(zip(KEY, [round(x, 3) for x in pcc])))


if __name__ == "__main__":
    main()
