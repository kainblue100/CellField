"""Generate tSNE + UMAP clustering with multiple colorings (cell type, spatial domain, CNV subclone)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.manifold import TSNE

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

def main():
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
    expr = expr[:, real]
    ez = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)
    domains = np.load(f"{OUT}/spatial_domains.npy")
    cnv = np.load(f"{OUT}/cnv_profile.npy")

    # subsample for tSNE speed
    rng = np.random.RandomState(0)
    sub = rng.choice(len(expr), 12000, replace=False)

    # tSNE
    ts = TSNE(n_components=2, perplexity=30, random_state=0, n_jobs=-1).fit_transform(ez[sub])
    np.save(f"{OUT}/tsne_gt.npy", ts.astype(np.float32))

    # UMAP (reuse if exists, else skip)
    import umap
    u = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(ez[sub])
    np.save(f"{OUT}/umap_multi.npy", u.astype(np.float32))

    gt_sub = gt[sub]
    dom_sub = domains[sub]
    cnv_sub = cnv[sub]

    # figure 1: tSNE + UMAP colored by cell type (top 10 types)
    ct_names = list(np.unique(gt_sub))
    colors = cm.tab20(np.linspace(0, 1, len(ct_names)))
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for ax, coord, title in [(axes[0], ts, "tSNE"), (axes[1], u, "UMAP")]:
        for i, t in enumerate(ct_names):
            m = gt_sub == t
            ax.scatter(coord[m, 0], coord[m, 1], s=3, c=[colors[i]], alpha=0.6, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    axes[1].legend(markerscale=4, fontsize=6, loc="center left", bbox_to_anchor=(1, 0.5), ncol=2)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_tsne_umap_celltype.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_tsne_umap_celltype.png")

    # figure 2: UMAP + tSNE colored by spatial domain
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, coord, title in [(axes[0], ts, "tSNE (spatial domain)"), (axes[1], u, "UMAP (spatial domain)")]:
        sc = ax.scatter(coord[:, 0], coord[:, 1], c=dom_sub, s=3, cmap="tab10", alpha=0.7, rasterized=True)
        plt.colorbar(sc, ax=ax, label="spatial domain")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_tsne_umap_domain.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_tsne_umap_domain.png")

    # figure 3: CNV subclone clustering (from cnv profile, hierarchical)
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = linkage(cnv_sub, method="ward")
    subclone = fcluster(Z, t=4, criterion="maxclust")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, coord, title in [(axes[0], ts, "tSNE (CNV subclone)"), (axes[1], u, "UMAP (CNV subclone)")]:
        sc = ax.scatter(coord[:, 0], coord[:, 1], c=subclone, s=3, cmap="viridis", alpha=0.7, rasterized=True)
        plt.colorbar(sc, ax=ax, label="CNV subclone")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_tsne_umap_cnv.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("saved fig_tsne_umap_cnv.png")


if __name__ == "__main__":
    main()
