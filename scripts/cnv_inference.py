"""Feature 5: CNV inference + evolution from predicted full transcriptome (HisToSpatialCNV-style)."""
import os, json
import numpy as np
import pandas as pd
import mygene
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

DATA = "/mnt/storage/bzhang/CellField/data/comparison"
OUT = DATA

def main():
    # load full transcriptome + genes
    pred_full = np.load(f"{DATA}/pred_full_transcriptome.npy").astype(np.float32)  # 41K x 17764
    genes = open(f"{DATA}/full_genes.txt").read().splitlines()
    print("pred full:", pred_full.shape, "genes:", len(genes))

    # gene -> chromosome via mygene
    mg = mygene.MyGeneInfo()
    # batch query (chunk to avoid too-large request)
    gene2chr = {}
    for s in range(0, len(genes), 2000):
        chunk = genes[s:s+2000]
        try:
            r = mg.querymany(chunk, scopes="symbol", fields="genomic_pos.chr", species="human", verbose=False)
            for x in r:
                if "genomic_pos" in x and "chr" in x["genomic_pos"]:
                    gene2chr[x["query"]] = x["genomic_pos"]["chr"]
        except Exception as e:
            print("query failed at", s, str(e)[:80])
    print("mapped genes:", len(gene2chr), "/", len(genes))

    # keep only autosomal + X genes with chrom mapping
    chr_of_gene = [gene2chr.get(g, None) for g in genes]
    valid = [i for i, c in enumerate(chr_of_gene) if c is not None and c in [str(j) for j in range(1, 23)] + ["X"]]
    pred_valid = pred_full[:, valid]
    chr_valid = [chr_of_gene[i] for i in valid]
    print("valid genes:", len(valid))

    # z-score per cell (relative to its own mean)
    cell_mean = pred_valid.mean(1, keepdims=True)
    cell_std = pred_valid.std(1, keepdims=True) + 1e-8
    Z = (pred_valid - cell_mean) / cell_std

    # per-chromosome mean CNV signal
    chroms = sorted(set(chr_valid), key=lambda x: (int(x) if x != "X" else 23))
    cnv = np.zeros((Z.shape[0], len(chroms)), dtype=np.float32)
    for j, c in enumerate(chroms):
        idx = [i for i, cc in enumerate(chr_valid) if cc == c]
        cnv[:, j] = Z[:, idx].mean(1)
    print("CNV profile:", cnv.shape, "chromosomes:", chroms)

    # save CNV profile
    np.save(f"{OUT}/cnv_profile.npy", cnv)
    with open(f"{OUT}/cnv_chromosomes.txt", "w") as fh:
        fh.write("\n".join(chroms))

    # subclone identification via hierarchical clustering
    # subsample for clustering speed
    rng = np.random.RandomState(0)
    sub = rng.choice(cnv.shape[0], 5000, replace=False)
    Z_link = linkage(cnv[sub], method="ward")
    from scipy.cluster.hierarchy import fcluster
    n_subclones = 4
    labels = fcluster(Z_link, t=n_subclones, criterion="maxclust")
    print("subclone counts (subsample):")
    print(pd.Series(labels).value_counts())

    # save dendrogram as text summary
    summary = {
        "n_cells": int(cnv.shape[0]),
        "n_chromosomes": int(len(chroms)),
        "n_genes_mapped": int(len(valid)),
        "n_subclones": int(n_subclones),
        "subclone_counts": {str(k): int(v) for k, v in pd.Series(labels).value_counts().items()},
    }
    json.dump(summary, open(f"{OUT}/cnv_summary.json", "w"), indent=2)
    print("saved cnv_summary.json")


if __name__ == "__main__":
    main()
