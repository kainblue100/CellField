"""Feature 1: Full-transcriptome imputation from the 302-gene panel using LuCA reference.

Trains a ridge regression mapping the 298 common panel genes -> all 17,764
transcriptome genes on the LuCA reference, then applies to CellField predictions.
"""
import os, json
import numpy as np
import h5py
import scipy.sparse as sp
from sklearn.linear_model import Ridge

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
LUCA = "/mnt/storage/bzhang/CELLxGENE_LuCA_core_46e0287b.h5ad"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"


def read_cat(node):
    cats = node["categories"][:]
    cats = np.array([x.decode() if isinstance(x, bytes) else x for x in cats])
    return cats[node["codes"][:]]


def main():
    print("loading LuCA...", flush=True)
    hf = h5py.File(LUCA, "r")
    gn = read_cat(hf["var"]["feature_name"])
    Xg = hf["X"]
    data = Xg["data"][:]; indices = Xg["indices"][:]; indptr = Xg["indptr"][:]
    shape = tuple(Xg.attrs["shape"])
    X = sp.csr_matrix((data, indices, indptr), shape=shape)
    hf.close()
    print("LuCA:", X.shape, "genes:", len(gn))

    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real_mask = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl")) for g in genes])
    panel = [genes[i] for i in np.where(real_mask)[0]]
    common = sorted(set(panel) & set(gn))
    print("common panel genes:", len(common))

    gene_idx = {g: i for i, g in enumerate(gn)}
    common_idx = [gene_idx[g] for g in common]
    all_idx = list(range(len(gn)))

    # downsample LuCA to 20K cells for ridge training
    rng = np.random.RandomState(0)
    keep = rng.choice(X.shape[0], 20000, replace=False)
    keep = np.sort(keep)
    Xs = np.asarray(X[keep][:, :].todense(), dtype=np.float32)
    del X
    Xs = np.log1p(Xs)
    print("subset:", Xs.shape)

    # train ridge: panel -> full transcriptome
    Xtr = Xs[:, common_idx]
    Ytr = Xs  # full
    clf = Ridge(alpha=1.0)
    clf.fit(Xtr, Ytr)
    print("ridge trained:", clf.coef_.shape)

    # apply to my predicted expression
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)  # 302 genes
    gi = {g: i for i, g in enumerate(panel)}
    pred_common = pred[:, [gi[g] for g in common]]
    pred_full = clf.predict(pred_common)  # -> 17,764 genes
    print("imputed full transcriptome:", pred_full.shape)

    # save
    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/pred_full_transcriptome.npy", pred_full.astype(np.float32))
    with open(f"{OUT}/full_genes.txt", "w") as fh:
        fh.write("\n".join(gn))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
