"""scClassify with LuCA core (892K cells, 17K genes, 51 tumor-aware cell types)."""
import os, sys, json
import numpy as np
import pandas as pd
import h5py
import scipy.sparse as sp
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

sys.path.insert(0, "/mnt/storage/bzhang/CellField")

LUCA = "/mnt/storage/bzhang/CELLxGENE_LuCA_core_46e0287b.h5ad"
DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
CT_COL = "cell_type_tumor"


def read_categorical(node):
    cats = node["categories"][:]
    cats = np.array([x.decode() if isinstance(x, bytes) else x for x in cats])
    codes = node["codes"][:]
    return cats[codes]


def main():
    print("loading LuCA...", flush=True)
    hf = h5py.File(LUCA, "r")

    # cell types
    ct = read_categorical(hf["obs"][CT_COL])
    cell_types = np.unique(ct)
    print("cell types:", len(cell_types))

    # gene names
    var = hf["var"]
    gn = read_categorical(var["feature_name"])
    print("genes:", len(gn), "example:", gn[:5])

    # read sparse X
    Xg = hf["X"]
    data = Xg["data"][:]
    indices = Xg["indices"][:]
    indptr = Xg["indptr"][:]
    shape = tuple(Xg.attrs["shape"])
    X = sp.csr_matrix((data, indices, indptr), shape=shape)
    hf.close()
    print("X:", X.shape, "sparsity:", X.nnz / (X.shape[0]*X.shape[1]))

    # intersect genes
    panel = [g.strip() for g in open(f"{DATA}/genes.txt") if g.strip()]
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    real_mask = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl")) for g in genes])
    panel_real = [genes[i] for i in np.where(real_mask)[0]]
    common_genes = sorted(set(panel_real) & set(gn))
    print("overlap genes:", len(common_genes), "/", len(panel_real))
    gene_idx = {g: i for i, g in enumerate(gn)}
    common_idx = [gene_idx[g] for g in common_genes]

    # downsample (max 800 per type)
    rng = np.random.RandomState(0)
    keep = []
    for t in cell_types:
        ids = np.where(ct == t)[0]
        if len(ids) > 800:
            ids = rng.choice(ids, 800, replace=False)
        keep.append(ids)
    keep = np.sort(np.concatenate(keep))

    X_ref = X[keep][:, common_idx]
    X_ref = np.asarray(X_ref.todense(), dtype=np.float32)
    y_ref = ct[keep]
    del X
    print("reference:", X_ref.shape)

    X_ref = np.log1p(X_ref)
    mu = X_ref.mean(0, keepdims=True)
    sd = X_ref.std(0, keepdims=True) + 1e-8
    Xz = (X_ref - mu) / sd

    clf = LinearSVC(C=1.0, max_iter=5000, random_state=0)
    clf.fit(Xz, y_ref)
    print("SVM trained")

    # my data
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)[:, real_mask]
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
    gi = {g: i for i, g in enumerate(panel_real)}
    common_i = [gi[g] for g in common_genes]
    expr_c = np.nan_to_num(expr[:, common_i])
    pred_c = np.nan_to_num(pred[:, common_i])
    expr_z = (expr_c - mu) / sd
    pred_z = (pred_c - mu) / sd

    ann_gt = clf.predict(expr_z)
    ann_pred = clf.predict(pred_z)
    agree = float((ann_gt == ann_pred).mean())
    print("=== LuCA scClassify ===")
    print("agreement (measured vs predicted):", round(agree, 3))
    print("measured top types:")
    print(pd.Series(ann_gt).value_counts().head(15))
    print("predicted top types:")
    print(pd.Series(ann_pred).value_counts().head(15))

    np.save(f"{OUT}/scclassify_luca_gt.npy", ann_gt)
    np.save(f"{OUT}/scclassify_luca_pred.npy", ann_pred)
    summary = {
        "reference": "LuCA core (892K cells, 51 tumor-aware types)",
        "n_cell_types": int(len(cell_types)),
        "n_overlap_genes": int(len(common_genes)),
        "agreement": agree,
    }
    json.dump(summary, open(f"{OUT}/scclassify_luca_summary.json", "w"), indent=2)
    print("saved")


if __name__ == "__main__":
    main()
