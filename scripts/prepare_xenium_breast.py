"""Prepare Xenium breast (breast3d rep1) single-cell data for CellField, consistent with LUAD prepare."""
import os
import numpy as np
import pandas as pd
import tifffile
from scipy.io import mmread
import scipy.sparse as sp

SAMPLE = "/mnt/storage/bzhang/breast3d/data/xenium/rep1/outs/outs"
SUPERVISED = "/mnt/storage/bzhang/breast3d/data/xenium/rep1/supervised.csv.gz"
OUT = "/mnt/storage/bzhang/CellField/data/xenium_breast"
PIXEL = 0.2125
SUBSET = 80000


def main():
    b = pd.read_csv(f"{SAMPLE}/cell_feature_matrix/barcodes.tsv.gz", header=None, compression="gzip")
    f = pd.read_csv(f"{SAMPLE}/cell_feature_matrix/features.tsv.gz", header=None, sep="\t", compression="gzip")
    m = mmread(f"{SAMPLE}/cell_feature_matrix/matrix.mtx.gz")
    if sp.issparse(m):
        m = m.toarray()
    if m.shape[0] == len(f) and m.shape[1] == len(b):
        m = m.T
    print("expr:", m.shape, "genes:", len(f))

    cells = pd.read_csv(f"{SAMPLE}/cells.csv.gz", compression="gzip")
    cells["cell_id"] = cells["cell_id"].astype(str)
    bcid = b[0].astype(str).str.replace(r"-1$", "", regex=True)
    cells = cells.set_index("cell_id").loc[bcid].reset_index()
    xc = cells["x_centroid"].to_numpy(float) / PIXEL
    yc = cells["y_centroid"].to_numpy(float) / PIXEL
    area = cells["cell_area"].to_numpy(float)
    nuc = cells["nucleus_area"].to_numpy(float)
    print("cells matched:", len(cells))

    # cell types from supervised.csv.gz (Barcode -> Cluster)
    sup = pd.read_csv(SUPERVISED, compression="gzip")
    sup_map = dict(zip(sup["Barcode"].astype(int).astype(str), sup["Cluster"]))
    gt = np.array([sup_map.get(str(cid), "Unlabeled") for cid in bcid], dtype=object)
    print("cell type counts:", pd.Series(gt).value_counts().to_dict())

    rng = np.random.RandomState(0)
    idx = rng.choice(len(cells), min(SUBSET, len(cells)), replace=False)
    idx = np.sort(idx)

    morph = tifffile.imread(f"{SAMPLE}/morphology_mip.ome.tif")
    print("morph:", morph.shape, morph.dtype)

    feats = []
    r = 16
    for k, i in enumerate(idx):
        xi, yi = int(round(xc[i])), int(round(yc[i]))
        patch = morph[max(0, yi - r):yi + r, max(0, xi - r):xi + r]
        if patch.size == 0:
            dapi = [0.0] * 6
        else:
            dapi = [float(patch.mean()), float(patch.std()), float(patch.min()),
                    float(patch.max()), float((patch > 0).mean()), float(patch.sum())]
        feats.append([area[i], nuc[i]] + dapi)
        if k % 20000 == 0:
            print(f"  {k}/{len(idx)}", flush=True)

    X = np.vstack(feats).astype(np.float32)
    coords = np.stack([xc[idx], yc[idx]], axis=1).astype(np.float32)
    expr = np.log1p(m[idx].astype(np.float32))

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/X.npy", X)
    np.save(f"{OUT}/coords.npy", coords)
    np.save(f"{OUT}/expr.npy", expr)
    with open(f"{OUT}/genes.txt", "w") as fh:
        fh.write("\n".join(f[1]))
    np.save(f"{OUT}/gt_celltype.npy", gt[idx])
    np.save(f"{OUT}/cell_ids.npy", bcid[idx].to_numpy())
    print("saved ->", OUT, "X", X.shape, "coords", coords.shape, "expr", expr.shape, "gt", gt[idx].shape)


if __name__ == "__main__":
    main()
