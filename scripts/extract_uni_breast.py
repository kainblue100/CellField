"""Extract UNI (ViT-L, 1024-dim) H&E features for Xenium breast using correct homography (M_inv)."""
import os
import numpy as np
import pandas as pd
import tifffile
import torch
from scipy.io import mmread
import scipy.sparse as sp

REP = "/mnt/storage/bzhang/breast3d/data/xenium/rep1"
SAMPLE = f"{REP}/outs/outs"
SUPERVISED = f"{REP}/supervised.csv.gz"
HE = f"{REP}/he.ome.tif"
HOM = f"{REP}/he_homography.csv.gz"
WEIGHTS = "/mnt/storage/bzhang/CellField/weights/uni/pytorch_model.bin"
OUT = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni"
PIXEL = 0.2125
SUBSET = 80000
PATCH = 224
BATCH = 8


def main():
    b = pd.read_csv(f"{SAMPLE}/cell_feature_matrix/barcodes.tsv.gz", header=None, compression="gzip")
    f = pd.read_csv(f"{SAMPLE}/cell_feature_matrix/features.tsv.gz", header=None, sep="\t", compression="gzip")
    m = mmread(f"{SAMPLE}/cell_feature_matrix/matrix.mtx.gz")
    if sp.issparse(m):
        m = m.toarray()
    if m.shape[0] == len(f) and m.shape[1] == len(b):
        m = m.T

    cells = pd.read_csv(f"{SAMPLE}/cells.csv.gz", compression="gzip")
    cells["cell_id"] = cells["cell_id"].astype(str)
    bcid = b[0].astype(str).str.replace(r"-1$", "", regex=True)
    cells = cells.set_index("cell_id").loc[bcid].reset_index()
    xu = cells["x_centroid"].to_numpy(float)
    yu = cells["y_centroid"].to_numpy(float)

    # homography: M maps HE px -> morph px; we need M_inv (morph px -> HE px)
    M = pd.read_csv(HOM, compression="gzip", header=None).to_numpy().astype(float)
    Minv = np.linalg.inv(M)
    mor = np.stack([xu / PIXEL, yu / PIXEL, np.ones(len(xu))], axis=1)
    he_px = mor @ Minv.T  # [n, 3]
    he_x = he_px[:, 0]; he_y = he_px[:, 1]

    he = tifffile.imread(HE)
    if he.ndim == 3 and he.shape[0] == 3:
        he = np.transpose(he, (1, 2, 0))
    H, W = he.shape[:2]
    half = PATCH // 2
    valid = (he_x >= half) & (he_x < W - half) & (he_y >= half) & (he_y < H - half)
    print(f"HE: {H}x{W}, mapped cells in-range: {valid.sum()}/{len(xu)}")

    rng = np.random.RandomState(0)
    idx = np.where(valid)[0]
    idx = rng.choice(idx, min(SUBSET, len(idx)), replace=False)
    idx = np.sort(idx)

    import timm
    model = timm.create_model("vit_large_patch16_224", img_size=224, pretrained=False,
                              num_classes=0, init_values=1e-5)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"), strict=False)
    model.eval().cuda()
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    feats = np.zeros((len(idx), 1024), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), BATCH):
            e = min(s + BATCH, len(idx))
            batch = np.zeros((e - s, 3, PATCH, PATCH), dtype=np.float32)
            for j, i in enumerate(idx[s:e]):
                xi, yi = int(round(he_x[i])), int(round(he_y[i]))
                p = np.zeros((PATCH, PATCH, 3), dtype=np.uint8)
                x0, y0 = xi - half, yi - half
                sx0, sy0 = max(0, x0), max(0, y0)
                sx1, sy1 = min(W, x0 + PATCH), min(H, y0 + PATCH)
                dx0, dy0 = sx0 - x0, sy0 - y0
                p[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = he[sy0:sy1, sx0:sx1]
                pn = (p.astype(np.float32) / 255.0 - mean[None, None, :]) / std[None, None, :]
                batch[j] = pn.transpose(2, 0, 1)
            xb = torch.from_numpy(batch).cuda()
            feats[s:e] = model(xb).cpu().numpy()
            if e % 8192 == 0 or e == len(idx):
                print(f"  {e}/{len(idx)}", flush=True)

    # cell types
    sup = pd.read_csv(SUPERVISED, compression="gzip")
    sup_map = dict(zip(sup["Barcode"].astype(int).astype(str), sup["Cluster"]))
    gt = np.array([sup_map.get(str(cid), "Unlabeled") for cid in bcid], dtype=object)

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/X.npy", feats)
    np.save(f"{OUT}/coords.npy", np.stack([he_x[idx], he_y[idx]], 1).astype(np.float32))
    np.save(f"{OUT}/expr.npy", np.log1p(m[idx].astype(np.float32)))
    with open(f"{OUT}/genes.txt", "w") as fh:
        fh.write("\n".join(f[1]))
    np.save(f"{OUT}/gt_celltype.npy", gt[idx])
    print("saved ->", OUT, "X", feats.shape, "coords", np.stack([he_x[idx], he_y[idx]], 1).shape)


if __name__ == "__main__":
    main()
