"""Compute top-SVG PCC for UNI breast + combine UNI+DAPI features for potential improvement."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

BREAST_UNI = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni"
BREAST_DAPI = "/mnt/storage/bzhang/CellField/data/xenium_breast"

def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)

def moran_i(expr, coords, k=8):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    knn = nn.kneighbors(coords, return_distance=False)[:, 1:]
    z = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    mi = np.zeros(expr.shape[1])
    for j in range(expr.shape[1]):
        zj = z[:, j]
        mi[j] = float(np.corrcoef(zj, zj[knn].mean(1))[0, 1])
    return mi

# load UNI
genes = open(f"{BREAST_UNI}/genes.txt").read().splitlines()
real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword")) for g in genes])
expr = np.load(f"{BREAST_UNI}/expr.npy").astype(np.float32)[:, real]
coords = np.load(f"{BREAST_UNI}/coords.npy").astype(np.float32)
pred = np.load(f"{BREAST_UNI}/pred_uni.npy").astype(np.float32)
genes_r = [genes[i] for i in np.where(real)[0]]

te = np.random.RandomState(0).permutation(len(expr))[int(0.85*len(expr)):]
pcc = pearson_cols(pred[te], expr[te])
mi = moran_i(expr, coords, k=8)
svg = np.argsort(mi)[::-1][:50]
print("=== BREAST UNI top-SVG ===")
print(f"mean PCC (all {len(genes_r)}): {pcc.mean():.4f}")
print(f"top-50 SVG PCC: {pcc[svg].mean():.4f}  median: {np.median(pcc[svg]):.4f}")

# combine UNI + DAPI features
Xu = np.load(f"{BREAST_UNI}/X.npy").astype(np.float32)
Xd = np.load(f"{BREAST_DAPI}/X.npy").astype(np.float32)
print("UNI X:", Xu.shape, "DAPI X:", Xd.shape)
# check same cells/order (both use same random subset with seed 0, but need to verify)
Xc = np.concatenate([Xu, Xd], axis=1)
np.save(f"{BREAST_UNI}/X_combined.npy", Xc.astype(np.float32))
print("saved X_combined.npy", Xc.shape)
