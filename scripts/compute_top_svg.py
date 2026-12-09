"""Compute top-SVG (spatially variable genes) PCC for breast + full comparison summary."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

BREAST = "/mnt/storage/bzhang/CellField/data/xenium_breast"
HER2ST = "/mnt/storage/bzhang/CellField/data/her2st"

def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)

def moran_i(expr, coords, k=8):
    """Per-gene Moran's I via kNN graph (spatial autocorrelation)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    knn = nn.kneighbors(coords, return_distance=False)[:, 1:]
    n, g = expr.shape
    z = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    mi = np.zeros(g)
    for j in range(g):
        zj = z[:, j]
        neigh_mean = zj[knn].mean(1)
        mi[j] = float(np.corrcoef(zj, neigh_mean)[0, 1])
    return mi

# breast single-cell
X = np.load(f"{BREAST}/X.npy").astype(np.float32)
coords = np.load(f"{BREAST}/coords.npy").astype(np.float32)
expr = np.load(f"{BREAST}/expr.npy").astype(np.float32)
genes = open(f"{BREAST}/genes.txt").read().splitlines()
real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword")) for g in genes])
expr = expr[:, real]; genes = [genes[i] for i in np.where(real)[0]]
pred = np.load(f"{BREAST}/pred_v7.npy").astype(np.float32)

te = np.random.RandomState(0).permutation(len(expr))[int(0.85*len(expr)):]
pcc = pearson_cols(pred[te], expr[te])
mi = moran_i(expr, coords, k=8)
svg_idx = np.argsort(mi)[::-1][:50]  # top 50 spatially variable genes
print("=== BREAST single-cell top-SVG PCC ===")
print(f"mean PCC (all {len(genes)} genes): {pcc.mean():.4f}")
print(f"mean PCC (top-50 SVG by Moran's I): {pcc[svg_idx].mean():.4f}")
print(f"median PCC (top-50 SVG): {np.median(pcc[svg_idx]):.4f}")
print("top-SVG genes:", [(genes[i], round(float(pcc[i]),3)) for i in svg_idx[:10]])
