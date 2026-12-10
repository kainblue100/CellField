import anndata as ad
import pandas as pd
import numpy as np
import os

BREAST = "/mnt/storage/bzhang/CELLxGENE_breast_atlas.h5ad"
XENIUM_GENES = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni/genes.txt"
OUT = "/mnt/storage/bzhang/CellField/data/scclassify_breast_cxg"
os.makedirs(OUT, exist_ok=True)

def coarse(ct):
    s = str(ct).lower()
    if "malignant" in s or "cancer" in s: return "Malignant"
    if "fibroblast" in s: return "Fibroblast"
    if "macrophage" in s: return "Macrophage"
    if "t cell" in s or "cd4" in s or "cd8" in s: return "T"
    if "b cell" in s or "plasma" in s: return "B"
    if "endothelial" in s: return "Endothelial"
    if "natural killer" in s or "nk" in s: return "NK"
    if "dendritic" in s: return "DC"
    if "mast" in s: return "Mast"
    return "Other"

a = ad.read_h5ad(BREAST, backed="r")
ct = a.obs["cell_type"].map(coarse)
print("coarse category counts:")
print(ct.value_counts())

# gene symbols via feature_name
feat = [str(f) for f in a.var["feature_name"]]
feat_map = {}
for i, fn in enumerate(feat):
    feat_map.setdefault(fn, []).append(i)

xen = open(XENIUM_GENES).read().splitlines()
real = [g for g in xen if not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword"))]
common = [g for g in real if g in feat_map]
print(f"Xenium real: {len(real)}, intersection (by symbol): {len(common)}")

# subset 800 cells/category (top 8 coarse categories)
top_cats = ct.value_counts().index[:8].tolist()
rng = np.random.RandomState(0)
sel_idx = []
for c in top_cats:
    ci = np.where(ct.to_numpy() == c)[0]
    sel_idx.extend(rng.choice(ci, min(800, len(ci)), replace=False).tolist())
sel_idx = np.sort(sel_idx)
print("subset cells:", len(sel_idx), "categories:", top_cats)

col_idx = [feat_map[g][0] for g in common]
X = a[sel_idx, col_idx].X
if hasattr(X, "toarray"):
    X = X.toarray()
X = np.asarray(X, dtype=np.float32)
print("X mean/max:", round(float(X.mean()), 3), round(float(X.max()), 3))

labels = ct.to_numpy()[sel_idx]
donors = a.obs["donor_id"].to_numpy()[sel_idx]

pd.DataFrame(X, columns=common).to_csv(f"{OUT}/breast_ref_log1p.csv", index=False)
pd.DataFrame({"cell": sel_idx, "celltype": labels, "donor": donors.astype(str)}).to_csv(f"{OUT}/breast_ref_meta.csv", index=False)
print("saved ->", OUT, "X", X.shape, "donors:", len(set(donors.astype(str))))
