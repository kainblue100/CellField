import anndata as ad
import pandas as pd
import numpy as np
import os

HLCA = "/mnt/storage/bzhang/CELLxGENE_HLCA_core_688185ad.h5ad"
XENIUM_GENES = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni/genes.txt"
OUT = "/mnt/storage/bzhang/CellField/data/scclassify_hlca_full"
os.makedirs(OUT, exist_ok=True)

MERGED = {
    "Airway epithelium": "Epithelium", "Alveolar epithelium": "Epithelium",
    "Myeloid": "Myeloid", "Lymphoid": "Lymphoid", "Blood vessels": "Blood vessels",
    "Fibroblast lineage": "Fibroblast", "Submucosal Gland": "Submucosal Gland",
    "Lymphatic EC": "Lymphatic EC", "Smooth muscle": "Smooth muscle",
}

a = ad.read_h5ad(HLCA, backed="r")
ann = a.obs["ann_level_2"]
keep = ann.isin(list(MERGED.keys()))
cat8 = ann[keep].map(MERGED)

rng = np.random.RandomState(0)
sel_idx = []
for ct in cat8.unique():
    ct_idx = np.where(cat8.to_numpy() == ct)[0]
    sel_idx.extend(rng.choice(ct_idx, min(800, len(ct_idx)), replace=False).tolist())
sel_idx = np.sort(sel_idx)
print("subset cells:", len(sel_idx))

# full transcriptome (all 27K genes), use feature_name as symbol
feat_names = [str(f) for f in a.var["feature_name"]]
X = a[sel_idx, :].X
if hasattr(X, "toarray"):
    X = X.toarray()
X = np.asarray(X, dtype=np.float32)
print("full X shape:", X.shape)

labels = cat8.to_numpy()[sel_idx]
donors = a.obs["donor_id"].to_numpy()[np.where(keep)[0][sel_idx]]

# save as npz (binary, avoids huge CSV)
np.savez_compressed(f"{OUT}/hlca_reference_full.npz", X=X)
pd.DataFrame({"cell": sel_idx, "celltype": labels, "donor": donors.astype(str)}).to_csv(f"{OUT}/hlca_reference_meta.csv", index=False)
with open(f"{OUT}/genes.txt", "w") as f:
    f.write("\n".join(feat_names))
print("saved full HLCA reference ->", OUT, "X", X.shape, "genes", len(feat_names))
