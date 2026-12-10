import numpy as np, pandas as pd, os

DATA = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni"
REF = "/mnt/storage/bzhang/CellField/data/scclassify_breast_cxg"
OUT = "/mnt/storage/bzhang/CellField/data/scclassify_breast_cxg/query"
os.makedirs(OUT, exist_ok=True)

expr = np.load(f"{DATA}/expr.npy").astype(np.float32)      # 80000 x 541 log1p
pred = np.load(f"{DATA}/pred_hier.npy").astype(np.float32) # 80000 x 321 z-scored
genes = open(f"{DATA}/genes.txt").read().splitlines()
gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)

real = [g for g in genes if not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword"))]
real_mask = np.array([g in real for g in genes])
expr_r = expr[:, real_mask]

# common genes with breast atlas
ref_genes = pd.read_csv(f"{REF}/breast_ref_log1p.csv", nrows=0).columns.tolist()
common = [g for g in real if g in ref_genes]
ci = [real.index(g) for g in common]
expr_c = expr_r[:, ci]

# un-z-score predicted to log1p (for scale-matching; note full-slide mu/sd)
mu = expr_c.mean(0); sd = expr_c.std(0) + 1e-8
pred_c = pred[:, ci] * sd + mu

# ground truth -> 8 coarse categories
COARSE = {
    "Stromal": "Fibroblast", "Perivascular-Like": "Fibroblast", "Stromal_&_T_Cell_Hybrid": "Fibroblast",
    "Invasive_Tumor": "Malignant", "DCIS_1": "Malignant", "DCIS_2": "Malignant",
    "Prolif_Invasive_Tumor": "Malignant", "T_Cell_&_Tumor_Hybrid": "Malignant",
    "Macrophages_1": "Macrophage", "Macrophages_2": "Macrophage",
    "CD4+_T_Cells": "T", "CD8+_T_Cells": "T",
    "B_Cells": "B", "Endothelial": "Endothelial",
    "Myoepi_ACTA2+": "Other", "Myoepi_KRT15+": "Other",
    "IRF7+_DCs": "Other", "LAMP3+_DCs": "Other", "Mast_Cells": "Other",
    "Unlabeled": None,
}
gt_c = np.array([COARSE.get(t, "Other") for t in gt], dtype=object)

pd.DataFrame(expr_c, columns=common).to_csv(f"{OUT}/measured_log1p.csv", index=False)
pd.DataFrame(pred_c, columns=common).to_csv(f"{OUT}/predicted_log1p.csv", index=False)
pd.DataFrame({"celltype": gt_c}).to_csv(f"{OUT}/celltype.csv", index=False)
print("exported query:", expr_c.shape, "common genes:", len(common))
print("coarse gt counts:", pd.Series(gt_c).value_counts().to_dict())
