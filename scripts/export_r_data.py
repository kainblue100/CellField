"""Export data to CSV for R ggplot2 plotting."""
import numpy as np, pandas as pd, os

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"
RDIR = "/mnt/storage/bzhang/CellField/cellfield/tutorials/r_data"
os.makedirs(RDIR, exist_ok=True)

def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)

expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
genes = open(f"{DATA}/genes.txt").read().splitlines()
real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
expr_r = expr[:, real]
genes_r = [genes[i] for i in np.where(real)[0]]
gi = {g: i for i, g in enumerate(genes)}
gi_r = {g: i for i, g in enumerate(genes_r)}

ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)
pz = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
n = len(expr_r)
rng = np.random.RandomState(0)
te = rng.permutation(n)[int(0.85*n):]
pcc = pearson_cols(pz[te], ez[te])

# 1. gene PCC
pd.DataFrame({"gene": genes_r, "pcc": pcc}).to_csv(f"{RDIR}/pcc.csv", index=False)

# 2. UMAP + cell type
gt = np.load(f"{OUT}/scclassify_luca_gt.npy", allow_pickle=True)
pred_ct = np.load(f"{OUT}/scclassify_luca_pred.npy", allow_pickle=True)
import umap
u_gt = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(ez)
u_pd = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(pz)
pd.DataFrame({"x": u_gt[:,0], "y": u_gt[:,1], "celltype": gt, "type": "ground truth"}).to_csv(f"{RDIR}/umap_gt.csv", index=False)
pd.DataFrame({"x": u_pd[:,0], "y": u_pd[:,1], "celltype": pred_ct, "type": "predicted"}).to_csv(f"{RDIR}/umap_pred.csv", index=False)

# 3. spatial gene expression (key genes)
coords = np.load(f"{DATA}/coords_aligned.npy").astype(np.float32)
for g in ["MUC5B", "SCGB1A1", "HOPX", "NAPSA"]:
    gt_e = expr[:, gi[g]]; pd_e = pred[:, gi_r[g]]
    gt_z = (gt_e - gt_e.mean()) / (gt_e.std() + 1e-8)
    pd_z = (pd_e - pd_e.mean()) / (pd_e.std() + 1e-8)
    pd.DataFrame({"x": coords[:,0], "y": coords[:,1], "expr": gt_z, "type": "ground truth"}).to_csv(f"{RDIR}/spatial_{g}_gt.csv", index=False)
    pd.DataFrame({"x": coords[:,0], "y": coords[:,1], "expr": pd_z, "type": "predicted"}).to_csv(f"{RDIR}/spatial_{g}_pred.csv", index=False)

print("exported CSVs to", RDIR)
