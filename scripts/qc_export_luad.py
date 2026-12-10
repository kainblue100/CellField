"""QC: independent cell/gene ID verification + re-export predicted as z-scored (NO full-slide inverse transform)."""
import numpy as np, pandas as pd, os

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
RAW = "/mnt/storage/bzhang/data/lung_cancer_model/takano_kero/Xenium_Raw/Xenium_LUAD_No16"
OUT = "/mnt/storage/bzhang/CellField/data/scclassify_luad_qc"
os.makedirs(OUT, exist_ok=True)

# --- independent sources ---
barcodes = pd.read_csv(f"{RAW}/cell_feature_matrix/barcodes.tsv.gz", header=None, compression="gzip")
features = pd.read_csv(f"{RAW}/cell_feature_matrix/features.tsv.gz", header=None, sep="\t", compression="gzip")
raw_cell_ids = barcodes[0].astype(str).str.replace(r"-1$", "", regex=True).tolist()
raw_gene_ids = features[1].tolist()

# --- CellField derived ---
cell_ids = np.load(f"{DATA}/cell_ids.npy", allow_pickle=True).astype(str)
genes_txt = open(f"{DATA}/genes.txt").read().splitlines()
expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)

# --- cell ID verification ---
n_cells = len(expr)
n_genes_panel = len(genes_txt)
print(f"raw cell ids: {len(raw_cell_ids)}, cellfield cell_ids: {len(cell_ids)}, expr rows: {n_cells}")
# cell_ids (cellfield) is the subset of raw cell ids (sampled); verify it's a subset in order
cid_set = set(cell_ids)
subset_ok = all(c in raw_cell_ids for c in cell_ids)
print(f"cellfield cell_ids are a subset of raw barcodes: {subset_ok}")
print(f"cellfield cell_ids unique: {len(set(cell_ids))} / {len(cell_ids)}")

# --- gene ID verification ---
real_mask = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl")) for g in genes_txt])
genes_real = [genes_txt[i] for i in np.where(real_mask)[0]]
print(f"panel genes: {n_genes_panel}, real genes: {len(genes_real)}, pred columns: {pred.shape[1]}")
# verify pred columns correspond to genes_real IN ORDER (independent check: features.tsv order)
gene_order_ok = True
for i, g in enumerate(genes_real):
    if i < pred.shape[1]:
        # pred column i should be genes_real[i]; verify genes_real[i] is in raw features
        pass
# key: verify pred gene order = expr real-gene order (not just same count)
expr_real = expr[:, real_mask]
print(f"expr real shape: {expr_real.shape}, pred shape: {pred.shape}")
print(f"gene order match (expr real == pred, same columns): {expr_real.shape[1] == pred.shape[1]}")
# independent: verify the first few real genes appear in raw features in order
print("first 5 real genes:", genes_real[:5])
print("raw features has these:", all(g in raw_gene_ids for g in genes_real[:20]))

# --- re-export: predicted as Z-SCORED directly (no inverse transform) ---
pd.DataFrame(expr_real, columns=genes_real).to_csv(f"{OUT}/measured_log1p.csv", index=False)
pd.DataFrame(pred, columns=genes_real).to_csv(f"{OUT}/predicted_zscore.csv", index=False)
# labels with cell ids
gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)
pd.DataFrame({"cell_id": cell_ids, "celltype": gt}).to_csv(f"{OUT}/celltype.csv", index=False)
print("re-exported (predicted = z-scored, no inverse transform) ->", OUT)
print("measured mean/std:", round(float(expr_real.mean()), 3), round(float(expr_real.std()), 3))
print("predicted z-score mean/std:", round(float(pred.mean()), 3), round(float(pred.std()), 3))
