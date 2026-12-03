"""Train + evaluate CellField on HER2ST (spot-as-node, Wang 4-fold).

Transductive: one graph over all spots; each fold trains on 2 patient-groups and
tests on 1 group (flow-matching loss masked to training nodes).
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/storage/bzhang/CellField")
from cellfield import CellField
from cellfield.data import build_knn_edges

DATA = "/mnt/storage/bzhang/CellField/data/her2st"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 200
K = 8
SEED = 0

SVG = ["IGHA1", "IGKC", "IGLC2", "B2M", "FN1", "C3", "HLA-B", "CD24", "HLA-DRA",
       "IGHM", "MGP", "CD74", "IGLC3", "IGHG3", "APOE", "ERBB2", "LYZ", "GNAS",
       "TIMP1", "HNRNPA2B1"]
HVG = ["IGHG4", "IGHG3", "IGKC", "IGHA1", "IGLC2", "IGLC3", "CALML5", "IGHM",
       "S100A9", "MUCL1", "IGHG1", "S100A8", "AP000769.1", "SLC9A3R1", "FN1",
       "PTPRF", "TFF3", "MGP", "PHB", "COL1A2", "IFI27", "MIEN1", "C1QA", "PSMB3",
       "ERBB2", "TPT1", "CISD3", "GRB7", "BEST1", "C3"]


def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    denom = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / denom, nan=0.0)


def masked_flow_loss(model, x, edge_index, expr, mask):
    h = model.encode(x, edge_index)
    z1 = expr[mask]
    cond = h[mask]
    z0 = torch.randn_like(z1)
    t = torch.rand(z1.shape[0], 1, device=z1.device)
    zt = (1 - t) * z0 + t * z1
    v = model.velocity(zt, t, cond)
    return ((v - (z1 - z0)) ** 2).mean()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X = np.load(f"{DATA}/X.npy").astype(np.float32)
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    expr = np.log1p(np.load(f"{DATA}/expr.npy").astype(np.float32))
    patient = np.load(f"{DATA}/patient.npy", allow_pickle=True)
    genes = (open(f"{DATA}/genes.txt").read().splitlines())

    coords = (coords - coords.min(0)) / (coords.max(0) - coords.min(0) + 1e-8)
    n = X.shape[0]

    src, dst = build_knn_edges(coords, k=K)
    edge_index = (src.to(DEVICE), dst.to(DEVICE))
    x = torch.from_numpy(X).to(DEVICE)
    expr_t = torch.from_numpy(expr).to(DEVICE)

    svg_idx = np.array([genes.index(g) for g in SVG if g in genes])
    hvg_idx = np.array([genes.index(g) for g in HVG if g in genes])

    patients = sorted(set(patient.tolist()))
    groups = [patients[i:i + 2] for i in range(0, len(patients), 2)]
    folds = []
    for group in groups:
        folds.append(np.isin(patient, group))

    all_pcc = []
    fold_results = []
    for fi, test_mask in enumerate(folds):
        train_mask = ~test_mask
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]

        model = CellField(d_in=1024, d_genes=len(genes), n_cell_types=6).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        t0 = time.time()
        for ep in range(EPOCHS):
            model.train()
            loss = masked_flow_loss(model, x, edge_index, expr_t, torch.from_numpy(train_idx).to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ep % 50 == 0 or ep == EPOCHS - 1:
                print(f"fold {fi} epoch {ep}: loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

        model.eval()
        with torch.no_grad():
            pred = model.sample_expression(x, edge_index, len(genes), n_steps=100).cpu().numpy()
        pcc = pearson_cols(pred[test_idx], expr[test_idx])
        fold_results.append({"fold": fi, "pcc_mean": float(pcc.mean()),
                             "pcc_median": float(np.median(pcc)),
                             "svg_pcc": float(pcc[svg_idx].mean()) if len(svg_idx) else 0.0,
                             "hvg_pcc": float(pcc[hvg_idx].mean()) if len(hvg_idx) else 0.0})
        all_pcc.append(pcc)
        print(f"fold {fi} DONE: {fold_results[-1]}", flush=True)

    pcc_all = np.concatenate(all_pcc)
    print("=== FINAL ===")
    print(f"pcc_mean (all genes, all folds): {pcc_all.mean():.4f}")
    print(f"pcc_median: {np.median(pcc_all):.4f}")
    print("per-fold:", fold_results)
    print(f"svg_pcc mean over folds: {np.mean([r['svg_pcc'] for r in fold_results]):.4f}")
    print(f"hvg_pcc mean over folds: {np.mean([r['hvg_pcc'] for r in fold_results]):.4f}")
    print("published GHIST: pcc=0.16, svg=0.27, hvg=0.20")


if __name__ == "__main__":
    main()
