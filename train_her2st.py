"""CellField v3 on HER2ST (spot-as-node, Wang 4-fold).

Fixes over v2: per-sample kNN graph (v2 wrongly built one global graph after
global coordinate normalization, connecting spots across different tissue
sections). Keeps: per-gene z-score, per-dim feature standardisation, k-means
pseudo cell-type multi-task heads, cosine LR, 400 epochs.
"""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "/mnt/storage/bzhang/CellField")
from cellfield import CellField
from cellfield.data import neighbour_composition_target

DATA = "/mnt/storage/bzhang/CellField/data/her2st"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 400
K = 8
N_CLUSTERS = 6
N_STEPS = 200
SEED = 0

SVG = ["IGHA1", "IGKC", "IGLC2", "B2M", "FN1", "C3", "HLA-B", "CD24", "HLA-DRA",
       "IGHM", "MGP", "CD74", "IGLC3", "IGHG3", "APOE", "ERBB2", "LYZ", "GNAS",
       "TIMP1", "HNRNPA2B1"]
HVG = ["IGHG4", "IGHG3", "IGKC", "IGHA1", "IGLC2", "IGLC3", "CALML5", "IGHM",
       "S100A9", "MUCL1", "IGHG1", "S100A8", "AP000769.1", "SLC9A3R1", "FN1",
       "PTPRF", "TFF3", "MGP", "PHB", "COL1A2", "IFI27", "MIEN1", "C1QA", "PSMB3",
       "ERBB2", "TPT1", "CISD3", "GRB7", "BEST1", "C3"]


def build_per_sample_edges(coords, sample, k=8):
    srcs, dsts = [], []
    offset = 0
    for s in sorted(set(sample.tolist())):
        idx = np.where(sample == s)[0]
        c = coords[idx].astype(np.float32)
        c = (c - c.min(0)) / (c.max(0) - c.min(0) + 1e-8)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(c)
        knn = nn.kneighbors(c, return_distance=False)
        s_local = np.repeat(np.arange(len(idx)), k)
        d_local = knn[:, 1:].reshape(-1)
        srcs.append(s_local + offset)
        dsts.append(d_local + offset)
        offset += len(idx)
    src = torch.from_numpy(np.concatenate(srcs).astype(np.int64))
    dst = torch.from_numpy(np.concatenate(dsts).astype(np.int64))
    return src, dst


def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    denom = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / denom, nan=0.0)


def train_fold(Xz, expr_z, edge_index, train_idx, pseudo_ct, neigh_target, n_genes):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = CellField(d_in=Xz.shape[1], d_genes=n_genes, n_cell_types=N_CLUSTERS,
                      d_hidden=256, d_flow_hidden=512, n_graph_layers=4, dropout=0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    x = torch.from_numpy(Xz).to(DEVICE)
    z1 = torch.from_numpy(expr_z).to(DEVICE)
    ct = torch.from_numpy(pseudo_ct).to(DEVICE)
    nt = torch.from_numpy(neigh_target).to(DEVICE)
    tr = torch.from_numpy(train_idx).to(DEVICE)

    for ep in range(EPOCHS):
        model.train()
        h = model.encode(x, edge_index)
        z1_tr = z1[tr]
        h_tr = h[tr]
        z0 = torch.randn_like(z1_tr)
        t = torch.rand(z1_tr.shape[0], 1, device=DEVICE)
        zt = (1 - t) * z0 + t * z1_tr
        v = model.velocity(zt, t, h_tr)
        loss_flow = ((v - (z1_tr - z0)) ** 2).mean()
        loss_ct = F.cross_entropy(model.predict_cell_type(h[tr]), ct[tr])
        loss_nc = F.mse_loss(F.softmax(model.predict_neighborhood(h[tr]), dim=-1), nt[tr])
        loss_reg = F.mse_loss(model.predict_expression(h[tr]), z1[tr])
        total = loss_flow + 1.0 * loss_reg + 0.5 * loss_ct + 0.5 * loss_nc
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        if ep % 100 == 0 or ep == EPOCHS - 1:
            print(f"  ep {ep}: flow {loss_flow.item():.4f} reg {loss_reg.item():.4f} ct {loss_ct.item():.4f} nc {loss_nc.item():.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        h = model.encode(x, edge_index)
        pred = model.predict_expression(h).cpu().numpy()
    return model, pred


def main():
    X = np.load(f"{DATA}/X.npy").astype(np.float32)
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    expr = np.log1p(np.load(f"{DATA}/expr.npy").astype(np.float32))
    patient = np.load(f"{DATA}/patient.npy", allow_pickle=True)
    sample = np.load(f"{DATA}/sample.npy", allow_pickle=True)
    genes = open(f"{DATA}/genes.txt").read().splitlines()

    src, dst = build_per_sample_edges(coords, sample, k=K)
    edge_index = (src.to(DEVICE), dst.to(DEVICE))
    print("graph edges:", src.shape[0])

    svg_idx = np.array([genes.index(g) for g in SVG if g in genes])
    hvg_idx = np.array([genes.index(g) for g in HVG if g in genes])

    patients = sorted(set(patient.tolist()))
    groups = [patients[i:i + 2] for i in range(0, len(patients), 2)]
    folds = [np.isin(patient, g) for g in groups]

    results = []
    for fi, test_mask in enumerate(folds):
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        t0 = time.time()
        print(f"=== fold {fi} ===", flush=True)

        mu = expr[train_idx].mean(0)
        sd = expr[train_idx].std(0) + 1e-8
        expr_z = (expr - mu) / sd

        mu_x = X[train_idx].mean(0)
        sd_x = X[train_idx].std(0) + 1e-8
        Xz = (X - mu_x) / sd_x

        km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=SEED).fit(expr_z[train_idx])
        pseudo_ct = km.predict(expr_z).astype(np.int64)

        ct_t = torch.from_numpy(pseudo_ct).to(DEVICE)
        neigh_target = neighbour_composition_target(ct_t, edge_index, N_CLUSTERS).cpu().numpy()

        _, pred = train_fold(Xz, expr_z, edge_index, train_idx, pseudo_ct, neigh_target, len(genes))
        pcc = pearson_cols(pred[test_idx], expr_z[test_idx])
        r = {"fold": fi, "pcc_mean": float(pcc.mean()), "pcc_median": float(np.median(pcc)),
             "svg_pcc": float(pcc[svg_idx].mean()), "hvg_pcc": float(pcc[hvg_idx].mean())}
        results.append(r)
        print(f"fold {fi} DONE ({time.time()-t0:.0f}s): {r}", flush=True)

    print("=== FINAL ===")
    print("per-fold:", results)
    print(f"pcc_mean: {np.mean([r['pcc_mean'] for r in results]):.4f}  (GHIST 0.16)")
    print(f"svg_pcc:  {np.mean([r['svg_pcc'] for r in results]):.4f}  (GHIST 0.27)")
    print(f"hvg_pcc:  {np.mean([r['hvg_pcc'] for r in results]):.4f}  (GHIST 0.20)")


if __name__ == "__main__":
    main()
