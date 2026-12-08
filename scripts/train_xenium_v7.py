"""CellField v7: real ground-truth cell types + exclude negative-control genes."""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "/mnt/storage/bzhang/CellField")
from cellfield import CellField

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 300
K = 8
SEED = 0


def build_edges(coords, k=8):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    knn = nn.kneighbors(coords, return_distance=False)
    src = np.repeat(np.arange(len(coords)), k)
    dst = knn[:, 1:].reshape(-1)
    return torch.from_numpy(src.astype(np.int64)), torch.from_numpy(dst.astype(np.int64))


def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)


def info_nce_loss(emb, labels, temperature=0.1):
    emb = F.normalize(emb, dim=-1)
    sim = emb @ emb.T / temperature
    diag = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    mask = (labels[:, None] == labels[None, :]) & ~diag
    pos_sum = torch.where(mask, sim, torch.full_like(sim, -1e9))
    log_sum_pos = torch.logsumexp(pos_sum, dim=-1)
    sim_masked = sim.masked_fill(diag, -1e9)
    log_sum_all = torch.logsumexp(sim_masked, dim=-1)
    has_pos = mask.any(dim=-1)
    return -(log_sum_pos - log_sum_all)[has_pos].mean()


class CellFieldV7(CellField):
    def __init__(self, d_in, d_genes, n_cell_types, d_hidden=256, d_flow_hidden=512,
                 n_graph_layers=4, dropout=0.2, d_proj=128):
        super().__init__(d_in, d_genes, n_cell_types, d_hidden, d_flow_hidden, n_graph_layers, dropout)
        self.projection = nn.Sequential(nn.Linear(d_hidden, d_proj), nn.GELU(), nn.Linear(d_proj, d_proj))
        self.regression_head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_genes),
        )


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    X = np.load(f"{DATA}/X.npy").astype(np.float32)
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)

    # exclude blank/negative-control genes
    real_mask = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl")) for g in genes])
    real_idx = np.where(real_mask)[0]
    expr = expr[:, real_idx]
    genes = [genes[i] for i in real_idx]
    g = len(genes)
    n = len(expr)
    print("data:", n, "cells,", g, "real genes (excluded", int((~real_mask).sum()), "neg controls)")

    mu = expr.mean(0); sd = expr.std(0) + 1e-8
    ez = (expr - mu) / sd
    mx = X.mean(0); sx = X.std(0) + 1e-8
    Xz = (X - mx) / sx

    # map cell types to ints
    ct_names = np.unique(gt)
    ct_map = {t: i for i, t in enumerate(ct_names)}
    pseudo = np.array([ct_map[t] for t in gt])
    n_ct = len(ct_names)
    print("cell types:", n_ct, ct_names)

    idx = np.random.RandomState(SEED).permutation(n)
    tr = idx[:int(0.7*n)]; te = idx[int(0.85*n):]

    src, dst = build_edges(coords, k=K)
    edge_index = (src.to(DEVICE), dst.to(DEVICE))
    x = torch.from_numpy(Xz).to(DEVICE)
    z1 = torch.from_numpy(ez).to(DEVICE)
    ct = torch.from_numpy(pseudo).to(DEVICE)

    # cell-type means
    ct_means = np.zeros((n_ct, g), dtype=np.float32)
    for t in range(n_ct):
        m = pseudo[tr] == t
        if m.sum() > 0:
            ct_means[t] = ez[tr][m].mean(0)
    ct_means_t = torch.from_numpy(ct_means).to(DEVICE)

    model = CellFieldV7(d_in=X.shape[1], d_genes=g, n_cell_types=n_ct,
                        d_hidden=256, d_flow_hidden=512, n_graph_layers=4, dropout=0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    tr_t = torch.from_numpy(tr).to(DEVICE)

    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        h = model.encode(x, edge_index)
        h_tr = h[tr_t]
        z1_tr = z1[tr_t]
        ct_tr = ct[tr_t]

        pred_expr = model.predict_expression(h_tr)
        ct_logits = model.predict_cell_type(h_tr)

        loss_mse = F.mse_loss(pred_expr, z1_tr)
        loss_ct = F.cross_entropy(ct_logits, ct_tr)
        pred_ct = ct_logits.argmax(-1)
        loss_cond = F.mse_loss(pred_expr, ct_means_t[pred_ct])

        cont_n = min(2048, len(tr))
        cont_ids = torch.from_numpy(np.random.RandomState(ep).choice(len(tr), cont_n, replace=False)).to(DEVICE)
        emb = model.projection(h_tr[cont_ids])
        loss_cont = info_nce_loss(emb, ct_tr[cont_ids], temperature=0.1)

        total = loss_mse + 0.5 * loss_ct + 0.3 * loss_cond + 0.2 * loss_cont
        opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()

        if ep % 50 == 0 or ep == EPOCHS-1:
            print(f"  ep {ep}: mse {loss_mse.item():.4f} ct {loss_ct.item():.4f} "
                  f"cond {loss_cond.item():.4f} cont {loss_cont.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        h = model.encode(x, edge_index)
        pred = model.predict_expression(h).cpu().numpy()

    pcc = pearson_cols(pred[te], ez[te])
    print("=== v7 RESULTS (real genes only, test cells) ===")
    print(f"per-gene pcc mean: {pcc.mean():.4f}  median: {np.median(pcc):.4f}")
    print(f"pcc > 0.1 genes: {(pcc>0.1).sum()}/{len(pcc)}")
    top = np.argsort(pcc)[::-1][:20]
    print("top genes:", [(genes[i], round(float(pcc[i]),3)) for i in top])
    np.save(f"{DATA}/pred_v7.npy", pred.astype(np.float32))
    print("saved pred_v7.npy (real genes)")


if __name__ == "__main__":
    main()
