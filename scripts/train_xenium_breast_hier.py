"""MLLM-HWSI-inspired 4-scale hierarchical CellField: cell->patch->region->WSI -> per-cell gene expression."""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "/mnt/storage/bzhang/CellField")
from cellfield.model import MessagePassingLayer

DATA = "/mnt/storage/bzhang/CellField/data/xenium_breast_uni"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 300
K = 8
SEED = 0
SUBSET = 80000
PATCH_SIZE = 700.0     # H&E px (~254 um)
REGION_SIZE = 2800.0   # H&E px (~1 mm)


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


def scatter_mean(src, index, dim_size):
    out = torch.zeros(dim_size, src.shape[1], device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)
    cnt = torch.zeros(dim_size, device=src.device, dtype=src.dtype)
    cnt.index_add_(0, index, torch.ones(index.shape[0], device=src.device, dtype=src.dtype))
    return out / cnt.clamp(min=1).unsqueeze(-1)


class CellEncoder(nn.Module):
    def __init__(self, d_in, d_hidden=256, n_layers=4, dropout=0.2):
        super().__init__()
        layers = []
        for i in range(n_layers):
            d = d_in if i == 0 else d_hidden
            layers.append(MessagePassingLayer(d, d_hidden, dropout))
        self.layers = nn.ModuleList(layers)

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
        return x


class HierarchicalCellField(nn.Module):
    """4-scale: cell (graph) -> patch (grid pool) -> region (grid pool) -> WSI (global pool)."""
    def __init__(self, d_in, d_genes, n_cell_types, d_hidden=256, n_layers=4, dropout=0.2):
        super().__init__()
        self.cell_encoder = CellEncoder(d_in, d_hidden, n_layers, dropout)
        self.regression_head = nn.Sequential(
            nn.Linear(d_hidden * 4, d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_genes))
        self.cell_type_head = nn.Linear(d_hidden, n_cell_types)
        self.projection = nn.Sequential(nn.Linear(d_hidden, 128), nn.GELU(), nn.Linear(128, 128))

    def forward(self, x, edge_index, coords):
        h_cell = self.cell_encoder(x, edge_index)          # [N, d]
        N = h_cell.shape[0]
        # patch pooling
        patch_id = (coords[:, 0] / PATCH_SIZE).floor().long() + \
                   (coords[:, 1] / PATCH_SIZE).floor().long() * 10000
        _, patch_inv = torch.unique(patch_id, return_inverse=True)
        h_patch = scatter_mean(h_cell, patch_inv, patch_inv.max() + 1)   # [P, d]
        # region pooling
        region_id = (coords[:, 0] / REGION_SIZE).floor().long() + \
                    (coords[:, 1] / REGION_SIZE).floor().long() * 10000
        _, region_inv = torch.unique(region_id, return_inverse=True)
        h_region = scatter_mean(h_cell, region_inv, region_inv.max() + 1)  # [R, d]
        # WSI pooling
        h_wsi = h_cell.mean(0, keepdim=True)                 # [1, d]
        # broadcast back to each cell
        h_multi = torch.cat([h_cell, h_patch[patch_inv], h_region[region_inv],
                             h_wsi.expand(N, -1)], dim=-1)   # [N, 4d]
        expr = self.regression_head(h_multi)
        ct = self.cell_type_head(h_cell)
        return expr, ct, h_cell


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    X = np.load(f"{DATA}/X_combined.npy").astype(np.float32)
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
    genes = open(f"{DATA}/genes.txt").read().splitlines()
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)
    real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword")) for g in genes])
    expr = expr[:, real]; genes = [genes[i] for i in np.where(real)[0]]
    g = len(genes); n = len(expr)
    rng = np.random.RandomState(SEED)
    sub = np.sort(rng.choice(n, min(SUBSET, n), replace=False))
    X = X[sub]; coords = coords[sub]; expr = expr[sub]; gt = gt[sub]
    n = len(expr)
    print(f"data: {n} cells, {g} genes, X dim {X.shape[1]}")

    ez = (expr - expr.mean(0)) / (expr.std(0) + 1e-8)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-8)
    ct_names = np.unique(gt); ct_map = {t: i for i, t in enumerate(ct_names)}
    pseudo = np.array([ct_map[t] for t in gt]); n_ct = len(ct_names)

    idx = np.random.RandomState(SEED).permutation(n)
    tr = idx[:int(0.7*n)]; te = idx[int(0.85*n):]
    src, dst = build_edges(coords, k=K)
    edge = (src.to(DEVICE), dst.to(DEVICE))
    x = torch.from_numpy(Xz).to(DEVICE); z = torch.from_numpy(ez).to(DEVICE)
    ct = torch.from_numpy(pseudo).to(DEVICE)
    c = torch.from_numpy(coords).to(DEVICE)

    model = HierarchicalCellField(d_in=X.shape[1], d_genes=g, n_cell_types=n_ct).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    tr_t = torch.from_numpy(tr).to(DEVICE)
    ct_means = np.zeros((n_ct, g), dtype=np.float32)
    for t in range(n_ct):
        m = pseudo[tr] == t
        if m.sum() > 0: ct_means[t] = ez[tr][m].mean(0)
    ct_means_t = torch.from_numpy(ct_means).to(DEVICE)

    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        pred_expr_all, ct_logits_all, h_all = model(x, edge, c)
        pred_expr = pred_expr_all[tr_t]
        loss_mse = F.mse_loss(pred_expr, z[tr_t])
        ct_logits = ct_logits_all[tr_t]
        loss_ct = F.cross_entropy(ct_logits, ct[tr_t])
        loss_cond = F.mse_loss(pred_expr, ct_means_t[ct_logits.argmax(-1)])
        cont_n = min(2048, len(tr))
        cont_ids = torch.from_numpy(np.random.RandomState(ep).choice(len(tr), cont_n, replace=False)).to(DEVICE)
        loss_cont = info_nce_loss(model.projection(h_all[tr_t][cont_ids]), ct[tr_t][cont_ids])
        total = loss_mse + 0.5 * loss_ct + 0.3 * loss_cond + 0.2 * loss_cont
        opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        if ep % 50 == 0 or ep == EPOCHS - 1:
            print(f"  ep {ep}: mse {loss_mse.item():.4f} ct {loss_ct.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        pred, _, _ = model(x, edge, c)
        pred = pred.cpu().numpy()
    np.save(f"{DATA}/pred_hier.npy", pred.astype(np.float32))

    pcc = pearson_cols(pred[te], ez[te])
    print("=== BREAST 4-scale hierarchical (MLLM-HWSI-inspired) ===")
    print(f"per-gene pcc mean: {pcc.mean():.4f}  median: {np.median(pcc):.4f}")

    labeled = gt[te] != "Unlabeled"
    te_lab = te[labeled]
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(ez[tr][gt[tr] != "Unlabeled"], gt[tr][gt[tr] != "Unlabeled"])
    acc = float((lr.predict(pred[te_lab]) == gt[te_lab]).mean())
    print(f"cell type acc (logistic, test): {acc:.4f}")
    print("saved pred_hier.npy")


if __name__ == "__main__":
    main()
