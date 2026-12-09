"""Transfer: pretrain on LUAD lung -> fine-tune graph_encoder on Xenium breast. Eval PCC + cell type + top-SVG."""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier

sys.path.insert(0, "/mnt/storage/bzhang/CellField")
from cellfield import CellField

LUNG = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
BREAST = "/mnt/storage/bzhang/CellField/data/xenium_breast"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS_PRETRAIN = 200
EPOCHS_FINETUNE = 150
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


def load_data(path):
    X = np.load(f"{path}/X.npy").astype(np.float32)
    coords = np.load(f"{path}/coords.npy").astype(np.float32)
    expr = np.load(f"{path}/expr.npy").astype(np.float32)
    genes = open(f"{path}/genes.txt").read().splitlines()
    real_mask = np.array([not (g.startswith("BLANK") or g.startswith("NegControl") or g.startswith("NegCtrl") or g.startswith("DeprecatedCodeword")) for g in genes])
    expr = expr[:, real_mask]
    genes = [genes[i] for i in np.where(real_mask)[0]]
    return X, coords, expr, genes


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)

    # === PRETRAIN ON LUNG ===
    Xl, cl, el, gl = load_data(LUNG)
    gtl = np.load(f"{LUNG}/gt_celltype.npy", allow_pickle=True)
    gl_names = np.unique(gtl); gl_map = {t: i for i, t in enumerate(gl_names)}
    el = (el - el.mean(0)) / (el.std(0) + 1e-8)
    Xlz = (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-8)
    gl_pseudo = np.array([gl_map[t] for t in gtl])
    n = len(el); gl_genes = len(gl)
    print(f"LUNG pretrain: {n} cells, {gl_genes} genes, {len(gl_names)} cell types")

    src, dst = build_edges(cl, k=K)
    edge_l = (src.to(DEVICE), dst.to(DEVICE))
    xl = torch.from_numpy(Xlz).to(DEVICE)
    zl = torch.from_numpy(el).to(DEVICE)
    ctl = torch.from_numpy(gl_pseudo).to(DEVICE)
    model_l = CellFieldV7(d_in=Xl.shape[1], d_genes=gl_genes, n_cell_types=len(gl_names)).to(DEVICE)
    opt = torch.optim.AdamW(model_l.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_PRETRAIN)
    tr = np.random.RandomState(SEED).permutation(n)[:int(0.7*n)]
    tr_t = torch.from_numpy(tr).to(DEVICE)
    for ep in range(EPOCHS_PRETRAIN):
        model_l.train()
        h = model_l.encode(xl, edge_l)[tr_t]
        pred = model_l.predict_expression(h)
        loss = F.mse_loss(pred, zl[tr_t]) + 0.5 * F.cross_entropy(model_l.predict_cell_type(h), ctl[tr_t])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    torch.save(model_l.graph_encoder.state_dict(), f"{BREAST}/encoder_lung.pt")
    torch.save(model_l.projection.state_dict(), f"{BREAST}/projection_lung.pt")
    print("saved lung encoder + projection")

    # === FINETUNE ON BREAST (transfer encoder) ===
    Xb, cb, eb, gb = load_data(BREAST)
    gtb = np.load(f"{BREAST}/gt_celltype.npy", allow_pickle=True)
    gb_names = np.unique(gtb); gb_map = {t: i for i, t in enumerate(gb_names)}
    eb = (eb - eb.mean(0)) / (eb.std(0) + 1e-8)
    Xbz = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-8)
    gb_pseudo = np.array([gb_map[t] for t in gtb])
    nb = len(eb); gb_genes = len(gb)
    print(f"BREAST finetune: {nb} cells, {gb_genes} genes, {len(gb_names)} cell types")

    src, dst = build_edges(cb, k=K)
    edge_b = (src.to(DEVICE), dst.to(DEVICE))
    xb = torch.from_numpy(Xbz).to(DEVICE)
    zb = torch.from_numpy(eb).to(DEVICE)
    ctb = torch.from_numpy(gb_pseudo).to(DEVICE)
    model_b = CellFieldV7(d_in=Xb.shape[1], d_genes=gb_genes, n_cell_types=len(gb_names)).to(DEVICE)
    model_b.graph_encoder.load_state_dict(torch.load(f"{BREAST}/encoder_lung.pt"))
    model_b.projection.load_state_dict(torch.load(f"{BREAST}/projection_lung.pt"))
    opt = torch.optim.AdamW(model_b.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FINETUNE)
    tr = np.random.RandomState(SEED).permutation(nb)[:int(0.7*nb)]
    te = np.random.RandomState(SEED).permutation(nb)[int(0.85*nb):]
    tr_t = torch.from_numpy(tr).to(DEVICE)
    for ep in range(EPOCHS_FINETUNE):
        model_b.train()
        h = model_b.encode(xb, edge_b)[tr_t]
        pred = model_b.predict_expression(h)
        loss = F.mse_loss(pred, zb[tr_t]) + 0.5 * F.cross_entropy(model_b.predict_cell_type(h), ctb[tr_t])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 50 == 0:
            print(f"  ft ep {ep}: {loss.item():.4f}", flush=True)

    model_b.eval()
    with torch.no_grad():
        pred_b = model_b.predict_expression(model_b.encode(xb, edge_b)).cpu().numpy()
    np.save(f"{BREAST}/pred_transfer.npy", pred_b.astype(np.float32))
    torch.save(model_b.state_dict(), f"{BREAST}/model_transfer.pt")

    pcc = pearson_cols(pred_b[te], eb[te])
    labeled = gtb[te] != "Unlabeled"
    te_lab = te[labeled]
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(eb[tr], gtb[tr])
    acc = float((knn.predict(pred_b[te_lab]) == gtb[te_lab]).mean())
    print("=== TRANSFER RESULTS (lung -> breast) ===")
    print(f"per-gene pcc mean: {pcc.mean():.4f}  median: {np.median(pcc):.4f}")
    print(f"cell type accuracy (predicted expr, {len(te_lab)} cells): {acc:.4f}")
    print("saved pred_transfer.npy + model_transfer.pt")


if __name__ == "__main__":
    main()
