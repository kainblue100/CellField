"""CellField evaluation: per-gene Pearson / SSIM, Wang-style fold tables.

Matches the Wang et al. Nat Commun 2025 protocol used to report GHIST on HER2ST
(pcc_mean, ssim, hvg_pcc, svg_pcc), so results are directly comparable.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import mean_squared_error

from .model import CellField
from .data import CellGraphDataset


def pearson_cols(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    p = pred.astype(np.float64)
    t = truth.astype(np.float64)
    p = p - p.mean(0, keepdims=True)
    t = t - t.mean(0, keepdims=True)
    denom = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (p * t).sum(0) / denom
    return np.nan_to_num(r, nan=0.0)


def ssim_cols(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-column structural similarity (simplified 1D SSIM)."""
    mu_p = pred.mean(0)
    mu_t = truth.mean(0)
    var_p = pred.var(0)
    var_t = truth.var(0)
    cov = ((pred - mu_p) * (truth - mu_t)).mean(0)
    c1, c2 = 1e-4, 9e-4
    return (2 * mu_p * mu_t + c1) * (2 * cov + c2) / ((mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2))


def subset_mean(values: np.ndarray, mask: np.ndarray) -> float:
    return float(values[mask].mean()) if mask.any() else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True)
    ap.add_argument("--coords", required=True)
    ap.add_argument("--expr", required=True)
    ap.add_argument("--cell-type", default=None)
    ap.add_argument("--ckpt", required=True, help="trained CellField checkpoint")
    ap.add_argument("--d-genes", type=int, default=785)
    ap.add_argument("--n-cell-types", type=int, default=6)
    ap.add_argument("--svg", default=None, help=".npy bool mask for spatially variable genes")
    ap.add_argument("--hvg", default=None, help=".npy bool mask for highly variable genes")
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=100)
    args = ap.parse_args()

    X = np.load(args.x)
    coords = np.load(args.coords)
    Y = np.load(args.expr)
    cell_type = np.load(args.cell_type) if args.cell_type else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CellGraphDataset(X, coords, Y, cell_type, k=args.k_neighbors)

    model = CellField(
        d_in=X.shape[1],
        d_genes=args.d_genes,
        n_cell_types=args.n_cell_types,
    ).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    x = dataset.X.to(device)
    edge_index = (dataset.edge_src.to(device), dataset.edge_dst.to(device))
    pred = model.sample_expression(x, edge_index, args.d_genes, n_steps=args.n_steps).cpu().numpy()

    pcc = pearson_cols(pred, Y)
    ssim = ssim_cols(pred, Y)

    out = {
        "pcc_mean": float(pcc.mean()),
        "pcc_median": float(np.median(pcc)),
        "ssim_mean": float(ssim.mean()),
        "rmse_mean": float(np.sqrt(mean_squared_error(pred, Y))),
    }
    if args.svg:
        out["svg_pcc"] = subset_mean(pcc, np.load(args.svg))
        out["svg_ssim"] = subset_mean(ssim, np.load(args.svg))
    if args.hvg:
        out["hvg_pcc"] = subset_mean(pcc, np.load(args.hvg))
        out["hvg_ssim"] = subset_mean(ssim, np.load(args.hvg))

    for k, v in out.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
