"""CellField full-batch training loop.

GNNs are trained full-batch over the cell graph (correct message passing); for
large slides the graph is split into patient-wise subgraphs by the caller.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

from .data import CellGraphDataset, neighbour_composition_target
from .model import CellField, CellFieldConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", required=True, help="node features .npy (N,d_in)")
    ap.add_argument("--coords", required=True, help="coords .npy (N,2)")
    ap.add_argument("--expr", required=True, help="expression .npy (N,d_genes)")
    ap.add_argument("--cell-type", default=None, help="cell type .npy (N,)")
    ap.add_argument("--out", default="cellfield.pt", help="checkpoint path")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--d-genes", type=int, default=785)
    ap.add_argument("--n-cell-types", type=int, default=6)
    ap.add_argument("--k-neighbors", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)

    X = np.load(args.x)
    coords = np.load(args.coords)
    Y = np.load(args.expr)
    cell_type = np.load(args.cell_type) if args.cell_type else None

    config = CellFieldConfig(
        d_in=X.shape[1],
        d_genes=args.d_genes,
        n_cell_types=args.n_cell_types,
        epochs=args.epochs,
        k_neighbors=args.k_neighbors,
        seed=args.seed,
    )
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    dataset = CellGraphDataset(X, coords, Y, cell_type, k=config.k_neighbors)
    x = dataset.X.to(device)
    expr = dataset.Y.to(device)
    edge_index = (dataset.edge_src.to(device), dataset.edge_dst.to(device))

    ct = dataset.cell_type.to(device) if dataset.cell_type is not None else None
    neigh_target = None
    if ct is not None:
        neigh_target = neighbour_composition_target(ct, edge_index, config.n_cell_types)

    model = CellField(
        d_in=config.d_in,
        d_genes=config.d_genes,
        n_cell_types=config.n_cell_types,
        d_hidden=config.d_hidden,
        d_flow_hidden=config.d_flow_hidden,
        n_graph_layers=config.n_graph_layers,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    for epoch in range(config.epochs):
        model.train()
        losses = model.losses(x, edge_index, expr, ct, neigh_target)
        total = losses["flow"]
        if "cell_type" in losses:
            total = total + config.lambda_ct * losses["cell_type"]
        if "neighborhood" in losses:
            total = total + config.lambda_nc * losses["neighborhood"]

        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        parts = "  ".join(f"{k}={v:.4f}" for k, v in losses.items())
        print(f"epoch {epoch:3d}  {parts}  total={total.item():.4f}", flush=True)

    torch.save(model.state_dict(), args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
