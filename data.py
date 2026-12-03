"""Cell-graph construction and dataset utilities for CellField.

Inputs are assumed pre-extracted (see DESIGN.md pipeline):
  - node features X      : (N, d_in)  foundation-model cell embeddings + morphology
  - spatial coordinates  : (N, 2)
  - expression Y         : (N, d_genes)  log-normalised cell expression
  - cell type labels     : (N,)          optional
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def build_knn_edges(coords: np.ndarray, k: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an undirected kNN edge list over cell centroids."""
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    idx = nn.kneighbors(coords, return_distance=False)
    src = np.repeat(np.arange(coords.shape[0]), k)
    dst = idx[:, 1:].reshape(-1)  # drop self
    return torch.from_numpy(src.astype(np.int64)), torch.from_numpy(dst.astype(np.int64))


def neighbour_composition_target(
    cell_type: torch.Tensor,
    edge_index: tuple[torch.Tensor, torch.Tensor],
    n_types: int,
) -> torch.Tensor:
    """Ground-truth neighbourhood composition = mean one-hot of spatial neighbours."""
    src, dst = edge_index
    one_hot = F.one_hot(cell_type, n_types).float()
    num_nodes = cell_type.shape[0]
    agg = torch.zeros(num_nodes, n_types, device=cell_type.device, dtype=torch.float32)
    agg.index_add_(0, dst, one_hot[src])
    deg = torch.zeros(num_nodes, device=cell_type.device, dtype=torch.float32)
    deg.index_add_(0, dst, torch.ones(src.shape[0], device=cell_type.device, dtype=torch.float32))
    deg = deg.clamp(min=1.0)
    return agg / deg.unsqueeze(-1)


class CellGraphDataset(Dataset):
    """Thin container; training is full-batch over the graph (GNN)."""

    def __init__(
        self,
        X: np.ndarray,
        coords: np.ndarray,
        Y: np.ndarray,
        cell_type: np.ndarray | None = None,
        k: int = 8,
    ):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.Y = torch.from_numpy(Y.astype(np.float32))
        self.coords = coords
        self.cell_type = None if cell_type is None else torch.from_numpy(cell_type.astype(np.int64))
        self.edge_src, self.edge_dst = build_knn_edges(coords, k)

    @property
    def edge_index(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.edge_src, self.edge_dst

    def __len__(self) -> int:
        return self.X.shape[0]
