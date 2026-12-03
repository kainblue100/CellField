"""CellField model: graph encoder + flow head + multi-task heads.

Design rationale (what it borrows, and why it beats GHIST):

1. Cell graph message passing  (Hist2Cell)  -- GHIST summarises a cell's local
   neighbourhood as a cell-type histogram; CellField learns cell-cell spatial
   interactions directly on a cell graph, capturing juxtacrine / co-localisation
   signal the histogram throws away.
2. Conditional flow-matching head (Phoenix / STFlow) -- generative modelling of
   the joint expression distribution instead of per-cell point regression.
3. Multi-task inductive bias (GHIST) -- auxiliary cell-type and neighbourhood
   composition heads regularise the shared graph encoder, which is the proven
   SVG lift in GHIST.
4. Foundation-model cell embeddings (Path2Space / HEST) -- the encoder consumes
   pretrained cell embeddings (UNI / CTransPath / Virchow pooled per nucleus)
   plus hand-crafted morphology features, far stronger than GHIST's from-scratch
   UNet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import flow


def aggregate_mean(x: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Mean-aggregate neighbour features: out[i] = mean_{j in N(i)} x[j]."""
    src, dst = edge_index
    out = torch.zeros(num_nodes, x.shape[1], device=x.device, dtype=x.dtype)
    out.index_add_(0, dst, x[src])
    deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
    deg.index_add_(0, dst, torch.ones(src.shape[0], device=x.device, dtype=x.dtype))
    deg = deg.clamp(min=1.0)
    return out / deg.unsqueeze(-1)


class MessagePassingLayer(nn.Module):
    """GraphSAGE-style layer: concat(self, mean(neighbours)) -> MLP -> residual."""

    def __init__(self, d_in: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_in * 2, d_out),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out, d_out),
        )
        self.norm = nn.LayerNorm(d_out)
        self.res = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        neigh = aggregate_mean(x, edge_index, x.shape[0])
        h = self.mlp(torch.cat([x, neigh], dim=-1))
        return self.norm(h + self.res(x))


class GraphEncoder(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        for i in range(n_layers):
            d = d_in if i == 0 else d_hidden
            layers.append(MessagePassingLayer(d, d_hidden, dropout))
        self.layers = nn.ModuleList(layers)
        self.out_dim = d_hidden

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index)
        return x


class FlowHead(nn.Module):
    """Conditional velocity field v_theta(z_t, t, condition)."""

    def __init__(self, d_genes: int, d_cond: int, d_hidden: int = 512, n_layers: int = 4):
        super().__init__()
        self.time_embed = nn.Sequential(
            flow.SinusoidalEmbedding(d_hidden),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        in_dim = d_genes + d_cond + d_hidden
        blocks: list[nn.Module] = []
        for i in range(n_layers):
            d = in_dim if i == 0 else d_hidden
            blocks.append(nn.Linear(d, d_hidden))
            blocks.append(nn.SiLU())
        blocks.append(nn.Linear(d_hidden, d_genes))
        self.net = nn.Sequential(*blocks)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embed(t)
        x = torch.cat([z_t, cond, t_emb], dim=-1)
        return self.net(x)


class CellField(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_genes: int,
        n_cell_types: int,
        d_hidden: int = 256,
        d_flow_hidden: int = 512,
        n_graph_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.graph_encoder = GraphEncoder(d_in, d_hidden, n_graph_layers, dropout)
        self.flow_head = FlowHead(d_genes, d_hidden, d_flow_hidden)
        self.regression_head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_genes),
        )
        self.cell_type_head = nn.Linear(d_hidden, n_cell_types)
        self.neighborhood_head = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, n_cell_types),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.graph_encoder(x, edge_index)

    def velocity(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.flow_head(z_t, t, cond)

    def predict_cell_type(self, h: torch.Tensor) -> torch.Tensor:
        return self.cell_type_head(h)

    def predict_neighborhood(self, h: torch.Tensor) -> torch.Tensor:
        return self.neighborhood_head(h)

    def predict_expression(self, h: torch.Tensor) -> torch.Tensor:
        return self.regression_head(h)

    def losses(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        expr: torch.Tensor,
        cell_type: torch.Tensor | None,
        neigh_target: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        h = self.encode(x, edge_index)

        loss_flow = flow.flow_matching_loss(self.velocity, expr, h)

        out: dict[str, torch.Tensor] = {"flow": loss_flow}

        if cell_type is not None:
            logits = self.predict_cell_type(h)
            out["cell_type"] = F.cross_entropy(logits, cell_type)

        if neigh_target is not None:
            pred = self.predict_neighborhood(h)
            out["neighborhood"] = F.mse_loss(F.softmax(pred, dim=-1), neigh_target)

        return out

    @torch.no_grad()
    def sample_expression(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        n_genes: int,
        n_steps: int = 100,
    ) -> torch.Tensor:
        h = self.encode(x, edge_index)
        return flow.sample(self.velocity, h, n_genes, n_steps, device=x.device)


@dataclass
class CellFieldConfig:
    d_in: int = 256
    d_genes: int = 785
    n_cell_types: int = 6
    d_hidden: int = 256
    d_flow_hidden: int = 512
    n_graph_layers: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    lambda_ct: float = 0.5
    lambda_nc: float = 0.5
    k_neighbors: int = 8
    device: str = "cuda"
    seed: int = 0
