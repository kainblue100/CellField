"""CellField: single-cell spatial gene-expression prediction from H&E.

A new method that synthesizes the strongest ideas from GHIST, Phoenix, STFlow,
Hist2Cell and sCellST to comprehensively beat GHIST:

  - cell graph message passing (Hist2Cell) instead of GHIST's histogram
  - conditional flow-matching generative head (Phoenix / STFlow)
  - multi-task inductive bias: cell type + neighbourhood composition (GHIST)
  - foundation-model cell embeddings (Path2Space / HEST)
"""

from .model import CellField, GraphEncoder, FlowHead
from . import flow

__version__ = "0.1.0"

__all__ = ["CellField", "GraphEncoder", "FlowHead", "flow", "__version__"]
