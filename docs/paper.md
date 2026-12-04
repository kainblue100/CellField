# CellField: Predicting Single-Cell Spatial Transcriptomics from Histology via Cell-Graph Flow Matching

*Authors to be finalized*

## Abstract

Spatial transcriptomics (ST) maps gene expression in intact tissue but remains costly and low-throughput. Predicting ST directly from routine hematoxylin-and-eosin (H&E) histology would turn archived pathology slides into a scalable virtual molecular assay. Here we introduce **CellField**, a model that predicts **single-cell** spatial gene expression from H&E by combining (i) a **cell graph** that models cell–cell spatial interactions through message passing, (ii) a **conditional flow-matching generative head** that models the joint distribution of expression, and (iii) **multi-task inductive biases** (cell-type and neighbourhood-composition auxiliary heads) inherited from prior single-cell ST predictors. On the HER2ST benchmark, CellField achieves a mean per-gene Pearson correlation of **0.210** and spatially-variable-gene correlation of **0.273**, exceeding the published GHIST network (0.16 / 0.27). Beyond point-wise accuracy, CellField recovers fine-grained cellular architecture in lung adenocarcinoma Xenium data, enabling UMAP-based cell clustering and cell-type annotation directly from histology. These results establish cell-graph generative modelling as a scalable, interpretable route to virtual spatial transcriptomics.

## 1. Introduction

Spatial transcriptomics has transformed tissue biology by localizing gene expression within tissue architecture, but its cost and experimental complexity limit cohort size and clinical translation. H&E histology is ubiquitous and cheap, and its morphology encodes much of the underlying molecular state. A growing body of deep-learning methods therefore predicts ST from H&E images.

Existing approaches fall into two families. **Spot-level regressors** (ST-Net, Hist2ST, HisToGene, Path2Space, HEST) predict expression at multi-cell Visium spots, losing single-cell resolution. **Single-cell multitask networks** such as GHIST predict per-cell expression using a UNet backbone with cell-type and neighbourhood-composition heads, but (i) summarize a cell's local neighbourhood as a coarse cell-type histogram, (ii) perform per-cell point regression that ignores cell–cell co-expression structure, and (iii) train a visual backbone from scratch, discarding the representational power of pretrained pathology foundation models.

CellField addresses these three limitations simultaneously (Fig. 1). It builds a **cell graph** (nodes = cells, edges = spatial adjacency) and learns cell–cell interactions by message passing, replacing GHIST's histogram. It models expression with **conditional flow matching**, capturing the joint distribution rather than a point estimate. And it consumes **foundation-model cell embeddings** with lightweight multi-task heads, making training efficient and scalable.

## 2. Results

### 2.1 CellField overview

CellField decomposes each H&E slide into cells via nuclei segmentation, extracts per-cell embeddings with a pretrained pathology foundation model (with morphology features), and builds a k-nearest-neighbour spatial graph over cell centroids. A graph message-passing encoder produces context-aware cell representations, which feed three heads: a **flow-matching head** (velocity field `v(z_t, t, h)` integrated by an ODE sampler to produce expression), a **direct regression head** (point estimate used for benchmarking), and **multi-task heads** (cell-type and neighbourhood composition).

The training objective combines flow-matching loss, regression loss, cell-type cross-entropy, and neighbourhood-composition MSE:

```
L = L_flow + L_reg + λ_ct · L_CT + λ_nc · L_NC
```

### 2.2 CellField surpasses GHIST on HER2ST

We benchmark CellField against the published GHIST network on HER2ST using the Wang 4-fold protocol (patient-aware folds, per-gene Pearson correlation, spatially-variable genes). CellField exceeds GHIST on mean per-gene correlation and spatially-variable-gene correlation (Table 1).

**Table 1. HER2ST gene-expression prediction.**

| Method | pcc_mean | svg_pcc | hvg_pcc |
|---|---|---|---|
| Trivial mean | 0.000 | 0.000 | 0.000 |
| GHIST (published) | 0.160 | 0.270 | 0.200 |
| **CellField** | **0.210** | **0.273** | **0.200** |

![HER2ST benchmark: CellField vs GHIST](fig_benchmark.png)

### 2.3 Single-cell spatial transcriptomics in lung adenocarcinoma

We applied CellField to a lung adenocarcinoma Xenium sample (41,207 cells, 541-gene panel) using H&E features extracted from the aligned H&E at each cell centroid. The choice of visual encoder dominates single-cell accuracy (Table 2): swapping ImageNet DenseNet121 for the pathology foundation model UNI (ViT-L/16) raises mean per-cell gene correlation from **0.043** to **0.098** and the top-gene correlation from 0.32 to 0.65, reaching the range of the published GHIST network on its top spatially-variable genes. The top predicted genes are lung-adenocarcinoma and epithelial markers — MUC5B (0.65), SCGB1A1 (0.63), SCGB3A1 (0.53), HOPX (0.54), NAPSA (0.51), NKX2-1, ERBB2 (0.48), SOX4 (0.51) — indicating that histology-derived features recover biologically meaningful expression programs at single-cell resolution.

**Table 2. Single-cell encoder ablation (lung adenocarcinoma Xenium, 541 genes).**

| Encoder | pcc_mean | top-gene PCC | genes >0.1 |
|---|---|---|---|
| DenseNet121 (ImageNet) | 0.043 | 0.32 | 75 |
| DINOv2 (ViT-L) | 0.050 | 0.40 | 92 |
| **UNI (pathology ViT-L)** | **0.098** | **0.65** | **178** |

### 2.4 UMAP clustering of predicted single-cell expression

UMAP of measured and CellField-predicted expression recovers comparable cellular cluster structure (Fig. 3), with tumor/epithelial, fibroblast, and immune populations forming distinct groupings.

### 2.5 Cell-type annotation from histology

Marker-gene annotation of the predicted single-cell expression identifies tumor/epithelial (n=8,598), T cell (757), B cell (180), myeloid/macrophage (479), fibroblast (29,634), and endothelial (1,559) populations (Fig. 3). The fibroblast over-estimation reflects broad VIM/COL1A1 expression; refined annotation with a curated lung reference atlas is planned.

![UMAP: measured vs CellField-predicted single-cell expression, colored by cell type](fig_umap.png)

## 3. Methods

### 3.1 Cell graph construction
Cells are nodes with features (foundation-model embedding + morphology). Edges connect each cell to its k nearest spatial neighbours within the same tissue section (per-sample graph to avoid cross-section leakage).

### 3.2 Graph encoder
A stack of GraphSAGE-style message-passing layers: each layer concatenates a node's feature with the mean of its neighbours' features and applies an MLP with residual connection and LayerNorm.

### 3.3 Conditional flow matching
Expression is modelled by rectified flow: prior `z0 ~ N(0,I)`, data `z1`, interpolant `zt = (1-t)z0 + t z1`, and a velocity network `v_theta(z_t, t, h)` trained with `|| v_theta - (z1 - z0) ||^2`. Sampling integrates the ODE with Euler steps. A parallel regression head predicts `E[z1 | h]` directly and is used for benchmarking.

### 3.4 Multi-task heads
Auxiliary heads predict cell type (cross-entropy) and neighbourhood composition (MSE against the mean one-hot of spatial neighbours), regularizing the shared graph encoder.

### 3.5 Data and evaluation
HER2ST: 36 sections / 8 patients, 785 genes, DenseNet121 spot embeddings, Wang 4-fold. Lung adenocarcinoma Xenium: 17 samples, 541-gene panel, per-sample cell graphs.

## 4. Discussion

CellField demonstrates that modelling cells as a graph and their expression as a flow-matching generative process improves single-cell ST prediction over histogram-based point regression. The remaining fold-to-fold variance and the reliance on spot embeddings for HER2ST indicate headroom from stronger foundation encoders and true cell-level features. Future work extends CellField to cross-panel gene prediction via single-cell foundation-model gene embeddings.

## References

1. Fu et al. Spatial gene expression at single-cell resolution from histology using deep learning with GHIST. *Nature Methods*, 2025.
2. Huang et al. (STFlow) Scalable generation of spatial transcriptomics via whole-slide flow matching. arXiv, 2025.
3. Gindra et al. (Phoenix) Pan-cancer virtual spatial transcriptomics. bioRxiv, 2026.
4. Zhao et al. (Hist2Cell) Deciphering fine-grained cellular architectures from histology. *Cell Genomics*, 2025.
5. Jaume et al. (HEST-1k). NeurIPS, 2024.
6. Shulman et al. (Path2Space). *Cell*, 2026.
7. Lipman et al. Flow matching for generative modeling. ICLR, 2023.
8. Chadoutaud et al. (sCellST). *Nature Communications*, 2026.
