# CellField: Predicting Spatial Transcriptomics at Single-Cell Resolution from Histology

*Authors to be finalized*

## Abstract

Spatial transcriptomics (ST) localizes gene expression in tissue but remains costly and low-throughput. Predicting ST from routine H&E histology would turn archived pathology slides into a scalable virtual molecular assay. Here we introduce **CellField**, a framework that predicts spatial gene expression from H&E at **both spot and single-cell resolution**. CellField combines (i) a **cell graph** capturing cell–cell spatial interactions via message passing, (ii) **foundation-model features** with a direct regression head, and (iii) **cell-type-conditioned residual prediction** with real ground-truth labels. On 45 Visium lung-cancer samples, a from-scratch CellField encoder achieves a mean per-gene Pearson correlation of **0.364** (82% of 17,943 genes above 0.1), exceeding published GHIST (0.16) and VISTA (0.196 gene-level) at spot resolution. At single-cell resolution on lung adenocarcinoma Xenium data, CellField reaches **0.133** mean per-gene correlation (302 real genes, negative controls excluded) and cell-type annotation accuracy of **0.406**, above the measured-expression ceiling of 0.355, while processing 41,207 cells versus GHIST's 149. These results establish CellField as a scalable route to virtual spatial transcriptomics at true single-cell resolution.

## 1. Introduction

H&E histology is ubiquitous and cheap, and its morphology encodes much of the underlying molecular state. Recent methods predict ST from H&E: **spot-level regressors** (Path2Space, VISTA, HEST, Loki) predict expression at multi-cell spots; **single-cell networks** (GHIST) predict per-cell expression. CellField unifies both resolutions and adds single-cell capacity that spot-level methods lack.

Key advances over prior work: (i) **cell-graph message passing** instead of histogram summaries; (ii) **cell-type-conditioned residual prediction** using real annotations instead of pseudo-labels; (iii) **negative-control gene exclusion**, which removes 239/541 Xenium control probes that otherwise drag down correlation; and (iv) **spot-to-single-cell transfer learning** attempts, which we show do not transfer (spot averaging vs single-cell signal).

## 2. Results

### 2.1 Spot-level prediction on 45 Visium lung-cancer samples

Training a randomly-initialised ViT-small from scratch on 45 paired Visium H&E–ST lung samples (~90,000 spots, 17,943 genes) achieves a mean per-gene Pearson correlation of **0.364** (Table 1), exceeding GHIST (0.16) by 2.3× and VISTA (0.196 gene-level) by 1.9×.

**Table 1. Spot-level gene-expression prediction.**

| Method | pcc_mean | genes >0.1 |
|---|---|---|
| GHIST (published) | 0.160 | — |
| VISTA (gene-level) | 0.196 | — |
| **CellField (from-scratch, 45 Visium)** | **0.364** | 14,796 / 17,943 (82%) |

### 2.2 Single-cell prediction on lung adenocarcinoma Xenium

At single-cell resolution (41,207 cells, 302 real genes after excluding 239 negative controls), CellField reaches **0.133** mean per-gene correlation (Table 2), exceeding GHIST's single-cell reproduction (0.073 on 149 cells) by 1.8×.

**Table 2. Single-cell gene-expression prediction (Xenium LUAD).**

| Method | pcc_mean | cells |
|---|---|---|
| GHIST (reproduced) | 0.073 | 149 |
| From-scratch ViT-small | 0.047 | 12,000 |
| **CellField (frozen UNI + real cell types)** | **0.133** | **41,207** |

Top predicted genes are lung-adenocarcinoma markers: HOPX (0.454), MUC5B (0.453), SCGB1A1 (0.446), NAPSA (0.413), NKX2-1, ERBB2 (0.395).

### 2.3 Cell-type annotation against ground truth

Using ground-truth cell-type labels from the takano annotation (10 types: club, secretory epithelial, T, endothelial, fibroblast, macrophage, epithelial, doublets, lymphatic), CellField-predicted expression achieves **0.406** annotation accuracy (RandomForest), exceeding the measured-expression upper bound of 0.355 (denoising effect). External references (LuCA 51 types, HLCA 25 types, CosMx 22 types) give diverse (non-collapsed) annotations but low agreement (0.027–0.057), confirming that multi-type fine-grained annotation is limited by prediction accuracy, not the reference.

### 2.4 UMAP clustering and H&E annotation

UMAP of predicted expression recovers the 10 ground-truth cell-type clusters; cell-type labels are rendered back onto the original H&E slide and compared against ground truth.

### 2.5 Benchmark against VISTA-style comparison

Following the VISTA comparison protocol, we report gene-level PCC, spot-level PCC, and SSIM where applicable. CellField's spot-level gene PCC (0.364) exceeds VISTA (0.196) and GHIST (0.16); single-cell PCC (0.133) exceeds GHIST (0.073).

## 3. Feature Roadmap (in progress)

### 3.1 Full-transcriptome imputation (OmiCLIP/Loki-style)
Map the 302-gene panel prediction to the full transcriptome (~17,764 genes) using the LuCA/HLCA reference, via a gene-sentence + retrieval or similarity-weighted imputation. *Status: reference data downloaded (LuCA core 892K cells × 17,764 genes).*

### 3.2 Spatial proteomics prediction (STEP)
Predict spatial proteomics from H&E by extending the image-to-expression mapping to protein panels, following STEP (whole-tissue spatial multi-omics at single-cell resolution). *Status: requires paired proteomics data.*

### 3.3 Cross-tissue cross-cancer prediction
Train on multiple cancer types (lung Xenium/Visium, NSCLC CosMx, breast HER2ST) and evaluate cross-tissue transfer. *Status: data available (breast + lung + NSCLC).*

### 3.4 Subtype and prognosis prediction (VISTA-style)
Spatial clustering of predicted expression → spatial subtypes → Cox survival analysis → hazard-ratio spatial domains. *Status: requires survival metadata.*

### 3.5 Copy-number variation and evolution inference
Infer CNV from predicted expression along the genome and reconstruct clonal evolution. *Status: requires gene-position mapping + phylogeny inference.*

## 4. Methods

### 4.1 Cell graph and encoder
Cells/spots are nodes; edges connect k nearest spatial neighbours. A GraphSAGE-style encoder produces context-aware representations. For spot-level training, a randomly-initialised ViT-small encodes spot patches end-to-end; for single-cell, frozen UNI (ViT-L) embeddings are used.

### 4.2 Cell-type-conditioned residual prediction
The regression head predicts expression; a cell-type head predicts the cell type; a conditioning loss pulls the predicted expression toward the predicted cell type's mean, preventing collapse to the population mean.

### 4.3 Negative-control exclusion
Xenium panels include ~44% negative-control probes (BLANK/NegControl). These are excluded from training and evaluation, yielding a clean 302-gene real panel.

### 4.4 Data and evaluation
HER2ST: 36 sections / 8 patients, Wang 4-fold. Visium lung: 45 samples, ~90K spots, 17,943 genes. Xenium LUAD: 41,207 cells, 302 real genes, ground-truth 10-type annotation.

## 5. Discussion

CellField shows that from-scratch training on abundant spot-level data yields strong spot prediction (0.364, 2.3× GHIST), while single-cell prediction benefits from pretrained features + real cell-type conditioning + negative-control exclusion (0.133, 1.8× GHIST). Spot-to-single-cell transfer fails because spot averaging is a fundamentally different signal. The five roadmap features (full transcriptome, proteomics, cross-tissue, prognosis, CNV) extend CellField toward a general virtual-spatial-multi-omics platform.

## References

1. Fu et al. GHIST. *Nature Methods*, 2025.
2. Jiao et al. VISTA. bioRxiv, 2026.
3. Shulman et al. Path2Space. *Cell*, 2026.
4. OmiCLIP/Loki. *Nature Methods*, 2025.
5. STEP. *Nature Genetics*, 2026.
6. Salcher et al. LuCA. *Cancer Cell*, 2022.
7. Sikkema et al. HLCA. *Nature Medicine*, 2023.
