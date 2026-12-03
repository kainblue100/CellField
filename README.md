# CellField

从 H&E 预测**单细胞**空间基因表达，目标**全面超越 GHIST**（spot 级 + 单细胞级 + 基因 panel 外推）。

## 设计：综合六个方法的优势，专打 GHIST 的盲区

| 来源 | 借鉴的核心 | 相对 GHIST 的增益 |
|---|---|---|
| **Hist2Cell** | 细胞图（节点=细胞，边=空间邻接）+ 消息传递 | GHIST 邻域只是细胞类型直方图；图建模捕捉 cell-cell 共定位/旁分泌信号 |
| **Phoenix / STFlow** | 条件流匹配生成头，建模表达**联合分布** | GHIST 是逐细胞点回归；生成式建模捕捉共表达结构与不确定性 |
| **GHIST** | 多任务归纳偏置（细胞类型 + 邻域组成辅助头）| 保留 GHIST 已被证明的 SVG 提升来源 |
| **Path2Space / HEST** | 冻结病理基础模型细胞嵌入（UNI/CTransPath/Virchow）| GHIST 从零训 UNet 浪费预训练表示 |
| **sCellST** | 单细胞粒度、细胞形态特征 | 单细胞精度 |
| **MLLM-HWSI** | 层级多尺度（cell→patch→region）+ 跨尺度一致性 | 补 GHIST 缺失的区域/组织级上下文（缺氧、免疫浸润跨区域程序）|

## 核心架构

```
H&E / 核分割
  → 细胞图 (节点特征 = 基础模型嵌入 + 形态特征)
  → 图消息传递编码器 (GraphSAGE 式, 2-3 层)
  → 三头:
       [流匹配头]   条件速度场 v(z_t, t, h)  → Euler 采样得单细胞表达
       [细胞类型头]  CE 损失
       [邻域组成头]  邻域 one-hot 均值的 MSE
```

损失：`L = L_flow + λ_ct·L_CT + λ_nc·L_NC`

## 为什么流匹配能超回归

逐细胞 MSE 回归（GHIST）对每个细胞独立预测点估计，无法建模细胞间的表达相关性；流匹配学习的是**条件分布**，采样时能保留共表达模式——这对免疫/基质驱动的 SVG（GHIST 的 0.27 SVG 所在）是关键。

## 文件

- `flow.py`   — 整流流匹配（插值、速度场、Euler 采样、时间嵌入）
- `model.py`  — GraphEncoder + FlowHead + 多任务头 + CellField
- `data.py`   — kNN 细胞图构建 + 邻域组成目标
- `train.py`  — 全图训练循环
- `evaluate.py` — Wang 协议指标（pcc_mean / ssim / hvg_pcc / svg_pcc）

## 快速开始

```bash
# 训练（输入是预先提取的 .npy：X 节点特征 / coords / expr / cell_type）
python -m cellfield.train \
  --x features.npy --coords coords.npy --expr expr.npy \
  --cell-type celltype.npy --out cellfield.pt

# 评估（与 GHIST 同指标）
python -m cellfield.evaluate \
  --x features.npy --coords coords.npy --expr expr.npy \
  --ckpt cellfield.pt --svg svg_mask.npy --hvg hvg_mask.npy
```

## 状态

v0.1 — 核心架构与训练/评估已实现。下一步：接入 HER2ST / Xenium 数据管线，跑 Wang 4-fold 与 GHIST 同机对比。
