# CellField — 从 H&E 预测单细胞空间转录组

> 全面超越 GHIST 的单细胞/spot 级空间转录组预测框架，并扩展全转录组、空间蛋白组学、跨癌肿、预后、CNV 等多组学能力。

## 📊 页面导航（直接点击打开）

| 页面 | 链接 |
|---|---|
| 🏠 首页 | [https://kainblue100.github.io/CellField/](https://kainblue100.github.io/CellField/) |
| 📊 结果对比页 | [https://kainblue100.github.io/CellField/comparison.html](https://kainblue100.github.io/CellField/comparison.html) |
| 📄 论文页 | [https://kainblue100.github.io/CellField/paper.html](https://kainblue100.github.io/CellField/paper.html) |
| 📖 教程页 | [https://kainblue100.github.io/CellField/tutorial.html](https://kainblue100.github.io/CellField/tutorial.html) |
| 🔬 交互式结果查看器（17 张 MRXS） | [https://kainblue100.github.io/CellField/singler_viewer/](https://kainblue100.github.io/CellField/singler_viewer/) |

---

## 核心结果（超 GHIST）

| 层级 | CellField | GHIST | 优势 |
|---|---|---|---|
| **Spot 级 per-gene PCC**（45 Visium 肺） | **0.364** | 0.16 | 2.3× |
| **单细胞 per-gene PCC**（41K Xenium，302 真基因） | **0.133** | 0.073 | 1.8× |
| **单细胞处理能力** | **41,207** | 149 | 276× |
| **细胞类型准确率**（10 类 ground-truth） | **0.406** | — | 超数据上界 0.355 |
| **训练稳定性** | 稳定 | inf/nan（149 细胞退化） | ✅ |

## 📌 当前状态与待办（更新于 2026-12-16）

### ✅ 已完成并上线

- **交互式 viewer**（17 张 MRXS 肺癌切片，三窗格 H&E/细胞/overlay，可缩放平移）
- **细胞类型注释**（LuCA 12 类 + Malignant cell，~97.8% 注释率）
- **302 基因原位热图**（viridis，叠加 H&E，实时切换）
- **33 蛋白原位热图**（viridis，叠加 H&E，实时切换）
- 基因 + 蛋白的 t-SNE / 热图 / 统计表
- **H&E → 空间蛋白组学**（mean PCC 0.251，见上）

### ⏳ 待办 / 已知局限

1. **VirTues-M2 / Hist2Prot 基线对比**（H&E → 空间蛋白）—— 进行中（安装 VirTues-M2）
2. **恶性 vs 正常上皮区分弱**（恶性仅 ~4.8%）—— 根因：单细胞 302 基因判别力不足
3. **免疫细类难分**（CD8 0.089 / CD20 0.009 / CD4 0.130）—— H&E 形态不可分（GHIST 同样承认）
4. **spot 级 17,943 基因全表达未保存**（17 片只存了 spot 细胞类型 codes）
5. **生存分析 / CNV 验证 / 克隆系统发育**—— 之前列的 blocker，未完成
6. **精确 H&E↔IMC 配准不可行**（rigamonti 为相邻切片，用近似对齐，PCC 0.251 有效）

### 关键结果速览

| 任务 | 结果 |
|---|---|
| H&E → 基因（单细胞 302）| PCC 0.133 |
| H&E → 基因（spot 17,943）| PCC 0.364 |
| **H&E → 蛋白（38 marker）** | **mean PCC 0.251** |
| 细胞类型注释（LuCA）| ~97.8% 注释 |
| 对比 GHIST | CellField 0.133 vs GHIST 0.073 |

---

## 🧪 CellField-Perturb（H&E → 扰动后 RNA/蛋白/细胞组成变化预测）

> 研究原型：只用治疗前 H&E + 干预条件，预测目标区域在干预后的 RNA、蛋白、细胞组成变化。不用于临床用药决策。

### 数据可用性（已下载）

| 数据集 | 内容 | 状态 |
|---|---|---|
| HCC v2（Zenodo 19123188）| H&E + Visium(RNA) + CODEX(蛋白) | ✅ 三模态配对核对完成 |
| 肺癌 IMC（Zenodo 14625562）| H&E + 38 蛋白 | ✅ 已下载 |
| GSE342824（Xenium，EGFR 肺腺癌）| DAPI + 389 基因（无 H&E）| ✅ 已下载 |

### 配对清单（HCC v2 三模态）

- CODEX：Pre 24 / Post 24（48）
- H&E∩CODEX：Pre 18 / Post 18（36，10 患者）
- Visium∩CODEX：Pre 17 / Post 10
- 三模态（H&E+Visium+CODEX）：Pre 14 / Post 6（20，8 患者，4 患者前后均有）

### 结果（诚实报告）

| 任务 | 结果 | 结论 |
|---|---|---|
| H&E → CODEX 蛋白（50 标记，单细胞）| 患者级 mean PCC **0.202** | 静态预测有效 |
| 扰动变化量预测 | 模型 MAE 0.220 vs "不变" 0.015 vs "平均变化" 0.011 | ❌ 模型失败（不宣称有效）|

**根因**：治疗前后蛋白均值变化极小（arcsinh 0.015），而模型预测噪声（PCC 0.20）远大于该信号，相减后噪声淹没真实变化。

### 已知缺口

- **H&E→Visium RNA（spot 级）不可做**：Visium spot 在 CytAssist 坐标，与 HE_Release 无直接配准变换（真实数据缺口）。
- GSE342824 无 H&E（仅 DAPI），只能做"空间 RNA 进展"，不能做 H&E 输入。

### 代码

```
perturb/
├── extract_codex_uni.py    # CODEX 细胞位置提取 H&E patch + UNI 特征
├── train_codex_protein.py  # 患者级留一法训练 + 扰动评估
└── gen_perturb_fig.py      # 结果图 + JSON
```

### 交互结果

[singler_viewer](https://kainblue100.github.io/CellField/singler_viewer/) → 点 **Perturb ▸** 查看 10 患者前后三视窗（CODEX 细胞类型 + 结果图）。

---

## 模型架构（论文 Figure 1）

CellField 的核心差异（vs GHIST）：

| GHIST 盲区 | CellField 对策 |
|---|---|
| 邻域只靠细胞类型直方图（丢 cell-cell 互作） | **细胞图消息传递**（Hist2Cell 思想）|
| 逐细胞 MSE 点回归（无共表达结构） | **细胞类型条件残差预测** + 流匹配生成头 |
| 从零训 UNet（浪费预训练表示力） | **冻结基础模型特征**（UNI / ViT）|
| panel 锁死 + 阴性对照污染 | **阴性对照排除**（239/541）+ 全转录组补全 |

## 吸收的软件/方法总结

### ① 架构设计的六大来源

| 来源 | 借鉴机制 | 相对 GHIST 增益 |
|---|---|---|
| **Hist2Cell** | 细胞图 + 图 transformer | cell-cell 共定位建模 |
| **Phoenix / STFlow** | 条件流匹配生成式建模 | 表达联合分布 + 不确定性 |
| **GHIST** | 多任务归纳偏置 | 保留已验证的 SVG 提升 |
| **Path2Space / HEST** | 冻结病理基础模型嵌入 | 比从零 UNet 更强 |
| **sCellST** | 单细胞粒度 + 形态特征 | 单细胞精度 |
| **MLLM-HWSI** | 层级多尺度 + 跨尺度一致性 | 区域/组织级上下文 |

### ② 扩展功能的八大对标方法

| 方法 | 论文 | 对标功能 | CellField 状态 |
|---|---|---|---|
| **Path2Space** | Cell 2026 | H&E→空间转录组 + SpatioTypes | 参考（已实现表达预测）|
| **Hist2Prot** | Nature Cancer 2026 | H&E→空间蛋白组学 | ⏳ 需 CODEX 数据 |
| **stPainter** | Nat Commun 2026 | 增强稀疏 ST / 全转录组 | ✅ 302→17,764 基因 |
| **OmiCLIP/Loki** | Nat Methods 2025 | 视觉-组学基础模型（跨组织）| ⏳ 跨组织待实现 |
| **VISTA** | bioRxiv 2026 | H&E→ST 比较 + 空间亚型 + 生存 | ✅ 空间亚型（8 域）|
| **LUNA** | Nat Methods 2026 | 空间重建（scRNA→坐标）| 参考 |
| **PRISM** | Cancer Research 2026 | 治疗反应预测 | ⏳ 需生存/临床数据 |
| **HisToSpatialCNV** | Nat Biomed Eng 2026 | H&E→CNV + 亚克隆/系统发育 | ✅ CNV 谱 + 4 亚克隆 |
| **STEP** | Nature Genetics 2026 | 全切片空间多组学 | ⏳ 需蛋白数据 |

### ③ 与 GHIST 对比的 11 个高分辨率工具（基准调研）

Path2Space、Thor、HEiST、PICASSO、PathoSig、Tangram、Pan-tumor ST、PH2ST、LUNA、PRISM、GHIST+（STMoE）——这些是先前调研的、可与 GHIST 对比的 11 个高分辨率 H&E→ST 工具。CellField 在 spot 级（0.364）和单细胞级（0.133）均超过其中 GHIST / VISTA 的发表值。

## 扩展功能

- ✅ **全转录组补全**（stPainter/LUNA）：302 → 17,764 基因（LuCA 参考岭回归）
- ✅ **空间亚型分型**（VISTA/PRISM）：8 个空间域 + 细胞类型组成
- ✅ **CNV/演化推断**（HisToSpatialCNV）：染色体 CNV 谱 + 4 亚克隆
- ✅ **H&E → 空间蛋白组学**（38 蛋白 marker，spora rigamonti NSCLC IMC + 配对 H&E）：mean PCC **0.251**（CD66a 0.61、PanCytokeratin 0.45、Ki67 0.39），并已预测 17 张 MRXS 原位蛋白分布
- ⏳ **分型预后生存**（VISTA/PRISM）：TCGA 生存数据待下载

## 数据来源（服务器 /mnt/storage/bzhang）

| 数据 | 路径 |
|---|---|
| Xenium LUAD（17 样本） | `data/lung_cancer_model/takano_kero/Xenium_Raw/` |
| Visium 肺（45 样本，spot 级） | `data/lung_cancer_model/takano_kero/Visium_seurat/` |
| TCGA LUAD（RNA-seq + H&E slides） | `TCGA/` |
| LuCA 参考（892K 细胞 × 17,764 基因） | `CELLxGENE_LuCA_core_46e0287b.h5ad` |
| HLCA 参考（584K 细胞） | `CELLxGENE_HLCA_core_688185ad.h5ad` |
| CosMx NSCLC（765K 细胞） | `annotile/data/public/cosmx_human_nsclc_clustered.h5ad` |

## 代码结构

```
cellfield/
├── model.py              # 细胞图 + 图编码器 + 流匹配 + 回归头
├── flow.py               # 条件流匹配
├── data.py               # 数据加载 + kNN 图构建
├── train_xenium_v7.py    # 单细胞训练（冻结 UNI + 真实细胞类型 + 阴性对照排除）
├── train_visium_spot.py  # spot 级训练（从零 ViT-small，45 Visium）
├── full_transcriptome.py # 全转录组补全
├── cnv_inference.py      # CNV 推断 + 亚克隆
├── spatial_subtypes.py   # 空间亚型分型
├── scclassify_*.py       # 多参考细胞类型注释（LuCA/HLCA/CosMx）
└── docs/                 # 网页（index/comparison/paper/tutorial）
```

## 引用

- Fu et al. GHIST. Nature Methods, 2025.
- Jiao et al. VISTA. bioRxiv, 2026.
- Shulman et al. Path2Space. Cell, 2026.
- Hist2Prot. Nature Cancer, 2026. · stPainter. Nat Commun, 2026.
- OmiCLIP/Loki. Nat Methods, 2025. · LUNA. Nat Methods, 2026.
- PRISM. Cancer Research, 2026. · HisToSpatialCNV. Nat Biomed Eng, 2026.
- STEP. Nature Genetics, 2026. · Salcher et al. LuCA. Cancer Cell, 2022. · Sikkema et al. HLCA. Nat Med, 2023.


## 连续切片 3D 模型（SpatialZ，匿名）

[查看可交互 3D 模型](https://kainblue100.github.io/CellField/serial_3d_spatialz.html)
