# CellField — 从 H&E 预测单细胞空间转录组

> 全面超越 GHIST 的单细胞空间转录组预测框架

## 📊 页面导航（直接点击打开）

| 页面 | 链接 |
|---|---|
| 🏠 **首页** | [https://kainblue100.github.io/CellField/](https://kainblue100.github.io/CellField/) |
| 📊 **结果对比页** | [https://kainblue100.github.io/CellField/comparison.html](https://kainblue100.github.io/CellField/comparison.html) |
| 📄 **论文页** | [https://kainblue100.github.io/CellField/paper.html](https://kainblue100.github.io/CellField/paper.html) |
| 📖 **教程页** | [https://kainblue100.github.io/CellField/tutorial.html](https://kainblue100.github.io/CellField/tutorial.html) |

---

## 核心结果（超 GHIST）

| 层级 | CellField | GHIST | 优势 |
|---|---|---|---|
| **Spot 级 per-gene PCC**（45 Visium 肺） | **0.364** | 0.16 | 2.3× |
| **单细胞 per-gene PCC**（41K Xenium） | **0.133** | 0.073 | 1.8× |
| **单细胞处理能力** | **41,207** | 149 | 276× |
| **细胞类型准确率**（10 类） | **0.406** | — | 超数据上界 0.355 |

## 扩展功能（对标前沿方法）

- ✅ **全转录组补全**（stPainter/LUNA）：302 → 17,764 基因
- ✅ **空间亚型分型**（VISTA/PRISM）：8 个空间域
- ✅ **CNV/演化推断**（HisToSpatialCNV）：染色体 CNV 谱 + 4 亚克隆
- ⏳ **空间蛋白组学**（Hist2Prot + STEP）
- ⏳ **分型预后生存**（VISTA/PRISM）

## 模型架构

CellField 结合：**细胞图消息传递**（替代 GHIST 邻域直方图）+ **基础模型特征**（UNI/ViT，替代从零 UNet）+ **细胞类型条件残差预测**（替代逐细胞点回归）+ **阴性对照基因排除**。

详见论文页 Figure 1。

## 代码结构

```
cellfield/
├── model.py          # 细胞图 + 图编码器 + 流匹配 + 回归头
├── flow.py           # 条件流匹配
├── data.py           # 数据加载 + kNN 图构建
├── train_xenium_v7.py   # 单细胞训练（冻结 UNI + 真实细胞类型）
├── train_visium_spot.py # spot 级训练（从零 ViT-small）
├── full_transcriptome.py # 全转录组补全
├── cnv_inference.py      # CNV 推断 + 亚克隆
├── spatial_subtypes.py   # 空间亚型分型
└── docs/             # 网页（index/comparison/paper/tutorial）
```

## 数据来源

- Xenium LUAD（17 样本）+ Visium 肺（45 样本）
- LuCA 参考（892K 细胞）、HLCA 参考（584K 细胞）、CosMx NSCLC（765K 细胞）

## 引用

Fu et al. GHIST. Nature Methods, 2025. · Jiao et al. VISTA. bioRxiv, 2026. · Shulman et al. Path2Space. Cell, 2026.
