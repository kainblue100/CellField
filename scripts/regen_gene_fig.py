"""Regenerate gene expression figure with latest results (v7 single-cell + spot-level)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)

# single-cell v7 (302 real genes)
expr = np.load(f"{DATA}/expr.npy").astype(np.float32)
pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)
genes = open(f"{DATA}/genes.txt").read().splitlines()
real = np.array([not (g.startswith("BLANK") or g.startswith("NegControl")) for g in genes])
expr_r = expr[:, real]
pred_r = pred
genes_r = [genes[i] for i in np.where(real)[0]]

ez = (expr_r - expr_r.mean(0)) / (expr_r.std(0) + 1e-8)
pz = (pred_r - pred_r.mean(0)) / (pred_r.std(0) + 1e-8)
n = len(expr_r)
rng = np.random.RandomState(0)
te = rng.permutation(n)[int(0.85*n):]
pcc = pearson_cols(pz[te], ez[te])
sc_mean = pcc.mean()
top = np.argsort(pcc)[::-1][:15]

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))

# panel 1: per-gene PCC histogram
axes[0].hist(pcc, bins=60, color="#4f8cff", alpha=0.8)
axes[0].axvline(sc_mean, color="red", linestyle="--", label=f"mean {sc_mean:.3f}")
axes[0].set_xlabel("per-gene Pearson r")
axes[0].set_ylabel("n genes")
axes[0].set_title(f"Single-cell Xenium (302 real genes)\nmean PCC {sc_mean:.3f}")
axes[0].legend()

# panel 2: top genes bar
tgenes = [genes_r[i] for i in top]
tvals = [pcc[i] for i in top]
axes[1].barh(range(len(tgenes))[::-1], tvals, color="#34d399")
axes[1].set_yticks(range(len(tgenes))[::-1])
axes[1].set_yticklabels(tgenes, fontsize=8)
axes[1].set_xlabel("Pearson r")
axes[1].set_title("Top predicted genes (single-cell)")

# panel 3: spot-level vs single-cell vs GHIST
bars = ["GHIST\nspot", "CellField\nsingle-cell", "CellField\nspot"]
vals = [0.16, 0.133, 0.364]
cols = ["#f87171", "#4f8cff", "#34d399"]
axes[2].bar(bars, vals, color=cols)
axes[2].set_ylabel("mean per-gene PCC")
axes[2].set_title("CellField vs GHIST")
for i, v in enumerate(vals):
    axes[2].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(f"{DOCS}/fig_gene.png", dpi=150, bbox_inches="tight")
plt.close()
print("saved fig_gene.png, sc_mean", sc_mean)
