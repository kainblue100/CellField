"""Spot-level from-scratch training on Visium lung data (more data than single-cell)."""
import os, sys, time, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import tifffile
import pandas as pd

DATA = "/mnt/storage/bzhang/CellField/data/visium"
HE_DIR = "/mnt/storage/bzhang/data/lung_cancer_model/takano_kero/Visium_HE"
OUT = "/mnt/storage/bzhang/CellField/weights/visium_scratch"
BATCH = 32
EPOCHS = 15
SEED = 0
CROP_PX = 194  # ~112 um at 0.578 um/px


def pearson_cols(pred, truth):
    p = pred.astype(np.float64) - pred.mean(0, keepdims=True)
    t = truth.astype(np.float64) - truth.mean(0, keepdims=True)
    d = np.sqrt((p * p).sum(0) * (t * t).sum(0))
    return np.nan_to_num((p * t).sum(0) / d, nan=0.0)


def main():
    import timm
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = timm.create_model("vit_small_patch16_224", img_size=224, pretrained=False, num_classes=0, init_values=1e-5)
    d_in = 384

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # collect samples (expr + coords + HE)
    expr_files = sorted(glob.glob(f"{DATA}/*_expr.csv"))
    print("samples:", len(expr_files))

    # use all samples for full pretraining
    all_patches = []
    all_expr = []
    all_genes = None
    for ef in expr_files:
        base = os.path.basename(ef).replace("_expr.csv", "")
        cf = ef.replace("_expr.csv", "_coords.csv")
        # find HE
        he_candidates = glob.glob(f"{HE_DIR}/*{base.split('_LUAD')[-1]}*.tif") + glob.glob(f"{HE_DIR}/*{base}*.tif")
        if not he_candidates:
            continue
        he = tifffile.imread(he_candidates[0])
        if he.ndim == 3 and he.shape[0] == 3:
            he = np.transpose(he, (1, 2, 0))
        H, W = he.shape[:2]
        expr = pd.read_csv(ef, index_col=0)
        coords = pd.read_csv(cf, index_col=0)
        if all_genes is None:
            all_genes = list(expr.index)
        else:
            expr = expr.reindex(all_genes)
        expr = expr.T  # spots x genes
        expr = expr.values.astype(np.float32)
        ir = coords["imagerow"].values.astype(float)
        ic = coords["imagecol"].values.astype(float)
        if len(ir) == 0 or np.isnan(ir).all() or np.isnan(ic).all():
            print("  skip (empty coords)", base)
            continue
        ir = ir.astype(int); ic = ic.astype(int)
        half = CROP_PX // 2
        for i in range(len(expr)):
            y, x = ir[i], ic[i]
            if np.isnan(y) or np.isnan(x):
                continue
            if x < half or x >= W-half or y < half or y >= H-half:
                continue
            p = he[y-half:y+half, x-half:x+half]
            p = np.array(Image.fromarray(p).resize((224, 224), Image.BILINEAR))
            pn = (p.astype(np.float32)/255.0 - mean[None,None,:]) / std[None,None,:]
            all_patches.append(pn.transpose(2,0,1))
            all_expr.append(expr[i])
        print("  loaded", base, len(all_patches), "spots", flush=True)

    patches = np.stack(all_patches).astype(np.float32)
    expr = np.stack(all_expr).astype(np.float32)
    print("total spots:", patches.shape, expr.shape)

    # z-score + split
    mu = expr.mean(0); sd = expr.std(0) + 1e-8
    ez = (expr - mu) / sd
    n = len(expr)
    g = expr.shape[1]
    idx = np.random.RandomState(SEED).permutation(n)
    tr = idx[:int(0.85*n)]; te = idx[int(0.85*n):]

    head = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, g)).cuda()
    model.cuda().train()
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    t0 = time.time()
    for ep in range(EPOCHS):
        model.train(); head.train()
        shuf = tr[np.random.RandomState(ep).permutation(len(tr))]
        nb = 0; tot = 0.0
        for s in range(0, len(shuf), BATCH):
            e = min(s+BATCH, len(shuf))
            ids = shuf[s:e]
            xb = torch.from_numpy(patches[ids]).cuda()
            y = torch.from_numpy(ez[ids]).cuda()
            loss = F.mse_loss(head(model(xb)), y)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
            nb += (e-s); tot += loss.item()*(e-s)
        sched.step()
        print(f"  ep {ep}: mse {tot/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval(); head.eval()
    preds = np.zeros((len(te), g), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(te), BATCH):
            e = min(s+BATCH, len(te))
            preds[s:e] = head(model(torch.from_numpy(patches[te[s:e]]).cuda())).cpu().numpy()
    pcc = pearson_cols(preds, ez[te])
    print("=== SPOT-LEVEL FROM-SCRATCH RESULTS ===")
    print(f"per-gene pcc mean: {pcc.mean():.4f}  median: {np.median(pcc):.4f}")
    print(f"pcc > 0.1 genes: {(pcc>0.1).sum()}/{len(pcc)}")
    top = np.argsort(pcc)[::-1][:15]
    print("top genes:", [(all_genes[i], round(float(pcc[i]),3)) for i in top])

    os.makedirs(OUT, exist_ok=True)
    torch.save(model.state_dict(), f"{OUT}/vit_spot.pth")
    torch.save(head.state_dict(), f"{OUT}/head_spot.pth")
    with open(f"{OUT}/genes.txt", "w") as fh:
        fh.write("\n".join(all_genes))
    np.save(f"{OUT}/mu.npy", mu); np.save(f"{OUT}/sd.npy", sd)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
