import os, glob
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

BASE = "/mnt/storage/bzhang/CellField/data/cellfield_perturb/hcc_v2"
WEIGHTS = "/mnt/storage/bzhang/CellField/weights/uni/pytorch_model.bin"
OUT = "/mnt/storage/bzhang/CellField/data/cellfield_perturb/codex_uni"
PATCH = 224
BATCH = 1
SUBSET = 30000  # max cells per region

pairing = pd.read_csv("/mnt/storage/bzhang/CellField/data/cellfield_perturb/hcc_pairing.csv")
regions = pairing[pairing["he_ok"] & pairing["codex_ok"]].reset_index(drop=True)

# marker list from first region
e0 = pd.read_csv(f"{BASE}/CODEX/CODEX-MIF/raw_data/{regions.region_id[0]}.expression.csv", nrows=2)
MARKERS = [c for c in e0.columns if c not in ("CELL_ID", "DAPI")]

import timm
model = timm.create_model("vit_large_patch16_224", img_size=224, pretrained=False,
                          num_classes=0, init_values=1e-5)
model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"), strict=False)
model.half().eval().cuda()
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

os.makedirs(OUT, exist_ok=True)

for ri, row in regions.iterrows():
    region = row.region_id
    patient = int(row.patient_id)
    state = row.state
    out_f = f"{OUT}/X_{region}.npy"
    if os.path.exists(out_f):
        print(f"skip {region}", flush=True)
        continue

    he = np.asarray(Image.open(f"{BASE}/HE/HE-{region}.jpg").convert("RGB"))
    H, W = he.shape[:2]
    cf = pd.read_csv(f"{BASE}/CODEX/CODEX-MIF/raw_data/{region}.cell_features.csv")
    ex = pd.read_csv(f"{BASE}/CODEX/CODEX-MIF/raw_data/{region}.expression.csv")
    m = cf.merge(ex, on="CELL_ID")
    if len(m) > SUBSET:
        m = m.sample(SUBSET, random_state=0).reset_index(drop=True)

    # transpose: he_x = Centroid_Y, he_y = Centroid_X
    xc = m.Centroid_Y.to_numpy(float)
    yc = m.Centroid_X.to_numpy(float)
    half = PATCH // 2
    valid = (xc >= half) & (xc < W - half) & (yc >= half) & (yc < H - half)
    m = m[valid].reset_index(drop=True)
    xc = m.Centroid_Y.to_numpy(float).astype(int)
    yc = m.Centroid_X.to_numpy(float).astype(int)

    Y = m[MARKERS].to_numpy(np.float32)
    feats = np.zeros((len(m), 1024), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(m), BATCH):
            e = min(s + BATCH, len(m))
            batch = np.zeros((e - s, 3, PATCH, PATCH), dtype=np.float32)
            for j, k in enumerate(range(s, e)):
                xi, yi = xc[k], yc[k]
                p = he[yi - half:yi + half, xi - half:xi + half]
                pn = (p.astype(np.float32) / 255.0 - mean[None, None, :]) / std[None, None, :]
                batch[j] = pn.transpose(2, 0, 1)
            feats[s:e] = model(torch.from_numpy(batch).cuda().half()).cpu().float().numpy()
            if e % 4096 == 0 or e == len(m):
                print(f"  {region} {e}/{len(m)}", flush=True)

    np.save(f"{OUT}/X_{region}.npy", feats)
    np.save(f"{OUT}/Y_{region}.npy", Y)
    np.save(f"{OUT}/coords_{region}.npy", np.stack([xc, yc], 1).astype(np.float32))
    with open(f"{OUT}/meta_{region}.txt", "w") as fh:
        fh.write(f"{region}\t{patient}\t{state}\n")
    print(f"DONE {region} {state} patient {patient}: {len(m)} cells", flush=True)

with open(f"{OUT}/markers.txt", "w") as fh:
    fh.write("\n".join(MARKERS))
print("ALL_EXTRACT_DONE", flush=True)
