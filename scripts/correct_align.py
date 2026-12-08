import numpy as np, tifffile, json

HE = "/mnt/storage/bzhang/data/lung_cancer_model/takano_kero/Xenium_HE/XeniumHE_LUAD_No16.tif"
DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
ALIGN = "/mnt/storage/bzhang/morphgate/results/takano/alignment.json"

he = tifffile.imread(HE)
if he.ndim == 3 and he.shape[0] == 3:
    he = np.transpose(he, (1, 2, 0))
print("XeniumHE shape:", he.shape[:2])

coords = np.load(f"{DATA}/coords.npy").astype(np.float64)
PIXEL = 0.2125
x_micron = coords[:, 0] * PIXEL
y_micron = coords[:, 1] * PIXEL

# find No16 record
align = json.load(open(ALIGN))
rec = [r for r in align if "No16" in r.get("folder", "")][0]
print("record:", rec["folder"], "code", rec["code"], "step", rec["step"])

def orient(x, y, code):
    if code % 2 == 1: x = -x
    turns = code // 2
    if turns == 1: x, y = -y, x
    elif turns == 2: x, y = -x, -y
    elif turns == 3: x, y = y, -x
    return x, y

def place(x, y, src, dst, scale, sx, sy):
    u = (x - src[0]) / max(src[1]-src[0], 1e-6)
    v = (y - src[2]) / max(src[3]-src[2], 1e-6)
    cx = 0.5*(dst[0]+dst[1]); cy = 0.5*(dst[2]+dst[3])
    px = cx + (u-0.5)*(dst[1]-dst[0])*scale + sx*(dst[1]-dst[0])
    py = cy + (v-0.5)*(dst[3]-dst[2])*scale + sy*(dst[3]-dst[2])
    return px, py

ox, oy = orient(x_micron, y_micron, rec["code"])
px, py = place(ox, oy, rec["src"], rec["dst"], rec["scale"], rec["shift_x"], rec["shift_y"])
px = px * rec["step"]; py = py * rec["step"]

print("aligned coords bbox: x", px.min(), px.max(), "y", py.min(), py.max())
print("H&E:", he.shape[1], he.shape[0])

# coverage: fraction within H&E
H, W = he.shape[:2]
inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
print("inside H&E:", inside.sum(), "/", len(px), "=", round(inside.mean(), 3))

coords_aligned = np.stack([px, py], axis=1).astype(np.float32)
np.save(f"{DATA}/coords_aligned.npy", coords_aligned)
print("saved coords_aligned.npy (correct transform)")
