"""Slice-1 qualitative row: three local regions, each as H&E / prediction / overlay."""
import json
import os
import sys

import cv2
import numpy as np
import openslide
from PIL import Image, ImageDraw, ImageFont

SID = 1
WSI = f"/mnt/storage/bzhang/serial-mrxs-study/section-{SID}/陈月泉-{SID}.mrxs"
ROOT = "/tmp/cf_push/docs/singler_viewer/data"
OUT = "/tmp/cf_push/docs/fig_qual_regions_slice1_row.png"
VIEW_DS = 8.0
WIN = 160
PANEL = 520
GAP = 12
LEVEL0 = int(WIN * VIEW_DS)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

COL = {
    "Malignant cell": "#dc2626", "Normal epithelial": "#a855f7", "T cell": "#22c55e",
    "Macrophage/Monocyte": "#f97316", "B cell": "#3b82f6", "NK cell": "#06b6d4",
    "Endothelial cell": "#ef4444", "Plasma cell": "#ec4899", "cDC": "#84cc16",
    "Stromal": "#eab308", "Mast cell": "#f59e0b", "Neutrophils": "#64748b",
    "pDC": "#14b8a6", "unannotated": "#9ca3af",
}


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def load_cells():
    cells = json.load(open(f"{ROOT}/cells_{SID}.json"))
    meta = json.load(open(f"{ROOT}/meta_{SID}.json"))
    x = np.array(cells["x"], np.float32)
    y = np.array(cells["y"], np.float32)
    code = np.array(cells["code"], np.int32)
    labels = meta["cluster_labels"]
    buf = open(f"{ROOT}/cells_{SID}_poly.bin", "rb").read()
    polys = [None] * len(x)
    p = 0
    for i in range(len(x)):
        n = buf[p]; p += 1
        if n:
            polys[i] = np.frombuffer(buf, np.int8, 2 * n, p).astype(np.float32).reshape(-1, 2) / 4.0
        p += 2 * n
    return x, y, code, labels, polys, meta


def tissue_fraction(slide, X, Y):
    ds = 4
    n = max(16, int(WIN * VIEW_DS / ds))
    rgba = slide.read_region((int(X * VIEW_DS), int(Y * VIEW_DS)), 2, (n, n))
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    a = np.asarray(bg.convert("L"), np.float32)
    return float((a < 225).mean())


def pick_regions(slide, x, y, code, labels, polys):
    step = WIN
    grids = {}
    for i in range(len(x)):
        if polys[i] is None:
            continue
        gx, gy = int(x[i] // step), int(y[i] // step)
        grids.setdefault((gx, gy), []).append(i)

    immune = {"T cell", "B cell", "NK cell", "Macrophage/Monocyte", "Plasma cell",
              "Neutrophils", "Mast cell", "cDC", "pDC"}
    epi = {"Malignant cell", "Normal epithelial"}
    stroma = {"Stromal", "Endothelial cell"}
    W, H = 9852, 23711
    cands = []
    for (gx, gy), idx in grids.items():
        if len(idx) < 50:
            continue
        X, Y = gx * step, gy * step
        if X < 0 or Y < 0 or X + WIN > W or Y + WIN > H:
            continue
        tf = tissue_fraction(slide, X, Y)
        if tf < 0.55:
            continue
        def frac(names):
            return sum(1 for i in idx if labels[code[i]] in names) / len(idx)
        cands.append({"n": len(idx), "epi": frac(epi), "imm": frac(immune),
                      "str": frac(stroma), "X": X, "Y": Y, "tf": tf})
    cands.sort(key=lambda c: -c["n"])
    print(f"{len(cands)} candidate windows with tissue")

    picks = []
    def far(c):
        return all((c["X"] - p["X"]) ** 2 + (c["Y"] - p["Y"]) ** 2 > 700 ** 2 for p in picks)
    def add(key, test):
        best = None
        for c in cands:
            if not far(c) or not test(c):
                continue
            if best is None or key(c) > key(best):
                best = c
        if best:
            picks.append(best)

    add(lambda c: c["epi"], lambda c: c["epi"] > 0.30)
    add(lambda c: c["imm"], lambda c: c["imm"] > 0.25)
    add(lambda c: c["str"], lambda c: c["str"] > 0.18)
    while len(picks) < 3:
        add(lambda c: c["n"], lambda c: True)
        cands = [c for c in cands if far(c)]
        if not cands:
            break
    return picks[:3]


def render_region(slide, X, Y, idx, x, y, code, labels, polys):
    rgba = slide.read_region((int(X * VIEW_DS), int(Y * VIEW_DS)), 0, (LEVEL0, LEVEL0))
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    rgb = np.asarray(bg.convert("RGB"))[:, :, ::-1].copy()
    he = cv2.resize(rgb, (PANEL, PANEL), interpolation=cv2.INTER_AREA)

    fill = np.full((PANEL, PANEL, 3), 248, np.uint8)
    painted = np.zeros((PANEL, PANEL), np.uint8)
    scale = PANEL / WIN

    for i in idx:
        col = np.array(hex_rgb(COL.get(labels[code[i]], "#9ca3af"))[::-1], np.uint8)
        if polys[i] is None:
            px = int((x[i] - X) * scale); py = int((y[i] - Y) * scale)
            cv2.circle(fill, (px, py), 2, col.tolist(), -1, cv2.LINE_AA)
            continue
        pts = np.round(np.c_[(x[i] - X + polys[i][:, 0]) * scale,
                             (y[i] - Y + polys[i][:, 1]) * scale]).astype(np.int32)
        cv2.fillPoly(fill, [pts], col.tolist(), cv2.LINE_AA)
        cv2.polylines(fill, [pts], True, (col * 0.55).astype(np.uint8).tolist(), 1, cv2.LINE_AA)
        cv2.fillPoly(painted, [pts], 1, cv2.LINE_AA)

    m = (painted > 0)[..., None]
    ov = np.where(m, (he * 0.58 + fill * 0.42).astype(np.uint8), he)
    # overlay outline: redraw contours thin on top
    for i in idx:
        if polys[i] is None:
            continue
        col = np.array(hex_rgb(COL.get(labels[code[i]], "#9ca3af"))[::-1], np.uint8)
        pts = np.round(np.c_[(x[i] - X + polys[i][:, 0]) * scale,
                             (y[i] - Y + polys[i][:, 1]) * scale]).astype(np.int32)
        cv2.polylines(ov, [pts], True, col.tolist(), 1, cv2.LINE_AA)

    bar = int(100 / 0.275 / LEVEL0 * PANEL)
    x0 = PANEL - bar - 20; y0 = PANEL - 26
    cv2.line(he, (x0, y0), (x0 + bar, y0), (25, 25, 25), 4, cv2.LINE_AA)
    cv2.putText(he, "100 um", (x0, y0 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (25, 25, 25), 1, cv2.LINE_AA)
    return he[:, :, ::-1], fill[:, :, ::-1], ov[:, :, ::-1]


def count_nuclei():
    b = open(f"{ROOT}/cells_{SID}_nuc.bin", "rb").read()
    p = 0
    n = 0
    while p < len(b):
        n += 1
        p += 11 + 2 * b[p + 10]
    if p == len(b):
        return n
    p = 0
    n = 0
    while p < len(b):
        n += 1
        p += 7 + 2 * b[p + 6]
    return n


def main():
    x, y, code, labels, polys, meta = load_cells()
    slide = openslide.OpenSlide(WSI)
    picks = pick_regions(slide, x, y, code, labels, polys)

    regions = []
    allidx = []
    for n, p in enumerate(picks, 1):
        X, Y = int(p["X"]), int(p["Y"])
        idx = [i for i in range(len(x)) if X <= x[i] < X + WIN and Y <= y[i] < Y + WIN]
        allidx += idx
        he, pred, ov = render_region(slide, X, Y, idx, x, y, code, labels, polys)
        if p["epi"] >= 0.30:
            sub = "alveolar / epithelial"
        elif p["imm"] >= 0.25:
            sub = "immune infiltrate"
        else:
            sub = "stroma / vessels"
        regions.append({"he": he, "pred": pred, "ov": ov,
                        "title": f"Region {n} - {sub} ({len(idx)} Xenium cells)",
                        "X": X, "Y": Y, "n": len(idx)})
        print(f"region {n}: world ({X},{Y}) cells {len(idx)} epi {p['epi']:.2f} "
              f"immune {p['imm']:.2f} stroma {p['str']:.2f} tissue {p['tf']:.2f}")

    counts = {}
    for i in allidx:
        counts[labels[code[i]]] = counts.get(labels[code[i]], 0) + 1
    legend = sorted(counts.items(), key=lambda kv: -kv[1])
    legend = [kv for kv in legend if kv[0] != "unannotated"] + [kv for kv in legend if kv[0] == "unannotated"]

    nuc_total = count_nuclei()
    n_ann = int(meta.get("n_annotated", len(x)))
    cov = 100.0 * n_ann / max(1, nuc_total)

    f_title = ImageFont.truetype(FONTB, 34)
    f_sub = ImageFont.truetype(FONT, 19)
    f_reg = ImageFont.truetype(FONTB, 22)
    f_lab = ImageFont.truetype(FONT, 20)
    f_leg = ImageFont.truetype(FONT, 17)

    group_w = 3 * PANEL + 2 * GAP
    left = 34
    top = 132
    head_h = 32
    label_h = 34
    meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    legend_text = max(meas.textlength(f"{n}  ({c})", font=f_leg) for n, c in legend) if legend else 100
    legend_w = int(24 + legend_text + 12)
    W = left + 3 * group_w + 2 * 34 + legend_w + 26
    H = top + head_h + PANEL + label_h + 72
    fig = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(fig)
    d.text((left, 20), f"Slice {SID} - Xenium cells with LuCA cell-type annotation",
           font=f_title, fill=(20, 20, 25))
    d.text((left, 60), f"{n_ann:,} annotated Xenium cells; {nuc_total:,} H&E nuclei detected by "
                       f"Cellpose ({cov:.1f}% of nuclei carry a cell type).",
           font=f_sub, fill=(85, 85, 92))
    d.text((left, 84), "Colours are LuCA/SingleR labels from the 302-gene Xenium panel; nuclei "
                       "without a Xenium cell are left uncoloured.",
           font=f_sub, fill=(85, 85, 92))

    for n, r in enumerate(regions):
        gx = left + n * (group_w + 34)
        d.text((gx, top - 4), r["title"], font=f_reg, fill=(18, 18, 24))
        for k, (im, lab) in enumerate(((r["he"], "H&E"), (r["pred"], "Xenium cell types"),
                                       (r["ov"], "Overlay"))):
            px = gx + k * (PANEL + GAP)
            fig.paste(Image.fromarray(im), (px, top + head_h))
            d.rectangle([px - 1, top + head_h - 1, px + PANEL, top + head_h + PANEL], outline=(205, 205, 210))
            tw = d.textlength(lab, font=f_lab)
            d.text((px + (PANEL - tw) / 2, top + head_h + PANEL + 7), lab, font=f_lab, fill=(45, 45, 52))

    lx = left + 3 * group_w + 2 * 34 + 12
    ly = top + head_h
    d.text((lx, ly - 30), "Xenium cell types", font=f_reg, fill=(18, 18, 24))
    for name, c in legend:
        d.rectangle([lx, ly, lx + 15, ly + 15], fill=hex_rgb(COL.get(name, "#9ca3af")))
        d.text((lx + 22, ly - 2), f"{name}  ({c})", font=f_leg, fill=(45, 45, 52))
        ly += 24

    fy = top + head_h + PANEL + label_h + 6
    d.text((left, fy), f"Coverage: {n_ann:,} / {nuc_total:,} nuclei ({cov:.1f}%) have a Xenium cell; "
                       "the remaining nuclei are not annotated (shown in H&E only).",
           font=f_sub, fill=(70, 70, 78))
    d.text((left, fy + 24), "Known limitations (README): malignant vs normal epithelium and immune "
                            "subtypes are weakly separated; treat these labels as exploratory.",
           font=f_sub, fill=(140, 70, 60))

    fig.save(OUT, dpi=(300, 300))
    print("wrote", OUT, fig.size)


if __name__ == "__main__":
    main()
