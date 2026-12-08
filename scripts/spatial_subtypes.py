"""Feature 4 (part 1): spatial subtype clustering from predicted expression (VISTA-style)."""
import numpy as np, pandas as pd, json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA = "/mnt/storage/bzhang/CellField/data/xenium_luad_uni"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"

def main():
    pred = np.load(f"{DATA}/pred_v7.npy").astype(np.float32)  # 302 real genes
    coords = np.load(f"{DATA}/coords.npy").astype(np.float32)
    gt = np.load(f"{DATA}/gt_celltype.npy", allow_pickle=True)

    # z-score expression + coords
    ez = (pred - pred.mean(0)) / (pred.std(0) + 1e-8)
    coords_norm = (coords - coords.mean(0)) / (coords.std(0) + 1e-8)

    # combined feature for spatial clustering (expression + spatial)
    feat = np.concatenate([ez, coords_norm * 0.5], axis=1)

    # spatial domains (like VISTA Cluster 0-7)
    n_domains = 8
    km = KMeans(n_clusters=n_domains, n_init=10, random_state=0).fit(feat)
    domains = km.predict(feat)
    print("spatial domains:")
    print(pd.Series(domains).value_counts())

    # subtype: cluster the domain-composition (per-sample; single sample -> use domain as subtype proxy)
    # identify dominant domain per region
    np.save(f"{OUT}/spatial_domains.npy", domains)

    # cross-tabulate domains vs ground-truth cell types
    ct_names = np.unique(gt)
    ct_map = {t: i for i, t in enumerate(ct_names)}
    gt_int = np.array([ct_map[t] for t in gt])
    ctab = np.zeros((n_domains, len(ct_names)))
    for d in range(n_domains):
        for t in range(len(ct_names)):
            ctab[d, t] = ((domains == d) & (gt_int == t)).sum()
    ctab_norm = ctab / (ctab.sum(1, keepdims=True) + 1e-8)
    print("\ndomain -> cell type composition (normalized):")
    df = pd.DataFrame(ctab_norm, columns=ct_names, index=[f"D{i}" for i in range(n_domains)])
    print(df.round(2))

    summary = {
        "n_domains": n_domains,
        "domain_counts": {f"D{i}": int((domains == i).sum()) for i in range(n_domains)},
        "dominant_cell_type_per_domain": {f"D{i}": ct_names[int(np.argmax(ctab[i]))] for i in range(n_domains)},
    }
    json.dump(summary, open(f"{OUT}/spatial_subtype_summary.json", "w"), indent=2)
    print("\nsaved spatial_subtype_summary.json")


if __name__ == "__main__":
    main()
