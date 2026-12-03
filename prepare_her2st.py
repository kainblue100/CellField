"""Prepare HER2ST data for CellField (spot-as-node, DenseNet121 embeddings).

Produces: X.npy (N,1024), coords.npy (N,2), expr.npy (N,G), patient.npy (N,),
sample.npy (N,), genes.txt (G).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HER2ST = Path("/mnt/storage/bzhang/morphgate/data/her2st/unpacked")
EMBED = Path("/mnt/storage/bzhang/morphgate/results/embed_densenet121")


def read_counts(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0)


def sample_names():
    names = []
    for p in sorted((HER2ST / "count-matrices").glob("*.tsv.gz")):
        stem = p.name.split(".")[0]
        if len(stem) == 2 and stem[0].isalpha() and stem[1].isdigit():
            names.append(stem)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/storage/bzhang/CellField/data/her2st")
    ap.add_argument("--n-genes", type=int, default=785)
    ap.add_argument("--min-spots", type=int, default=1000)
    args = ap.parse_args()

    names = sample_names()
    print("samples:", len(names))

    # common genes across all samples
    gene_sets = [set(read_counts(HER2ST / "count-matrices" / f"{n}.tsv.gz").columns) for n in names]
    common = sorted(set.intersection(*gene_sets))
    print("common genes:", len(common))

    xs, cs, ys, patients, samples = [], [], [], [], []
    for name in names:
        emb = np.load(EMBED / f"{name}.npy").astype(np.float32)
        counts = read_counts(HER2ST / "count-matrices" / f"{name}.tsv.gz")[common]
        counts = counts.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        sel = pd.read_csv(HER2ST / f"{name}_selection.tsv.gz", sep="\t")
        sel = sel[sel["selected"].astype(int) == 1] if "selected" in sel.columns else sel
        sel = sel.copy()
        sel["spot_id"] = [f"{int(round(x))}x{int(round(y))}" for x, y in zip(sel["x"], sel["y"])]
        sel = sel.drop_duplicates("spot_id").set_index("spot_id")
        shared = counts.index.intersection(sel.index)
        counts = counts.loc[shared]
        sel = sel.loc[shared]
        n = len(shared)
        xs.append(emb[:n])
        cs.append(np.stack([sel["pixel_x"].to_numpy(float), sel["pixel_y"].to_numpy(float)], axis=1).astype(np.float32))
        ys.append(counts.to_numpy(np.float32))
        patients.append(np.array([name[0]] * n))
        samples.append(np.array([name] * n))
        print(f"  {name}: {n} spots")

    X = np.vstack(xs)
    coords = np.vstack(cs)
    Y_all = np.vstack(ys)
    patient = np.concatenate(patients)
    sample = np.concatenate(samples)

    # gene panel: expressed in >= min-spots, top n-genes by variance after log1p
    genes = np.array(common)
    nz = (Y_all > 0).sum(axis=0)
    keep = nz >= args.min_spots
    Y = Y_all[:, keep]
    genes = genes[keep]
    Y_log = np.log1p(Y)
    order = np.argsort(Y_log.var(axis=0))[::-1][: args.n_genes]
    Y = Y[:, order]
    genes = genes[order]
    print("genes selected:", len(genes))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "coords.npy", coords)
    np.save(out / "expr.npy", Y)
    np.save(out / "patient.npy", patient)
    np.save(out / "sample.npy", sample)
    (out / "genes.txt").write_text("\n".join(genes))
    print("saved ->", out)
    print("X", X.shape, "coords", coords.shape, "expr", Y.shape)


if __name__ == "__main__":
    main()
