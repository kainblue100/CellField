"""Prognosis: KM survival of top CellField-predicted genes in TCGA-LUAD (VISTA/PRISM-style)."""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import chi2

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
})

SURV = "/mnt/storage/bzhang/TCGA/clinical/TCGA-LUAD_overall_survival_cBioPortal_PanCancerAtlas.csv"
MANIFEST = "/mnt/storage/bzhang/TCGA/rnaseq_manifest.csv"
RNASEQ = "/mnt/storage/bzhang/TCGA/rnaseq"
DOCS = "/mnt/storage/bzhang/CellField/cellfield/docs"

TOP_GENES = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA", "SOX4", "ERBB2"]


def logrank(time_a, event_a, time_b, event_b):
    # simple two-group log-rank test
    t = np.sort(np.unique(np.concatenate([time_a, time_b])))
    O1 = E1 = 0.0
    for ti in t:
        n1 = (time_a >= ti).sum(); n2 = (time_b >= ti).sum()
        n = n1 + n2
        if n == 0:
            continue
        d1 = ((time_a == ti) & (event_a == 1)).sum()
        d2 = ((time_b == ti) & (event_b == 1)).sum()
        d = d1 + d2
        if d == 0:
            continue
        O1 += d1
        E1 += d * n1 / n
    V = 0.0
    for ti in t:
        n1 = (time_a >= ti).sum(); n2 = (time_b >= ti).sum()
        n = n1 + n2
        d = ((time_a == ti) & (event_a == 1)).sum() + ((time_b == ti) & (event_b == 1)).sum()
        if n >= 2 and d > 0:
            V += d * (n - d) * n1 * n2 / (n * n * (n - 1))
    if V == 0:
        return 1.0
    z = (O1 - E1) ** 2 / V
    return chi2.sf(z, 1)


def km_curve(t, e):
    order = np.argsort(t)
    t = t[order]; e = e[order]
    uniq = np.unique(t)
    surv = np.ones(len(uniq))
    at_risk = len(t)
    for i, ti in enumerate(uniq):
        n_event = ((t == ti) & (e == 1)).sum()
        surv[i] = surv[i-1] * (1 - n_event / at_risk) if i > 0 else (1 - n_event / at_risk)
        at_risk -= ((t == ti)).sum()
    return uniq, surv


def main():
    surv = pd.read_csv(SURV)
    man = pd.read_csv(MANIFEST)
    # map case -> file
    case2file = dict(zip(man["case"], man["file_name"]))
    pats = surv["patient_id"].astype(str).tolist()

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    results = []
    for gi, g in enumerate(TOP_GENES):
        ax = axes[gi // 3, gi % 3]
        expr = []
        times = []; events = []
        for p in pats:
            f = case2file.get(p)
            if not f or not os.path.exists(f"{RNASEQ}/{f}"):
                continue
            try:
                df = pd.read_csv(f"{RNASEQ}/{f}", sep="\t", comment="#", usecols=["gene_name", "tpm_unstranded"])
            except Exception:
                continue
            row = df[df["gene_name"] == g]
            if len(row) == 0:
                continue
            expr.append(float(row["tpm_unstranded"].iloc[0]))
            times.append(float(surv[surv["patient_id"].astype(str) == p]["os_months"].iloc[0]))
            events.append(int(surv[surv["patient_id"].astype(str) == p]["os_event"].iloc[0]))
        if len(expr) < 20:
            continue
        expr = np.array(expr); times = np.array(times); events = np.array(events)
        med = np.median(expr)
        hi = expr >= med; lo = ~hi
        p = logrank(times[hi], events[hi], times[lo], events[lo])
        t_hi, s_hi = km_curve(times[hi], events[hi])
        t_lo, s_lo = km_curve(times[lo], events[lo])
        ax.step(t_hi, s_hi, where="post", color="#D1495B", label=f"High (n={hi.sum()})")
        ax.step(t_lo, s_lo, where="post", color="#4C8DB8", label=f"Low (n={lo.sum()})")
        ax.set_xlabel("Months"); ax.set_ylabel("Overall survival")
        ax.set_title(f"{g}  log-rank p={p:.3f}")
        ax.legend(frameon=False)
        results.append((g, p, hi.sum(), lo.sum()))
    for gi in range(len(TOP_GENES), 6):
        axes[gi // 3, gi % 3].axis("off")
    plt.tight_layout()
    plt.savefig(f"{DOCS}/fig_km_survival.png", dpi=300)
    plt.savefig(f"{DOCS}/fig_km_survival.pdf")
    plt.close()
    print("saved fig_km_survival.png")
    for r in results:
        print("gene", r[0], "log-rank p", round(r[1], 4), "high", r[2], "low", r[3])


if __name__ == "__main__":
    main()
