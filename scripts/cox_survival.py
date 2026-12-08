"""CC-02: Corrected TCGA-LUAD survival analysis.

Clarifies: MUC5B etc. use TCGA BULK RNA-seq (measured TPM), NOT H&E prediction.
Method: unique patient_id merge, continuous log1p(TPM) univariate Cox, HR/CI/PH check, Bonferroni.
"""
import numpy as np, pandas as pd, os
from lifelines import CoxPHFitter

SURV = "/mnt/storage/bzhang/TCGA/clinical/TCGA-LUAD_overall_survival_cBioPortal_PanCancerAtlas.csv"
MANIFEST = "/mnt/storage/bzhang/TCGA/rnaseq_manifest.csv"
RNASEQ = "/mnt/storage/bzhang/TCGA/rnaseq"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"

TOP_GENES = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA", "SOX4", "ERBB2"]


def main():
    surv = pd.read_csv(SURV)
    # dedup + complete OS
    surv = surv.drop_duplicates(subset="patient_id")
    surv = surv[surv["os_months"].notna() & surv["os_event"].notna()]
    print("survival: complete OS, unique patients =", len(surv))

    man = pd.read_csv(MANIFEST).drop_duplicates(subset="case", keep="first")
    print("rna-seq manifest: unique cases =", len(man))
    case2file = dict(zip(man["case"], man["file_name"]))

    # intersect
    common = set(surv["patient_id"].astype(str)) & set(man["case"].astype(str))
    surv = surv[surv["patient_id"].astype(str).isin(common)]
    print("intersection (survival ∩ rna-seq) =", len(surv))

    # build gene expression matrix (log1p TPM)
    expr_mat = {}
    missing = set()
    for p in surv["patient_id"].astype(str):
        f = case2file.get(p)
        if not f or not os.path.exists(f"{RNASEQ}/{f}"):
            missing.add(p); continue
        try:
            df = pd.read_csv(f"{RNASEQ}/{f}", sep="\t", comment="#", usecols=["gene_name", "tpm_unstranded"])
        except Exception:
            missing.add(p); continue
        gmap = dict(zip(df["gene_name"], df["tpm_unstranded"]))
        expr_mat[p] = gmap
    print("patients with rna-seq data:", len(expr_mat), "missing:", len(missing))

    n_events = int(surv[surv["patient_id"].astype(str).isin(expr_mat)]["os_event"].sum())
    n_total = len(expr_mat)
    print(f"n = {n_total}, events = {n_events}, censored = {n_total - n_events}")

    # univariate Cox per gene (continuous log1p TPM)
    rows = []
    for g in TOP_GENES:
        data = []
        for p in surv["patient_id"].astype(str):
            if p not in expr_mat:
                continue
            val = expr_mat[p].get(g)
            if val is None or pd.isna(val):
                continue
            row = surv[surv["patient_id"].astype(str) == p].iloc[0]
            data.append({"T": float(row["os_months"]), "E": int(row["os_event"]),
                         "gene": float(np.log1p(val))})
        d = pd.DataFrame(data)
        if len(d) < 20:
            rows.append({"gene": g, "n": len(d), "events": int(d["E"].sum()), "note": "insufficient"})
            continue
        cph = CoxPHFitter()
        try:
            cph.fit(d, duration_col="T", event_col="E")
            s = cph.summary.loc["gene"]
            hr = float(np.exp(s["coef"]))
            ci_low = float(np.exp(s["coef lower 95%"]))
            ci_high = float(np.exp(s["coef upper 95%"]))
            p = float(s["p"])
            # PH check
            ph_p = None
            try:
                cph.check_assumptions(d, p_value_threshold=0.01, show_progress=False)
                ph_p = "ok"
            except Exception as e:
                ph_p = "PH violation"
            rows.append({"gene": g, "n": len(d), "events": int(d["E"].sum()),
                         "HR": round(hr, 3), "CI_low": round(ci_low, 3), "CI_high": round(ci_high, 3),
                         "p": round(p, 4), "PH": ph_p})
        except Exception as e:
            rows.append({"gene": g, "n": len(d), "note": f"cox failed: {str(e)[:50]}"})

    res = pd.DataFrame(rows)
    # Bonferroni (6 genes)
    res["bonferroni_sig"] = (res["p"] < 0.05 / len(TOP_GENES)) if "p" in res else False
    res.to_csv(f"{OUT}/cox_univariate_results.csv", index=False)
    print("\n=== Univariate Cox (continuous log1p TPM, TCGA bulk RNA-seq) ===")
    print(res.to_string(index=False))
    print("\nBonferroni threshold (6 genes):", round(0.05/len(TOP_GENES), 4))
    print("NOTE: these are TCGA bulk RNA-seq (measured), NOT H&E prediction. Not external validation, no clinical conclusion.")


if __name__ == "__main__":
    main()
