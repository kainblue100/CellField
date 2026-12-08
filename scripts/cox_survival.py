"""CC-03: Corrected Cox with proper PH diagnosis (proportional_hazard_test) + Bonferroni on unrounded p."""
import numpy as np, pandas as pd, os
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

SURV = "/mnt/storage/bzhang/TCGA/clinical/TCGA-LUAD_overall_survival_cBioPortal_PanCancerAtlas.csv"
MANIFEST = "/mnt/storage/bzhang/TCGA/rnaseq_manifest.csv"
RNASEQ = "/mnt/storage/bzhang/TCGA/rnaseq"
OUT = "/mnt/storage/bzhang/CellField/data/comparison"

TOP_GENES = ["MUC5B", "SCGB1A1", "HOPX", "NAPSA", "SOX4", "ERBB2"]


def main():
    surv = pd.read_csv(SURV).drop_duplicates(subset="patient_id")
    surv = surv[surv["os_months"].notna() & surv["os_event"].notna()]
    man = pd.read_csv(MANIFEST).drop_duplicates(subset="case", keep="first")
    case2file = dict(zip(man["case"], man["file_name"]))
    common = set(surv["patient_id"].astype(str)) & set(man["case"].astype(str))
    surv = surv[surv["patient_id"].astype(str).isin(common)]
    print("intersection:", len(surv))

    expr_mat = {}
    for p in surv["patient_id"].astype(str):
        f = case2file.get(p)
        if not f or not os.path.exists(f"{RNASEQ}/{f}"):
            continue
        try:
            df = pd.read_csv(f"{RNASEQ}/{f}", sep="\t", comment="#", usecols=["gene_name", "tpm_unstranded"])
        except Exception:
            continue
        expr_mat[p] = dict(zip(df["gene_name"], df["tpm_unstranded"]))

    n_total = len(expr_mat)
    n_events = int(surv[surv["patient_id"].astype(str).isin(expr_mat)]["os_event"].sum())
    print(f"n={n_total}, events={n_events}, censored={n_total - n_events}")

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
        except Exception as e:
            rows.append({"gene": g, "n": len(d), "note": f"cox error: {str(e)[:60]}"})
            continue
        s = cph.summary.loc["gene"]
        hr = float(np.exp(s["coef"]))
        ci_low = float(np.exp(s["coef lower 95%"]))
        ci_high = float(np.exp(s["coef upper 95%"]))
        p = float(s["p"])

        # PH test: proportional_hazard_test (proper, returns p-value)
        try:
            ph = proportional_hazard_test(cph, d, time_transform="rank")
            ph_stat = float(ph.test_statistic)
            ph_p = float(ph.p_value)
            ph_status = "violated" if ph_p < 0.05 else "ok"
        except Exception as e:
            ph_stat = None
            ph_p = None
            ph_status = f"ph_test_error: {str(e)[:40]}"

        rows.append({"gene": g, "n": len(d), "events": int(d["E"].sum()),
                     "HR": hr, "CI_low": ci_low, "CI_high": ci_high,
                     "p": p, "PH_stat": ph_stat, "PH_p": ph_p, "PH": ph_status})

    res = pd.DataFrame(rows)
    # Bonferroni on UNROUNDED p, capped at 1.0
    n_tests = len(res)
    res["p_bonferroni"] = np.minimum(1.0, res["p"] * n_tests)
    res["bonferroni_sig"] = (res["p"] * n_tests) < 0.05  # judge on unrounded, uncapped
    # round for display (keep raw in CSV)
    disp = res.copy()
    for c in ["HR", "CI_low", "CI_high", "p", "p_bonferroni", "PH_stat", "PH_p"]:
        if c in disp:
            disp[c] = disp[c].round(4)
    disp.to_csv(f"{OUT}/cox_univariate_results_cc03.csv", index=False)
    res.to_csv(f"{OUT}/cox_univariate_results_cc03_raw.csv", index=False)

    print("\n=== Univariate Cox (continuous log1p TPM, TCGA bulk RNA-seq) ===")
    print(disp.to_string(index=False))
    print("\nBonferroni threshold:", round(0.05 / n_tests, 4), f"(n_tests={n_tests})")
    print("PH test: proportional_hazard_test, time_transform='rank'")
    print("Data = TCGA bulk RNA-seq (measured TPM), NOT H&E prediction. No external validation, no clinical conclusion.")


if __name__ == "__main__":
    main()
