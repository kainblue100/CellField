import pandas as pd, os

SURV = "/mnt/storage/bzhang/TCGA/clinical/TCGA-LUAD_overall_survival_cBioPortal_PanCancerAtlas.csv"
RNASEQ_MAN = "/mnt/storage/bzhang/TCGA/rnaseq_manifest.csv"
SLIDES_MAN = "/mnt/storage/bzhang/TCGA/tcga_luad_sample_manifest.csv"

surv = pd.read_csv(SURV)
print("=== survival ===")
print("rows:", len(surv), "cols:", list(surv.columns))
print("unique patient_id:", surv["patient_id"].nunique())
print("dup patient_id:", surv["patient_id"].duplicated().sum())
# complete OS = os_months + os_event not null
complete = surv[surv["os_months"].notna() & surv["os_event"].notna()]
print("complete OS:", len(complete), "unique:", complete["patient_id"].nunique())

rna = pd.read_csv(RNASEQ_MAN)
print("\n=== RNA-seq manifest ===")
print("rows:", len(rna), "unique case:", rna["case"].nunique())

slides = pd.read_csv(SLIDES_MAN)
print("\n=== slides manifest ===")
print("rows:", len(slides), "unique case:", slides["case"].nunique())

# intersection
surv_ids = set(complete["patient_id"].astype(str))
rna_ids = set(rna["case"].astype(str))
slide_ids = set(slides["case"].astype(str))
inter = surv_ids & rna_ids
print("\n=== intersection ===")
print("survival(complete) ∩ RNA-seq:", len(inter))
print("survival(complete) ∩ slides:", len(surv_ids & slide_ids))
print("RNA-seq ∩ slides:", len(rna_ids & slide_ids))
print("all three:", len(surv_ids & rna_ids & slide_ids))
print("survival not in RNA-seq:", len(surv_ids - rna_ids))
print("RNA-seq not in survival:", len(rna_ids - surv_ids))
