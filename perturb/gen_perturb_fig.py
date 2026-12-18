import glob, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

OUT = "/mnt/storage/bzhang/CellField/data/cellfield_perturb/codex_uni"
markers = [m for m in open(f"{OUT}/markers.txt").read().split("\n") if m]

X_all, Y_all = [], []
regions, patients, states = [], [], []
for f in sorted(glob.glob(f"{OUT}/X_*.npy")):
    rid = os.path.basename(f)[2:-4]
    x = np.load(f); y = np.load(f"{OUT}/Y_{rid}.npy")
    meta = open(f"{OUT}/meta_{rid}.txt").read().strip().split("\t")
    patient, state = int(meta[1]), meta[2]
    X_all.append(x); Y_all.append(y)
    regions += [rid]*len(x); patients += [patient]*len(x); states += [state]*len(x)

X = np.concatenate(X_all); Y = np.concatenate(Y_all)
regions = np.array(regions); patients = np.array(patients); states = np.array(states)
pat_list = sorted(np.unique(patients).tolist())

results = []
for test_pat in pat_list:
    tr = patients != test_pat; te = patients == test_pat
    sc = StandardScaler().fit(X[tr])
    model = Ridge(alpha=1.0).fit(sc.transform(X[tr]), Y[tr])
    Ypred = model.predict(sc.transform(X[te]))
    pccs = []
    for j in range(Y.shape[1]):
        if Y[te][:,j].std() > 1e-6 and Ypred[:,j].std() > 1e-6:
            pccs.append(pearsonr(Y[te][:,j], Ypred[:,j])[0])
    mean_pcc = np.nanmean(pccs)
    # perturbation
    pre_idx = states[te] == "Pre"; post_idx = states[te] == "Post"
    actual_pre = Y[te][pre_idx].mean(0); actual_post = Y[te][post_idx].mean(0)
    pred_pre = Ypred[pre_idx].mean(0); pred_post = Ypred[post_idx].mean(0)
    actual_d = actual_post - actual_pre
    pred_d = pred_post - pred_pre
    tr_pre = states[tr] == "Pre"; tr_post = states[tr] == "Post"
    avg_d = Y[tr][tr_post].mean(0) - Y[tr][tr_pre].mean(0)
    r = dict(
        patient=test_pat,
        mean_pcc=float(mean_pcc),
        mae_nochange=float(np.mean(np.abs(actual_d))),
        mae_avgchange=float(np.mean(np.abs(actual_d - avg_d))),
        mae_model=float(np.mean(np.abs(actual_d - pred_d))),
        dir_model=float(np.mean(np.sign(pred_d) == np.sign(actual_d))),
    )
    results.append(r)
    print(f"patient {test_pat}: PCC {mean_pcc:.4f}", flush=True)

mean_pcc = np.mean([r["mean_pcc"] for r in results])
res_json = dict(
    task="CellField-Perturb H&E -> CODEX protein (50 markers)",
    n_cells=int(len(X)), n_patients=len(pat_list), n_markers=len(markers),
    patient_level_mean_pcc=float(mean_pcc),
    perturbation=dict(
        mae_nochange=float(np.mean([r["mae_nochange"] for r in results])),
        mae_avgchange=float(np.mean([r["mae_avgchange"] for r in results])),
        mae_model=float(np.mean([r["mae_model"] for r in results])),
        dir_model=float(np.mean([r["dir_model"] for r in results])),
    ),
    per_patient=results,
)
os.makedirs(f"{OUT}/fig", exist_ok=True)
json.dump(res_json, open(f"{OUT}/fig/perturb_results.json", "w"), indent=2)

# Figure 1: per-patient PCC
fig, ax = plt.subplots(figsize=(7, 3.6))
xs = [r["patient"] for r in results]
ys = [r["mean_pcc"] for r in results]
ax.bar([str(x) for x in xs], ys, color="#3b82f6", alpha=0.85)
ax.axhline(mean_pcc, color="red", ls="--", lw=1, label=f"mean {mean_pcc:.3f}")
ax.set_ylabel("Mean PCC (50 proteins)")
ax.set_xlabel("Patient (leave-one-out)")
ax.set_title("CellField-Perturb · H&E → CODEX protein (static)")
ax.legend()
ax.set_ylim(0, 0.35)
plt.tight_layout(); plt.savefig(f"{OUT}/fig/perturb_protein_pcc.png", dpi=150); plt.close()

# Figure 2: perturbation MAE comparison
fig, ax = plt.subplots(figsize=(5.5, 3.6))
labels = ["no-change\nbaseline", "avg-change\nbaseline", "model"]
vals = [res_json["perturbation"]["mae_nochange"],
        res_json["perturbation"]["mae_avgchange"],
        res_json["perturbation"]["mae_model"]]
colors = ["#22c55e", "#eab308", "#ef4444"]
ax.bar(labels, vals, color=colors, alpha=0.85)
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Change MAE (arcsinh)")
ax.set_title("Perturbation prediction · model FAILS vs baselines")
plt.tight_layout(); plt.savefig(f"{OUT}/fig/perturb_change_mae.png", dpi=150); plt.close()
print("saved figures + results json", flush=True)
