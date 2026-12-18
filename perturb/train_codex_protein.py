import glob, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

OUT = "/mnt/storage/bzhang/CellField/data/cellfield_perturb/codex_uni"
BASE = "/mnt/storage/bzhang/CellField/data/cellfield_perturb/hcc_v2"

markers = open(f"{OUT}/markers.txt").read().split("\n")
markers = [m for m in markers if m]

# load all region features
X_all, Y_all = [], []
regions, patients, states = [], [], []
for f in sorted(glob.glob(f"{OUT}/X_*.npy")):
    rid = os.path.basename(f)[2:-4]  # X_<region>.npy -> <region>
    x = np.load(f); y = np.load(f"{OUT}/Y_{rid}.npy")
    meta = open(f"{OUT}/meta_{rid}.txt").read().strip().split("\t")
    patient = int(meta[1]); state = meta[2]
    X_all.append(x); Y_all.append(y)
    regions += [rid] * len(x); patients += [patient] * len(x); states += [state] * len(x)

X = np.concatenate(X_all); Y = np.concatenate(Y_all)
regions = np.array(regions); patients = np.array(patients); states = np.array(states)
print("total cells:", len(X), "markers:", len(markers), flush=True)
print("patients:", sorted(np.unique(patients).tolist()), flush=True)

pat_list = sorted(np.unique(patients).tolist())

def evaluate_patient(test_pat):
    tr = patients != test_pat
    te = patients == test_pat
    sc = StandardScaler().fit(X[tr])
    Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])
    model = Ridge(alpha=1.0).fit(Xtr, Y[tr])
    Ypred = model.predict(Xte)
    # per-marker PCC on test patient
    pccs = []
    for j in range(Y.shape[1]):
        if Y[te][:, j].std() > 1e-6 and Ypred[:, j].std() > 1e-6:
            pccs.append(pearsonr(Y[te][:, j], Ypred[:, j])[0])
    # perturbation: pre -> post change
    pre_idx = states[te] == "Pre"; post_idx = states[te] == "Post"
    res = {}
    if pre_idx.any() and post_idx.any():
        # aggregate to region mean (per marker) for pre and post
        pre_reg = np.unique(regions[te][pre_idx]); post_reg = np.unique(regions[te][post_idx])
        actual_pre = Y[te][pre_idx].mean(0); actual_post = Y[te][post_idx].mean(0)
        pred_pre = Ypred[pre_idx].mean(0); pred_post = Ypred[post_idx].mean(0)
        actual_d = actual_post - actual_pre
        pred_d = pred_post - pred_pre
        # "no change" baseline: predicted change = 0
        mae_nochange = np.mean(np.abs(actual_d))
        # "average change" baseline: use training mean change
        tr_pre = (states[tr] == "Pre"); tr_post = (states[tr] == "Post")
        avg_d = Y[tr][tr_post].mean(0) - Y[tr][tr_pre].mean(0)
        mae_avgchange = np.mean(np.abs(actual_d - avg_d))
        # model change
        mae_model = np.mean(np.abs(actual_d - pred_d))
        # direction concordance (per marker)
        dir_model = np.mean(np.sign(pred_d) == np.sign(actual_d)) if np.any(actual_d != 0) else np.nan
        res = dict(mae_nochange=mae_nochange, mae_avgchange=mae_avgchange,
                   mae_model=mae_model, dir_model=dir_model,
                   n_pre=int(pre_idx.sum()), n_post=int(post_idx.sum()))
    return np.nanmean(pccs), res

results = []
for p in pat_list:
    pcc, res = evaluate_patient(p)
    results.append((p, pcc, res))
    print(f"patient {p}: mean PCC {pcc:.4f} | perturb {res}", flush=True)

pccs = [r[1] for r in results if not np.isnan(r[1])]
print(f"\n=== overall mean PCC (patient-level): {np.mean(pccs):.4f} ===", flush=True)
if any(r[2] for r in results):
    for k in ["mae_nochange", "mae_avgchange", "mae_model", "dir_model"]:
        vals = [r[2][k] for r in results if r[2] and k in r[2]]
        print(f"{k}: {np.mean(vals):.4f}", flush=True)
