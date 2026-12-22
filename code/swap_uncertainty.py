"""
swap_uncertainty.py
===================
Second-round review (Reviewer 1): the background-swap sign test treated
subject-seed pairs as independent, but the same 92 subjects (only 18 HC)
recur in all four seeds, and swap backgrounds (donors) are reused across
recipients. This script re-assesses the same-label -> opposite-label swap
from reliance_allfolds.csv with resampling schemes that respect those
dependencies, and reports direction and magnitude descriptively.

Unit of independence: the subject. Each subject's shift is first averaged
over the four seeds (one value per subject), so no subject counts more
than once.

  (1) Subject-cluster bootstrap: resample subjects with replacement,
      stratified by class (18 HC, 74 PD), keeping each selected subject's
      predictions in every seed. Gives CIs for the mean shift per class and
      for the seed-averaged AUC(opposite) - AUC(same).
  (2) Donor-aware model-block bootstrap: within-cohort swap donors are
      always drawn from the recipient's own held-out fold, so each of the
      20 (seed, fold) models is a block that contains every recipient and
      every donor it used. Resampling whole blocks keeps all donor sharing
      inside a block; the statistic is the mean shift per class over the
      resampled blocks.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

B = 5000
rng = np.random.default_rng(0)
df = pd.read_csv("reliance_allfolds.csv")
df = df[df.cohort == "HandPD"]
seeds = sorted(df.seed.unique())

# per (seed, subject): mean P(PD) on same-label and opposite-label backgrounds
w = (df[df.condition.isin(["swap_same_label", "swap_opposite_label"])]
     .groupby(["seed", "fold", "subject", "label", "condition"]).p_pd.mean()
     .unstack("condition").reset_index())
w["shift"] = w.swap_opposite_label - w.swap_same_label          # opposite - same
w["toward"] = np.where(w.label == 1, w["shift"] < 0, w["shift"] > 0)

# ---------------- descriptive, subject = unit ----------------
subj = w.groupby(["subject", "label"]).agg(shift=("shift", "mean")).reset_index()
subj["toward"] = np.where(subj.label == 1, subj["shift"] < 0, subj["shift"] > 0)
print("Descriptive (seed-averaged, one value per subject)")
for lab, name in ((0, "HC"), (1, "PD")):
    s = subj[subj.label == lab]
    print(f"  {name}: n={len(s)}  toward background label {s.toward.sum()}/{len(s)}  "
          f"mean shift {s['shift'].mean():+.3f}  median {s['shift'].median():+.3f}")

# ---------------- (1) subject-cluster bootstrap ----------------
P = {}  # per seed: subject -> (y, p_same, p_opp)
for s in seeds:
    g = w[w.seed == s].set_index("subject")
    P[s] = g
subjects = {lab: subj[subj.label == lab].subject.values for lab in (0, 1)}
shift_by_subj = subj.set_index("subject")["shift"]


def auc_delta(sub_list):
    ds = []
    for s in seeds:
        g = P[s].loc[sub_list]
        ds.append(roc_auc_score(g.label, g.swap_opposite_label) -
                  roc_auc_score(g.label, g.swap_same_label))
    return np.mean(ds)


obs_d = auc_delta(list(subj.subject))
draws = {"HC": [], "PD": [], "dAUC": []}
for _ in range(B):
    hc = rng.choice(subjects[0], len(subjects[0]), replace=True)
    pd_ = rng.choice(subjects[1], len(subjects[1]), replace=True)
    draws["HC"].append(shift_by_subj.loc[hc].mean())
    draws["PD"].append(shift_by_subj.loc[pd_].mean())
    draws["dAUC"].append(auc_delta(list(hc) + list(pd_)))


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


print("\n(1) Subject-cluster bootstrap (stratified by class, subjects kept across seeds)")
for k in ("HC", "PD"):
    lo, hi = ci(draws[k])
    print(f"  mean shift {k}: {shift_by_subj[subj.set_index('subject').label == (k == 'PD')].mean():+.3f}"
          f"  95% CI {lo:+.3f} to {hi:+.3f}")
lo, hi = ci(draws["dAUC"])
print(f"  AUC(opposite) - AUC(same), seed-averaged: {obs_d:+.3f}  95% CI {lo:+.3f} to {hi:+.3f}")

# ---------------- (2) donor-aware model-block bootstrap ----------------
blocks = [g for _, g in w.groupby(["seed", "fold"])]
nb = len(blocks)
per_block = [(g[g.label == 0]["shift"].values, g[g.label == 1]["shift"].values) for g in blocks]
bd = {"HC": [], "PD": []}
for _ in range(B):
    pick = rng.integers(0, nb, nb)
    bd["HC"].append(np.concatenate([per_block[i][0] for i in pick]).mean())
    bd["PD"].append(np.concatenate([per_block[i][1] for i in pick]).mean())
print(f"\n(2) Donor-aware model-block bootstrap ({nb} blocks = (seed, fold) models)")
for k, lab in (("HC", 0), ("PD", 1)):
    lo, hi = ci(bd[k])
    print(f"  mean shift {k}: {w[w.label == lab]['shift'].mean():+.3f}  95% CI {lo:+.3f} to {hi:+.3f}")

# per-model direction (each model judged on its own held-out fold)
toward_models = {k: sum((g[g.label == lab]["shift"].mean() > 0) == (lab == 0) for g in blocks)
                 for k, lab in (("HC", 0), ("PD", 1))}
print(f"  models whose mean shift points toward the background label: "
      f"HC {toward_models['HC']}/{nb}, PD {toward_models['PD']}/{nb}")
