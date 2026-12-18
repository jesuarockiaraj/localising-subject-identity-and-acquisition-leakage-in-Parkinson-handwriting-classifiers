"""Summarise reliance_allfolds.csv: subject-level AUC per condition (mean +/- SD
over the four seeds; each HandPD subject is held out once per seed), the
same-label -> opposite-label background-swap shift, and the cross-cohort
conditions (Kaggle AUC per trained model, mean +/- SD over the 20 models)."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

df = pd.read_csv("reliance_allfolds.csv")
seeds = sorted(df.seed.unique())
print(f"{df.groupby(['seed','fold']).ngroups} models, seeds {seeds}\n")


def subj(d):
    return d.groupby("subject").agg(p=("p_pd", "mean"), y=("label", "first"))


def per_seed_auc(cond, cohort="HandPD"):
    out = []
    for s in seeds:
        g = subj(df[(df.seed == s) & (df.condition == cond) & (df.cohort == cohort)])
        out.append((roc_auc_score(g.y, g.p), g.p[g.y == 1].mean(), g.p[g.y == 0].mean(), len(g)))
    return np.array(out)


def show(cond, a):
    print(f"{cond:<26}{a[:,0].mean():>8.3f} +/- {a[:,0].std(ddof=1):.3f}"
          f"   [{a[:,0].min():.3f}-{a[:,0].max():.3f}]"
          f"   P(PD) PD {a[:,1].mean():.3f}  HC {a[:,2].mean():.3f}   n={int(a[0,3])}")


print("HandPD held-out, subject-level AUC (mean +/- SD over seeds, [range])")
for c in ["full", "trace", "binary_mask", "background_white", "background_inpaint",
          "swap_self", "swap_same_label", "swap_opposite_label", "handpd_trace_kaggle_bg"]:
    show(c, per_seed_auc(c))

# agreement of masked-view predictions with the full image
print("\nAgreement with full-image predicted class (subject level, mean over seeds)")
for c in ["trace", "binary_mask", "background_white", "background_inpaint"]:
    ag = []
    for s in seeds:
        f = subj(df[(df.seed == s) & (df.condition == "full") & (df.cohort == "HandPD")])
        m = subj(df[(df.seed == s) & (df.condition == c) & (df.cohort == "HandPD")])
        ag.append(((f.p >= .5) == (m.p.reindex(f.index) >= .5)).mean())
    print(f"  {c:<22}{np.mean(ag):.3f}")

# background-swap shift: opposite-label minus same-label background, per subject per seed
print("\nBackground swap: P(PD) shift from same-label to opposite-label background")
tot_toward = tot = 0
for s in seeds:
    same = subj(df[(df.seed == s) & (df.condition == "swap_same_label")])
    opp = subj(df[(df.seed == s) & (df.condition == "swap_opposite_label")])
    j = same.join(opp, lsuffix="_same", rsuffix="_opp").dropna()
    shift = j.p_opp - j.p_same
    toward = np.where(j.y_same == 1, shift < 0, shift > 0)  # toward the background's label
    tot_toward += toward.sum(); tot += len(j)
    print(f"  seed {s}: {toward.sum()}/{len(j)} subjects shift toward background label;"
          f" mean shift PD {shift[j.y_same == 1].mean():+.3f}, HC {shift[j.y_same == 0].mean():+.3f}")
d_auc = per_seed_auc("swap_opposite_label")[:, 0] - per_seed_auc("swap_same_label")[:, 0]
print(f"  AUC opposite - same: {d_auc.mean():+.3f} +/- {d_auc.std(ddof=1):.3f} over seeds")
print(f"  pooled: {tot_toward}/{tot} subject-seeds toward background label "
      f"(sign test p={binomtest(int(tot_toward), int(tot), 0.5).pvalue:.2g}; seeds not independent)")

print("\nKaggle (never in training), AUC per trained model (mean +/- SD over models)")
for c in ["kaggle_native", "kaggle_self", "kaggle_trace_handpd_bg"]:
    aucs, mp = [], []
    for (s, f), g in df[df.condition == c].groupby(["seed", "fold"]):
        gs = subj(g)
        aucs.append(roc_auc_score(gs.y, gs.p)); mp.append(gs.p.mean())
    print(f"  {c:<26}{np.mean(aucs):.3f} +/- {np.std(aucs, ddof=1):.3f}   mean P(PD) {np.mean(mp):.3f}   models={len(aucs)}")
