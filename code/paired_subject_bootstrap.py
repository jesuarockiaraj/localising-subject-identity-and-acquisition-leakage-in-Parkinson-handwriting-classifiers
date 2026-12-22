"""
paired_subject_bootstrap.py
===========================
Second-round review (Reviewer 1): hierarchical_bootstrap.py resamples
subjects independently within each resampled seed, so a subject drawn in
one seed need not be drawn in another. Because the same subjects appear in
every seed, that does not preserve their shared sampling variation.

This script implements the scheme the reviewer asked for: draw ONE subject
resample per bootstrap iteration and keep every selected subject's
predictions in every seed (a subject-level cluster bootstrap). For each
draw the paired delta-AUC (treat - baseline) is computed per seed on the
same resampled subjects and then averaged over seeds.

Two variants are reported:
  subject-cluster      seeds held fixed (all seeds averaged in every draw);
                       uncertainty from subject sampling only.
  subject-cluster+seed the same subject draw shared by all seeds, plus an
                       outer resample of seeds with replacement, so
                       seed-to-seed (training) variation is also included.

Inputs and per-subject aggregation are identical to
hierarchical_bootstrap.py / compare_2a_vs_baseline.py, so all three can be
compared directly on the same data.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_2a_vs_baseline import per_subject


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def _aligned(base, treat):
    """Return subjects present in every seed of both arms, and per-seed
    (y, p_base, p_treat) arrays aligned to that common subject order."""
    seeds = sorted(set(base.seed) & set(treat.seed))
    common = None
    for s in seeds:
        sb = set(base[base.seed == s].subject) & set(treat[treat.seed == s].subject)
        common = sb if common is None else common & sb
    subjects = sorted(common)
    arrays = {}
    for s in seeds:
        b = base[base.seed == s].set_index("subject").loc[subjects]
        t = treat[treat.seed == s].set_index("subject").loc[subjects]
        assert (b.y_true.values == t.y_true.values).all()
        arrays[s] = (b.y_true.values, b.y_prob.values, t.y_prob.values)
    return subjects, seeds, arrays


def cluster_bootstrap(base, treat, n_boot=5000, resample_seeds=False, seed=0):
    rng = np.random.default_rng(seed)
    subjects, seeds, arr = _aligned(base, treat)
    n = len(subjects)
    point = np.mean([_auc(y, pt) - _auc(y, pb) for y, pb, pt in arr.values()])
    base_auc = np.mean([_auc(y, pb) for y, pb, _ in arr.values()])
    treat_auc = np.mean([_auc(y, pt) for y, _, pt in arr.values()])
    draws = []
    while len(draws) < n_boot:
        r = rng.integers(0, n, n)                     # one subject draw ...
        chosen = (rng.choice(seeds, len(seeds), replace=True)
                  if resample_seeds else seeds)
        ds = []
        for s in chosen:                              # ... shared by every seed
            y, pb, pt = arr[s]
            if len(np.unique(y[r])) < 2:
                break
            ds.append(_auc(y[r], pt[r]) - _auc(y[r], pb[r]))
        else:
            draws.append(np.mean(ds))
    d = np.array(draws)
    return dict(n_subjects=n, n_seeds=len(seeds), base_auc=base_auc,
                treat_auc=treat_auc, dauc=point,
                ci=(np.percentile(d, 2.5), np.percentile(d, 97.5)),
                p_gt0=(d > 0).mean(), se=d.std(ddof=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--model", default="efficientnet_b0")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    def load(p):
        df = pd.read_csv(p)
        if "model" in df.columns:
            df = df[df.model == a.model]
        return per_subject(df, a.protocol)

    base, treat = load(a.baseline), load(a.treat)
    for name, rs in (("subject-cluster", False), ("subject-cluster+seed", True)):
        r = cluster_bootstrap(base, treat, a.n_boot, resample_seeds=rs)
        print(f"{a.label:32s} {name:21s} n_subj={r['n_subjects']:3d} seeds={r['n_seeds']} "
              f"raw={r['base_auc']:.3f} treat={r['treat_auc']:.3f} "
              f"dAUC={r['dauc']:+.3f} 95%CI {r['ci'][0]:+.3f} to {r['ci'][1]:+.3f} "
              f"P(d>0)={r['p_gt0']:.3f} SE={r['se']:.3f}")


if __name__ == "__main__":
    main()
