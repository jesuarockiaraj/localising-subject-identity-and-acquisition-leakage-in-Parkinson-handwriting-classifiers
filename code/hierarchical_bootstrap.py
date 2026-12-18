"""
hierarchical_bootstrap.py
=========================
Reviewer 1's statistical critique: compare_2a_vs_baseline.py's bootstrap
pools resampled deltas across seeds by concatenation, mixing subject-
sampling and seed-to-seed variance without separating them. This
implements the nested/hierarchical alternative the reviewer suggested:
resample SEEDS with replacement, then within each resampled seed resample
SUBJECTS with replacement, average across the resampled seeds to get one
bootstrap draw of the overall effect, and repeat.

Uses the exact same input CSVs and per-subject aggregation as
compare_2a_vs_baseline.py, so the two can be compared directly on the
same data.
"""
from __future__ import annotations
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_2a_vs_baseline import per_subject


def _auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan


def hierarchical_paired_delta(base, treat, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    seeds = sorted(set(base.seed) & set(treat.seed))

    # per-seed point estimates and aligned subject arrays, computed once
    per_seed = {}
    base_aucs, treat_aucs = [], []
    for s in seeds:
        b = base[base.seed == s].set_index("subject")
        t = treat[treat.seed == s].set_index("subject")
        common = b.index.intersection(t.index)
        if len(common) < 4:
            continue
        b, t = b.loc[common], t.loc[common]
        yb, pb = b.y_true.values, b.y_prob.values
        yt, pt = t.y_true.values, t.y_prob.values
        per_seed[s] = (yb, pb, yt, pt)
        base_aucs.append(_auc(yb, pb))
        treat_aucs.append(_auc(yt, pt))

    valid_seeds = list(per_seed.keys())
    if not valid_seeds:
        raise SystemExit("No overlapping seeds/subjects with both classes -- check inputs.")

    draws = []
    for _ in range(n_boot):
        # outer resample: seeds with replacement
        chosen_seeds = rng.choice(valid_seeds, size=len(valid_seeds), replace=True)
        seed_deltas = []
        for s in chosen_seeds:
            yb, pb, yt, pt = per_seed[s]
            idx = np.arange(len(yb))
            # inner resample: subjects with replacement, within this seed
            r = rng.choice(idx, size=len(idx), replace=True)
            if len(np.unique(yb[r])) < 2:
                continue
            da = _auc(yt[r], pt[r]) - _auc(yb[r], pb[r])
            if not np.isnan(da):
                seed_deltas.append(da)
        if seed_deltas:
            draws.append(float(np.mean(seed_deltas)))

    if not draws:
        raise SystemExit("No valid bootstrap draws -- check inputs.")
    d = np.array(draws)
    return dict(
        base_auc=float(np.nanmean(base_aucs)),
        treat_auc=float(np.nanmean(treat_aucs)),
        dauc_mean=float(d.mean()),
        ci=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))),
        p_gt0=float((d > 0).mean()),
        n_seeds=len(valid_seeds),
        n_draws=len(draws),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    def _load(path):
        df = pd.read_csv(path)
        if args.model and "model" in df.columns:
            df = df[df.model == args.model]
        elif "model" in df.columns and df["model"].nunique() > 1:
            warnings.warn(f"{path}: multiple architectures pooled; pass --model to restrict.")
        return df

    base = per_subject(_load(args.baseline), args.protocol)
    treat = per_subject(_load(args.treat), args.protocol)
    r = hierarchical_paired_delta(base, treat, args.n_boot)

    tag = f"protocol={args.protocol}" if args.protocol else "cross-dataset"
    print(f"\n=== mechanism-2 (2a) vs baseline | {tag} | HIERARCHICAL bootstrap ===")
    print(f"  seeds: {r['n_seeds']}  valid bootstrap draws: {r['n_draws']}")
    print(f"  baseline  AUC : {r['base_auc']:.3f}")
    print(f"  2a        AUC : {r['treat_auc']:.3f}")
    print(f"  paired dAUC   : {r['dauc_mean']:+.3f}  "
          f"(95% CI {r['ci'][0]:+.3f} .. {r['ci'][1]:+.3f})")
    print(f"  P(dAUC > 0)   : {r['p_gt0']:.3f}")


if __name__ == "__main__":
    main()
