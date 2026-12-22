"""
check_inner_split.py
====================
Second-round review (Reviewers 1 and 2): carve_inner_validation() in
pd_loso_pipeline_cross_dataset.py contains two defensive fallbacks, an
ungrouped stratified split when subject ids are missing and validation on
the training set itself when a class has fewer than two subjects. This
script reproduces the exact outer folds of every experiment that uses the
inner validation split and reports, per fold, which branch was taken and
how many subjects appear in both the inner-training and inner-validation
sets. No training is run.

Run from the folder containing Datasets/:
    python check_inner_split.py
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

import pd_loso_pipeline_cross_dataset as P


def branch(tr):
    groups = [s.subject for s in tr]
    y = np.array([s.label for s in tr])
    if any(g is None for g in groups):
        return "ungrouped-stratified fallback"
    per_class = min(len({g for g, yy in zip(groups, y) if yy == c}) for c in (0, 1))
    return "subject-grouped" if min(6, per_class) >= 2 else "train-as-validation fallback"


def outer_folds(samples, protocol, n_folds, seed):
    y = np.array([s.label for s in samples])
    g = np.array([s.subject for s in samples])
    if protocol == "P1_image":
        k = min(n_folds, int(np.bincount(y).min()))
        return StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    per_class = min(len({a for a, b in zip(g, y) if b == c}) for c in (0, 1))
    k = min(n_folds, len(set(g)), per_class)
    return StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)


def check(name, samples, fold_counts, seeds):
    g = [s.subject for s in samples]
    print(f"{name}: {len(samples)} images, {len(set(g))} subjects, "
          f"missing subject ids = {sum(x is None for x in g)}")
    for nf in fold_counts:
        for seed in seeds:
            cfg = P.Config(dataset="x", root="x", n_folds=nf, seed=seed)
            for protocol in ("P1_image", "P2_subject"):
                branches, overlap = set(), 0
                for tr_idx, _ in outer_folds(samples, protocol, nf, seed):
                    tr = [samples[i] for i in tr_idx]
                    branches.add(branch(tr))
                    inner_tr, inner_va = P.carve_inner_validation(tr, cfg)
                    overlap += len({s.subject for s in inner_tr} & {s.subject for s in inner_va})
                print(f"  k={nf:2d} seed={seed:4d} {protocol:10s} branch={sorted(branches)} "
                      f"subjects in both inner-train and inner-val = {overlap}")


if __name__ == "__main__":
    seeds = [999, 1001, 1002, 1003, 1234]
    check("HandPD spiral", P.discover_samples("Datasets/HandPD", "spiral"), [10, 5], seeds)
    check("HandPD meander", P.discover_samples("Datasets/HandPD", "meander"), [10], [1234])
    check("Kaggle spiral", P.discover_samples("Datasets/kaggle", "spiral"), [10], [1234])
    check("Kaggle wave", P.discover_samples("Datasets/kaggle", "wave"), [10], [1234])
