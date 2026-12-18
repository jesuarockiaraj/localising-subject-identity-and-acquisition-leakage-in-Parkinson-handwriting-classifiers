"""Reproduces Supplementary Table S5 (calibration): Brier score and expected
calibration error (ECE, 10 equal-width bins) for EfficientNet-B0's
subject-level predicted probabilities under P1, P2 and both cross-cohort
directions, mean +/- SD over four seeds.

All rows use the four-seed (999, 1001-1003), ten-fold EfficientNet-B0 runs
behind main-text Table 1. P1/P2 rows are computed twice: from those
predictions (test fold used for early stopping, as in Table 1) and from the inner-validation
predictions (early stopping on a split carved from each fold's training
subjects; results_innerval_raw_seed*). Cross-cohort rows are unaffected,
since their validation slice is always carved from the training cohort.
"""
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

MODEL = "efficientnet_b0"
N_BINS = 10


def ece(y_true, y_prob, n_bins=N_BINS):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    n = len(y_true)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        total += (mask.sum() / n) * abs(acc - conf)
    return total


def subject_level(df, protocol=None):
    if protocol is not None:
        df = df[df.protocol == protocol]
    df = df[df.model == MODEL]
    return (df.groupby(["seed", "subject"])
              .agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
              .reset_index())


def per_seed_metrics(df):
    briers, eces = [], []
    for seed, g in df.groupby("seed"):
        briers.append(brier_score_loss(g.y_true, g.y_prob))
        eces.append(ece(g.y_true.to_numpy(), g.y_prob.to_numpy()))
    return np.mean(briers), np.std(briers), np.mean(eces), np.std(eces)


def main():
    handpd = pd.read_csv("results_verify_combined_4seed/predictions_handpd_spiral.csv")
    inner = pd.concat([pd.read_csv(f) for f in
                       sorted(glob.glob("results_innerval_raw_seed*/predictions_handpd_spiral.csv"))])
    h2k = pd.read_csv("results_verify_cross_h2k_4seed/predictions_cross_handpd_spiral_to_kaggle_spiral.csv")
    k2h = pd.read_csv("results_verify_cross_k2h_4seed/predictions_cross_kaggle_spiral_to_handpd_spiral.csv")

    rows = []
    for label, df, protocol in [
        ("P1 (image-level)", handpd, "P1_image"),
        ("P2 (subject-grouped)", handpd, "P2_subject"),
        ("P1 (image-level), inner validation", inner, "P1_image"),
        ("P2 (subject-grouped), inner validation", inner, "P2_subject"),
    ]:
        sub = subject_level(df, protocol)
        b_mean, b_sd, e_mean, e_sd = per_seed_metrics(sub)
        rows.append((label, b_mean, b_sd, e_mean, e_sd))

    for label, df in [
        ("Cross-cohort HandPD->Kaggle", h2k),
        ("Cross-cohort Kaggle->HandPD", k2h),
    ]:
        sub = subject_level(df, protocol=None)
        b_mean, b_sd, e_mean, e_sd = per_seed_metrics(sub)
        rows.append((label, b_mean, b_sd, e_mean, e_sd))

    out = pd.DataFrame(rows, columns=["regime", "brier_mean", "brier_sd", "ece_mean", "ece_sd"])
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    out.to_csv("calibration_table.csv", index=False)
    print("\n[done] wrote calibration_table.csv")


if __name__ == "__main__":
    main()
