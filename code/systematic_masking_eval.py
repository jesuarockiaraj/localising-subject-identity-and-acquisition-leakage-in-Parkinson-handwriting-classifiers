"""
systematic_masking_eval.py
===========================
Reviewer 2's Major Comment 3 (Frontiers manuscript 2084322): a single
worked-example image (one subject, Figure/Supplementary Fig showing
P(PD) under full/background/trace) cannot establish whether a trained
classifier systematically relies on background information -- it is one
anecdote. The reviewer asks for "a systematic evaluation across subjects
using the same trained classifier under different masking conditions."

This script does exactly that: it loads the ONE real, fully trained
classifier checkpoint this study has saved (demo_ckpt/, trained by
train_demo_checkpoint.py under the honest subject-grouped P2 protocol,
StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1234), fold 0
of 5), reconstructs the exact same held-out validation split used to
train it, and runs inference -- with NO retraining, same frozen weights
throughout -- on every held-out image under four masking modes:

  full              unmodified image
  background_white  ink pixels set to white (the original, reviewer-
                    flagged construction)
  background_inpaint ink pixels reconstructed via Telea inpainting
                    (this revision's fix for the R1.1/R2.1 critique)
  trace             background pixels set to white, ink pixels kept

For each held-out subject (averaging over that subject's images when a
subject has more than one), we report:
  - subject-level AUC and balanced accuracy under each mode, using the
    SAME trained weights throughout (directly tests reliance, not just
    information availability)
  - the agreement rate between each mode's binary prediction and the
    full-image prediction (fraction of subjects where the prediction
    does NOT flip)
  - Pearson correlation between each mode's P(PD) and the full-image
    P(PD), across subjects

Outputs systematic_masking_eval.csv (per-subject, per-mode P(PD)) and
prints the summary table.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from background_inpaint import inpaint_background
from mech2_suppression import get_trace_mask, standardize_resolution
from pd_loso_pipeline_cross_dataset import build_model, discover_samples, make_transforms

CKPT = "demo_ckpt/efficientnet_b0_handpd_spiral_full.pt"
META = "demo_ckpt/efficientnet_b0_handpd_spiral_full.json"
MODES = ["full", "background_white", "background_inpaint", "trace"]


def make_view(rgb, ink_mask, mode):
    if mode == "full":
        return rgb
    if mode == "trace":
        out = rgb.copy()
        out[~ink_mask] = 255
        return out
    if mode == "background_white":
        out = rgb.copy()
        out[ink_mask] = 255
        return out
    if mode == "background_inpaint":
        return inpaint_background(rgb, ink_mask)
    raise ValueError(mode)


def main():
    meta = json.loads(Path(META).read_text())
    root, task, seed = meta["root"], meta["task"], meta["seed"]
    img_size = meta.get("img_size", 224)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(meta["model"])
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    model.to(device).eval()
    tf = make_transforms(img_size, train=False)

    # reconstruct the EXACT held-out split train_demo_checkpoint.py used --
    # same sample discovery, same splitter, same seed, same fold index.
    samples = discover_samples(root, task)
    labels = [s.label for s in samples]
    groups = [s.subject for s in samples]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, val_idx = next(sgkf.split(samples, labels, groups))
    val_samples = [samples[i] for i in val_idx]
    print(f"[split] {len(val_samples)} held-out images, "
          f"{len(set(s.subject for s in val_samples))} subjects "
          f"(never seen in training of {CKPT})")

    rows = []
    with torch.no_grad():
        for s in val_samples:
            bgr = cv2.imread(s.path, cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"[skip] unreadable: {s.path}")
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = standardize_resolution(rgb, 512)
            ink_mask = get_trace_mask(rgb)
            row = {"path": s.path, "subject": s.subject, "label": s.label}
            for mode in MODES:
                view = make_view(rgb, ink_mask, mode)
                x = tf(Image.fromarray(view)).unsqueeze(0).to(device)
                row[mode] = torch.softmax(model(x), dim=1)[0, 1].item()
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv("systematic_masking_eval.csv", index=False)
    print(f"[done] wrote systematic_masking_eval.csv ({len(df)} images)")

    # subject-level aggregation: mean P(PD) per subject per mode
    subj = df.groupby("subject").agg({**{m: "mean" for m in MODES}, "label": "first"})
    y = subj["label"].values
    print(f"\n{len(subj)} held-out subjects "
          f"({int((y == 1).sum())} PD, {int((y == 0).sum())} HC)\n")

    print(f"{'mode':<22}{'subject AUC':>14}{'bal_acc':>10}"
          f"{'agree w/ full':>16}{'corr w/ full':>14}")
    print("-" * 76)
    full_p = subj["full"].values
    full_pred = (full_p >= 0.5).astype(int)
    for mode in MODES:
        p = subj[mode].values
        pred = (p >= 0.5).astype(int)
        auc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
        tpr = pred[y == 1].mean() if (y == 1).any() else float("nan")
        tnr = (1 - pred[y == 0]).mean() if (y == 0).any() else float("nan")
        bal_acc = 0.5 * (tpr + tnr)
        agree = (pred == full_pred).mean()
        corr = np.corrcoef(p, full_p)[0, 1] if mode != "full" else 1.0
        print(f"{mode:<22}{auc:>14.3f}{bal_acc:>10.3f}{agree:>16.3f}{corr:>14.3f}")

    print("\nInterpretation: AUC measures whether THIS mode alone, under the\n"
          "SAME trained weights, still lets the classifier discriminate PD from\n"
          "HC. 'agree w/ full' and 'corr w/ full' measure the classifier's own\n"
          "behavioural reliance -- how much its per-subject decision changes\n"
          "when background information is altered, as opposed to whether the\n"
          "information is merely decodable (Table 'probe-raw'/'probe-supp',\n"
          "the diagnostic-lane frozen-feature probes).")


if __name__ == "__main__":
    main()
