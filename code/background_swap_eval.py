"""
background_swap_eval.py
=======================
Background-swapping test of whether a trained classifier's PD prediction
follows the drawn trace or the background it sits on (Reviewer 2, Major
Comment 3). Uses the existing trained checkpoint only -- no retraining.

A composite takes the ink pixels of image A (get_trace_mask, the same
mask used throughout the study) and pastes them onto the inpainted
background of image B (background_inpaint.inpaint_background, resized to
A's shape). Inpainting is used so B's background carries no silhouette of
B's own stroke.

Within-cohort (HandPD, the checkpoint's held-out subjects only, so neither
traces nor backgrounds were seen in training):
  W0 native        full image
  W1 self          A's trace on A's own inpainted background (compositing control)
  W2 same-label    A's trace on a different subject's background, same label
  W3 opposite      A's trace on a different subject's background, opposite label
Cross-cohort (checkpoint never trained on Kaggle):
  X0 Kaggle native, X1 Kaggle self-composite,
  X2 Kaggle trace on a HandPD held-out background,
  X3 HandPD held-out trace on a Kaggle background.

W2/W3/X2/X3 draw K random backgrounds per trace image and average P(PD).
Every condition is scored as subject-level AUC against the TRACE's label.
If the prediction follows the trace, AUC holds up under W3; if it follows
the background, W3 AUC falls toward or below 0.5.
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
KAGGLE_ROOT = "Datasets/kaggle"
K = 5
N_BOOT = 2000


def prep(sample):
    bgr = cv2.imread(sample.path, cv2.IMREAD_COLOR)
    rgb = standardize_resolution(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 512)
    mask = get_trace_mask(rgb)
    return dict(path=sample.path, subject=sample.subject, label=sample.label,
                rgb=rgb, mask=mask, bg=inpaint_background(rgb, mask))


def composite(a, b):
    h, w = a["rgb"].shape[:2]
    out = cv2.resize(b["bg"], (w, h), interpolation=cv2.INTER_AREA).copy()
    out[a["mask"]] = a["rgb"][a["mask"]]
    return out


def boot_auc(y, p, rng):
    aucs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            aucs.append(roc_auc_score(y[i], p[i]))
    return np.percentile(aucs, [2.5, 97.5])


def main():
    meta = json.loads(Path(META).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(meta["model"])
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
    model.to(device).eval()
    tf = make_transforms(meta.get("img_size", 224), train=False)

    def p_pd(rgb):
        with torch.no_grad():
            x = tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
            return torch.softmax(model(x), dim=1)[0, 1].item()

    hs = discover_samples(meta["root"], meta["task"])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=meta["seed"])
    _, val_idx = next(sgkf.split(hs, [s.label for s in hs], [s.subject for s in hs]))
    hand = [prep(hs[i]) for i in val_idx]
    kag = [prep(s) for s in discover_samples(KAGGLE_ROOT, "spiral")]
    print(f"[data] HandPD held-out {len(hand)} imgs / {len({x['subject'] for x in hand})} subj; "
          f"Kaggle {len(kag)} imgs / {len({x['subject'] for x in kag})} subj")

    rng = np.random.default_rng(0)
    rows = []

    def add(cond, a, prob, bg_label=None):
        rows.append(dict(condition=cond, cohort_trace=cohort_of[id(a)], subject=a["subject"],
                         trace_label=a["label"], bg_label=bg_label, p_pd=prob))

    cohort_of = {id(x): "HandPD" for x in hand} | {id(x): "Kaggle" for x in kag}

    def swap(cond, traces, pool, pick):
        for a in traces:
            cands = [b for b in pool if pick(a, b)]
            draws = [cands[j] for j in rng.choice(len(cands), size=min(K, len(cands)), replace=False)]
            probs = [p_pd(composite(a, b)) for b in draws]
            add(cond, a, float(np.mean(probs)),
                bg_label=float(np.mean([b["label"] for b in draws])))

    for a in hand:
        add("W0 native", a, p_pd(a["rgb"]))
        add("W1 self", a, p_pd(composite(a, a)), a["label"])
    swap("W2 same-label", hand, hand, lambda a, b: b["subject"] != a["subject"] and b["label"] == a["label"])
    swap("W3 opposite-label", hand, hand, lambda a, b: b["label"] != a["label"])
    for a in kag:
        add("X0 Kaggle native", a, p_pd(a["rgb"]))
        add("X1 Kaggle self", a, p_pd(composite(a, a)), a["label"])
    swap("X2 Kaggle trace / HandPD bg", kag, hand, lambda a, b: True)
    swap("X3 HandPD trace / Kaggle bg", hand, kag, lambda a, b: True)

    df = pd.DataFrame(rows)
    df.to_csv("background_swap_eval.csv", index=False)

    print(f"\n{'condition':<30}{'n subj':>7}{'AUC (trace label)':>19}{'95% CI':>15}"
          f"{'P(PD) PD-trace':>16}{'P(PD) HC-trace':>16}")
    print("-" * 103)
    brng = np.random.default_rng(1)
    for cond, g in df.groupby("condition", sort=True):
        s = g.groupby("subject").agg(p=("p_pd", "mean"), y=("trace_label", "first"))
        y, p = s["y"].values, s["p"].values
        auc = roc_auc_score(y, p)
        lo, hi = boot_auc(y, p, brng)
        print(f"{cond:<30}{len(s):>7}{auc:>19.3f}{f'{lo:.2f}-{hi:.2f}':>15}"
              f"{p[y == 1].mean():>16.3f}{p[y == 0].mean():>16.3f}")
    print("\n[done] wrote background_swap_eval.csv")


if __name__ == "__main__":
    main()
