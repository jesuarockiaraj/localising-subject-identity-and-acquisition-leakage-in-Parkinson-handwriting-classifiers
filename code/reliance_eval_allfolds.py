"""
reliance_eval_allfolds.py
=========================
Extends the single-checkpoint masking and background-swap evaluations
(systematic_masking_eval.py, background_swap_eval.py) to every fold of a
5-fold subject-grouped split (StratifiedGroupKFold, the same splitter as
the demo checkpoint) for each of the four seeds used throughout the
causal lane (999, 1001-1003): 20 EfficientNet-B0 models on HandPD spiral.

Each model is trained with the harness's own code (build_model,
train_one_fold) and an inner validation split carved from its training
subjects only (carve_inner_validation), then evaluated -- no retraining --
on its held-out fold. Every HandPD subject is therefore held out exactly
once per seed. Five folds, not ten, so each held-out fold contains enough
healthy-control subjects for within-fold same-label background swaps;
backgrounds for within-cohort swaps always come from that fold's held-out
drawings, never from images the model was trained on.

Conditions (P(PD) per held-out drawing):
  masking : full, background_white, background_inpaint, trace, binary_mask
  swaps   : self (own trace on own inpainted background), same_label,
            opposite_label (K random held-out backgrounds from other
            subjects, averaged)
  cross   : HandPD held-out trace on Kaggle backgrounds; every Kaggle
            spiral drawing native, self-composite, and on HandPD held-out
            backgrounds (the model never sees Kaggle in training)
Writes reliance_allfolds.csv (one row per drawing x condition x model).
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from background_inpaint import inpaint_background
from mech2_suppression import get_trace_mask, standardize_resolution
from pd_loso_pipeline_cross_dataset import (Config, DrawingDataset, build_model,
                                            carve_inner_validation, discover_samples,
                                            make_transforms, train_one_fold)

SEEDS = [999, 1001, 1002, 1003]
N_FOLDS = 5
K = 5
MASK_MODES = ["full", "background_white", "background_inpaint", "trace", "binary_mask"]


def prep(sample, cohort):
    bgr = cv2.imread(sample.path, cv2.IMREAD_COLOR)
    rgb = standardize_resolution(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 512)
    mask = get_trace_mask(rgb)
    return dict(path=sample.path, subject=sample.subject, label=sample.label,
                cohort=cohort, rgb=rgb, mask=mask, bg=inpaint_background(rgb, mask))


def view(d, mode):
    if mode == "full":
        return d["rgb"]
    if mode == "background_inpaint":
        return d["bg"]
    out = np.full_like(d["rgb"], 255) if mode == "binary_mask" else d["rgb"].copy()
    if mode == "trace":
        out[~d["mask"]] = 255
    elif mode == "background_white":
        out[d["mask"]] = 255
    elif mode == "binary_mask":
        out[d["mask"]] = 0
    return out


def composite(a, b):
    h, w = a["rgb"].shape[:2]
    out = cv2.resize(b["bg"], (w, h), interpolation=cv2.INTER_AREA).copy()
    out[a["mask"]] = a["rgb"][a["mask"]]
    return out


def main():
    smoke = "--smoke" in sys.argv
    out_csv = "reliance_allfolds_smoke.csv" if smoke else "reliance_allfolds.csv"
    t0 = time.time()
    hs = discover_samples("Datasets/HandPD", "spiral")
    ks = discover_samples("Datasets/kaggle", "spiral")
    hand = [prep(s, "HandPD") for s in hs]
    kag = [prep(s, "Kaggle") for s in ks]
    print(f"[prep] HandPD {len(hand)} / Kaggle {len(kag)} drawings in {time.time()-t0:.0f}s", flush=True)

    labels = np.array([s.label for s in hs])
    groups = np.array([s.subject for s in hs])
    rows = []

    for seed in (SEEDS[:1] if smoke else SEEDS):
        cfg = Config(dataset="handpd", root="Datasets/HandPD", task="spiral",
                     models=("efficientnet_b0",), seed=seed).finalize()
        if smoke:
            cfg.epochs = 1
        tf = make_transforms(cfg.img_size, train=False)
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr_idx, te_idx) in enumerate(sgkf.split(np.zeros(len(hs)), labels, groups)):
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)
            tr, va = carve_inner_validation([hs[i] for i in tr_idx], cfg)
            model = train_one_fold(build_model("efficientnet_b0"),
                                   DrawingDataset(tr, cfg.img_size, train=True),
                                   DrawingDataset(va, cfg.img_size, train=False), cfg)
            model.eval()

            def p_pd(imgs):
                with torch.no_grad():
                    x = torch.stack([tf(Image.fromarray(im)) for im in imgs]).to(cfg.device)
                    return torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()

            rng = np.random.default_rng(seed * 100 + fold)
            held = [hand[i] for i in te_idx]

            def add(cond, d, p, bg_label=None):
                rows.append(dict(seed=seed, fold=fold, condition=cond, cohort=d["cohort"],
                                 subject=d["subject"], label=d["label"],
                                 bg_label=bg_label, p_pd=float(p)))

            def swap(cond, d, pool):
                if not pool:
                    return
                picks = [pool[j] for j in rng.choice(len(pool), size=min(K, len(pool)), replace=False)]
                add(cond, d, p_pd([composite(d, b) for b in picks]).mean(),
                    float(np.mean([b["label"] for b in picks])))

            for d in held:
                for mode, p in zip(MASK_MODES, p_pd([view(d, m) for m in MASK_MODES])):
                    add(mode, d, p)
                add("swap_self", d, p_pd([composite(d, d)])[0], d["label"])
                swap("swap_same_label", d, [b for b in held if b["label"] == d["label"] and b["subject"] != d["subject"]])
                swap("swap_opposite_label", d, [b for b in held if b["label"] != d["label"]])
                swap("handpd_trace_kaggle_bg", d, kag)
            for d in kag:
                p_nat, p_self = p_pd([d["rgb"], composite(d, d)])
                add("kaggle_native", d, p_nat)
                add("kaggle_self", d, p_self, d["label"])
                swap("kaggle_trace_handpd_bg", d, held)

            n_hc = len({d["subject"] for d in held if d["label"] == 0})
            print(f"[seed {seed} fold {fold}] train {len(tr)} / val {len(va)} / held-out "
                  f"{len(held)} drawings ({n_hc} HC subjects)  elapsed {(time.time()-t0)/60:.1f} min",
                  flush=True)
            del model
            torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            if smoke:
                break

    print(f"[done] {out_csv} ({len(rows)} rows) in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
