"""Reviewer 1 positive-control check: does the injected corner marker
(inject_marker.py) get picked up by the Sauvola threshold (the same ink
mask used throughout mech2_suppression / the probe) and so survive as
"ink" in the suppressed-image render, rather than being suppressed to a
blank background? If it does, that would explain part of the positive
control's unexplained residual (suppressed-marked honest AUC 0.972 vs
marker-free baseline 0.944).

This regenerates the marker mirror from the raw HandPD spiral images
(inject_marker.py's own routine) and measures, for each image, what
fraction of the injected patch region (same 48x48 corner, margin 8) the
first-pass Sauvola mask (mech2_suppression.get_trace_mask) classifies as
ink, split by the injected label (PD = darker patch, HC = lighter patch).
"""
import glob
from pathlib import Path

import cv2
import numpy as np

from mech2_suppression import get_trace_mask, standardize_resolution
from inject_marker import inject

IN_ROOT = Path("Datasets/HandPD")
TASK = "spiral"
PATCH_SIZE = 48
MARGIN = 8


def main():
    rng = np.random.default_rng(0)
    imgs = [p for p in IN_ROOT.rglob("*.jpg")
            if TASK in p.parent.name.lower()
            and "__MACOSX" not in p.parts
            and not p.name.startswith("._")]
    print(f"[data] {len(imgs)} {TASK} images")

    rows = []
    for p in imgs:
        parent = p.parent.name.lower()
        label = 1 if "patient" in parent else 0
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = standardize_resolution(rgb, 512)
        ink_before = get_trace_mask(rgb)
        marked = inject(rgb, ink_before, label, rng, patch_size=PATCH_SIZE, margin=MARGIN)

        # Recompute the ink mask on the MARKED image (this is what
        # mech2_suppression.process() does when building the suppressed
        # mirror -- it reruns flatten_background + Sauvola from scratch).
        ink_after = get_trace_mask(marked)
        y0, x0 = MARGIN, MARGIN
        y1, x1 = y0 + PATCH_SIZE, x0 + PATCH_SIZE
        patch_ink_frac = float(ink_after[y0:y1, x0:x1].mean())
        rows.append((label, patch_ink_frac))

    rows = np.array(rows)
    for lab, name in [(1, "PD (darker patch)"), (0, "HC (lighter patch)")]:
        sel = rows[rows[:, 0] == lab][:, 1]
        print(f"{name}: n={len(sel)}  mean ink-fraction in patch region "
              f"={sel.mean():.3f}  (fraction of images with >10% patch "
              f"classified as ink: {(sel > 0.10).mean():.3f})")

    overall = rows[:, 1]
    print(f"\nOverall: mean ink-fraction in patch region = {overall.mean():.3f} "
          f"(n={len(overall)})")
    print("Baseline comparison: a 48x48 patch covers "
          f"{PATCH_SIZE*PATCH_SIZE / (512*512*0.8):.4f} of a typical image area "
          "(rough; actual width varies); a mean ink-fraction well above the "
          "image's overall ink-pixel fraction inside the patch region specifically "
          "would indicate the marker is being picked up as ink.")


if __name__ == "__main__":
    main()
