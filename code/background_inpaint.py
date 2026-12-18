"""
background_inpaint.py
======================
Fix for the Reviewer 1 / Reviewer 2 background-view critique on the
Frontiers submission (both reviewers, independently):

  The original "background-only" view (leak_decomposition_probe.apply_mask,
  mode="background") sets ink pixels to pure white (255) rather than
  inpainting them with the surrounding paper. On HandPD the paper is
  bluish, so the white ink-shaped cutout against non-white paper still
  encodes the full stroke silhouette/geometry. Any disease or cohort
  signal recovered from "background-only" under the old construction is
  therefore confounded with stroke-shape leakage through the cutout
  boundary, not necessarily genuine acquisition/paper artefacts.

Fix: dilate the ink mask slightly (so the inpainter doesn't just copy
mask-boundary pixels back in) and reconstruct the covered region with
cv2.inpaint (Telea), which fills plausibly from the surrounding texture
instead of leaving the stroke's exact outline visible as a flat colour
step.
"""
from __future__ import annotations

import cv2
import numpy as np


def inpaint_background(rgb: np.ndarray, ink_mask: np.ndarray, dilate_px: int = 5,
                        radius: int = 7) -> np.ndarray:
    """Return a background-only view with ink pixels reconstructed from the
    surrounding paper texture, instead of flattened to white.

    rgb: HxWx3 uint8 image (original colours).
    ink_mask: HxW bool, True where ink/trace was detected (mech2_suppression.get_trace_mask).
    dilate_px: how far to grow the mask before inpainting, so no sliver of
        the original stroke boundary survives at the mask edge.
    radius: cv2.inpaint neighbourhood radius.
    """
    k = max(1, dilate_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    mask_dilated = cv2.dilate(ink_mask.astype(np.uint8), kernel, iterations=1)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(bgr, mask_dilated * 255, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    import argparse
    from mech2_suppression import get_trace_mask

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="path to a sample drawing (jpg/png)")
    ap.add_argument("--out", default="background_inpaint_demo.png",
                    help="output side-by-side comparison PNG")
    ap.add_argument("--dilate-px", type=int, default=5)
    args = ap.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"could not read {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = get_trace_mask(rgb)

    old_bg = rgb.copy()
    old_bg[mask] = 255  # the original, criticised white-out construction

    new_bg = inpaint_background(rgb, mask, dilate_px=args.dilate_px)

    panel = np.concatenate([rgb, old_bg, new_bg], axis=1)
    cv2.imwrite(args.out, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    print(f"wrote {args.out} (left: original, middle: old white-out background, "
          f"right: new inpainted background)")
