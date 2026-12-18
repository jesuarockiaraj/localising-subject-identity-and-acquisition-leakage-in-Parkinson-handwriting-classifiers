"""Binary stroke-mask control (Reviewer 2, Major Comment 1): within-cohort
disease decodability from the ink mask alone (black stroke on white, no
paper, colour or intensity), on the same raw spiral images as the
background-only disease table. "full" is re-run as a reproducibility check.
"""
import json

from background_disease_probe import run_cohort, handpd_label, kaggle_label

MODES = ["full", "binary_mask"]
results = {
    "handpd_raw": run_cohort("Datasets/HandPD", "Datasets/HandPD/Spiral*/*.jpg",
                             handpd_label, "HandPD", "raw", modes=MODES),
    "kaggle_raw": run_cohort("Datasets/kaggle", "Datasets/kaggle/drawings/spiral/**/*.png",
                             kaggle_label, "Kaggle", "raw", modes=MODES),
}
with open("binary_mask_disease_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n[done] wrote binary_mask_disease_results.json")
