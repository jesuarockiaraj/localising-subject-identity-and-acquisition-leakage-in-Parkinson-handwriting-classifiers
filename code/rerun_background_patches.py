"""Background regions with no handwriting (Reviewer 2, Major Comment 1):
identity/cohort probe (pooled and spiral-only) and within-cohort disease
probe on the background_patches view (ink-free paper tiles, scrambled; see
background_patches.py). "full" is re-run alongside as a reproducibility check.
"""
import json

from leak_decomposition_probe import collect, run
from background_disease_probe import run_cohort, handpd_label, kaggle_label

print("##### identity/cohort probe, pooled (main-text Table 2 setting)")
run(collect("Datasets/HandPD/**/*.jpg", "Datasets/kaggle/drawings/**/*.png"),
    modes=("full", "background_patches"))
print("##### identity/cohort probe, spiral only (Supplementary Table S8 setting)")
run(collect("Datasets/HandPD/Spiral*/*.jpg", "Datasets/kaggle/drawings/spiral/**/*.png"),
    modes=("full", "background_patches"))
MODES = ["full", "background_patches"]
res = {
    "handpd_raw": run_cohort("Datasets/HandPD", "Datasets/HandPD/Spiral*/*.jpg",
                             handpd_label, "HandPD", "raw", modes=MODES),
    "kaggle_raw": run_cohort("Datasets/kaggle", "Datasets/kaggle/drawings/spiral/**/*.png",
                             kaggle_label, "Kaggle", "raw", modes=MODES),
}
json.dump(res, open("background_patches_disease_results.json", "w"), indent=2)
print("\n[done] wrote background_patches_disease_results.json")
