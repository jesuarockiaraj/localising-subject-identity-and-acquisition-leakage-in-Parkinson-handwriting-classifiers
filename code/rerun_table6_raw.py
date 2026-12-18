"""One-off rerun of Table 6 (within-cohort disease decodability), raw
images only, with the inpainted background mode added, for the Reviewer
1/2 background-silhouette-leak revision. Suppressed-image rows are
untouched by this fix (their background channel is a uniform white
canvas by construction, which is the reviewers' separate, already-
correct point) and are not rerun here since Datasets_2a/ is not present
in this checkout.
"""
import json

from background_disease_probe import run_cohort, handpd_label, kaggle_label

results = {}
results["handpd_raw"] = run_cohort(
    "Datasets/HandPD", "Datasets/HandPD/Spiral*/*.jpg", handpd_label,
    "HandPD", "raw")
results["kaggle_raw"] = run_cohort(
    "Datasets/kaggle", "Datasets/kaggle/drawings/spiral/**/*.png", kaggle_label,
    "Kaggle", "raw")

with open("table6_rerun_raw_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n[done] wrote table6_rerun_raw_results.json")
