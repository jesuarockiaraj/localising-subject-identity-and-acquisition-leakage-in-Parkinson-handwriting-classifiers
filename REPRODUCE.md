# Full reproduction commands, table by table

All commands assume you are in the repository's `code/` directory, the
datasets downloaded and laid out per the main `README.md`, and the derived
`Datasets_2a/`, `Datasets_2a_intensity/`, `Datasets_marker/` and
`Datasets_marker_2a/` mirrors already generated (commands in the README's
"Datasets" section). Every `--seeds` value below is the one used for the
numbers in the manuscript.

Numbering follows the manuscript: main-text Tables 1-6 and Figures 1-8;
Supplementary Tables S1-S8, Supplementary Figure S1, Supplementary Notes
N1-N2 and Supplementary Algorithms S1-S4.

**Early stopping in the training harness.** `pd_loso_pipeline_cross_dataset.py`
now always stops early on an inner validation split carved from each fold's
training subjects (`carve_inner_validation`). The within-cohort numbers that
the manuscript labels "test-fold early stopping" (Table 1's P1/P2 cells, the
test-fold rows of Table 5 and Supplementary Table S5, and Supplementary
Table S4) were produced by the earlier version of the harness, which used the
held-out test fold for early stopping; their prediction files are included in
`results/`, and every downstream statistic can be regenerated from them.
Re-running the commands below with the current harness gives the
inner-validation numbers instead. Cross-cohort runs always selected the
checkpoint on the training cohort and are unaffected.

**Operational note.** The harness writes to `results/` and overwrites the
previous run. Move or rename `results/` after each run (the folder names
under `results/` in this repository record which run is which):
```bash
mv results results_my_run_name
```

---

## Table 1 - Baseline replication (and Figure 3)

HandPD spiral, P1 vs. P2, EfficientNet-B0, seeds 999, 1001-1003:
```bash
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets/HandPD \
    --task spiral --models efficientnet_b0 --seeds 999 1001 1002 1003
```
Test-fold-early-stopping predictions: `results/results_verify_combined_4seed/`.
Inner-validation predictions: `results/results_innerval_raw_seed*/`.

Cross-cohort, EfficientNet-B0:
```bash
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets/HandPD \
    --task spiral --test-root Datasets/kaggle --test-task spiral --test-name kaggle \
    --models efficientnet_b0 --seeds 999 1001 1002 1003
python pd_loso_pipeline_cross_dataset.py --dataset kaggle --root Datasets/kaggle \
    --task spiral --test-root Datasets/HandPD --test-task spiral --test-name handpd \
    --models efficientnet_b0 --seeds 999 1001 1002 1003
```

VGG-16 / ResNet-50 cross-cohort cells (five seeds, context only; produced by
a separate run whose exact configuration was not logged, see Limitations):
```bash
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets/HandPD \
    --task spiral --test-root Datasets/kaggle --test-task spiral --test-name kaggle \
    --models vgg16 resnet50 --seeds 1 2 3 4 5
python pd_loso_pipeline_cross_dataset.py --dataset kaggle --root Datasets/kaggle \
    --task spiral --test-root Datasets/HandPD --test-task spiral --test-name handpd \
    --models vgg16 resnet50 --seeds 1 2 3 4 5
```

Figure 3: `python make_baseline_fig.py` (values recorded at the top of the
script).

---

## Table 2 - Identity/cohort probe, raw images

```bash
python leak_decomposition_probe.py \
    --handpd-glob "Datasets/HandPD/**/*.jpg" \
    --kaggle-glob "Datasets/kaggle/drawings/**/*.png" \
    --modes full background background_inpaint trace binary_mask background_patches
```
Prints subject re-ID@1 (with chance) and cohort balanced accuracy per view.
`background_inpaint` uses `background_inpaint.py`; `background_patches` uses
`background_patches.py` (ink-free paper tiles, shuffled). The patches view
together with its disease probe is also run by `python rerun_background_patches.py`.

## Table 3 - Rendering-invariance ladder, raw images (and Figure 5)

```bash
python rendering_invariance_probe.py \
    --handpd-glob "Datasets/HandPD/**/*.jpg" \
    --kaggle-glob "Datasets/kaggle/drawings/**/*.png" \
    --out rendering_invariance_results.json
```

## Table 4 - Identity/cohort probe, suppressed images

```bash
python leak_decomposition_probe.py \
    --handpd-glob "Datasets_2a/HandPD/**/*.jpg" \
    --kaggle-glob "Datasets_2a/kaggle/drawings/**/*.png"
```

## Table 5 - Causal comparison (and Figure 6)

Suppressed-image runs (the raw runs are those of Table 1):
```bash
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets_2a/HandPD \
    --task spiral --models efficientnet_b0 --seeds 999 1001 1002 1003
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets_2a/HandPD \
    --task spiral --test-root Datasets_2a/kaggle --test-task spiral --test-name kaggle \
    --models efficientnet_b0 --seeds 999 1001 1002 1003
python pd_loso_pipeline_cross_dataset.py --dataset kaggle --root Datasets_2a/kaggle \
    --task spiral --test-root Datasets_2a/HandPD --test-task spiral --test-name handpd \
    --models efficientnet_b0 --seeds 999 1001 1002 1003
```
Primary paired subject-cluster bootstrap (Table 5, Figure 6, Table S9 first two
columns), one call per row; each call prints the seeds-resampled (primary) and
seeds-fixed variants. Use the same `--baseline`/`--treat` files as the
hierarchical commands below, for example:
```bash
python paired_subject_bootstrap.py --protocol P2_subject \
    --baseline innerval_raw_allseeds_predictions.csv \
    --treat    innerval_supp_allseeds_predictions.csv
```
Output for all six comparisons is in `paired_subject_bootstrap.log`.

Hierarchical (seed-then-subject) bootstrap of the first revision
(sensitivity check, Table S9), one call per row:
```bash
# within HandPD, inner validation (primary row); concatenate the per-seed files first
python hierarchical_bootstrap.py --protocol P2_subject --model efficientnet_b0 \
    --baseline innerval_raw_allseeds_predictions.csv \
    --treat    innerval_supp_allseeds_predictions.csv
# within HandPD, test-fold early stopping
python hierarchical_bootstrap.py --protocol P2_subject --model efficientnet_b0 \
    --baseline results/results_verify_combined_4seed/predictions_handpd_spiral.csv \
    --treat    results/results_2a_verify_seeds_999_1001_1002_1003/predictions_handpd_spiral.csv
# cross-cohort
python hierarchical_bootstrap.py --model efficientnet_b0 \
    --baseline results/results_verify_cross_h2k_4seed/predictions_cross_handpd_spiral_to_kaggle_spiral.csv \
    --treat    results/results_2a_verify_cross_h2k_4seed/predictions_cross_handpd_spiral_to_kaggle_spiral.csv
python hierarchical_bootstrap.py --model efficientnet_b0 \
    --baseline results/results_verify_cross_k2h_4seed/predictions_cross_kaggle_spiral_to_handpd_spiral.csv \
    --treat    results/results_2a_verify_cross_k2h_4seed/predictions_cross_kaggle_spiral_to_handpd_spiral.csv
```
The flat-bootstrap sensitivity check is `compare_2a_vs_baseline.py` with the
same arguments. Figure 6: `python make_forest_plot.py` (values recorded at
the top of the script).

Intensity-preserving suppression variant (Results, causal section):
```bash
python mech2_suppression.py --in-root Datasets/HandPD --out-root Datasets_2a_intensity/HandPD \
    --target-height 512 --intensity-preserve
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets_2a_intensity/HandPD \
    --task spiral --models efficientnet_b0 --seeds 999 1001 1002 1003
```

## Table 6 - Within-cohort disease decodability by view

```bash
python background_disease_probe.py      # raw and suppressed, full/background/inpainted/trace
python rerun_binary_mask.py             # binary stroke mask column
python rerun_background_patches.py      # ink-free background patches column
```

---

## Positive control (Figure 4)

```bash
python inject_marker.py --in-root Datasets/HandPD --out-root Datasets_marker/HandPD --task spiral
python mech2_suppression.py --in-root Datasets_marker/HandPD --out-root Datasets_marker_2a/HandPD --target-height 512
python marker_probe.py --root Datasets_marker/HandPD --label raw-marked          # step (a)
python marker_probe.py --root Datasets_marker_2a/HandPD --label suppressed-marked # step (b)
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets_marker/HandPD \
    --task spiral --models efficientnet_b0 --seeds 1 2 3 4 5                     # step (c), raw
python pd_loso_pipeline_cross_dataset.py --dataset handpd --root Datasets_marker_2a/HandPD \
    --task spiral --models efficientnet_b0 --seeds 1 2 3 4 5                     # step (c), suppressed
python check_marker_survival.py   # fraction of the marker kept as ink after suppression
python make_positive_control_fig.py
```

## Deep CORAL pilot (Figure 8)

```bash
python coral_baseline.py --train-root Datasets/HandPD --train-task spiral \
    --test-root Datasets/kaggle --test-task spiral --direction handpd_to_kaggle \
    --model efficientnet_b0 --seeds 999 1001 1002 1003 --out coral_results_h2k.json
python make_intervention_comparison_fig.py
```

## Figures 1, 2 and 7

- Figure 1 (pipeline overview) was drawn in PowerPoint; `make_pipeline_thumbs.py`
  crops the real-data thumbnails used inside it.
- Figure 2 (all six views): `python make_masking_panel.py`
- Figure 7 (calibration): `python make_calibration_table.py` (writes
  `calibration_table.csv`, Supplementary Table S5), then
  `python make_calibration_fig.py`.

---

## Supplementary Material

| Item | Command(s) |
|---|---|
| Table S1, stratified re-identification and label-shuffle control | `python leak_decomposition_probe.py --handpd-glob "Datasets/HandPD/**/*.jpg" --kaggle-glob "Datasets/kaggle/drawings/**/*.png" --modes full --save-features` then `python stratified_reid.py` |
| Table S2, rendering ladder on suppressed images | `python rendering_invariance_probe.py --handpd-glob "Datasets_2a/HandPD/**/*.jpg" --kaggle-glob "Datasets_2a/kaggle/drawings/**/*.png" --out rendering_invariance_results_suppressed.json` |
| Table S3, HandPD pen-only ladders | `python handpd_clean_split.py`; `python rendering_invariance_penonly.py`; `python rendering_invariance_penonly_suppressed.py` |
| Table S4, meander and wave | `pd_loso_pipeline_cross_dataset.py --task meander` (HandPD) / `--task wave` (Kaggle), raw and `Datasets_2a`, `--seeds 1 2 3 4 5`, then `compare_2a_vs_baseline.py --protocol P2_subject`. These numbers come from the earlier harness version (three folds, test-fold early stopping); prediction files are in `results/`. |
| Table S5, calibration | `python make_calibration_table.py` |
| Tables S6-S7, masking and background-swap evaluation (20 classifiers) | `python reliance_eval_allfolds.py` (5 folds x seeds 999, 1001-1003; writes `reliance_allfolds.csv`), then `python summarize_reliance.py` and `python swap_uncertainty.py` (subject-cluster and donor-aware intervals). The single-checkpoint column: `python train_demo_checkpoint.py ...` (below), `python systematic_masking_eval.py`, `python background_swap_eval.py` |
| Table S8, spiral-only reanalysis | the Table 2, 4, S2 and S3 commands with `--handpd-glob "Datasets/HandPD/Spiral*/*.jpg"` and `--kaggle-glob "Datasets/kaggle/drawings/spiral/**/*.png"` (and the `Datasets_2a` equivalents) |
| Figure S1, worked example | `python train_demo_checkpoint.py --root Datasets/HandPD --task spiral --model efficientnet_b0 --seed 1234 --out demo_ckpt/efficientnet_b0_handpd_spiral_full.pt` then `python make_worked_example.py` |
| Note N1, resolution and aspect-ratio control | `python aspect_ratio_control.py` |
| Section 2.7, inner-split check (no fallback used) | `python check_inner_split.py` (writes the per-fold branch and subject overlap; see `check_inner_split.log`) |
| Note N2, guide/pen colour assignment | `python verify_guide_color.py` |
