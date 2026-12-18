"""Build the masking-mode illustration figure (main-text Figure 2).

Uses the SAME view construction as background_disease_probe.make_view
(get_trace_mask, standardize_resolution, background_inpaint,
background_patches) so the figure matches the actual pipeline, not a
reimplementation. Shows all six views: full, the white-out background
(which leaves a stroke silhouette), the inpainted background, the
ink-free background patches, trace-only and the binary stroke mask.
"""
import cv2
import matplotlib.pyplot as plt
from mech2_suppression import get_trace_mask, standardize_resolution
from background_disease_probe import make_view

SAMPLES = [
    ("HandPD (spiral)", "Datasets/HandPD/SpiralControl/0068-1.jpg"),
    ("Kaggle (spiral)", "Datasets/kaggle/drawings/spiral/testing/healthy/V01HE01.png"),
]
MODES = [
    ("full", "full"),
    ("background", "background\n(white-out)"),
    ("background_inpaint", "background\n(inpainted)"),
    ("background_patches", "background\n(ink-free patches)"),
    ("trace", "trace"),
    ("binary_mask", "binary\nstroke mask"),
]

fig, axes = plt.subplots(len(SAMPLES), len(MODES), figsize=(13.0, 4.9))
for row, (label, path) in enumerate(SAMPLES):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = standardize_resolution(rgb, 512)
    ink = get_trace_mask(rgb)
    for col, (mode, title) in enumerate(MODES):
        view = make_view(rgb, ink, mode)
        ax = axes[row, col]
        ax.imshow(view)
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(title, fontsize=11)
        if col == 0:
            ax.set_ylabel(label, fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#888")

plt.tight_layout()
plt.savefig("masking_panel.png", dpi=300)
plt.savefig("masking_panel.pdf")
print("done")
