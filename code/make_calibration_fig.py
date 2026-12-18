"""Calibration figure (Figure 7): grouped bars of Brier score and ECE across
evaluation regimes, four seeds (999, 1001-1003), test-fold early stopping for
P1/P2 as in Table 1. Numbers come directly from Supplementary Table S5
(calibration_table.csv from make_calibration_table.py)
(recorded, not re-derived here) so the figure always matches the numbers
quoted in the manuscript text.
"""
import numpy as np
import matplotlib.pyplot as plt
from pub_style import apply_style, rounded_gradient_bar, value_label, clean_spines, INDIGO, CORAL, MUTED

apply_style()

REGIMES = ["P1\n(image-level)", "P2\n(subject-\ngrouped)", "HandPD\n$\\rightarrow$Kaggle", "Kaggle\n$\\rightarrow$HandPD"]
BRIER = [(0.047, 0.004), (0.067, 0.008), (0.277, 0.022), (0.236, 0.041)]
ECE = [(0.091, 0.011), (0.106, 0.019), (0.220, 0.049), (0.274, 0.080)]

x = np.arange(len(REGIMES))
width = 0.34

fig, ax = plt.subplots(figsize=(7.6, 4.2))
b_vals, b_errs = zip(*BRIER)
e_vals, e_errs = zip(*ECE)

for xi, v, e in zip(x - width / 2, b_vals, b_errs):
    rounded_gradient_bar(ax, xi, v, width * 0.92, INDIGO, rounding=0.02)
    ax.errorbar(xi, v, yerr=e, fmt="none", ecolor="#2B2E4A", elinewidth=1.2, capsize=3, zorder=5)
    value_label(ax, xi, v + e, f"{v:.3f}", color="#2B2E4A", dy=0.006)
for xi, v, e in zip(x + width / 2, e_vals, e_errs):
    rounded_gradient_bar(ax, xi, v, width * 0.92, CORAL, rounding=0.02)
    ax.errorbar(xi, v, yerr=e, fmt="none", ecolor="#2B2E4A", elinewidth=1.2, capsize=3, zorder=5)
    value_label(ax, xi, v + e, f"{v:.3f}", color="#2B2E4A", dy=0.006)

ax.set_xticks(x)
ax.set_xticklabels(REGIMES, fontsize=9.3)
ax.set_ylabel("Score (lower is better)")
ax.set_xlim(-0.6, 3.6)
ax.set_ylim(0, 0.42)
ax.axvline(1.5, color=MUTED, lw=1, linestyle=(0, (1, 2)))
ax.text(0.5, 0.395, "within-cohort", ha="center", fontsize=8.5, color=MUTED, style="italic")
ax.text(2.5, 0.395, "cross-cohort", ha="center", fontsize=8.5, color=MUTED, style="italic")

handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=9, color=INDIGO),
           plt.Line2D([0], [0], marker="o", linestyle="", markersize=9, color=CORAL)]
ax.legend(handles, ["Brier score", "ECE"], loc="upper left", fontsize=9.5, frameon=False)
clean_spines(ax)

plt.tight_layout()
plt.savefig("calibration_fig.png", dpi=300)
plt.savefig("calibration_fig.pdf")
print("done")
