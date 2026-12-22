"""Forest plot of paired delta-AUC (raw vs. 2a-suppressed), EfficientNet-B0 only.

Point estimates and CIs are recorded from paired_subject_bootstrap.py
(variant "subject-cluster+seed", 5000 draws, seed 0; see
paired_subject_bootstrap.log), so the figure always matches the numbers
quoted in the manuscript text. Each draw resamples subjects once and uses
that same subject set in every seed (preserving the subjects' shared
sampling variation across seeds), and also resamples the seeds. Within-
cohort rows use innerval_* (inner validation) and the 4-seed test-fold
prediction files; see REPRODUCE.md.
"""
import numpy as np
import matplotlib.pyplot as plt
from pub_style import apply_style, MUTED, TEAL, CORAL

apply_style()

# label, mean dAUC, ci_lo, ci_hi
ROWS = [
    ("Cross-cohort\nHandPD$\\rightarrow$Kaggle", -0.041, -0.283, 0.185),
    ("Cross-cohort\nKaggle$\\rightarrow$HandPD", 0.017, -0.214, 0.210),
    ("Within-cohort HandPD spiral\n(inner validation)", -0.025, -0.096, 0.043),
    ("Within-cohort HandPD spiral\n(test-fold stopping)", -0.046, -0.113, 0.013),
]

fig, ax = plt.subplots(figsize=(6.6, 4.4))
ys = np.arange(len(ROWS))[::-1]

for i, (y, (label, mean, lo, hi)) in enumerate(zip(ys, ROWS)):
    if i % 2 == 0:
        ax.axhspan(y - 0.42, y + 0.42, color="#F4F6FB", zorder=0)
    ax.plot([lo, hi], [y, y], color=MUTED, lw=2.4, zorder=1, solid_capstyle="round")
    ax.plot([lo, lo], [y - 0.1, y + 0.1], color=MUTED, lw=2.2, zorder=1, solid_capstyle="round")
    ax.plot([hi, hi], [y - 0.1, y + 0.1], color=MUTED, lw=2.2, zorder=1, solid_capstyle="round")
    pt_color = CORAL if mean < 0 else TEAL
    ax.scatter([mean], [y], color=pt_color, s=130, zorder=3, edgecolor="white", linewidth=1.8)

ax.axvline(0, color="#2B2E4A", lw=1.2, linestyle=(0, (4, 3)), zorder=0)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in ROWS], fontsize=9.6)
ax.set_xlabel(r"Paired $\Delta$AUC (suppressed $-$ raw), 95% CI", fontsize=10)
ax.set_xlim(-0.45, 0.36)
ax.set_ylim(-0.6, len(ROWS) - 0.4)
for spine in ("top", "right", "left"):
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)

plt.tight_layout()
plt.savefig("auc_forest.png", dpi=300)
plt.savefig("auc_forest.pdf")
print("done")
