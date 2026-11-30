# plot_top_confusions.py
# Makes a slide-friendly "zoomed" view of the 5 confusion pairs discussed in the talk,
# instead of the full 21x21 confusion matrices (too small to read on a slide).
# Rates = % of the TRUE class predicted as the other class, on the test set.
# Values are the Phase 7 numbers from results/metrics/confusion_pairs_all.csv
# (also listed in phase7-results-summary.md, Section 3).
#
# Run from the project root:   python scripts/plot_top_confusions.py
# Output:                      results/figures/top_confusions_zoom.png

import matplotlib.pyplot as plt   # plotting library (already in requirements.txt)
import numpy as np                # used for bar positions

# Each row: (label shown on the y-axis, LogReg %, RF %, MobileNetV2 %)
pairs = [
    ("Back-wheel → Front-wheel",        13.4, 20.0, 30.4),
    ("Front-wheel → Back-wheel",        22.6, 15.5, 12.1),
    ("Front-window → Back-window",      11.8, 13.4, 17.8),
    ("Back-windshield → Windshield",    11.6,  7.8, 13.4),
    ("Back-bumper → Front-bumper",       5.3,  7.2,  4.9),
]

models = ["Logistic Regression", "Random Forest", "MobileNetV2"]
colors = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua (colorblind-checked)

labels = [p[0] for p in pairs]                     # pair names
values = np.array([p[1:] for p in pairs])          # shape (5 pairs, 3 models)

y = np.arange(len(pairs))   # one row per pair: 0, 1, 2, 3, 4
h = 0.26                    # height of each bar inside a group

fig, ax = plt.subplots(figsize=(10, 5.6))          # wide shape fits a 16:9 slide

for i, (model, color) in enumerate(zip(models, colors)):
    pos = y + (i - 1) * h                           # shift bars up/down inside the group
    bars = ax.barh(pos, values[:, i], height=h - 0.03, color=color, label=model)
    for bar, v in zip(bars, values[:, i]):          # write the % at the end of every bar
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%", va="center", fontsize=10, color="#333333")

ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=12)
ax.invert_yaxis()                                   # first pair at the top
ax.set_xlabel("% of the true class predicted as the other class (test set)", fontsize=11)
ax.set_xlim(0, 36)
ax.set_title("Top confusions: wheels and windows, not bumpers", fontsize=14, loc="left")
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)   # light grid behind the bars
ax.set_axisbelow(True)
for side in ("top", "right"):                       # remove the box edges we don't need
    ax.spines[side].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=11)

fig.tight_layout()
fig.savefig("results/figures/top_confusions_zoom.png", dpi=200)
print("Saved results/figures/top_confusions_zoom.png")
