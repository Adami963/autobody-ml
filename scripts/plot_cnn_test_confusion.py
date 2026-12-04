# plot_cnn_test_confusion.py
# Draws the MobileNetV2 TEST confusion matrix from saved predictions (no model is re-run).
# Run from the project root:  python scripts/plot_cnn_test_confusion.py
import numpy as np                      # arrays
import pandas as pd                     # reading the CSV files
import matplotlib.pyplot as plt         # plotting
from sklearn.metrics import confusion_matrix, accuracy_score

meta = pd.read_csv("data/processed/metadata_splits.csv")            # one row per crop
y_true = meta.loc[meta["split"] == "test", "class_id"].to_numpy()   # test labels, in file order
y_pred = np.load("results/predictions/y_pred_cnn.npy")              # saved CNN predictions
report = pd.read_csv("results/metrics/classification_report_cnn.csv", index_col=0)
names = list(report.index[:21])                                     # class names in ID order
print("accuracy:", accuracy_score(y_true, y_pred))                  # expect 0.78987

cm = confusion_matrix(y_true, y_pred, normalize="true") * 100       # row percentages
fig, ax = plt.subplots(figsize=(7, 6.4))                            # close to page width
ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(21), names, rotation=90, fontsize=9)
ax.set_yticks(range(21), names, fontsize=9)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
for i in range(21):
    for j in range(21):
        if cm[i, j] >= 5:                                           # label only cells of 5% or more
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                    fontsize=7, color="white" if cm[i, j] > 50 else "black")
fig.tight_layout()
fig.savefig("results/figures/cnn_test_confusion_matrix.png", dpi=250)
print("Saved results/figures/cnn_test_confusion_matrix.png")
