from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the per-class table saved by dataset_stats.py in Step 3
per_class_df = pd.read_csv("results/tables/per_class_counts.csv")

# Reshape from wide (one column per split) to long (one row per class+split pair)
# melt keeps "Class Name" as the identifier and stacks Train/Val/Test into two columns
plot_df = per_class_df.melt(
    id_vars="Class Name",
    value_vars=["Train", "Val", "Test"],
    var_name="Split",
    value_name="Object Count",
)

# Make sure the output folder exists (safe to run repeatedly)
Path("results/figures").mkdir(parents=True, exist_ok=True)

# Set the visual style BEFORE creating the figure so it applies to this plot
sns.set_theme(style="whitegrid")

# Create a tall figure because we have 21 class names to fit on the y-axis
plt.figure(figsize=(14, 7))

# Grouped horizontal bar chart: classes on the y-axis, counts on the x-axis,
# and one colored bar per split (hue) within each class
sns.barplot(
    data=plot_df,
    y="Class Name",
    x="Object Count",
    hue="Split",
    palette="viridis",
)

# Add a title and axis labels so the figure is readable on its own
plt.title("Object Count per Car Part Class across Dataset Splits", fontsize=15, pad=15)
plt.xlabel("Number of Annotated Objects", fontsize=12)
plt.ylabel("Car Part Class", fontsize=12)
plt.tight_layout()

# Save at high resolution, then close the figure to free memory
plot_path = "results/figures/class_distribution_per_split.png"
plt.savefig(plot_path, dpi=300)
plt.close()

print(f"[Checkpoint 2 Saved]: Figure exported to {plot_path}")