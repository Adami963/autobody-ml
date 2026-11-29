from pathlib import Path
from collections import Counter

import pandas as pd
import yaml

# Define base path to the dataset (your actual location)
dataset_root = Path("data/raw/car-parts-dataset/content/merged_car_parts_dataset")
splits = ["train", "val", "test"]

# Load class names from data.yaml (this script runs on its own, so it needs them)
with open(dataset_root / "data.yaml", "r") as file:
    class_names = yaml.safe_load(file)["names"]

# Dictionaries to hold results for each split
split_class_counts = {split: Counter() for split in splits}
split_image_counts = {}
split_object_totals = {}

for split in splits:
    # If your layout is images/ and labels/ at the top level, use:
    # labels_dir = dataset_root / "labels" / split
    labels_dir = dataset_root / "labels" / split
    label_files = list(labels_dir.glob("*.txt"))
    split_image_counts[split] = len(label_files)

    total_objects = 0
    # Read each label file, one line per annotated object
    for lbl_file in label_files:
        with open(lbl_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:        # skip blank lines
                    continue
                class_id = int(parts[0])   # first item is the class ID
                split_class_counts[split][class_id] += 1
                total_objects += 1

    split_object_totals[split] = total_objects

# Compile summary of dataset splits into a clean table
split_summary_df = pd.DataFrame({
    "Split": splits,
    "Images": [split_image_counts[s] for s in splits],
    "Annotated Objects": [split_object_totals[s] for s in splits],
    "Avg Objects / Image": [round(split_object_totals[s] / split_image_counts[s], 1) for s in splits]
})

print("=== Split Summary ===")
print(split_summary_df.to_string(index=False))
print(f"\nTotal dataset size: {sum(split_image_counts.values()):,} images, "
      f"{sum(split_object_totals.values()):,} annotated polygon objects.")

# Build per-class breakdown table
per_class_df = pd.DataFrame(index=range(21))
per_class_df["Class Name"] = [class_names[i] for i in range(21)]
for split in splits:
    per_class_df[split.capitalize()] = [split_class_counts[split][i] for i in range(21)]
per_class_df["Total"] = per_class_df["Train"] + per_class_df["Val"] + per_class_df["Test"]

print("\n=== Per-Class Object Distribution ===")
print(per_class_df.to_string(index=False))

# Save the per-class table so Step 4 can reuse it
per_class_df.to_csv("results/tables/per_class_counts.csv", index=False)
print("\nSaved per-class table to results/tables/per_class_counts.csv")