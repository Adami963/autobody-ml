from pathlib import Path
from collections import defaultdict

import pandas as pd

# Path to the dataset (images are stored in images/<split>)
dataset_root = Path("data/raw/car-parts-dataset/content/merged_car_parts_dataset")
splits = ["train", "val", "test"]


def extract_base_name(filename: str) -> str:
    """
    Recovers the original photo's ID by removing the Roboflow suffix.
    'Car-damages-100_png.rf.abc123.jpg' -> 'Car-damages-100_png'
    '1003.jpg'                          -> '1003'
    """
    if ".rf." in filename:
        return filename.split(".rf.")[0]   # [0] = the part BEFORE ".rf."
    # Numbered files have no suffix, so the name without its extension is the ID
    return Path(filename).stem


# files_by_base[split][base_id] = list of image filenames that share that base ID
files_by_base = {split: defaultdict(list) for split in splits}
split_base_ids = {}

for split in splits:
    img_dir = dataset_root / "images" / split
    image_names = sorted(p.name for p in img_dir.glob("*.*"))

    for name in image_names:
        files_by_base[split][extract_base_name(name)].append(name)

    # The set of unique base IDs in this split
    split_base_ids[split] = set(files_by_base[split].keys())
    print(f"Split '{split}': {len(image_names)} images -> "
          f"{len(split_base_ids[split])} unique base image IDs")

# Pairwise set intersections = base IDs that appear in BOTH splits
overlap_train_val = split_base_ids["train"] & split_base_ids["val"]
overlap_train_test = split_base_ids["train"] & split_base_ids["test"]
overlap_val_test = split_base_ids["val"] & split_base_ids["test"]

print("\n=== Data Leakage Analysis (Split Overlaps) ===")
print(f"Base images appearing in both TRAIN and VAL:  {len(overlap_train_val)}")
print(f"Base images appearing in both TRAIN and TEST: {len(overlap_train_test)}")
print(f"Base images appearing in both VAL and TEST:   {len(overlap_val_test)}")

# Show a few concrete examples so the problem is visible
print("\n=== Example: base images found in both TRAIN and TEST ===")
for base_id in sorted(overlap_train_test)[:3]:
    print(f"\nBase ID: {base_id}")
    print(f"  In train: {files_by_base['train'][base_id][:2]}")
    print(f"  In test:  {files_by_base['test'][base_id][:2]}")

# Save the overlap counts for the report
overlap_df = pd.DataFrame({
    "Split Pair": ["Train & Val", "Train & Test", "Val & Test"],
    "Overlapping Base Images": [
        len(overlap_train_val), len(overlap_train_test), len(overlap_val_test)
    ],
})
overlap_df.to_csv("results/tables/split_overlap.csv", index=False)
print("\nSaved overlap counts to results/tables/split_overlap.csv")