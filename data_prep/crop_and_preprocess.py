# data_prep/crop_and_preprocess.py
# Crops objects from YOLO polygons, splits by base photo, builds features.

from pathlib import Path  # clean way to handle file paths
from typing import Tuple, Dict  # type hints (labels only, they don't change behavior)
import cv2  # OpenCV: reads/resizes/saves images
import numpy as np  # arrays and math
import pandas as pd  # tables (DataFrames)
from sklearn.model_selection import (
    GroupShuffleSplit,
)  # split that keeps groups together
from sklearn.preprocessing import StandardScaler  # rescales features (mean 0, std 1)

RANDOM_SEED = 42  # fixed seed so the split is the same every run


def extract_base_image_id(filename: str) -> str:
    """Strip the Roboflow '.rf.<hash>' part to get the original photo's ID."""
    if ".rf." in filename:
        return filename.split(".rf.")[0]  # FIX: [0] takes the text before '.rf.'
    return Path(filename).stem  # plain-numbered files: just drop the extension


def parse_yolo_polygon(label_line: str, img_width: int, img_height: int):
    """Turn one label line into (class_id, polygon points, bounding box)."""
    parts = list(map(float, label_line.strip().split()))  # all numbers on the line
    class_id = int(parts[0])  # FIX: first number is the class

    # The rest are x,y pairs -> reshape into rows of [x, y]
    coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)

    # Labels are normalized (0 to 1); multiply to get real pixel positions
    coords[:, 0] = coords[:, 0] * img_width
    coords[:, 1] = coords[:, 1] * img_height

    # Bounding box = smallest rectangle containing every polygon point,
    # clamped so it never goes outside the image
    x_min = max(0, int(np.floor(coords[:, 0].min())))
    y_min = max(0, int(np.floor(coords[:, 1].min())))
    x_max = min(img_width, int(np.ceil(coords[:, 0].max())))
    y_max = min(img_height, int(np.ceil(coords[:, 1].max())))

    return class_id, coords.astype(np.int32), (x_min, y_min, x_max, y_max)


def crop_and_build_dataset(
    raw_dataset_dir: Path, output_dir: Path, target_size: Tuple[int, int] = (128, 128)
) -> pd.DataFrame:
    """Crop every annotated object, resize it, save it, and record metadata."""
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)  # create folders if missing

    records = []  # one dictionary per crop
    crop_counter = 0  # gives each crop a unique number

    print("Step 1: Cropping annotated objects from raw images...")

    for split_folder in ["train", "val", "test"]:
        # fixed
        img_folder = raw_dataset_dir / "images" / split_folder
        lbl_folder = raw_dataset_dir / "labels" / split_folder

        if not img_folder.exists():
            continue

        for img_path in img_folder.glob("*.*"):
            lbl_path = lbl_folder / f"{img_path.stem}.txt"  # matching label file
            if not lbl_path.exists():
                continue

            image = cv2.imread(str(img_path))  # returns None if unreadable
            if image is None:
                continue

            h, w, _ = image.shape
            base_id = extract_base_image_id(img_path.name)

            with open(lbl_path, "r") as f:
                lines = f.readlines()

            for line in lines:
                if not line.strip():  # skip blank lines
                    continue

                class_id, polygon_pts, (xmin, ymin, xmax, ymax) = parse_yolo_polygon(
                    line, w, h
                )

                # Skip tiny boxes (under 5 pixels): too small to be useful
                if (xmax - xmin) < 5 or (ymax - ymin) < 5:
                    continue

                crop = image[ymin:ymax, xmin:xmax]  # slice the rectangle out
                resized_crop = cv2.resize(
                    crop, target_size, interpolation=cv2.INTER_AREA
                )

                crop_filename = f"crop_{crop_counter:07d}_cls{class_id}.jpg"
                crop_path = crops_dir / crop_filename
                cv2.imwrite(str(crop_path), resized_crop)  # save to disk

                records.append(
                    {
                        "crop_id": crop_counter,
                        "crop_file": crop_filename,
                        "crop_path": str(crop_path),
                        "base_image_id": base_id,
                        "raw_image": img_path.name,
                        "class_id": class_id,
                        "orig_width": (xmax - xmin),
                        "orig_height": (ymax - ymin),
                        "aspect_ratio": round((xmax - xmin) / max(1, (ymax - ymin)), 3),
                    }
                )
                crop_counter += 1

    df_metadata = pd.DataFrame(records)
    print(
        f"Extraction complete! Generated {len(df_metadata)} valid crops across 21 classes."
    )
    return df_metadata


def perform_grouped_split(df: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 split where all crops from one base photo stay in one split."""
    print("\nStep 2: Performing leak-free Grouped Split on base_image_id...")

    # Split 1: 70% train, 30% temporary (val + test)
    gss_train = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=RANDOM_SEED)
    train_idx, temp_idx = next(gss_train.split(df, groups=df["base_image_id"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    # Split 2: cut the 30% in half -> 15% val, 15% test
    gss_val = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=RANDOM_SEED)
    val_idx, test_idx = next(gss_val.split(temp_df, groups=temp_df["base_image_id"]))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined_df = pd.concat([train_df, val_df, test_df], axis=0).reset_index(drop=True)

    # Safety check: no photo ID may appear in two splits
    train_groups = set(train_df["base_image_id"])
    val_groups = set(val_df["base_image_id"])
    test_groups = set(test_df["base_image_id"])
    assert len(train_groups & val_groups) == 0, "Leakage: train and val share groups!"
    assert len(train_groups & test_groups) == 0, "Leakage: train and test share groups!"
    assert len(val_groups & test_groups) == 0, "Leakage: val and test share groups!"

    print("Leakage verification passed: zero overlapping vehicle IDs across splits.")
    print(
        f"Crops distribution -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
    )
    return combined_df


def extract_features_for_classical_models(
    df: pd.DataFrame, feature_size: Tuple[int, int] = (32, 32)
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Make flattened pixel features. The scaler is fit on TRAIN ONLY."""
    print("\nStep 3: Extracting feature representations for classical models...")

    splits_data = {"train": [], "val": [], "test": []}
    splits_labels = {"train": [], "val": [], "test": []}

    for _, row in df.iterrows():
        img = cv2.imread(row["crop_path"])

        # If a crop file can't be read, skip it instead of crashing
        if img is None:
            continue
            
        small_img = cv2.resize(
            img, feature_size, interpolation=cv2.INTER_AREA
        )  # 32x32x3
        feat_vector = small_img.flatten().astype(
            np.float32
        )  # 3,072 numbers in one row

        split_name = row["split"]
        splits_data[split_name].append(feat_vector)
        splits_labels[split_name].append(row["class_id"])

    X_train_raw = np.array(splits_data["train"], dtype=np.float32)
    X_val_raw = np.array(splits_data["val"], dtype=np.float32)
    X_test_raw = np.array(splits_data["test"], dtype=np.float32)
    y_train = np.array(splits_labels["train"], dtype=np.int64)
    y_val = np.array(splits_labels["val"], dtype=np.int64)
    y_test = np.array(splits_labels["test"], dtype=np.int64)

    # ---- LEAKAGE SAFEGUARD: fit on train only ----
    scaler = StandardScaler()
    print("Fitting StandardScaler strictly on X_train...")
    X_train_scaled = scaler.fit_transform(X_train_raw)  # learns mean/std, then applies

    print("Transforming X_val and X_test using the pre-fit scaler parameters...")
    X_val_scaled = scaler.transform(X_val_raw)  # applies train mean/std only
    X_test_scaled = scaler.transform(X_test_raw)

    return {
        "train": (X_train_scaled, y_train),
        "val": (X_val_scaled, y_val),
        "test": (X_test_scaled, y_test),
    }


if __name__ == "__main__":
    raw_dir = Path(
        "data/raw/car-parts-dataset/content/merged_car_parts_dataset"
    )  # fixed
    processed_dir = Path("data/processed")

    metadata_df = crop_and_build_dataset(raw_dir, processed_dir, target_size=(128, 128))
    split_df = perform_grouped_split(metadata_df)

    metadata_csv_path = processed_dir / "metadata_splits.csv"
    split_df.to_csv(metadata_csv_path, index=False)
    print(f"Metadata index successfully saved to: {metadata_csv_path}")

    feature_dict = extract_features_for_classical_models(
        split_df, feature_size=(32, 32)
    )

    features_dir = processed_dir / "features"
    features_dir.mkdir(exist_ok=True)

    # FIX: each dictionary entry is an (X, y) pair, so save [0] as X and [1] as y
    np.save(features_dir / "X_train.npy", feature_dict["train"][0])
    np.save(features_dir / "y_train.npy", feature_dict["train"][1])
    np.save(features_dir / "X_val.npy", feature_dict["val"][0])
    np.save(features_dir / "y_val.npy", feature_dict["val"][1])
    np.save(features_dir / "X_test.npy", feature_dict["test"][0])
    np.save(features_dir / "y_test.npy", feature_dict["test"][1])

    print(f"Processed feature arrays saved to: {features_dir}")
    print(
        "\n[Phase 3 Pipeline Complete]: Classification dataset ready for model training!"
    )
