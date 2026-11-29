from pathlib import Path

from PIL import Image

# Path to the dataset (images are stored in images/<split>)
dataset_root = Path("data/raw/car-parts-dataset/content/merged_car_parts_dataset")


def verify_dataset_integrity(root_dir: Path) -> None:
    """
    Scans every image across train, val, and test splits to identify corrupted files.
    """
    total_scanned = 0
    corrupted_files = []   # will hold (file path, error message) pairs

    for split in ["train", "val", "test"]:
        img_dir = root_dir / "images" / split
        for img_path in sorted(img_dir.glob("*.*")):
            total_scanned += 1
            try:
                # Pass 1: check the file structure is valid
                with Image.open(img_path) as img:
                    img.verify()
                # Pass 2: reopen and fully decode the pixels
                # (verify() makes the image unusable, so it has to be reopened)
                with Image.open(img_path) as img:
                    img.load()
            except Exception as e:
                # Record the bad file and keep scanning
                corrupted_files.append((str(img_path), str(e)))

        print(f"Finished scanning split: {split}")

    print(f"\nIntegrity check complete: {total_scanned} images scanned.")
    if corrupted_files:
        print(f"WARNING: Found {len(corrupted_files)} corrupted files!")
        for path, err in corrupted_files:
            print(f"  {path}: {err}")
    else:
        print("[Checkpoint 4 Passed]: Zero corrupted images found. All images are readable.")


verify_dataset_integrity(dataset_root)