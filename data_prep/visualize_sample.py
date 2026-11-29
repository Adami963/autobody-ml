from pathlib import Path

import cv2
import numpy as np
import yaml

# Paths for your dataset layout: images/<split> and labels/<split>
dataset_root = Path("data/raw/car-parts-dataset/content/merged_car_parts_dataset")

# Load class names from data.yaml so labels can be printed on the image
with open(dataset_root / "data.yaml", "r") as file:
    class_names = yaml.safe_load(file)["names"]


def visualize_sample(image_path: Path, label_path: Path, save_path: str) -> None:
    """
    Loads an image and overlays YOLO segmentation polygons with class labels.
    """
    # 1. Read the image with OpenCV (returns a NumPy array in BGR color order)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Image shape is (height, width, color channels); we only need height and width
    height, width, _ = image.shape

    # 2. Read all label lines (one line = one annotated object)
    with open(label_path, "r") as f:
        lines = f.readlines()

    # Generate 21 random but repeatable colors, one per class (seed makes it the same each run)
    np.random.seed(42)
    colors = np.random.randint(50, 255, size=(21, 3), dtype=int)

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:          # a polygon needs a class ID plus at least 3 (x, y) points
            continue

        class_id = int(parts[0])    # first number is the class ID
        # Remaining numbers are x1 y1 x2 y2 ...; reshape into rows of (x, y) pairs
        coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)

        # 3. Denormalize: scale fractions up to pixel positions
        coords[:, 0] = coords[:, 0] * width     # all x values
        coords[:, 1] = coords[:, 1] * height    # all y values
        # OpenCV drawing functions want integer points in shape (N, 1, 2)
        polygon_pts = coords.astype(np.int32).reshape((-1, 1, 2))

        color = tuple(int(c) for c in colors[class_id])

        # 4. Draw the polygon outline on the image
        cv2.polylines(image, [polygon_pts], isClosed=True, color=color, thickness=2)

        # 5. Write the class name near the first corner of the polygon
        text_x = int(coords[0, 0])
        text_y = max(15, int(coords[0, 1]) - 5)    # keep text from going off the top edge
        cv2.putText(
            image,
            class_names[class_id],
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    # Save the annotated image
    cv2.imwrite(save_path, image)
    print(f"[Checkpoint 3 Saved]: Visual sample preview exported to {save_path}")


# Pick the first image (alphabetically) in the train split
sample_img = sorted((dataset_root / "images" / "train").glob("*.jpg"))[0]
# The label file has the same name as the image, but ends in .txt
sample_lbl = dataset_root / "labels" / "train" / f"{sample_img.stem}.txt"
print(f"Using image: {sample_img.name}")

visualize_sample(sample_img, sample_lbl, "results/figures/annotated_sample_preview.png")
