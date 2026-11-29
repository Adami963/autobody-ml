import yaml
from pathlib import Path

# Define path to the data.yaml configuration file
yaml_path = Path("data/raw/car-parts-dataset/content/merged_car_parts_dataset/data.yaml")

# Open and parse the YAML file
with open(yaml_path, "r") as file:
    data_cfg = yaml.safe_load(file)

# Extract number of classes and class names list
num_classes = data_cfg.get("nc")
class_names = data_cfg.get("names")

# Print verification summary
print(f"Total number of classes (nc): {num_classes}")
print("Index-to-Class Mapping:")
for idx, name in enumerate(class_names):
    print(f"  ID {idx:2d} -> {name}")

# Assert test to ensure exactly 21 classes exist
assert num_classes == 21, f"Expected 21 classes, found {num_classes}"
assert len(class_names) == 21, f"Expected 21 names, found {len(class_names)}"
print("\n[Checkpoint 1 Passed]: data.yaml correctly defines all 21 auto body classes.")