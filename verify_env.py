# verify_env.py
# Check that all required libraries can be imported and print their versions

import sys
# sys.version is a long string like "3.10.14 | packaged by conda-forge ...".
# .split()[0] keeps only the first piece, which is the version number.
# (The guide's version prints the whole list, so I added the [0].)
print(f"Python version: {sys.version.split()[0]}")

import numpy as np
print(f"NumPy version: {np.__version__}")

import pandas as pd
print(f"Pandas version: {pd.__version__}")

import sklearn
print(f"Scikit-learn version: {sklearn.__version__}")

import cv2
print(f"OpenCV version: {cv2.__version__}")

import PIL
print(f"Pillow version: {PIL.__version__}")

import yaml
print(f"PyYAML version: {yaml.__version__}")

import matplotlib
print(f"Matplotlib version: {matplotlib.__version__}")

import seaborn as sns
print(f"Seaborn version: {sns.__version__}")

import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")

# Ask TensorFlow which devices (CPU/GPU) it can see
devices = tf.config.list_physical_devices()
print(f"TensorFlow visible devices: {[d.device_type for d in devices]}")

print("\nAll packages imported successfully! Setup is complete.")