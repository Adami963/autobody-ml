import os
import random
import numpy as np
import tensorflow as tf
import keras


def set_seeds(seed: int = 42) -> None:
    """Seed every random number generator this project uses."""
    # Python reads PYTHONHASHSEED only at startup, so this affects subprocesses, not this process
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)                # Python's built-in random module
    np.random.seed(seed)             # NumPy's global generator (also scikit-learn's fallback)
    tf.random.set_seed(seed)         # TensorFlow ops: weight init, shuffling, augmentation
    keras.utils.set_random_seed(seed)  # Keras 3's one-call version of the above
    print(f"Global random seed set to: {seed}")
