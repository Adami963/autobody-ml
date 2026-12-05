# autobody-ml: 21-Class Car Body Part Classification

**CS4743 course project, Texas State University.** Author: Adami Chavez-Angel

This project builds a classifier that labels a cropped photo of a car body part as one of 21 classes (Back-bumper, Hood, Windshield, ...). It compares three structurally different models on the same leak-free split:

1. **Multinomial Logistic Regression**: a linear baseline on 32×32 pixels
2. **Random Forest**: a non-linear ensemble on the same 32×32 pixels
3. **Fine-tuned MobileNetV2**: a CNN with ImageNet-pretrained weights on 128×128 crops

**Result:** MobileNetV2 reaches **78.99% test accuracy (macro F1 0.7838)**, against 62.27% for the Random Forest and 42.72% for Logistic Regression. Both improvements are statistically significant.

---

## 1. Dataset

- **Source:** [Car Parts Dataset](https://www.kaggle.com/datasets/danishali273/car-parts-dataset) by Danish Ali (Kaggle). YOLO polygon annotations, 21 classes, exported from Roboflow.
- **License:** see the Kaggle dataset page. The data is not redistributed in this repo; download it yourself (Section 4).
- **Size:** 8,450 images with 112,962 annotated objects. Many images are Roboflow-augmented copies (`*.rf.<hash>.jpg`) of the same photograph; grouping them gives **2,753 base photographs**.

### Preprocessing

- Each polygon becomes an **axis-aligned bounding-box crop** of the original image. Boxes under 5 px wide or tall and unreadable files are skipped, which leaves **112,762 crops**.
- **Grouped split on `base_image_id`** with scikit-learn's `GroupShuffleSplit` (seed 42): every augmented copy of a photo lands in the same split.

  | Split | Base photos | Crops |
  |---|---|---|
  | Train | 1,927 | 78,323 |
  | Val | 413 | 17,364 |
  | Test | 413 | 17,075 |

  The split is grouped, not stratified, but each class's share differs by at most **0.71 percentage points** across splits. Overlap between splits: **zero** base images.
- **Classical models:** each crop is resized to 32×32 RGB and flattened to **3,072 features**, then standardized with a `StandardScaler` fit on the training split only (`X_{train,val,test}.npy`).
- **CNN:** 128×128 RGB crops; the model contains its own `Rescaling` layer, so it takes raw 0–255 pixels.

---

## 2. Results

All tuning used the validation split only. Each final model predicted the test set exactly once. Source: `results/model_comparison_table.csv`.

| Model | Best hyperparameters | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test Weighted F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | `C=0.01, penalty='l2', solver='lbfgs'` | 40.36% | 0.3876 | **42.72%** | **0.4105** | 0.4221 |
| Random Forest | `n_estimators=200, max_depth=35, min_samples_leaf=2, max_features=0.2` | 60.95% | 0.5931 | **62.27%** | **0.6112** | 0.6205 |
| MobileNetV2 | Head warm-up 6 epochs @ LR 1e-3; fine-tune @ LR 1e-5; Dropout 0.3; batch 64 | 77.87% | 0.7688 | **78.99%** | **0.7838** | 0.7885 |

CNN validation scores come from the best epoch (16) of the Colab run.

### CNN warm-up learning-rate comparison

`notebooks/04b_warmup_lr_comparison.ipynb` compares three learning rates for the frozen-base warm-up (6 epochs each, seed 42, no callbacks, validation data only). Each row is the epoch with the lowest validation loss.

| Warm-up LR | Best epoch | Val loss | Val accuracy |
|---|---|---|---|
| 0.01 | 4 | 2.8437 | 55.40% |
| 0.001 | 6 | 1.2211 | 62.15% |
| 0.0001 | 6 | 1.3030 | 60.11% |

This comparison was run on 2026-12-03, **after** the test-set evaluation. It supports the 0.001 already used; the final model and test results are unchanged.

### Are the differences real?

| Comparison | Accuracy gain (95% CI) | Macro F1 gain (95% CI) | McNemar |
|---|---|---|---|
| LogReg → RF | +19.55 pts [+18.1, +20.9] | +0.201 [+0.186, +0.217] | χ² = 1982.1, p < 0.001 |
| RF → CNN | +16.72 pts [+15.1, +18.4] | +0.173 [+0.153, +0.191] | χ² = 1575.8, p < 0.001 |

Confidence intervals come from a **cluster bootstrap** (1,000 resamples of the 413 test photos, seed 42), because crops from the same photo are correlated.

### Main findings

- **Balanced across classes:** macro and weighted F1 differ by at most 0.012 for every model, so accuracy isn't driven by the common classes.
- **Front-wheel vs. Back-wheel** is the hardest pair for every model. The CNN predicts 30.4% of Back-wheels as Front-wheel. An isolated wheel crop has no position cue, so this is a limit of the problem setup.
- **Front-window → Back-window** is the CNN's second-largest error (17.8%), higher than both classical models.
- **Attractor classes:** the classical models dump many classes into Headlight and Back-window (e.g., RF: Trunk → Headlight 17.7%). The CNN shows almost none of this.
- **The expected bumper confusion did not appear:** Front/Back-bumper confusion is ≤7.2% for every model.

Full per-pair rates: `results/metrics/confusion_pairs_all.csv`. Figures: `results/figures/`.

### Limitations

1. **Residual duplicates:** 7.6% of test crops come from plain numbered filenames with no Roboflow hash, so their duplicates can't be grouped. All three models score *lower* on that subset, so there's no sign of inflated metrics.
2. **Effective sample size:** 17,075 test crops come from only 413 photographs.
3. **Unequal inputs:** 32×32 for the classical models vs. 128×128 plus ImageNet pretraining for the CNN.
4. **CNN training is not bit-reproducible:** the original run seeded only the `tf.data` shuffle, and GPU operations are nondeterministic. A retrain lands close to, but not exactly at, the numbers above. The submitted `.keras` file is the reference model.
5. **Version split between Colab and local** (Section 5).

---

## 3. Repository structure

```text
autobody-ml/
├── data_prep/                      # Data scripts. Run from the project root.
│   ├── verify_yaml.py              # Checks data.yaml (class names and paths)
│   ├── check_integrity.py          # Checks that images and label files match
│   ├── dataset_stats.py            # Per-class counts in Kaggle's original split -> results/tables/per_class_counts.csv
│   ├── check_split_overlap.py      # Leakage audit of Kaggle's original split -> results/tables/split_overlap.csv
│   ├── plot_distribution.py        # Class distribution figure -> results/figures/
│   ├── visualize_sample.py         # Saves one annotated sample image -> results/figures/
│   ├── crop_and_preprocess.py      # Crops, grouped split (seed 42), 32x32 features
│   └── verify_split.py             # Sanity checks on the crops and the split
├── data/processed/
│   └── metadata_splits.csv         # One row per crop with its split (committed; everything else in data/ is regenerated)
├── models/utils.py                 # set_seeds() helper (not called; notebooks set their own seeds)
├── notebooks/
│   ├── 02_multinomial_logistic_regression.ipynb   # local
│   ├── 03_random_forest.ipynb                     # local
│   ├── 04_mobilenetv2_transfer_learning.ipynb     # Google Colab (GPU)
│   ├── 04b_warmup_lr_comparison.ipynb             # Google Colab: warm-up learning-rate comparison
│   └── 05_model_comparison_and_evaluation.ipynb   # local: test set, statistics, figures
├── results/
│   ├── figures/                    # Confusion matrices, learning curves, comparison chart
│   ├── metrics/                    # Classification reports, test metrics, confusion pairs
│   ├── predictions/                # Saved test-set predictions for all three models
│   ├── saved_models/               # LogReg .joblib, MobileNetV2 .keras (original + compat); RF is a Release download
│   ├── tables/                     # Dataset counts and split audit
│   ├── model_comparison_table.csv  # The results table above
│   ├── random_forest_metrics.json  # Random Forest train/validation scores (notebook 03)
│   ├── env_versions.txt            # Output of verify_env.py
│   └── env_freeze_local.txt        # Full package list of the tested local environment
├── scripts/
│   ├── make_keras_compat.py        # Makes the Colab-trained .keras file loadable locally (Section 5)
│   ├── plot_cnn_test_confusion.py  # CNN test confusion matrix from saved predictions -> results/figures/
│   └── plot_top_confusions.py      # Chart of five selected confusion pairs -> results/figures/
├── verify_env.py                   # Prints library versions; confirms the environment works
├── requirements.txt                # Exact pins for the local environment
└── environment.yml                 # Conda: Python 3.10 + requirements.txt
```

There's no `01_` notebook: exploratory analysis (Phases 1–2) was done with the `data_prep` scripts.

---

## 4. How to reproduce

All commands run from the project root.

### 4.1 Environment (Linux, macOS or Windows; CPU is enough)

```bash
git clone https://github.com/Adami963/autobody-ml.git
cd autobody-ml

conda env create -f environment.yml        # Python 3.10 + exact pins
conda activate autobody-ml
python -m ipykernel install --user --name autobody-ml --display-name "Python (autobody-ml)"

python verify_env.py                       # should end with "All packages imported successfully!"
```

Without conda: create any Python **3.10** virtual environment and run `pip install -r requirements.txt`.

### 4.2 Dataset

Download the dataset zip from the [Kaggle page](https://www.kaggle.com/datasets/danishali273/car-parts-dataset) (or with the Kaggle CLI: `kaggle datasets download -d danishali273/car-parts-dataset`), then:

```bash
mkdir -p data/raw
unzip -q car-parts-dataset.zip -d data/raw/car-parts-dataset
ls data/raw/car-parts-dataset/content/merged_car_parts_dataset   # expect: data.yaml  images  labels
```

### 4.3 Run order

| # | Command | Output |
|---|---|---|
| 1 | `python data_prep/verify_yaml.py` | Confirms the 21 classes |
| 2 | `python data_prep/check_integrity.py` | Image/label consistency |
| 3 | `python data_prep/dataset_stats.py` | `results/tables/per_class_counts.csv` |
| 4 | `python data_prep/check_split_overlap.py` | `results/tables/split_overlap.csv` (why we re-split) |
| 5 | `python data_prep/plot_distribution.py` and `python data_prep/visualize_sample.py` | EDA figures |
| 6 | `python data_prep/crop_and_preprocess.py` (about 1 minute on CPU) | `data/processed/crops/` (112,762 JPGs), `metadata_splits.csv`, `features/X_*.npy`, `y_*.npy` |
| 7 | `python data_prep/verify_split.py` | Split and file checks |
| 8 | `notebooks/02_multinomial_logistic_regression.ipynb` | `results/saved_models/logistic_regression_best.joblib` |
| 9 | `notebooks/03_random_forest.ipynb` | `results/saved_models/random_forest_best.joblib` |
| 10 | `notebooks/04_...ipynb` **on Colab** (Section 4.4) | `mobilenetv2_best.keras` in your Google Drive |
| 11 | Copy the model from Drive and convert it (Section 5) | `mobilenetv2_best_compat.keras` |
| 12 | `notebooks/05_model_comparison_and_evaluation.ipynb` | Test metrics, predictions, statistics, figures, comparison table |
| 13 | `python scripts/plot_cnn_test_confusion.py` and `python scripts/plot_top_confusions.py` (optional) | `cnn_test_confusion_matrix.png`, `top_confusions_zoom.png` in `results/figures/` |

Steps 1–5 are checks and EDA; only step 6 is required before the notebooks. Run notebooks with the "Python (autobody-ml)" kernel (`jupyter lab`).

Step 13 re-runs no model. The first script reads the saved CNN predictions; the second plots rates typed into the script from `confusion_pairs_all.csv`.

**Shortcut, without retraining:** do 4.1, 4.2 and step 6, download the Random Forest model (below), then run notebook 05. The LogReg and MobileNetV2 models are already in the repo. Notebook 05 predicts the test set on CPU, so it needs `X_test.npy` from step 6.

**Download the Random Forest model.** At 96 MB it's attached to a GitHub Release instead of committed:

```bash
curl -L -o results/saved_models/random_forest_best.joblib \
  https://github.com/Adami963/autobody-ml/releases/download/v1.0/random_forest_best.joblib
```

**Determinism check:** after step 6, `git status` should show `data/processed/metadata_splits.csv` as unchanged. The split is fully determined by seed 42.

### 4.4 Notebook 04 on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Adami963/autobody-ml/blob/main/notebooks/04_mobilenetv2_transfer_learning.ipynb)

1. Runtime → Change runtime type → **T4 GPU**.
2. Run the cells in order. Cell 1 mounts **your** Google Drive and prints the versions. The Kaggle cell asks you to upload **your own** `kaggle.json` (kaggle.com → Settings → API → Create New Token).
3. The setup cell clones this repo, runs `data_prep/crop_and_preprocess.py` and prints `Split identical to committed metadata_splits.csv? True`.
4. **Full training** saves the best model to `MyDrive/autobody_ml_results/saved_models/mobilenetv2_best.keras`. **To skip training,** run the "Skip training" cell instead of the training cells; it evaluates the submitted model from the cloned repo.

---

### 4.5 Notebook 04b (optional)

Not needed to reproduce the results above. Run it on Colab with a T4 GPU; the comparison is its last cell.

- It expects `crop_and_preprocess.py` in `MyDrive/autobody_ml/data_prep/`.
- The earlier cells repeat the full training from notebook 04 and **overwrite** `MyDrive/autobody_ml_results/saved_models/mobilenetv2_best.keras`. To run only the comparison, run the setup, data pipeline and augmentation cells, then the last cell.
- The submitted model is the copy in `results/saved_models/`.

---

## 5. Colab vs. local versions

| | Local (data, LogReg, RF, evaluation) | Colab (MobileNetV2 training) |
|---|---|---|
| Python | 3.10.22 | 3.13.16 |
| TensorFlow | 2.21.0 | 2.21.0 |
| Keras | 3.12.4 | **3.13.2** |
| Hardware | CPU | T4 GPU |

The model was trained with Keras 3.13.2. The Colab Python and TensorFlow versions were recorded by notebook 04's version printout on 2026-11-29; Colab updates its runtime over time, so a later session may show newer versions.

Keras 3.13.2 requires Python ≥ 3.11, so it can't be installed in the local 3.10 environment, and a `.keras` file saved by 3.13.2 fails to load in 3.12.4 (Dense layers carry a `quantization_config` field that 3.12.4 doesn't recognize). `scripts/make_keras_compat.py` removes that field, which is always `None`, from the model's `config.json`, and copies the weights byte-for-byte:

```bash
# 1. Download MyDrive/autobody_ml_results/saved_models/mobilenetv2_best.keras into results/saved_models/
# 2. Make the locally loadable copy:
python scripts/make_keras_compat.py results/saved_models/mobilenetv2_best.keras \
                                    results/saved_models/mobilenetv2_best_compat.keras
# expected: Removed 1 'quantization_config' field(s).
```

Notebook 05 loads the compat file with `compile=False`. On Colab, load the original file.

Using Python ≥ 3.11 with Keras ≥ 3.13 locally would avoid the conversion, but that setup is **untested** for this project. The pins in `requirements.txt` are the environment that produced the results above.

### Random seeds

Seed **42** everywhere: `GroupShuffleSplit`, LogReg and Random Forest `random_state` (also stored in the saved models), `RandomizedSearchCV`, the `tf.data` shuffle, and the notebook 05 bootstrap (`np.random.default_rng(42)`). LogReg tuning uses a `PredefinedSplit` (train → val), so there's no random CV shuffling. Notebook 04 now also calls `keras.utils.set_random_seed(42)`; that cell was added after the submitted model was trained. Notebook 04b resets seed 42 before each learning-rate run.

---

## 6. Attribution

- **Dataset:** Danish Ali, *Car Parts Dataset*, Kaggle. https://www.kaggle.com/datasets/danishali273/car-parts-dataset
- **Model architecture:** M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. "MobileNetV2: Inverted Residuals and Linear Bottlenecks." *CVPR*, 2018.
- **Pretrained weights:** ImageNet weights loaded through `keras.applications.MobileNetV2` (Keras / TensorFlow). ImageNet: J. Deng et al., "ImageNet: A Large-Scale Hierarchical Image Database," *CVPR*, 2009.
- **Libraries:** scikit-learn, TensorFlow/Keras, NumPy, pandas, SciPy, OpenCV, Matplotlib, seaborn.
