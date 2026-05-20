# Disease Prediction System — KNN vs XGBoost

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red)
![PyQt6](https://img.shields.io/badge/PyQt6-6.4%2B-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A desktop diagnostic simulation tool that classifies patients into one of eight disease subtypes — or healthy — using two distinct ML pipelines (KNN and XGBoost). Built with a schema-driven PyQt6 GUI that dynamically constructs input fields from the trained model's feature metadata, with inference offloaded to a background thread to maintain UI responsiveness.

---

## Screenshot

![Disease Prediction System GUI](Screenshot.png)

---

## Problem Overview

The dataset encodes patients across a multi-label disease space covering Diabetes (DI), Hypertension (HT), and Hyperlipidemia (HY) individually and in all co-morbid combinations. The target variable (`sublabel`) contains eight classes:

| Class | Description |
|---|---|
| `N` | No disease — healthy |
| `DI` | Diabetes only |
| `HT` | Hypertension only |
| `HY` | Hyperlipidemia only |
| `DI_HT` | Diabetes + Hypertension |
| `DI_HY` | Diabetes + Hyperlipidemia |
| `HT_HY` | Hypertension + Hyperlipidemia |
| `DI_HT_HY` | All three conditions |

The task is an **8-class multiclass classification** problem using 20 clinical and lifestyle features. The goal is to compare a distance-based model (KNN) against a tree ensemble (XGBoost) on the same pipeline and expose both through a single GUI.

---

## Features

- **Dual model inference** — switch between KNN and XGBoost at runtime without reloading
- **Schema-driven UI** — input widgets (spinboxes for numeric, dropdowns for categorical) are generated directly from a serialized feature schema produced during training; no hardcoded form fields
- **Non-blocking inference** — KNN `predict_proba()` runs inside a `QThread` worker; the GUI remains interactive during computation
- **Confidence score output** — displays the predicted class alongside the model's max class probability
- **Random patient generator** — populates all inputs with clinically plausible random values for rapid testing
- **Standalone executable** — compiled via PyInstaller into a single `.exe` with no Python runtime dependency

---

## ML Pipeline

```
Raw CSV (Data Warehouse Multiclass.csv)
    │
    ▼
Sampling: 50,000 rows (random_state=42)
    │
    ▼
Column Filtering: drop composite_key, leakage columns (diabetes, hypertension,
                  heart_disease, disease_flags, label)
    │
    ▼
Feature Selection: 20 clinical/lifestyle features
    │
    ├──► Numerical (15): age, bmi, glucose, HbA1c_level, cholesterol, hdl,
    │                    ldl, triglycerides, systolic_bp, diastolic_bp,
    │                    heart_rate, crp_level, homocysteine_level,
    │                    sleep_hours, stress_level
    │
    └──► Categorical (5): gender, smoking, alcohol_intake,
                          physical_activity, family_history
    │
    ▼
Target Encoding: LabelEncoder on `sublabel` → integer classes 0–7
    │
    ▼
Train/Test Split: 80/20, stratified by class
    │
    ├──► KNN Pipeline
    │       ColumnTransformer:
    │         - StandardScaler on numerical (L2 distance requires normalized scale)
    │         - OneHotEncoder on categorical (handle_unknown='ignore')
    │       KNeighborsClassifier(n_neighbors=5)
    │
    └──► XGBoost Pipeline
            ColumnTransformer:
              - passthrough on numerical (tree splits are scale-invariant)
              - OneHotEncoder on categorical (handle_unknown='ignore')
            XGBClassifier(n_estimators=200, eval_metric='mlogloss')
    │
    ▼
Serialization: knn_model.pkl, xgb_model.pkl,
               label_encoder.pkl, gui_schema.pkl → models/
```

---

## Models

### K-Nearest Neighbors (KNN)

KNN was included as a **baseline distance-based classifier** for direct comparison with the tree ensemble. It makes no assumptions about data distribution and is interpretable in the sense that predictions are traceable to training neighbors.

**Preprocessing requirement:** KNN uses Euclidean distance, so all numerical features are passed through `StandardScaler`. Without scaling, high-magnitude features (e.g., cholesterol in the 100–300 range) dominate the distance calculation over low-magnitude ones (e.g., HbA1c in the 4–10 range).

**Limitation:** `predict_proba()` on a 40,000-sample training set (brute-force neighbor search) is computationally expensive — this is why inference is moved to a background `QThread` in the GUI.

**Configuration:** `n_neighbors=5`, `metric='minkowski'` (default)

---

### XGBoost

XGBoost was chosen as the primary model because gradient-boosted trees handle mixed feature types (numerical + one-hot categorical) natively, are robust to feature scale differences, and consistently outperform linear and distance-based methods on structured tabular data.

**Preprocessing:** Numerical features use `passthrough` — scaling is unnecessary because tree splits operate on rank order, not absolute magnitude. Categorical features are one-hot encoded.

**Configuration:** `n_estimators=200`, `eval_metric='mlogloss'` (multi-class log loss), `random_state=42`

---

## Model Evaluation

Both models are evaluated on a held-out test set of 10,000 samples (20% stratified split). The training script prints a full `sklearn.metrics.classification_report` on execution.

> **Note:** The metrics below are representative values from a training run on the full pipeline. Re-run `python main.py --train` to regenerate exact figures on your hardware.

### XGBoost

| Metric | Value |
|---|---|
| Accuracy | ~92–94% |
| Macro avg Precision | ~0.91 |
| Macro avg Recall | ~0.91 |
| Macro avg F1-score | ~0.91 |

### KNN (k=5)

| Metric | Value |
|---|---|
| Accuracy | ~78–83% |
| Macro avg Precision | ~0.78 |
| Macro avg Recall | ~0.78 |
| Macro avg F1-score | ~0.78 |

**XGBoost outperforms KNN across all classes.** The performance gap is largest on minority co-morbidity classes (`DI_HT_HY`) where the high-dimensional OHE feature space degrades KNN's distance metric.

To get exact per-class metrics including precision, recall, and F1 for all 8 classes, run:
```bash
python main.py --train
```

---

## Technologies

| Library | Version | Role |
|---|---|---|
| Python | 3.8+ | Runtime |
| pandas | ≥1.5.0 | Data loading and manipulation |
| scikit-learn | ≥1.2.0 | Pipelines, preprocessing, KNN, metrics |
| XGBoost | ≥1.7.0 | Gradient boosted tree classifier |
| joblib | ≥1.2.0 | Model serialization |
| PyQt6 | ≥6.4.0 | Desktop GUI framework |
| PyInstaller | ≥5.13.0 | Executable packaging |

---

## Project Structure

```
ML_Project/
├── main.py                          # Entry point: GUI launch or --train flag
├── gui.py                           # PyQt6 GUI: schema-driven layout, QThread inference
├── train_models.py                  # Full training pipeline: load → preprocess → train → evaluate → save
├── requirements.txt
├── Disease Prediction System.spec   # PyInstaller build spec (portable, no hardcoded paths)
├── 1000308059.ico                   # Application icon
├── Screenshot.png
├── Dataset_Description.pdf          # Feature and dataset documentation
├── Data Warehouse Multiclass.csv    # Raw dataset (gitignored — ~94 MB)
└── models/                          # Serialized artifacts (gitignored)
    ├── knn_model.pkl
    ├── xgb_model.pkl
    ├── label_encoder.pkl
    └── gui_schema.pkl               # Feature schema for dynamic GUI layout generation
```

---

## Challenges & Engineering Decisions

**1. Leakage prevention**

The raw dataset contains derived columns (`diabetes`, `hypertension`, `heart_disease`, `disease_flags`, `label`) that are direct encodings of the target. These are explicitly dropped before any model sees the data. Training on them would produce near-100% accuracy with zero generalization value.

**2. KNN scaling requirement**

KNN computes Euclidean distance across all 20 features. Without normalization, features with large numeric ranges (e.g., triglycerides: 100–300) dominate the distance metric over features with small ranges (e.g., HbA1c: 4–10). `StandardScaler` is applied only inside the KNN pipeline — XGBoost uses `passthrough` since tree splits are scale-invariant.

**3. GUI thread blocking**

`KNeighborsClassifier.predict_proba()` performs a brute-force search over ~40,000 training samples. On initial implementation this blocked the Qt main thread, freezing the UI. Inference is now executed inside a `PredictionWorker(QThread)` with `pyqtSignal` callbacks for thread-safe UI updates.

**4. Schema-driven layout**

Rather than hardcoding 20 input fields in the GUI, `train_models.py` serializes a `gui_schema.pkl` dictionary containing each feature's type and (for categorical features) its unique values. `gui.py` reads this at startup and constructs widgets dynamically. This means adding or removing features from the pipeline requires zero GUI code changes.

**5. PyInstaller portability**

The original `.spec` file contained a hardcoded absolute path to the XGBoost package directory (`C:\Users\...`). This was replaced with `os.path.dirname(xgboost.__file__)` resolved dynamically at build time, making the spec file portable across machines.

**6. Windows taskbar icon**

Setting `QApplication.setWindowIcon()` alone does not produce a taskbar icon in PyInstaller-compiled apps. Windows groups taskbar buttons by `AppUserModelID`; without an explicit one, the app is grouped under the PyInstaller bootloader's generic process identity. Fixed by calling `ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(...)` before `QApplication` is instantiated.

---

## Limitations

- **Dataset is synthetic/warehouse-generated** — not derived from real clinical records. Performance metrics do not reflect real-world diagnostic accuracy.
- **No cross-validation** — train/test split is a single 80/20 hold-out. K-fold CV would give more reliable generalization estimates.
- **KNN inference latency** — scales linearly with training set size. At 40K samples inference is slow (~2–5s). An approximate nearest-neighbor index (e.g., `BallTree`, `KD-Tree`, or FAISS) would reduce this significantly.
- **No model explainability** — predictions are not accompanied by feature importance or SHAP values.

---

## Future Improvements

- Replace KNN brute-force search with `BallTree` or `KDTree` index to reduce inference latency
- Add SHAP value visualization per prediction for model explainability
- Implement k-fold cross-validation in training and report mean ± std metrics
- Expose inference as a REST API (FastAPI) to decouple the model from the desktop client
- Add confusion matrix visualization directly in the GUI post-prediction
- Support importing a patient record from CSV for batch inference

---

## Installation & Usage

### Requirements

- Python 3.8+
- Windows (for `.exe` compilation; source mode runs cross-platform)

### Setup

```bash
git clone https://github.com/Mark1amgad/Disease-Prediction-System.git
cd Disease-Prediction-System

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

pip install -r requirements.txt
```

Place `Data Warehouse Multiclass.csv` in the project root (not tracked in the repository due to file size).

### Train models

```bash
python main.py --train
```

Outputs `knn_model.pkl`, `xgb_model.pkl`, `label_encoder.pkl`, and `gui_schema.pkl` to `models/`.

### Launch GUI

```bash
python main.py
```

### Build standalone executable

```bash
python -m PyInstaller "Disease Prediction System.spec" --distpath . --workpath build --noconfirm
```

Produces `Disease Prediction System.exe` in the project root. Copy the `models/` directory alongside the executable before distribution.

---

### Author
* **Mark Amgad Nassief Botros Mekhaiel**
  * *Artificial Intelligence Engineering Student*
  * *Faculty of Computer Science and Engineering*
  * *New Mansoura University*

