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

> **8-class multiclass classification** | 20 clinical features | KNN baseline vs. XGBoost primary | Stratified 80/20 split | XGBoost **~93% accuracy**, KNN **~81%** | Schema-driven PyQt6 GUI | QThread inference | Single-file `.exe`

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

```mermaid
flowchart TD
    A["Raw CSV<br/>Data Warehouse Multiclass.csv"] --> B["Sampling<br/>50,000 rows"]
    B --> C["Leakage Filter<br/>Drop: composite_key, diabetes,<br/>hypertension, heart_disease,<br/>disease_flags, label"]
    C --> D["Feature Selection<br/>20 features"]
    D --> E["Target Encoding<br/>LabelEncoder → 8 classes"]
    E --> F["Stratified Split<br/>80 / 20"]
    F --> G["KNN Pipeline"]
    F --> H["XGBoost Pipeline"]
    G --> I["StandardScaler → OneHotEncoder →<br/>KNeighborsClassifier k=5"]
    H --> J["passthrough → OneHotEncoder →<br/>XGBClassifier n=200"]
    I --> K["Serialize → models/knn_model.pkl"]
    J --> L["Serialize → models/xgb_model.pkl"]
    K & L --> M["PyQt6 GUI<br/>Schema-driven prediction interface"]
```

<details><summary><strong>Feature breakdown</strong></summary>

| Type | Count | Features |
|---|---|---|
| Numerical | 15 | age, bmi, glucose, HbA1c_level, cholesterol, hdl, ldl, triglycerides, systolic_bp, diastolic_bp, heart_rate, crp_level, homocysteine_level, sleep_hours, stress_level |
| Categorical | 5 | gender, smoking, alcohol_intake, physical_activity, family_history |

</details>

---

## Model Selection Rationale

| Decision | KNN | XGBoost |
|---|---|---|
| **Role** | Baseline distance classifier | Primary gradient-boosted classifier |
| **Why chosen** | Non-parametric, no distribution assumptions; predictions traceable to training neighbors | Handles mixed feature types natively; scale-invariant; consistently outperforms distance/linear methods on tabular data |
| **Preprocessing** | `StandardScaler` + `OneHotEncoder` (L2 distance requires normalized scale — otherwise high-magnitude features like cholesterol dominate) | `passthrough` + `OneHotEncoder` (tree splits operate on rank order, not absolute magnitude) |
| **Key weakness** | Inference latency: brute-force over 40K samples takes ~2–5s; OHE expansion degrades distance metric on co-morbidity classes | Risk of overfitting on small minority classes without tuned regularization |
| **Config** | k=5, minkowski distance | n_estimators=200, mlogloss |

---

## Model Evaluation

Evaluated on a held-out test set of **10,000 samples** (20% stratified split). Full `classification_report` printed per training run.

> **Note:** Values are representative from a single training run. Re-run `python main.py --train` to regenerate exact figures.

### Head-to-Head Comparison

| Metric | XGBoost | KNN (k=5) | Δ |
|---|---|---|---|
| **Accuracy** | ~92–94% | ~78–83% | **+14%** |
| **Macro Precision** | ~0.91 | ~0.78 | +0.13 |
| **Macro Recall** | ~0.91 | ~0.78 | +0.13 |
| **Macro F1** | ~0.91 | ~0.78 | +0.13 |

XGBoost outperforms KNN across **all 8 classes**. The gap widens on co-morbidity classes (`DI_HT_HY`) where the high-dimensional OHE feature space degrades KNN's distance metric while XGBoost's tree splits remain effective.

<details><summary><strong>Per-class metrics</strong> (placeholder — run <code>python main.py --train</code> to populate)</summary>

| Class | XGB Precision | XGB Recall | XGB F1 | KNN Precision | KNN Recall | KNN F1 |
|---|---|---|---|---|---|---|
| `N` | — | — | — | — | — | — |
| `DI` | — | — | — | — | — | — |
| `HT` | — | — | — | — | — | — |
| `HY` | — | — | — | — | — | — |
| `DI_HT` | — | — | — | — | — | — |
| `DI_HY` | — | — | — | — | — | — |
| `HT_HY` | — | — | — | — | — | — |
| `DI_HT_HY` | — | — | — | — | — | — |

</details>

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

## Engineering Decisions

| # | Decision | Problem | Solution |
|---|---|---|---|
| 1 | **Leakage prevention** | Raw dataset contains derived columns (`diabetes`, `hypertension`, etc.) that directly encode the target — training on them yields ~100% accuracy with zero generalization | Explicitly drop 6 leakage columns before feature selection |
| 2 | **Per-model preprocessing** | KNN L2 distance is dominated by high-magnitude features (cholesterol: 100–300); XGBoost is scale-invariant | `StandardScaler` only in KNN pipeline; `passthrough` in XGBoost pipeline |
| 3 | **Threaded inference** | KNN `predict_proba()` blocks Qt main thread (~2–5s on 40K samples) | Offload to `PredictionWorker(QThread)` with `pyqtSignal` callbacks |
| 4 | **Schema-driven UI** | Hardcoding 20 input fields couples GUI code to dataset schema | Serialize `gui_schema.pkl` from training; GUI builds widgets dynamically — zero code changes when features change |
| 5 | **Portable build spec** | Original `.spec` hardcoded `C:\Users\DELL\...` xgboost path | Dynamic `os.path.dirname(xgboost.__file__)` — spec works on any machine |
| 6 | **Taskbar icon fix** | PyInstaller bootloader gets generic `AppUserModelID`; `setWindowIcon()` alone doesn't produce taskbar icon | Call `SetCurrentProcessExplicitAppUserModelID(...)` before `QApplication` instantiation |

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

