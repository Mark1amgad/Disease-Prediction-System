# 🩺 Disease Prediction System: KNN vs XGBoost

A modern, highly responsive, dark-themed PyQt6 graphical desktop application that utilizes machine learning classifiers (K-Nearest Neighbors and XGBoost) to perform real-time disease diagnostic simulations based on patient medical traits.

---

## 📸 Screenshot

![Disease Prediction System GUI](Screenshot.png)

---

## 🌟 Key Features

*   **Dual Predictive Engines**: Toggle seamlessly between **K-Nearest Neighbors (KNN)** (distance-based, optimized with standardized scaling) and **XGBoost** (gradient-boosted trees, optimized for categorical/non-linear traits).
*   **Dynamic UI Layout Generation**: The interface dynamically builds inputs (numerical spinboxes and categorical dropdowns) based on the dataset schema extracted during model training.
*   **One-Click Diagnostic Simulations**: Provides instant diagnostic predictions (Negative/Normal vs Positive with specific disease sublabel classification).
*   **"Random Patient" Generator**: Effortlessly populate inputs with statistically randomized medical data for immediate testing and verification.
*   **Standalone Executable (`.exe`)**: Packaged into a clean, single-binary desktop app that launches instantly without any command-line usage or Python dependencies installed locally.

---

## 📊 Technical Architecture & Models

```mermaid
graph TD
    A[Data Warehouse Multiclass.csv] -->|preprocess| B[train_models.py]
    B -->|fit & evaluate| C[KNN Pipeline]
    B -->|fit & evaluate| D[XGBoost Pipeline]
    C -->|serialize| E[models/knn_model.pkl]
    D -->|serialize| F[models/xgb_model.pkl]
    B -->|serialize schema| G[models/gui_schema.pkl]
    E & F & G -->|load| H[gui.py / Desktop App]
```

### 🧠 Model Specifications
1.  **K-Nearest Neighbors (KNN)**:
    *   **Pre-processing**: Scaled through `StandardScaler` for continuous numerical features and encoded with `OneHotEncoder` for categorical factors, combined in a scikit-learn `Pipeline`.
    *   **Configuration**: 5 neighbors ($k=5$), distance-based classification.
2.  **XGBoost Classifier**:
    *   **Pre-processing**: Passthrough for numerical traits and one-hot encoding for categorical variables.
    *   **Configuration**: 200 estimators, multi-class log-loss evaluation metric.

---

## 🚀 Getting Started

### Prerequisites

*   **Python 3.8+**
*   **Windows OS** (for PyInstaller executable generation)

### Installation (Source Mode)

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <your-repository-url>
   cd ML_Project
   ```

2. (Optional) Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   ```

3. Install the dependencies listed in `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

4. Place your raw dataset file (`Data Warehouse Multiclass.csv`) in the root directory.

---

## 🖥️ Usage

### Running the Desktop GUI App
Start the PyQt6 interface directly with:
```bash
python main.py
```

### Training the Machine Learning Models
To retrain the KNN and XGBoost classifiers on the dataset and regenerate the pickle serialized files:
```bash
python main.py --train
```

---

## 📦 Bundling Standalone Executable (`.exe`)

You can compile this PyQt6 project into a single, clean `.exe` application with no console background window.

1. Install PyInstaller:
   ```bash
   pip install pyinstaller
   ```

2. Compile using the optimized script packaging setup:
   ```bash
   pyinstaller --noconsole --onefile --name "Disease Prediction System" --clean main.py
   ```

3. Locate your compiled executable in the `dist/` directory. Copy the `models/` directory alongside `Disease Prediction System.exe` so the application can load your saved model weights.
   ```text
   dist/
   ├── Disease Prediction System.exe
   └── models/
       ├── gui_schema.pkl
       ├── knn_model.pkl
       ├── label_encoder.pkl
       └── xgb_model.pkl
   ```

4. Double-click `Disease Prediction System.exe` to run the application immediately!

---

## 🔒 Version Control & Safety Audit

The project features a tailored `.gitignore` to prevent accidental commits of large datasets and model files to GitHub:
*   `Data Warehouse Multiclass.csv` (94.1 MB) - **Ignored** (exceeds standard limits).
*   `models/*.pkl` (approx. 14 MB total binary files) - **Ignored** (binary weights).
*   `__pycache__/` and build artifacts (`build/`, `dist/`) - **Ignored**.
*   `*.spec` - **Tracked** (portable build configuration for the project).

---

## 🛠️ Main Modules

*   `main.py`: Central entry point. Orchestrates GUI launch or model retraining via command-line arguments.
*   `train_models.py`: Machine learning training pipeline. Loads the multiclass data, handles stratified splits, builds ML pre-processing pipelines, trains KNN/XGBoost, displays classification reports, and outputs model pickle files.
*   `gui.py`: Interactive desktop GUI designed with modern, styling configurations in PyQt6. Employs a dynamic layout builder that reads feature schemas and displays prediction results with responsive, clean color states.
*   `Dataset_Description.pdf`: Academic documentation providing granular insights on columns, clinical parameters, and features included in the patient warehouse.

---

### 👤 Author
* **Mark Amgad Nassief Botros Mekhaiel**
  * *Artificial Intelligence Engineering Student*
  * *Faculty of Computer Science and Engineering*
  * *New Mansoura University*
