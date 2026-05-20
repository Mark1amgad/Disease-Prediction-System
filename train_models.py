"""
Disease Prediction Model Training Module

This module handles all ML logic: data loading, preprocessing, model creation,
training, evaluation, and saving.
"""

import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score


# =====================
# Configuration
# =====================
CSV_FILENAME = "Data Warehouse Multiclass.csv"
SAMPLE_SIZE = 50000
RANDOM_STATE = 42
TEST_SIZE = 0.2

COLUMNS_TO_DROP = [
    "composite_key",
    "diabetes",
    "hypertension",
    "heart_disease",
    "disease_flags",
    "label"
]

FEATURES_20 = [
    "age", "gender", "bmi", "glucose", "HbA1c_level",
    "cholesterol", "hdl", "ldl", "triglycerides",
    "systolic_bp", "diastolic_bp", "heart_rate",
    "crp_level", "homocysteine_level", "smoking",
    "alcohol_intake", "physical_activity", "sleep_hours",
    "family_history", "stress_level"
]

TARGET_COLUMN = "sublabel"


def get_base_dir():
    """Get the base directory of this script."""
    return os.path.dirname(os.path.abspath(__file__))


def load_and_prepare_data():
    """
    Load CSV data and prepare features/target.

    Returns:
        tuple: (X DataFrame, y encoded array, label_encoder, df_raw)
    """
    csv_path = os.path.join(get_base_dir(), CSV_FILENAME)
    print("Loading data...")
    df = pd.read_csv(csv_path)
    df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    # Drop leakage/irrelevant columns
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")

    # Split features and target
    X = df[FEATURES_20]
    y_raw = df[TARGET_COLUMN]

    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y, label_encoder, df


def build_models(X):
    """
    Build KNN and XGBoost pipelines based on column types.

    Args:
        X: Feature DataFrame

    Returns:
        tuple: (knn_pipeline, xgb_pipeline, num_cols, cat_cols)
    """
    # Detect column types
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    print(f"Numerical features: {len(num_cols)}")
    print(f"Categorical features: {len(cat_cols)}")

    # KNN pipeline (requires scaling so that all features have the same range and the distance between features is the same)
    preprocess_knn = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    knn_pipeline = Pipeline([
        ("preprocess", preprocess_knn),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ])

    # XGBoost pipeline (no scaling needed because XGBoost handles feature scaling internally)
    preprocess_xgb = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    xgb_pipeline = Pipeline([
        ("preprocess", preprocess_xgb),
        ("model", XGBClassifier(
            n_estimators=200,  # Number of trees
            random_state=RANDOM_STATE,
            eval_metric='mlogloss' # Evaluation metric
        ))
    ])

    return knn_pipeline, xgb_pipeline, num_cols, cat_cols


def train_and_evaluate():
    """
    Main training function: loads data, builds models, trains, evaluates, and saves.

    Returns:
        dict: Trained models and metadata
    """
    # Load and prepare data
    X, y, label_encoder, df = load_and_prepare_data()

    # Split data (stratified for class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y  # stratified sampling ensures that the proportion of each class in the training and testing sets is the same as in the original dataset
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Build models
    knn_model, xgb_model, num_cols, cat_cols = build_models(X)

    # Train models
    print("\nTraining KNN...")
    knn_model.fit(X_train, y_train)

    print("Training XGBoost...")
    xgb_model.fit(X_train, y_train)

    # Evaluate
    target_names = label_encoder.classes_

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)

    knn_pred = knn_model.predict(X_test)
    print("\n=== KNN ===")
    print("Accuracy:", accuracy_score(y_test, knn_pred))
    print(classification_report(y_test, knn_pred, target_names=target_names))

    xgb_pred = xgb_model.predict(X_test)
    print("\n=== XGBoost ===")
    print("Accuracy:", accuracy_score(y_test, xgb_pred))
    print(classification_report(y_test, xgb_pred, target_names=target_names))

    # Save models
    models_dir = os.path.join(get_base_dir(), "models")
    os.makedirs(models_dir, exist_ok=True)

    print("\nSaving models...")
    joblib.dump(knn_model, os.path.join(models_dir, "knn_model.pkl"))
    joblib.dump(xgb_model, os.path.join(models_dir, "xgb_model.pkl"))
    joblib.dump(label_encoder, os.path.join(models_dir, "label_encoder.pkl"))

    # Save schema for GUI
    schema = {}
    for col in num_cols:
        schema[col] = {"type": "numeric"}
    for col in cat_cols:
        schema[col] = {
            "type": "categorical",
            "values": df[col].dropna().astype(str).unique().tolist()
        }
    joblib.dump(schema, os.path.join(models_dir, "gui_schema.pkl"))

    print(f"Models saved to '{models_dir}' directory")

    return {
        "knn_model": knn_model,
        "xgb_model": xgb_model,
        "label_encoder": label_encoder,
        "num_cols": num_cols,
        "cat_cols": cat_cols
    }


if __name__ == "__main__":
    train_and_evaluate()
