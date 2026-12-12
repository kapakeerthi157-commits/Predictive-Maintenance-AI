
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "predictive_maintenance_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"

NUMERIC_FEATURES = FEATURES[1:]
CATEGORICAL_FEATURES = ["Type"]


def load_dataset():
    candidates = [
        DATA_DIR / "ai4i2020.csv",
        DATA_DIR / "ai4i2020_clean.csv",
        DATA_DIR / "ai4i2020_original.csv",
    ]

    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)

            if all(c in df.columns for c in FEATURES + [TARGET]):
                print(f"Dataset loaded: {path.name}")
                return df

    raise FileNotFoundError(
        "Could not find a CSV containing the six required features "
        "and Machine failure. Check the dataset folder."
    )


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision_failure": round(
            float(precision_score(y_true, predictions, zero_division=0)), 4
        ),
        "recall_failure": round(
            float(recall_score(y_true, predictions, zero_division=0)), 4
        ),
        "f1_failure": round(
            float(f1_score(y_true, predictions, zero_division=0)), 4
        ),
        "f2_failure": round(
            float(fbeta_score(y_true, predictions, beta=2, zero_division=0)), 4
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["No failure", "Failure"],
            output_dict=True,
            zero_division=0
        )
    }


def main():
    print("\nPREDICTIVE MAINTENANCE AI - MODEL TRAINING")
    print("=" * 55)

    df = load_dataset()

    df = df[FEATURES + [TARGET]].copy()
    df = df.drop_duplicates()
    df = df.dropna()

    df["Type"] = df["Type"].astype(str)
    df[TARGET] = df[TARGET].astype(int)

    X = df[FEATURES]
    y = df[TARGET]

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both classes 0 and 1.")

    # 70% training, 10% validation, 20% final testing.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.125,
        random_state=42,
        stratify=y_train_val
    )

    print(f"Total rows: {len(df)}")
    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Testing rows: {len(X_test)}")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                StandardScaler(),
                NUMERIC_FEATURES
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=2
            )
        )
    ])

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    # Tune threshold on validation data only.
    validation_probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.5
    best_f2 = -1

    for threshold in np.arange(0.05, 0.96, 0.01):
        predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        score = fbeta_score(
            y_val,
            predictions,
            beta=2,
            zero_division=0
        )

        if score > best_f2:
            best_f2 = score
            best_threshold = float(threshold)

    print(f"\nSelected validation threshold: {best_threshold:.2f}")
    print(f"Validation F2-score: {best_f2:.4f}")

    # Evaluate once on untouched test data.
    test_probabilities = model.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(
        y_test,
        test_probabilities,
        best_threshold
    )

    metrics["roc_auc"] = round(
        float(roc_auc_score(y_test, test_probabilities)), 4
    )

    metadata = {
        "rows_used": int(len(df)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "accuracy": metrics["accuracy"],
        "precision_failure": metrics["precision_failure"],
        "recall_failure": metrics["recall_failure"],
        "f1_failure": metrics["f1_failure"],
        "f2_failure": metrics["f2_failure"],
        "roc_auc": metrics["roc_auc"],
        "threshold": metrics["threshold"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": metrics["classification_report"],
        "algorithm": "Random Forest (300 trees, balanced_subsample)",
        "target": TARGET,
        "features": FEATURES,
        "dataset": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "note": (
            "Threshold selected using validation data. "
            "Final metrics use an untouched stratified test set. "
            "Performance is not a guarantee of real-world results."
        )
    }

    joblib.dump(model, MODEL_PATH)

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nFINAL TEST RESULTS")
    print("=" * 55)
    print(json.dumps(metadata, indent=2))

    print("\nMODEL SAVED:")
    print(MODEL_PATH)

    print("\nMETADATA SAVED:")
    print(METADATA_PATH)

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
