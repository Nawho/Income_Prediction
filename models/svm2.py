# fast_adult_mlflow_dropin_binary.py
from __future__ import annotations

import mlflow, mlflow.sklearn
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from packaging.version import Version

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, RocCurveDisplay
)

from config import paths

# ----------------------------
# Data
# ----------------------------
adult_df = pd.read_csv(paths.data_processed / "adult_income_data_merged.csv")
adult_df = adult_df.drop(columns=["final_person_weight", "education"], errors="ignore")

# Ensure binary int labels 0/1
adult_df["income"] = adult_df["income"].astype(int)

X = adult_df.drop("income", axis=1)
y = adult_df["income"]  # already 0/1

num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# Version guards (sklearn)
# ----------------------------
SKL = Version(sklearn.__version__)

# OneHotEncoder: sparse_output (>=1.2) vs sparse (<1.2)
ohe_kwargs = {"handle_unknown": "ignore"}
if SKL >= Version("1.2"):
    ohe_kwargs["sparse_output"] = True
else:
    ohe_kwargs["sparse"] = True  # legacy arg

# Build sparse-friendly preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(with_mean=False), num_cols),
        ("cat", OneHotEncoder(**ohe_kwargs), cat_cols),
    ],
    remainder="drop",
    sparse_threshold=0.3,
)

def make_calibrated_linear_svc(C: float = 1.0, cv: int = 3) -> CalibratedClassifierCV:
    base = LinearSVC(C=C, loss="hinge", random_state=42)
    if SKL >= Version("1.4"):
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)
    else:
        return CalibratedClassifierCV(base_estimator=base, method="sigmoid", cv=cv)

# ----------------------------
# Pipeline (with caching)
# ----------------------------
clf = make_calibrated_linear_svc(C=1.0, cv=3)

pipe = Pipeline(
    steps=[("preprocessor", preprocessor), ("clf", clf)],
)

# ----------------------------
# MLflow
# ----------------------------
mlflow.set_experiment("adult-income-fast")
mlflow.sklearn.autolog(log_models=False)

with mlflow.start_run(run_name="LinearSVC+Calibrated_binary"):
    mlflow.log_params({
        "model": "LinearSVC+Calibrated(sigmoid)",
        "cv": 3,
        "C": 1.0,
        "sklearn_version": sklearn.__version__,
        "ohe_param": "sparse_output" if SKL >= Version("1.2") else "sparse",
        "scaler_with_mean": False,
        "sparse_threshold": 0.3,
        "target_binary": True,
    })

    # Train
    pipe.fit(X_train, y_train)

    # Predict
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]  # probabilities for class 1

    # Metrics (no mapping needed)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    # Confusion Matrix figure (labels 0/1)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig_cm = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix - LinearSVC (Calibrated)")
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, [0, 1])
    plt.yticks(ticks, [0, 1])
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    mlflow.log_figure(fig_cm, "confusion_matrix.png")
    plt.close(fig_cm)

    # ROC figure
    fig_roc = plt.figure()
    RocCurveDisplay.from_predictions(
        y_true=y_test,
        y_pred=y_prob,
        name=f"LinearSVC+Calibrated (AUC={metrics['roc_auc']:.3f})",
    )
    mlflow.log_figure(fig_roc, "roc_curve.png")
    plt.close(fig_roc)

    # Log the model with signature & example
    mlflow.sklearn.log_model(
        sk_model=pipe,
        artifact_path="model",
        input_example=X_test.iloc[:5],
        registered_model_name=None,
    )

print("✅ Done. Launch MLflow UI with:  mlflow ui  (http://127.0.0.1:5000)")
