# rbf_svm_mlflow_experiment.py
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
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, RocCurveDisplay
)

# Optional: fast param search (keeps model = RBF SVC)
try:
    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
    from sklearn.model_selection import HalvingGridSearchCV
    HAVE_HALVING = True
except Exception:
    HAVE_HALVING = False

from config import paths

# ----------------------------
# Load & clean
# ----------------------------
adult_df = pd.read_csv(paths.data_processed / "adult_income_data_merged.csv")

# Drop known unused + any all-null columns
adult_df = adult_df.drop(columns=["final_person_weight", "education"], errors="ignore")
all_null_cols = [c for c in adult_df.columns if adult_df[c].isna().all()]
if all_null_cols:
    adult_df = adult_df.drop(columns=all_null_cols)

# Target (accepts 0/1 or strings)
if adult_df["income"].dtype.kind in "ifub":  # numeric/bool
    y = adult_df["income"].astype(int)
else:
    y = adult_df["income"].apply(lambda x: 1 if x == ">50K" else 0).astype(int)

X = adult_df.drop("income", axis=1)

# Column splits
num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------
# Sparse-friendly preprocessing (faster)
# ----------------------------
SKL = Version(sklearn.__version__)
ohe_kwargs = {"handle_unknown": "ignore", "dtype": np.float32}
if SKL >= Version("1.2"):
    ohe_kwargs["sparse_output"] = True
else:
    ohe_kwargs["sparse"] = True  # legacy arg

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(with_mean=False), num_cols),  # keep sparse
        ("cat", OneHotEncoder(**ohe_kwargs), cat_cols),
    ],
    remainder="drop",
    sparse_threshold=0.3,
)

# Cache transforms across fits (helps if you grid-search below)

base_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)),
    ],
)

# ----------------------------
# (Optional) small, fast search (same model, just better C/gamma)
# ----------------------------
use_search = HAVE_HALVING  # set to False to skip and use default C=1, gamma='scale'
if use_search:
    param_grid = {
        "classifier__C": [0.5, 1.0, 2.0],
        "classifier__gamma": ["scale", 0.1, 0.01],
        # keep model intention, no feature tricks
    }
    search = HalvingGridSearchCV(
        base_pipeline,
        param_grid=param_grid,
        factor=2,
        resource="n_samples",
        max_resources="auto",
        scoring="roc_auc",
        cv=3,
        n_jobs=-1,
        verbose=0,
    )
    final_model = search
else:
    final_model = base_pipeline

# ----------------------------
# Train
# ----------------------------
mlflow.set_experiment("adult-income-rbf-svm")
mlflow.sklearn.autolog(log_models=False)

run_name = "RBF_SVM" + ("_halving" if use_search else "")
with mlflow.start_run(run_name=run_name):
    # Log setup params
    mlflow.log_params({
        "model": "SVC(rbf, probability=True)",
        "search": "HalvingGridSearchCV" if use_search else "none",
        "sklearn_version": sklearn.__version__,
        "ohe_param": "sparse_output" if SKL >= Version("1.2") else "sparse",
        "scaler_with_mean": False,
        "dropped_all_null_cols": ",".join(all_null_cols) if all_null_cols else "",
        "n_num": len(num_cols),
        "n_cat": len(cat_cols),
    })

    final_model.fit(X_train, y_train)

    if use_search:
        best = final_model.best_estimator_
        mlflow.log_params({f"best_{k}": v for k, v in final_model.best_params_.items()})
    else:
        best = final_model  # already a Pipeline

    # ----------------------------
    # Evaluate
    # ----------------------------
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]  # class 1 probabilities

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    fig_cm = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Matriz de confusión - SVM (RBF)")
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, [0, 1])
    plt.yticks(ticks, [0, 1])
    plt.ylabel("Real")
    plt.xlabel("Predicho")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    mlflow.log_figure(fig_cm, "confusion_matrix.png")
    plt.close(fig_cm)

    # ROC
    fig_roc = plt.figure()
    RocCurveDisplay.from_predictions(
        y_true=y_test,
        y_pred=y_prob,
        name=f"SVM RBF (AUC={metrics['roc_auc']:.3f})",
    )
    mlflow.log_figure(fig_roc, "roc_curve.png")
    plt.close(fig_roc)

    # Log model
    mlflow.sklearn.log_model(
        sk_model=best,
        artifact_path="model",
        input_example=X_test.iloc[:5],
        registered_model_name=None,
    )

print("✅ Listo. Abrí el UI:  mlflow ui   (http://127.0.0.1:5000)")
