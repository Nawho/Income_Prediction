from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
)
import matplotlib.pyplot as plt
import pandas as pd
from config import paths

adult_df = pd.read_csv(paths.data_processed / "adult_income_data_merged.csv")

adult_df.drop(columns=["final_person_weight", "education"], inplace=True)

X = adult_df.drop("income", axis=1)
y = adult_df["income"]

# Separar columnas según tipo de dato
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# Dividir en entrenamiento y test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Tamaño entrenamiento: {X_train.shape}")
print(f"Tamaño test: {X_test.shape}")

# ============================================================
# 2. Pipeline de preprocesamiento
# ============================================================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)

# ============================================================
# 3. Modelo SVM
# ============================================================
svm_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", SVC(kernel="rbf", C=1, gamma="scale", probability=True))
])

# Entrenar modelo
print("\nEntrenando modelo SVM...")
svm_pipeline.fit(X_train, y_train)
print("✅ Entrenamiento completado.")

# ============================================================
# 4. Evaluación del modelo
# ============================================================
y_pred = svm_pipeline.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\n🔍 Accuracy: {acc:.4f}\n")
print("Reporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))

# ============================================================
# 5. Matriz de confusión
# ============================================================
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["<=50K", ">50K"]).plot(cmap="Blues")
plt.title("Matriz de confusión - SVM")
plt.show()

# ============================================================
# 6. Curva ROC
# ============================================================
y_prob = svm_pipeline.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"SVM (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("Curva ROC - SVM")
plt.xlabel("Tasa de falsos positivos (FPR)")
plt.ylabel("Tasa de verdaderos positivos (TPR)")
plt.legend()
plt.show()
