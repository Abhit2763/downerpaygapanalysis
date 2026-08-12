"""
Part 1.3 Data Analysis - Model Training and Evaluation
Models: SVM (Support Vector Machine) and Neural Network (MLP)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

X = pd.read_csv("X_features.csv")
y = pd.read_csv("y_target.csv").squeeze()

# Train/test split (stratified to preserve class balance in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# Scale features (important for SVM and MLP, both distance/gradient based)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}

# ---------------- SVM ----------------
svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
svm_proba = svm.predict_proba(X_test_scaled)[:, 1]

results["SVM"] = {
    "accuracy": accuracy_score(y_test, svm_pred),
    "precision": precision_score(y_test, svm_pred),
    "recall": recall_score(y_test, svm_pred),
    "f1": f1_score(y_test, svm_pred),
    "roc_auc": roc_auc_score(y_test, svm_proba),
    "confusion_matrix": confusion_matrix(y_test, svm_pred),
}

# ---------------- Neural Network (MLP) ----------------
mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
mlp.fit(X_train_scaled, y_train)
mlp_pred = mlp.predict(X_test_scaled)
mlp_proba = mlp.predict_proba(X_test_scaled)[:, 1]

results["Neural Network (MLP)"] = {
    "accuracy": accuracy_score(y_test, mlp_pred),
    "precision": precision_score(y_test, mlp_pred),
    "recall": recall_score(y_test, mlp_pred),
    "f1": f1_score(y_test, mlp_pred),
    "roc_auc": roc_auc_score(y_test, mlp_proba),
    "confusion_matrix": confusion_matrix(y_test, mlp_pred),
}

# ---------------- Print results ----------------
print("\n" + "=" * 50)
for name, r in results.items():
    print(f"\n{name}")
    print(f"  Accuracy:  {r['accuracy']:.3f}")
    print(f"  Precision: {r['precision']:.3f}")
    print(f"  Recall:    {r['recall']:.3f}")
    print(f"  F1-score:  {r['f1']:.3f}")
    print(f"  ROC-AUC:   {r['roc_auc']:.3f}")
    print(f"  Confusion Matrix:\n{r['confusion_matrix']}")

# ---------------- Plot confusion matrices ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (name, r) in zip(axes, results.items()):
    sns.heatmap(r["confusion_matrix"], annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Outside range", "In target range"],
                yticklabels=["Outside range", "In target range"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
print("\nSaved confusion_matrices.png")

# ---------------- Plot metric comparison bar chart ----------------
metrics_df = pd.DataFrame({
    name: {k: v for k, v in r.items() if k != "confusion_matrix"}
    for name, r in results.items()
}).T
metrics_df.to_csv("model_metrics.csv")
print("\nSaved model_metrics.csv")
print(metrics_df)

fig, ax = plt.subplots(figsize=(8, 5))
metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot(kind="bar", ax=ax)
ax.set_title("Model Performance Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("metric_comparison.png", dpi=150)
print("Saved metric_comparison.png")
