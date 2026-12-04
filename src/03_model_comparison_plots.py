# Step 3: Visualization & Model Comparison Plots

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc

output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "employee_attrition_final.csv")
df = pd.read_csv(data_path)

sns.set_style("whitegrid")

# 1. Bar Chart: Classification Metrics Comparison
clf_results = pd.read_csv(os.path.join(output_dir, "classification_metrics.csv"))

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(clf_results))
width = 0.2

metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

for idx, metric in enumerate(metrics):
    ax.bar(x + idx * width, clf_results[metric], width, label=metric, color=colors[idx])

ax.set_xlabel("Models")
ax.set_ylabel("Score (0 to 1)")
ax.set_title("Classification Model Performance Comparison")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(clf_results["Model"], rotation=15)
ax.set_ylim(0, 1.1)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_classification_comparison.png"), dpi=150)
plt.close()
print("Saved 01_classification_comparison.png")

# 2. Confusion Matrices Subplots
X = df.drop(columns=["Attrition_Encoded"])
y = df["Attrition_Encoded"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf_models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()

for idx, (name, model) in enumerate(clf_models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx], cbar=False)
    axes[idx].set_title(f"{name} Confusion Matrix")
    axes[idx].set_xlabel("Predicted Label")
    axes[idx].set_ylabel("True Label")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02_confusion_matrices.png"), dpi=150)
plt.close()
print("Saved 02_confusion_matrices.png")

# 3. ROC Curves
fig, ax = plt.subplots(figsize=(8, 6))

for name, model in clf_models.items():
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.predict(X_test)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

ax.plot([0, 1], [0, 1], "k--", label="Random Chance")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves for Classification Models")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_roc_curves.png"), dpi=150)
plt.close()
print("Saved 03_roc_curves.png")

# 4. Regression Metrics Comparison Bar Chart
reg_results = pd.read_csv(os.path.join(output_dir, "regression_metrics.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# MAE & RMSE
x = np.arange(len(reg_results))
axes[0].bar(x - 0.15, reg_results["MAE"], width=0.3, label="MAE", color="salmon")
axes[0].bar(x + 0.15, reg_results["RMSE"], width=0.3, label="RMSE", color="teal")
axes[0].set_xticks(x)
axes[0].set_xticklabels(reg_results["Model"], rotation=15)
axes[0].set_ylabel("Error Value")
axes[0].set_title("Regression Errors (MAE vs RMSE)")
axes[0].legend()

# R2 Score
axes[1].bar(reg_results["Model"], reg_results["R2 Score"], color="purple", alpha=0.7)
axes[1].set_xticklabels(reg_results["Model"], rotation=15)
axes[1].set_ylabel("R2 Score")
axes[1].set_title("R2 Score by Regression Model")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "04_regression_comparison.png"), dpi=150)
plt.close()
print("Saved 04_regression_comparison.png")

print("All plots generated successfully!")
