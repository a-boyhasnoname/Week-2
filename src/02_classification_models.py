# Step 2: Classification Models
# Predicting employee attrition (Attrition_Encoded: 0 for No, 1 for Yes)

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# 1. Load dataset
data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "employee_attrition_final.csv")
df = pd.read_csv(data_path)

print("--- Step 2: Training Classification Models ---\n")

# Features and target
# Target: Attrition_Encoded
X = df.drop(columns=["Attrition_Encoded"])
y = df["Attrition_Encoded"]

# 2. Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print(f"Attrition distribution in test set:\n{y_test.value_counts()}")

# Classification algorithms required by Week 2
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree Classifier": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest Classifier": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
}

results = []
conf_matrices = {}

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    conf_matrices[name] = cm
    
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })
    
    print(f"\n{name}:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print("  Confusion Matrix:")
    print(cm)

# Save results
results_df = pd.DataFrame(results)
output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(output_dir, exist_ok=True)
results_df.to_csv(os.path.join(output_dir, "classification_metrics.csv"), index=False)

print("\n--- Summary of Classification Results ---")
print(results_df)
