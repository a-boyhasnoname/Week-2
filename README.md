# Week 2: Supervised Machine Learning Models

## Objective
1. Implement supervised learning algorithms:
   - Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor
   - Classification: Logistic Regression, Decision Tree Classifier, Random Forest Classifier, K-Nearest Neighbors (KNN)
2. Learn model training, train-test splitting, prediction, and performance evaluation metrics:
   - Regression metrics: MAE, MSE, RMSE, R² Score
   - Classification metrics: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC
3. Deliverable: Train models, compare their performance on the preprocessed dataset, generate evaluation plots, and document findings in a Word report.

## Project Structure
```
Week2-Supervised-ML-Models/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── employee_attrition_final.csv   # Preprocessed dataset from Week 1
├── src/
│   ├── 01_regression_models.py        # Predicting MonthlySalary (Linear Regression, Decision Tree, Random Forest)
│   ├── 02_classification_models.py    # Predicting Attrition (Logistic Reg, Decision Tree, Random Forest, KNN)
│   ├── 03_model_comparison_plots.py  # Performance comparison charts & confusion matrices
│   └── generate_report.py             # Generates Week2_Report.docx
├── outputs/                           # Plots and comparison metrics
└── report/
    └── Week2_Report.docx              # Submission report
```

## How to Run
```bash
python src/01_regression_models.py
python src/02_classification_models.py
python src/03_model_comparison_plots.py
python src/generate_report.py
```
