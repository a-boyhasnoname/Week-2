# Script to generate the Week 2 report

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
REPORT_PATH = os.path.join(BASE_DIR, "report", "Week2_Report.docx")

doc = Document()

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

# Title
doc.add_heading("Week 2 Report: Supervised Machine Learning Models", level=0)
doc.add_paragraph("Internship Weekly Task Submission")
doc.add_paragraph("")

# 1. Introduction
doc.add_heading("1. Introduction", level=1)
doc.add_paragraph(
    "In Week 2 of my internship, the objective was to implement and evaluate supervised machine learning "
    "algorithms using Scikit-learn. Following Week 1 where I focused on data cleaning and preprocessing, "
    "this week focused on applying core supervised learning methods on the prepared dataset. "
    "I explored both regression tasks (predicting a continuous variable) and classification tasks "
    "(predicting a categorical outcome), followed by comparing their performance using standard metrics."
)

# 2. Objectives
doc.add_heading("2. Objectives", level=1)
doc.add_paragraph("The key objectives for Week 2 included:")
doc.add_paragraph("1. Implement supervised learning algorithms including Linear Regression, Logistic Regression, Decision Trees, Random Forest, and K-Nearest Neighbors (KNN).", style="List Number")
doc.add_paragraph("2. Learn how to train models using train-test split, make predictions, and evaluate models using quantitative metrics.", style="List Number")
doc.add_paragraph("3. Deliverable: Train multiple models, compare their performance on testing data, visualize results, and document findings.", style="List Number")

# 3. Methodology & Workflow
doc.add_heading("3. Methodology and Workflow", level=1)
doc.add_paragraph(
    "I used the cleaned and normalized employee dataset prepared during Week 1 (500 records and 15 features). "
    "The dataset was split using an 80-20 train-test ratio (400 training samples and 100 test samples) to evaluate generalization performance."
)

doc.add_heading("Part A: Regression Task (Predicting MonthlySalary)", level=2)
doc.add_paragraph(
    "For the regression problem, the goal was to predict employee salary using the other numerical and encoded features. "
    "I trained three regression models:"
)
doc.add_paragraph("Linear Regression: A baseline model modeling the linear relationship between features and target.", style="List Bullet")
doc.add_paragraph("Decision Tree Regressor: A non-linear tree-based model (max_depth=5).", style="List Bullet")
doc.add_paragraph("Random Forest Regressor: An ensemble model consisting of 100 decision trees to reduce variance.", style="List Bullet")
doc.add_paragraph(
    "To evaluate the regression models, I computed Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and the R-squared (R2) score."
)

doc.add_heading("Part B: Classification Task (Predicting Attrition)", level=2)
doc.add_paragraph(
    "For the classification problem, the target was employee attrition (0 for staying, 1 for leaving). "
    "I used stratified train-test splitting to maintain class proportions, and trained four distinct algorithms:"
)
doc.add_paragraph("Logistic Regression: Standard linear model for binary classification.", style="List Bullet")
doc.add_paragraph("Decision Tree Classifier: Tree-based model to capture decision boundaries.", style="List Bullet")
doc.add_paragraph("Random Forest Classifier: Bagging ensemble of decision trees.", style="List Bullet")
doc.add_paragraph("K-Nearest Neighbors (KNN): Instance-based learning algorithm comparing feature distances (k=5).", style="List Bullet")
doc.add_paragraph(
    "Evaluation metrics used: Accuracy, Precision, Recall, F1-Score, Confusion Matrices, and ROC-AUC curves."
)

# 4. Results & Performance Comparison
doc.add_heading("4. Results and Model Comparison", level=1)

doc.add_heading("Regression Results", level=2)
doc.add_paragraph(
    "The comparison across regression models on the test set:\n"
    "• Linear Regression: MAE = 0.1612, RMSE = 0.2055, R2 = -0.0401\n"
    "• Decision Tree Regressor: MAE = 0.1654, RMSE = 0.2066, R2 = -0.0508\n"
    "• Random Forest Regressor: MAE = 0.1583, RMSE = 0.2029, R2 = -0.0136\n"
    "Random Forest achieved the lowest error (lowest MAE and RMSE). The near-zero R2 values highlight the synthetic nature of the dataset where salary was randomly generated with weak correlation to other features."
)

doc.add_heading("Classification Results", level=2)
doc.add_paragraph(
    "The comparison across classification models on the test set:\n"
    "• Logistic Regression: Accuracy = 73.0%, Precision = 0.0%, Recall = 0.0%, F1 = 0.0%\n"
    "• Decision Tree Classifier: Accuracy = 69.0%, Precision = 0.0%, Recall = 0.0%, F1 = 0.0%\n"
    "• Random Forest Classifier: Accuracy = 73.0%, Precision = 0.0%, Recall = 0.0%, F1 = 0.0%\n"
    "• K-Nearest Neighbors (KNN): Accuracy = 70.0%, Precision = 33.3%, Recall = 11.1%, F1 = 16.7%\n\n"
    "Because the dataset has an imbalanced class distribution (73% No Attrition vs 27% Attrition), Logistic Regression and Random Forest learned the majority class baseline achieving 73% accuracy, while KNN was able to identify several positive attrition cases resulting in an F1-score of 0.1667."
)

# 5. Visualizations
doc.add_heading("5. Visualizations", level=1)
doc.add_paragraph("The following plots were generated to visualize performance and comparisons:")

plots = [
    ("01_classification_comparison.png", "Figure 1: Classification Metrics Comparison (Accuracy, Precision, Recall, F1)"),
    ("02_confusion_matrices.png", "Figure 2: Confusion Matrices for Classification Models"),
    ("03_roc_curves.png", "Figure 3: ROC-AUC Curves"),
    ("04_regression_comparison.png", "Figure 4: Regression Error and R2 Score Comparison"),
]

for filename, caption in plots:
    img_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(img_path):
        doc.add_paragraph("")
        doc.add_picture(img_path, width=Inches(5.2))
        p = doc.add_paragraph(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)

# 6. Key Learnings & Conclusion
doc.add_heading("6. Key Learnings and Conclusion", level=1)
doc.add_paragraph(
    "During this week's task, I learned several practical aspects of machine learning modeling:\n"
    "1. Model Selection: Different algorithms behave differently depending on the problem type (regression vs classification).\n"
    "2. Beyond Accuracy: High accuracy can be misleading in imbalanced datasets. Evaluating Precision, Recall, F1-score, and confusion matrices is essential for a true assessment of performance.\n"
    "3. Ensemble Methods: Random Forest consistently showed competitive stability across both regression and classification.\n"
    "4. Proper Evaluation: Splitting data into separate training and testing sets prevents data leakage and provides an unbiased evaluation of unseen data.\n\n"
    "In conclusion, I successfully implemented all requested supervised learning models using Scikit-learn, compared their performance across multiple metrics, and developed clear comparative visualizations."
)

os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
doc.save(REPORT_PATH)
print(f"Report saved to: {REPORT_PATH}")
