# Customer Churn Prediction System
### Assessment 4 – Artificial Intelligence and Machine Learning
**Company:** Digitivity Solutions

---

## Project Overview

This project builds a complete **Customer Churn Prediction System** using the Telco Customer Churn dataset (IBM/Kaggle). It identifies customers likely to cancel their service and provides actionable business recommendations to retain them.

**Churn** = A customer stopping their relationship with the business (cancelling subscription, closing account, etc.)

---

## Project Structure

```
churn_assessment/
│
├── churn_prediction.ipynb          ← Main Jupyter Notebook (all code)
├── telco_churn_dataset.csv         ← Dataset (Telco Customer Churn)
├── model_comparison_results.csv    ← Generated model metrics (after running)
├── model_comparison_summary.md     ← Written model comparison report
├── README.md                       ← This file
│
└── Visualizations (generated on run):
    ├── viz_churn_distribution.png
    ├── viz_correlation_heatmap.png
    ├── viz_distributions.png
    ├── viz_model_comparison.png
    ├── viz_confusion_matrices.png
    ├── viz_feature_importance.png
    ├── viz_risk_scores.png
    ├── viz_shap_importance.png
    └── viz_shap_beeswarm.png
```

---

## Setup & Installation

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab

### Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter
```

### Run the Notebook
```bash
jupyter notebook churn_prediction.ipynb
```
Then run all cells from top to bottom (Kernel → Restart & Run All).

---

## Dataset

**Source:** Telco Customer Churn — IBM Sample Dataset (Kaggle)  
**Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
**Size:** 7,043 rows × 21 columns  

| Column | Description |
|--------|-------------|
| tenure | Months the customer has been with the company |
| MonthlyCharges | Monthly fee charged |
| TotalCharges | Total amount charged |
| Contract | Type: Month-to-month / One year / Two year |
| Churn | Target variable: Yes / No |

---

## Models Used

| Model | Purpose |
|-------|---------|
| Logistic Regression | Baseline — simple & explainable |
| Random Forest | Ensemble — handles complex patterns |
| XGBoost | Gradient boosting — strong on imbalanced classes |

---

## Unique Features

1. **Churn Risk Scoring (0–100%)** — Risk tier: Low / Medium / High
2. **Smart Rule Engine** — IF/ELSE logic with business recommendations
3. **SHAP Explainability** — Why does the model predict churn?
4. **Interactive Predictor** — Input any customer → get instant prediction

---

## Results Summary

The following results were obtained after training on an 80/20 train-test split with `random_state=42` and `stratify=y`. All features were scaled using `StandardScaler`.

| Model | Accuracy | F1 Score | Precision | Recall | ROC-AUC | Cross-Val (5-fold) |
|-------|----------|----------|-----------|--------|---------|-------------------|
| Logistic Regression | 74.17% | 0.6200 | 0.5086 | 0.7941 | **0.8465** | 0.7532 |
| **Random Forest** | **76.86%** | **0.6304** | **0.5472** | **0.7433** | 0.8425 | **0.7742** |
| XGBoost | 76.30% | 0.6187 | 0.5398 | 0.7246 | 0.8376 | 0.7625 |

**Key observations:**
- **Random Forest** achieves the best overall Accuracy (76.86%), F1 Score (0.6304), and Cross-Validation score (0.7742)
- **Logistic Regression** leads on ROC-AUC (0.8465) and Recall (0.7941), making it strongest at catching actual churners
- **XGBoost** performs competitively but does not rank first on any single metric in this run
- High Recall on Logistic Regression (0.79) means it misses fewer real churn cases — important for retention campaigns

---

## Author
**[Nekilesh_M_2303717674421029]**  
Assessment 4 — AI & Machine Learning  
Digitivity Solutions Selection Assessment
