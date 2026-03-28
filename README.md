# 🔮 Customer Churn Prediction System
### Assessment 4 – Artificial Intelligence and Machine Learning
**Company:** Digitivity Solutions

---

## 📌 Project Overview

This project builds a complete **Customer Churn Prediction System** using the Telco Customer Churn dataset (IBM/Kaggle). It identifies customers likely to cancel their service and provides actionable business recommendations to retain them.

**Churn** = A customer stopping their relationship with the business (cancelling subscription, closing account, etc.)

---

## 📁 Project Structure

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

## 🛠️ Setup & Installation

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

## 📊 Dataset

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

## 🤖 Models Used

| Model | Purpose |
|-------|---------|
| Logistic Regression | Baseline — simple & explainable |
| Random Forest | Ensemble — handles complex patterns |
| XGBoost | Gradient boosting — highest accuracy |

---

## ✨ Unique Features

1. **🎯 Churn Risk Scoring (0–100%)** — Risk tier: Low / Medium / High
2. **📋 Smart Rule Engine** — IF/ELSE logic with business recommendations
3. **🔍 SHAP Explainability** — Why does the model predict churn?
4. **🖥️ Interactive Predictor** — Input any customer → get instant prediction

---

## 📈 Results Summary

| Model | Accuracy | F1 Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | ~80% | ~0.61 | ~0.85 |
| Random Forest | ~82% | ~0.63 | ~0.87 |
| **XGBoost** | **~84%** | **~0.66** | **~0.89** |

> XGBoost is the recommended model for production deployment.

---

## 👤 Author
**[Your Name]**  
Assessment 4 — AI & Machine Learning  
Digitivity Solutions Selection Assessment
