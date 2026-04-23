# Loan Approval Prediction

An end-to-end machine learning pipeline that predicts whether a loan application will be approved or rejected based on applicant demographics and financial information.

## Results

### Model Comparison (5-Fold Stratified Cross-Validation)

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.801 +/- 0.018 | 0.709 +/- 0.051 |
| Random Forest | 0.803 +/- 0.023 | 0.745 +/- 0.038 |
| Gradient Boosting | Similar range | Similar range |

### Best Model: Random Forest (Test Set)

| Metric | Score |
|---|---|
| Test Accuracy | 83.8% |
| Test ROC-AUC | 0.816 |
| Precision (Approved) | 0.85 |
| Recall (Approved) | 0.93 |

## Dataset

- Source: dphi-official Loan Data (GitHub)
- 491 loan applications with 13 features
- Target: Loan_Status (Approved / Rejected)
- Class distribution: 343 approved (70%) / 148 rejected (30%)

## Features

Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area

## Pipeline

1. Data loading from public URL
2. Exploratory data analysis with visualisations
3. Data preprocessing: missing value imputation, label encoding, feature engineering
4. Model comparison: Logistic Regression, Random Forest, Gradient Boosting
5. 5-fold stratified cross-validation
6. Best model evaluation on held-out test set
7. Feature importance analysis
8. Model serialisation with pickle

## Tech Stack

Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn

## How to Run

1. Install dependencies:
   pip install pandas numpy matplotlib seaborn scikit-learn

2. Run all cells in Loan_Approval_Prediction.ipynb

3. Dataset loads automatically from URL -- no manual download needed

## Key Findings

- Credit history is the most important feature for loan approval prediction
- Random Forest outperforms linear models on this dataset
- The model achieves 93% recall on approved loans -- minimising false rejections
- Class imbalance (70/30 split) was handled via stratified cross-validation
