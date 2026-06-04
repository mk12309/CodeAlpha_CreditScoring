# CodeAlpha Task 1 Report

## Task

**Task 1: Credit Scoring Model**

## Objective

Predict an individual's creditworthiness using past financial data.

## Approach

This project uses a supervised classification workflow:

1. Load a task-specific financial dataset
2. Clean and preprocess the data
3. Engineer a few financial features
4. Train multiple classification models
5. Compare results using evaluation metrics
6. Save the best model for later prediction

## Dataset

- Primary dataset: local CSV copy at `data/financial_credit.csv`
- Columns:
  - income
  - debt
  - payment_history
  - missed_payments
  - loan_amount
  - age
  - employment_years
  - savings
- Fallback dataset: regenerated financial dataset if the CSV cannot be loaded

## Feature Engineering

The project adds interpretable features such as:

- `debt_to_income_ratio`
- `loan_to_income_ratio`
- `savings_to_debt_ratio`
- `payment_consistency`
- `payment_history_score`
- `age_band`

## Models Trained

- Logistic Regression
- Decision Tree
- Random Forest

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Results

Dataset summary:

- Rows: 1000
- Columns: 9
- Missing values: 0
- Target balance: 535 creditworthy / 465 not creditworthy

Model comparison:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9000 | 0.9065 | 0.9065 | 0.9065 | 0.9695 |
| Decision Tree | 0.7950 | 0.8056 | 0.8131 | 0.8093 | 0.8275 |
| Random Forest | 0.8750 | 0.8796 | 0.8879 | 0.8837 | 0.9513 |

**Best Model:** Logistic Regression

**Best model interpretation:** Logistic Regression produced the strongest ROC-AUC and the highest overall classification scores, so it is the most reliable model for this task.

## Output Files

- `data/financial_credit.csv`
- `artifacts/credit_scoring_model.joblib`
- `artifacts/metrics.json`

## How to Run

```powershell
cd "C:\code alpha\codealpha_credit_scoring"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
python -m src.predict --input examples/sample_application.json
```

## Conclusion

This task successfully builds a credit scoring system that predicts whether an applicant is creditworthy. Logistic Regression performed best on the test set and was saved for future predictions.
