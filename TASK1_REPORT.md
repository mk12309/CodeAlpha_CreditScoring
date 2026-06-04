# CodeAlpha Task 1 Report

## Task

**Task 1: Credit Scoring Model**

## Objective

Predict an individual's creditworthiness using past financial data.

## Approach

This project uses a supervised classification workflow:

1. Load a credit dataset
2. Clean and preprocess the data
3. Engineer a few financial features
4. Train multiple classification models
5. Compare results using evaluation metrics
6. Save the best model for later prediction

## Dataset

- Primary dataset: local CSV copy at `data/credit_g.csv`
- Source dataset: `credit-g` from OpenML
- Fallback dataset: synthetic financial dataset if the dataset cannot be loaded

## Feature Engineering

The project adds interpretable features such as:

- `credit_amount_per_month`
- `installment_to_credit_ratio`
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
- Columns: 21
- Missing values: 0
- Target balance: 700 good / 300 bad

Model comparison:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6750 | 0.8378 | 0.6643 | 0.7410 | 0.7648 |
| Decision Tree | 0.6050 | 0.7748 | 0.6143 | 0.6853 | 0.6565 |
| Random Forest | 0.7200 | 0.8043 | 0.7929 | 0.7986 | 0.7871 |

**Best Model:** Random Forest

**Best model interpretation:** Random Forest produced the strongest overall balance of accuracy, recall, and ROC-AUC, so it is the most reliable model for this task.

## Output Files

- `data/credit_g.csv`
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

This task successfully builds a credit scoring system that predicts whether an applicant is creditworthy. The Random Forest model performed best on the test set and was saved for future predictions.
