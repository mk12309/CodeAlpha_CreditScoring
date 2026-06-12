# CodeAlpha Task 1 Report: Credit Scoring Model

## Objective

Build a machine learning model that predicts an individual's creditworthiness (credit status) using historical financial records, such as income, debt levels, payment history, savings, and other key features.

## Dataset

- **File**: `data/financial_credit.csv`
- **Total Records**: 1,000 customers
- **Target Variable**: `creditworthy` (1 = Creditworthy / Good Credit, 0 = Not Creditworthy / Bad Credit)
- **Features**:
  - `income`: Customer monthly income
  - `debt`: Customer monthly debt obligations
  - `payment_history`: Qualitative class (`poor`, `average`, `good`, `excellent`)
  - `missed_payments`: Total count of missed/delayed payments
  - `loan_amount`: Amount requested for loan
  - `age`: Applicant age
  - `employment_years`: Continuous years of employment
  - `savings`: Customer total savings

## Approach & Feature Engineering

To maximize predictive power, we performed the following preprocessing steps:
1. **Deriving Financial Ratios**:
   - `debt_to_income_ratio` = `debt` / `income`
   - `loan_to_income_ratio` = `loan_amount` / `income`
   - `savings_to_debt_ratio` = `savings` / `debt`
2. **Transforming Missed Payments**:
   - `payment_consistency` = `1 / (1 + missed_payments)`
3. **Ordinal Encoding**:
   - Mapped `payment_history` categorical strings into ordinal values `[0, 1, 2, 3]`.
4. **Age Binning**:
   - Segmented age into bands (`18-25`, `26-35`, `36-50`, `50+`).
5. **Model Architectures**:
   - Benchmarked **Logistic Regression**, **Decision Trees**, and **Random Forest Classifiers**.
   - Evaluated performance using 5 metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

## Evaluation Results

All models were evaluated on an independent 20% validation split (200 test records).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | **90.00%** | **0.9065** | **0.9065** | **0.9065** | **0.9695** |
| Random Forest | 87.50% | 0.8796 | 0.8879 | 0.8837 | 0.9513 |
| Decision Tree | 79.50% | 0.8056 | 0.8131 | 0.8093 | 0.8275 |

### Selected Model
The **Logistic Regression** model was selected for the final deployment based on having the highest Area Under the ROC Curve (ROC-AUC = **96.95%**) and overall balanced F1-score (**90.65%**).

---

## Confusion Matrices (Test Split)

### 1. Logistic Regression (Selected)
- **True Negative (Bad predicted Bad)**: 83
- **False Positive (Bad predicted Good)**: 10
- **False Negative (Good predicted Bad)**: 10
- **True Positive (Good predicted Good)**: 97

### 2. Random Forest
- **True Negative**: 80
- **False Positive**: 13
- **False Negative**: 12
- **True Positive**: 95

### 3. Decision Tree
- **True Negative**: 72
- **False Positive**: 21
- **False Negative**: 20
- **True Positive**: 87

## Sample Predictions (Logistic Regression)

Here are sample predictions run on the first few rows of `financial_credit.csv`:

| Row | Income ($) | Debt ($) | Payment History | Missed Payments | Loan Amount ($) | Age | Savings ($) | Actual | Predicted | Probability (Good) |
| :-: | :---: | :---: | :---: | :-: | :---: | :-: | :---: | :---: | :---: | :---: |
| 1 | 6778.96 | 2311.08 | Good | 1 | 5734.54 | 45 | 2590.79 | Good | **Good** | 99.98% |
| 2 | 4224.03 | 1306.07 | Excellent | 0 | 5135.54 | 65 | 4986.40 | Good | **Good** | 97.51% |
| 3 | 7625.86 | 1778.29 | Good | 0 | 8215.23 | 24 | 5060.55 | Good | **Good** | 99.57% |
| 4 | 7987.07 | 3350.87 | Average | 5 | 7705.19 | 58 | 3985.79 | Bad | **Bad** | 0.30% |
| 5 | 2493.03 | 2404.49 | Poor | 2 | 3066.58 | 45 | 2586.46 | Bad | **Bad** | 0.10% |

## Conclusion

The Credit Scoring Model successfully predicts creditworthiness. The Logistic Regression model performs exceptionally well, reaching an accuracy of 90.00% and an AUC of 96.95%. The features constructed from monthly income, debt obligations, and past payment history show a strong predictive relationship with whether an applicant is classified as creditworthy.
