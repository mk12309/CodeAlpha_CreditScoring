# Task 1: Credit Scoring Model

This project implements a machine learning system to predict an individual's creditworthiness using past financial data. It trains and compares multiple classification models, performs feature engineering, and provides a web-based interactive visualization dashboard of the evaluation metrics.

## Project Structure

```text
codealpha_credit_scoring/
  README.md                 # Project overview and guide
  TASK1_REPORT.md           # Detailed task evaluation report
  requirements.txt          # Python dependencies
  result.html               # Main visualization dashboard
  results.html              # Duplicate path of the dashboard
  data/
    financial_credit.csv    # Credit dataset (1000 records)
  src/
    __init__.py
    data.py                 # Dataset loading and feature engineering
    train.py                # Model training, validation, and serialization
    predict.py              # CLI tool for individual predictions
  artifacts/
    credit_scoring_model.joblib # Saved pipeline of the selected model
    metrics.json                # Evaluation metrics for all candidate models
```

## Objective

Predict whether an applicant is **creditworthy** (Good credit status = 1) or **not creditworthy** (Bad credit status = 0) based on historical financial attributes.

## Dataset & Features

The dataset `data/financial_credit.csv` contains 1000 customer records with the following core features:
- **income**: Customer monthly income
- **debt**: Customer monthly debt obligations
- **payment_history**: History classification (`poor`, `average`, `good`, `excellent`)
- **missed_payments**: Total missed/delayed payments
- **loan_amount**: Amount requested for the loan
- **age**: Applicant's age
- **employment_years**: Continuous years of employment
- **savings**: Customer total savings amount

### Feature Engineering

The `src/data.py` script automatically derives highly predictive financial metrics:
1. `debt_to_income_ratio`: Monthly debt divided by monthly income
2. `loan_to_income_ratio`: Requested loan amount divided by monthly income
3. `savings_to_debt_ratio`: Total savings divided by monthly debt
4. `payment_consistency`: Formulated as `1 / (1 + missed_payments)`
5. `payment_history_score`: Categorical mapping of payment history into scores `[0, 1, 2, 3]`
6. `age_band`: Age categorized into bins (`18-25`, `26-35`, `36-50`, `50+`)

## Model Training & Evaluation

The training process (`src/train.py`) benchmarks three classification algorithms:
1. **Logistic Regression** (with hyperparameter tuning and class weighting)
2. **Decision Tree** (with cost-complexity controls)
3. **Random Forest** (ensemble with 300 estimators)

The models are assessed using:
- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **ROC-AUC** (Receiver Operating Characteristic - Area Under Curve)

## Setup & How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train Models**:
   Trains Logistic Regression, Decision Tree, and Random Forest. Selects the best performing model (by ROC-AUC) and saves it under `artifacts/`.
   ```bash
   python -m src.train
   ```

3. **Perform Individual Prediction**:
   Run a prediction for a single application payload (JSON format):
   ```bash
   python -m src.predict --input examples/sample_application.json
   ```

4. **View Web Dashboard**:
   Start a simple web server inside the project root:
   ```bash
   python -m http.server 8001
   ```
   Open your browser and navigate to: [http://127.0.0.1:8001/result.html](http://127.0.0.1:8001/result.html)
