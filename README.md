# CodeAlpha - Credit Scoring Model

This project predicts whether a customer is likely to be creditworthy using a machine learning classification pipeline.

## What this project does

- Loads a real credit scoring dataset from OpenML (`credit-g`)
- Keeps a local copy at `data/credit_g.csv`
- Adds a few simple engineered features
- Trains and compares three models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Evaluates the best model using:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
- Saves the trained pipeline for later predictions

If the local CSV is not available, the project falls back to OpenML.
If the download is not available, the project automatically falls back to a synthetic demo dataset so the code still runs.

## Folder structure

```text
codealpha_credit_scoring/
  README.md
  TASK1_REPORT.md
  results.html
  requirements.txt
  data/
    credit_g.csv
  examples/
    sample_application.json
  src/
    __init__.py
    data.py
    train.py
    predict.py
  artifacts/
```

## Step-by-step setup

### 1. Create and activate a virtual environment

```powershell
cd codealpha_credit_scoring
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train the model

```powershell
python -m src.train
```

This will:

- load the local dataset if it exists
- otherwise download the dataset
- clean and engineer features
- train three models
- print evaluation metrics
- save the best model to `artifacts/credit_scoring_model.joblib`

### 4. Run a prediction

```powershell
python -m src.predict --input examples/sample_application.json
```

### 5. Optional: create your own input file

Make a JSON file with values similar to the sample file and pass it to the prediction script.

### 6. View the dashboard

Open `results.html` in Chrome to see the task output, dataset summary, model comparison, and sample prediction in a dashboard view.

## Suggested GitHub submission name

```text
CodeAlpha_CreditScoring
```

## What to say in your video

1. Problem statement: predict creditworthiness
2. Dataset used: OpenML credit-g dataset and local CSV copy
3. Feature engineering: ratios and age bands
4. Models used: Logistic Regression, Decision Tree, and Random Forest
5. Metrics: Accuracy, Precision, Recall, F1, ROC-AUC
6. Final output: dashboard plus saved model and example prediction
