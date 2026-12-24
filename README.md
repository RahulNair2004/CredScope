# CredScope AI — Explainable Credit Risk Assessment

An end-to-end Machine Learning application that predicts borrower delinquency risk and explains individual predictions using SHAP.

**Live Demo:** http://15.252.143.54  
**API Docs:** http://15.252.143.54/docs

## Features

- Borrower delinquency probability prediction.
- Low, Medium and High risk classification.
- Class imbalance handling and threshold optimisation.
- Sigmoid probability calibration.
- Global and individual SHAP explanations.
- FastAPI prediction API and Streamlit dashboard.
- Docker containerisation and AWS EC2 deployment.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · FastAPI · Streamlit · Docker · Nginx · AWS EC2

## Dataset

**Give Me Some Credit — Kaggle**

Approximately 150,000 labelled borrower records. The target variable, `SeriousDlqin2yrs`, indicates serious delinquency within two years.

The separate `cs-test.csv` file is reserved for generating predictions, not model evaluation.

## Model Performance

**Selected Model:** XGB_Weighted + Sigmoid Calibration

| Metric | Score |
|---|---:|
| ROC-AUC | 0.8692 |
| PR-AUC | 0.4032 |
| Raw Brier Score | 0.1408 |
| Calibrated Brier Score | 0.0493 |
| Classification Threshold | 0.26 |

## Architecture

```text
User
  |
Nginx (80)
  |
Streamlit Frontend (8501)
  |
FastAPI (8000)
  |
Calibrated XGBoost
  |
SHAP Explanations
  |
Risk Assessment
```

**Deployment:** AWS EC2 with Docker Compose and Nginx reverse proxy.

## Run Locally

```bash
git clone https://github.com/RahulNair2004/CredScope.git
cd CredScope
docker compose up --build -d
```

Open `http://localhost:8501` to access the application.

## Project Structure

```text
CredScope/
├── api/                  # FastAPI application
├── frontend/             # Streamlit dashboard
├── src/                  # ML preprocessing and prediction
├── credscope_artifacts/  # Trained model and metadata
├── data/                 # Dataset
├── notebook/             # ML notebooks
├── Dockerfile
├── compose.yaml
└── requirements.txt
```

## Limitations

This is an educational decision-support prototype trained on historical US borrower data. It is not a production lending system. The public demonstration uses HTTP; only synthetic, non-sensitive inputs should be used.

---

**Developed as an end-to-end Machine Learning, Explainable AI and Cloud Deployment project.**