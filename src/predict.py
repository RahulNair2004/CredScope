import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap # type: ignore

from src.preprocessing import engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "credscope_artifacts"

FEATURE_LABELS = {
    "TotalPastDueCount": "Total Past-Due Payments",
    "RevolvingUtilizationOfUnsecuredLines": "Credit Card Utilization Ratio",
    "age": "Borrower Age",
    "NumberOfTimes90DaysLate": "90+ Days Past Due Count",
    "NumberOfTime30-59DaysPastDueNotWorse": "30-59 Days Past Due Count",
    "NumberOfTime60-89DaysPastDueNotWorse": "60-89 Days Past Due Count",
    "DebtRatio": "Debt-to-Income Ratio",
    "MonthlyIncome": "Monthly Income",
    "EstimatedMonthlyDebt": "Estimated Monthly Debt",
    "IncomePerDependent": "Income Per Dependent",
    "NumberOfOpenCreditLinesAndLoans": "Open Credit Lines & Loans",
    "NumberRealEstateLoansOrLines": "Real Estate Loans",
    "NumberOfDependents": "Number of Dependents",
    "HasPastDelinquency": "Prior Delinquency History",
    "SevereDelinquency": "Severe (90+ Days) Delinquency Flag",
    "IncomeMissing": "Income Not Reported Flag",
    "ZeroIncome": "Zero Reported Income Flag",
    "PastDueSentinelFlag": "Unusual Past-Due Code Flag",
}


class CreditRiskPredictor:
    """Loads saved CredScope artifacts for calibrated risk scoring and SHAP explanations."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        model_path = artifact_dir / "model.joblib"
        meta_path = artifact_dir / "metadata.json"

        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError("Artifacts not found.")

        self.model = joblib.load(model_path)
        with open(meta_path, "r") as f:
            self.metadata = json.load(f)

        self.threshold = self.metadata["threshold"]
        self.raw_features = self.metadata["raw_features"]

        # Extract fitted preprocessor & XGBoost estimator from first calibrated fold for SHAP
        base_pipe = self.model.calibrated_classifiers_[0].estimator
        self.preprocessor = base_pipe.named_steps["prep"]
        self.xgb_estimator = base_pipe.named_steps["model"]
        self.feature_names = [
            name.split("__")[-1] for name in self.preprocessor.get_feature_names_out()
        ]
        self.explainer = shap.TreeExplainer(self.xgb_estimator)

    def _prepare_features(self, borrower_data: dict) -> pd.DataFrame:
        df_raw = pd.DataFrame([borrower_data])
        return engineer_features(df_raw, expected_cols=self.raw_features)

    def predict_single(self, borrower_data: dict) -> dict:
        """Scores one borrower and returns calibrated delinquency risk."""
        X_engineered = self._prepare_features(borrower_data)
        prob = float(self.model.predict_proba(X_engineered)[0, 1])
        review_required = bool(prob >= self.threshold)

        return {
            "delinquency_probability": round(prob, 4),
            "risk_category": "High Risk" if review_required else "Lower Risk",
            "review_required": review_required,
            "threshold_used": self.threshold,
        }

    def explain_single(self, borrower_data: dict, top_n: int = 5) -> dict:
        """Returns calibrated prediction alongside top N SHAP feature explanations."""
        X_engineered = self._prepare_features(borrower_data)
        prob = float(self.model.predict_proba(X_engineered)[0, 1])
        review_required = bool(prob >= self.threshold)

        X_trans = self.preprocessor.transform(X_engineered)
        shap_vals = self.explainer.shap_values(X_trans)[0]

        top_indices = np.argsort(np.abs(shap_vals))[::-1][:top_n]
        explanations = []

        for idx in top_indices:
            feat_code = self.feature_names[idx]
            impact = float(shap_vals[idx])
            val = float(X_trans[0, idx])

            explanations.append({
                "feature": FEATURE_LABELS.get(feat_code, feat_code),
                "feature_code": feat_code,
                "value": round(val, 2),
                "shap_impact": round(impact, 4),
                "effect": "Increases Risk" if impact > 0 else "Reduces Risk",
            })

        return {
            "delinquency_probability": round(prob, 4),
            "risk_category": "High Risk" if review_required else "Lower Risk",
            "review_required": review_required,
            "threshold_used": self.threshold,
            "top_influential_features": explanations,
        }
