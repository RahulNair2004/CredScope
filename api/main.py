from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import CreditRiskPredictor

app = FastAPI(
    title="CredScope AI - Credit Risk Assessment API",
    description="Calibrated 2-year borrower delinquency prediction with SHAP explainability.",
    version="1.0.0",
)

predictor = CreditRiskPredictor()


class BorrowerInput(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "RevolvingUtilizationOfUnsecuredLines": 0.85,
                "age": 34,
                "NumberOfTime30-59DaysPastDueNotWorse": 2,
                "DebtRatio": 0.45,
                "MonthlyIncome": 4200,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 1,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 2,
            }
        },
    )

    RevolvingUtilizationOfUnsecuredLines: float = Field(..., ge=0)
    age: int = Field(..., ge=18, le=120)
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(
        ..., ge=0, alias="NumberOfTime30-59DaysPastDueNotWorse"
    )
    DebtRatio: float = Field(..., ge=0)
    MonthlyIncome: Optional[float] = Field(default=None, ge=0)
    NumberOfOpenCreditLinesAndLoans: int = Field(..., ge=0)
    NumberOfTimes90DaysLate: int = Field(..., ge=0)
    NumberRealEstateLoansOrLines: int = Field(..., ge=0)
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(
        ..., ge=0, alias="NumberOfTime60-89DaysPastDueNotWorse"
    )
    NumberOfDependents: Optional[int] = Field(default=None, ge=0)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": predictor.metadata["model_name"],
        "threshold": predictor.threshold,
        "expected_features": predictor.raw_features,
    }


@app.post("/predict")
def predict_delinquency(borrower: BorrowerInput):
    payload = borrower.model_dump(by_alias=True)
    try:
        return predictor.predict_single(payload)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction engine error: {exc}")


@app.post("/explain")
def explain_delinquency(borrower: BorrowerInput, top_n: int = 5):
    """Returns calibrated risk prediction plus top N SHAP feature explanations."""
    payload = borrower.model_dump(by_alias=True)
    try:
        return predictor.explain_single(payload, top_n=top_n)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explainability engine error: {exc}")
