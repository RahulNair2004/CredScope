import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def select_raw_features(df: pd.DataFrame, expected_cols: list[str] | None = None) -> pd.DataFrame:
    """Drops ID/target columns dynamically and enforces column order if expected_cols is passed."""
    if expected_cols is not None:
        missing = [col for col in expected_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        return df[expected_cols].copy()

    raw_cols = [col for col in df.columns if col not in ["Unnamed: 0", "SeriousDlqin2yrs"]]
    return df[raw_cols].copy()


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handles invalid 0 ages and sentinel codes (96, 98) without data leakage."""
    data = df.copy()
    past_due_cols = [col for col in data.columns if "PastDue" in col or "90DaysLate" in col]

    # Replace invalid 0 age with NaN so SimpleImputer fills it using training median
    data["age"] = data["age"].replace(0, np.nan)

    # Flag and replace sentinel codes (96, 98) in past-due columns with NaN
    data["PastDueSentinelFlag"] = data[past_due_cols].isin([96, 98]).any(axis=1).astype(int)
    for col in past_due_cols:
        data[col] = data[col].replace([96, 98], np.nan)

    return data


def engineer_features(df: pd.DataFrame, expected_cols: list[str] | None = None) -> pd.DataFrame:
    """Creates domain features and missingness flags before pipeline imputation."""
    data = select_raw_features(df, expected_cols)
    data = clean_raw_data(data)

    past_due_cols = [col for col in data.columns if "PastDue" in col or "90DaysLate" in col]

    # 1. Missingness and zero-income flags (created BEFORE imputation)
    data["IncomeMissing"] = data["MonthlyIncome"].isna().astype(int)
    data["ZeroIncome"] = (data["MonthlyIncome"] == 0).astype(int)
    data["DependentsMissing"] = data["NumberOfDependents"].isna().astype(int)

    # 2. Past-due aggregations (preserve NaN when sentinel codes were masked so imputer handles them)
    data["TotalPastDueCount"] = data[past_due_cols].sum(axis=1, min_count=1)
    data["HasPastDelinquency"] = np.where(
        data["TotalPastDueCount"].isna(), np.nan, (data["TotalPastDueCount"] > 0).astype(float)
    )
    data["SevereDelinquency"] = np.where(
        data["NumberOfTimes90DaysLate"].isna(), np.nan, (data["NumberOfTimes90DaysLate"] > 0).astype(float)
    )

    # 3. Age brackets (values outside bins become NaN and are handled by categorical imputer)
    bins = [20, 30, 40, 50, 60, 75, np.inf]
    labels = ["21-30", "31-40", "41-50", "51-60", "61-75", "75+"]
    data["age_group"] = pd.cut(data["age"], bins=bins, labels=labels, include_lowest=True)

    # 4. Financial ratios (keep units consistent in dollars; return NaN when income is missing or 0)
    valid_income = (data["IncomeMissing"] == 0) & (data["ZeroIncome"] == 0)
    data["EstimatedMonthlyDebt"] = np.where(
        valid_income,
        data["DebtRatio"] * data["MonthlyIncome"],
        np.nan,
    )
    data["IncomePerDependent"] = data["MonthlyIncome"] / (data["NumberOfDependents"].fillna(0) + 1)

    return data


def build_preprocessor(X_sample: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Builds the exact unscaled ColumnTransformer used by our winning XGBoost model."""
    cat_columns = X_sample.select_dtypes(include=["object", "category"]).columns.tolist()
    num_columns = [col for col in X_sample.columns if col not in cat_columns]

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_columns),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), cat_columns),
    ])

    return preprocessor, num_columns, cat_columns
