import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

from src.preprocessing import build_preprocessor, engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cs-training.csv"
ARTIFACT_DIR = BASE_DIR / "credscope_artifacts"


def find_optimal_threshold(y_true: pd.Series, probs: np.ndarray) -> float:
    """Searches full probability range (0.05 to 0.90) to maximize F1 on OOF validation predictions."""
    best_thresh = 0.50
    best_f1 = 0.0

    for t in np.arange(0.05, 0.90, 0.01):
        score = f1_score(y_true, (probs >= t).astype(int))
        if score > best_f1:
            best_f1 = score
            best_thresh = round(float(t), 2)

    return best_thresh


def main():
    print("Loading dataset and engineering features")
    df = pd.read_csv(DATA_PATH)
    raw_features = [col for col in df.columns if col not in ["Unnamed: 0", "SeriousDlqin2yrs"]]

    X = engineer_features(df)
    y = df["SeriousDlqin2yrs"]

    # 2. Stratified Train/Test Split (matches notebook split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 3. Build winning XGBoost pipeline + Sigmoid Calibrator (exact notebook hyperparameters)
    preprocessor, num_cols, cat_cols = build_preprocessor(X_train)
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    base_pipeline = ImbPipeline([
        ("prep", preprocessor),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=neg_pos_ratio,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=42,
        )),
    ])

    calibrated_model = CalibratedClassifierCV(estimator=base_pipeline, method="sigmoid", cv=3)

    # 4. Tune threshold strictly on out-of-fold calibrated training predictions
    print("Finding optimal calibrated threshold via 5-fold cross-validation")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        calibrated_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_threshold = find_optimal_threshold(y_train, oof_probs)

    # 5. Fit final calibrated model on full X_train and evaluate ONCE on untouched X_test
    print("3. Fitting final calibrated model and evaluating on untouched test set...")
    calibrated_model.fit(X_train, y_train)
    test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    metrics = {
        "calibrated_threshold": best_threshold,
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "test_brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
        "test_precision": round(float(precision_score(y_test, test_preds)), 4),
        "test_recall": round(float(recall_score(y_test, test_preds)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds)), 4),
    }

    print("Final Reproducible Test Results")
    for k, v in metrics.items():
        print(f"  {k:<22}: {v}")

    # 6. Save model.joblib and metadata.json
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, ARTIFACT_DIR / "model.joblib")

    metadata = {
        "model_name": "XGB_Weighted_Sigmoid_Calibrated",
        "threshold": best_threshold,
        "raw_features": raw_features,
        "engineered_features": X_train.columns.tolist(),
        "num_columns": num_cols,
        "cat_columns": cat_cols,
        "metrics": metrics,
    }
    with open(ARTIFACT_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nSaved model and metadata cleanly to: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
