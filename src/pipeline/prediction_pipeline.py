import pandas as pd
from pathlib import Path
from src.inference.predict import predict, load_artifacts, build_input
from src.utils.logger import get_logger

logger = get_logger(__name__)


def predict_single(input_data: dict) -> dict:
    logger.info("Running single prediction...")
    result = predict(**input_data)
    logger.info("Result: %s", result)
    return result


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Running batch prediction on %d records...", len(df))
    model, scaler, threshold, feature_columns = load_artifacts()
    results = []

    for _, row in df.iterrows():
        input_df = build_input(
            tenure=row.get("tenure", 0),
            monthly_charges=row.get("MonthlyCharges", 0),
            total_charges=row.get("TotalCharges", 0),
            senior_citizen="Yes" if row.get("SeniorCitizen", 0) == 1 else "No",
            contract=row.get("Contract", "Month-to-month"),
            internet_service=row.get("InternetService", "DSL"),
            payment_method=row.get("PaymentMethod", "Electronic check"),
            paperless_billing=row.get("PaperlessBilling", "No"),
            feature_columns=feature_columns
        )
        if scaler is not None:
            prob = model.predict_proba(scaler.transform(input_df))[0][1]
        else:
            prob = model.predict_proba(input_df)[0][1]

        results.append({
            "churn_probability": round(float(prob), 4),
            "churn_prediction":  bool(prob > threshold),
            "risk_level":        "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low")
        })

    output = df.copy()
    output["churn_probability"] = [r["churn_probability"] for r in results]
    output["churn_prediction"]  = [r["churn_prediction"]  for r in results]
    output["risk_level"]        = [r["risk_level"]        for r in results]
    logger.info("Batch prediction complete.")
    return output
