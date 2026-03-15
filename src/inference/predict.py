import pandas as pd
from pathlib import Path
from src.utils.common import load_object
from src.utils.logger import get_logger

logger = get_logger(__name__)

ROOT          = Path(__file__).resolve().parent.parent.parent
MODEL_PATH    = ROOT / "models" / "churn_model.pkl"
FEATURES_PATH = ROOT / "models" / "feature_columns.pkl"


def load_artifacts(model_path: Path = MODEL_PATH,
                   features_path: Path = FEATURES_PATH) -> tuple:
    artifact = load_object(model_path)
    features = load_object(features_path)
    return artifact["model"], artifact["scaler"], artifact["threshold"], features


def build_input(tenure, monthly_charges, total_charges, senior_citizen,
                contract, internet_service, payment_method,
                paperless_billing, feature_columns: list) -> pd.DataFrame:
    avg_spend    = total_charges / max(tenure, 1)
    charge_ratio = monthly_charges / (total_charges + 1)
    tenure_group = "New" if tenure <= 12 else ("Medium" if tenure <= 36 else "Loyal")

    raw = {
        "tenure":              tenure,
        "MonthlyCharges":      monthly_charges,
        "TotalCharges":        total_charges,
        "SeniorCitizen":       1 if senior_citizen == "Yes" else 0,
        "AverageSpend":        avg_spend,
        "ChargesPerMonth":     avg_spend,
        "ChargeRatio":         charge_ratio,
        "IsLongTerm":          1 if tenure > 24 else 0,
        "HighSpender":         1 if monthly_charges > 80 else 0,
        "LowTenureHighBill":   1 if (tenure < 12 and monthly_charges > 70) else 0,
        "Contract_{}".format(contract): 1,
        "InternetService_{}".format(internet_service): 1,
        "PaymentMethod_{}".format(payment_method): 1,
        "PaperlessBilling_Yes": 1 if paperless_billing == "Yes" else 0,
        "TenureGroup_{}".format(tenure_group): 1,
    }
    return pd.DataFrame([raw]).reindex(columns=feature_columns, fill_value=0)


def predict(tenure, monthly_charges, total_charges, senior_citizen,
            contract, internet_service, payment_method, paperless_billing,
            model_path: Path = MODEL_PATH,
            features_path: Path = FEATURES_PATH) -> dict:

    model, scaler, threshold, feature_columns = load_artifacts(model_path, features_path)
    input_df = build_input(tenure, monthly_charges, total_charges, senior_citizen,
                           contract, internet_service, payment_method,
                           paperless_billing, feature_columns)

    if scaler is not None:
        prob = model.predict_proba(scaler.transform(input_df))[0][1]
    else:
        prob = model.predict_proba(input_df)[0][1]

    churn = bool(prob > threshold)
    risk  = "High" if prob >= 0.7 else ("Medium" if prob >= 0.4 else "Low")

    logger.info("Prediction: prob=%.4f churn=%s risk=%s", prob, churn, risk)
    return {
        "churn_probability": round(float(prob), 4),
        "churn_prediction":  churn,
        "risk_level":        risk,
        "threshold_used":    threshold
    }
