import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pytest
from src.inference.predict import predict, build_input, load_artifacts

MODEL_PATH    = Path("models/churn_model.pkl")
FEATURES_PATH = Path("models/feature_columns.pkl")

SAMPLE = dict(
    tenure=12,
    monthly_charges=75.0,
    total_charges=900.0,
    senior_citizen="No",
    contract="Month-to-month",
    internet_service="Fiber optic",
    payment_method="Electronic check",
    paperless_billing="Yes"
)


def test_predict_returns_dict():
    result = predict(**SAMPLE)
    assert isinstance(result, dict)


def test_predict_keys():
    result = predict(**SAMPLE)
    assert "churn_probability" in result
    assert "churn_prediction" in result
    assert "risk_level" in result
    assert "threshold_used" in result


def test_probability_range():
    result = predict(**SAMPLE)
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_churn_prediction_is_bool():
    result = predict(**SAMPLE)
    assert isinstance(result["churn_prediction"], bool)


def test_risk_level_valid():
    result = predict(**SAMPLE)
    assert result["risk_level"] in ["Low", "Medium", "High"]


def test_low_risk_customer():
    result = predict(
        tenure=60, monthly_charges=30.0, total_charges=1800.0,
        senior_citizen="No", contract="Two year",
        internet_service="DSL", payment_method="Credit card (automatic)",
        paperless_billing="No"
    )
    assert result["churn_probability"] < 0.5


def test_high_risk_customer():
    result = predict(
        tenure=2, monthly_charges=95.0, total_charges=190.0,
        senior_citizen="Yes", contract="Month-to-month",
        internet_service="Fiber optic", payment_method="Electronic check",
        paperless_billing="Yes"
    )
    assert result["churn_probability"] > 0.3
