import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.inference.predict import predict
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn probability using ML model.",
    version="1.0.0"
)


class CustomerInput(BaseModel):
    tenure:           int   = Field(..., ge=0, le=72,  example=12)
    monthly_charges:  float = Field(..., ge=0, le=200, example=75.0)
    total_charges:    float = Field(..., ge=0,          example=900.0)
    senior_citizen:   str   = Field(..., example="No")
    contract:         str   = Field(..., example="Month-to-month")
    internet_service: str   = Field(..., example="Fiber optic")
    payment_method:   str   = Field(..., example="Electronic check")
    paperless_billing:str   = Field(..., example="Yes")


class PredictionOutput(BaseModel):
    churn_probability: float
    churn_prediction:  bool
    risk_level:        str
    threshold_used:    float


@app.get("/health")
def health():
    return {"status": "ok", "service": "churn-prediction-api"}


@app.post("/predict", response_model=PredictionOutput)
def predict_churn(customer: CustomerInput):
    try:
        result = predict(
            tenure=customer.tenure,
            monthly_charges=customer.monthly_charges,
            total_charges=customer.total_charges,
            senior_citizen=customer.senior_citizen,
            contract=customer.contract,
            internet_service=customer.internet_service,
            payment_method=customer.payment_method,
            paperless_billing=customer.paperless_billing
        )
        logger.info("API prediction: %s", result)
        return result
    except Exception as e:
        logger.error("Prediction error: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))
