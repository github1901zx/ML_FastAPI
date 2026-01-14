from pydantic import BaseModel

class ClientData(BaseModel):
    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int

class PredictionResponse(BaseModel):
    churn: int
    probability: float

class TrainResponse(BaseModel):
    message: str
    metrics: dict
