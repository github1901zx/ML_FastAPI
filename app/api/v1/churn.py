from fastapi import APIRouter, HTTPException
import pandas as pd
from app.models.schemas import ClientData, PredictionResponse, TrainResponse
from app.services.churn_service import ChurnService

router = APIRouter()
churn_service = ChurnService()

@router.post("/train", response_model=TrainResponse)
def train():
    try:
        metrics = churn_service.train_model()
        return {"message": "Model trained successfully", "metrics": metrics}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/predict", response_model=PredictionResponse)
def get_prediction(data: ClientData):
    df = pd.DataFrame([data.model_dump()])
    try:
        prediction, probabilities = churn_service.predict(df)
        return {
            "churn": int(prediction[0]),
            "probability": float(probabilities[0][1])
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/metrics")
def get_metrics():
    metrics = churn_service.get_metrics()
    if metrics is None:
        raise HTTPException(status_code=404, detail="Model metrics not found. Please train the model first.")
    return metrics
