from fastapi.testclient import TestClient
import os
import pytest
from app.main import app

client = TestClient(app)

def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to Churn Prediction Service"}

def test_train_model():
    response = client.post("/train")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "Model trained successfully"
    assert "metrics" in data
    assert "accuracy" in data["metrics"]

def test_get_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "accuracy" in response.json()

def test_predict():
    payload = {
        "monthly_fee": 29.99,
        "usage_hours": 40.22,
        "support_requests": 1,
        "account_age_months": 1,
        "failed_payments": 0,
        "region": "europe",
        "device_type": "mobile",
        "payment_method": "paypal",
        "autopay_enabled": 0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn" in data
    assert "probability" in data
    assert data["churn"] in [0, 1]
    assert 0 <= data["probability"] <= 1
