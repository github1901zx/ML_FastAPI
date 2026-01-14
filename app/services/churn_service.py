import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

from app.repository.model_repository import ModelRepository
from app.core.config import DATASET_PATH

class ChurnService:
    def __init__(self):
        self.repository = ModelRepository()

    def train_model(self):
        if not os.path.exists(DATASET_PATH):
            raise FileNotFoundError("Dataset not found")

        df = pd.read_csv(DATASET_PATH)
        
        X = df.drop("churn", axis=1)
        y = df["churn"]
        
        categorical_features = ["region", "device_type", "payment_method"]
        numeric_features = ["monthly_fee", "usage_hours", "support_requests", "account_age_months", "failed_payments", "autopay_enabled"]
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_features),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ]
        )
        
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(random_state=42)),
            ]
        )
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred)),
            "recall": float(recall_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred)),
        }
        
        self.repository.save_model(pipeline)
        self.repository.save_metrics(metrics)
        
        return metrics

    def predict(self, data: pd.DataFrame):
        model = self.repository.load_model()
        if model is None:
            raise ValueError("Model not trained yet")
        
        prediction = model.predict(data)
        probabilities = model.predict_proba(data)
        
        return prediction, probabilities

    def get_metrics(self):
        return self.repository.load_metrics()
