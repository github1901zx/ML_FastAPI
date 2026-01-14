import joblib
import os
from app.core.config import MODEL_PATH, METRICS_PATH

class ModelRepository:
    def save_model(self, model):
        joblib.dump(model, MODEL_PATH)

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            return joblib.load(MODEL_PATH)
        return None

    def save_metrics(self, metrics):
        joblib.dump(metrics, METRICS_PATH)

    def load_metrics(self):
        if os.path.exists(METRICS_PATH):
            return joblib.load(METRICS_PATH)
        return None
