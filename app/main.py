from fastapi import FastAPI
from app.api.v1 import churn
from app.core.config import PROJECT_NAME

app = FastAPI(title=PROJECT_NAME)

app.include_router(churn.router)

@app.get("/")
def read_root():
    return {"message": f"Welcome to {PROJECT_NAME}"}
