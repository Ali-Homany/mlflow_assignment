import os
import numpy as np
import mlflow.sklearn
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_DIR = os.environ.get("MODEL_DIR", "model")
model = mlflow.sklearn.load_model(MODEL_DIR)


app = FastAPI(title="Digits classifier")


class PredictRequest(BaseModel):
    features: List[float] = Field(..., min_length=64, max_length=64)


@app.post("/predict")
def predict(req: PredictRequest):
    pred = model.predict(np.array(req.features).reshape(1, -1))
    return {
        "prediction": int(pred[0])
    }
