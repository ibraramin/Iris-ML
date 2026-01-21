import joblib
import uvicorn
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List


MODEL_PATH = os.path.join("models", "iris_model.joblib")


model = None


@asynccontextmanager
async def lifespan(app: FastAPI):

    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model has loaded")
    else:
        print("Model does not exist or wrong path (edit in srs/app.py).")
    yield

    model = None


app = FastAPI(title="Iris Prediction API", lifespan=lifespan)


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


class PredictionOutput(BaseModel):
    species_id: int
    species_name: str


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: IrisInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = [
        [data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]
    ]

    prediction = model.predict(features)[0]

    classes = {0: "setosa", 1: "versicolor", 2: "virginica"}

    return PredictionOutput(
        species_id=int(prediction), species_name=classes.get(int(prediction), "unknown")
    )


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=True)
