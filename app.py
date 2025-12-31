from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import os

app = FastAPI(title="House Price Predictor", version="1.0")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "house_price_model.pkl")
model = None


class HouseFeatures(BaseModel):
    size: float
    bedrooms: float


class BatchRequest(BaseModel):
    inputs: List[HouseFeatures]


@app.on_event("startup")
def load_model():
    global model
    try:
        model = joblib.load(MODEL_PATH)
        app.logger = None  # placeholder if a logger is needed later
    except Exception as e:
        # Keep startup going but raise on prediction if model is missing
        model = None


@app.get("/", tags=["health"])
def root():
    """Health check"""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", tags=["predict"])
def predict(features: HouseFeatures):
    """Make a prediction for a single sample"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = [[features.size, features.bedrooms]]
    try:
        pred = model.predict(X)[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"prediction": float(pred)}


@app.post("/predict/batch", tags=["predict"])
def predict_batch(req: BatchRequest):
    """Make predictions for a batch of samples"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = [[f.size, f.bedrooms] for f in req.inputs]
    try:
        preds = model.predict(X).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"predictions": [float(p) for p in preds]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
