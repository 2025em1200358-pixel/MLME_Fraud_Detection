import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.config import ARTIFACT_DIR, FEATURES
from serving.schemas import Transaction, PredictionResponse

app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")
model = None
threshold = None

@app.on_event("startup")
def load_artifacts():
    global model, threshold
    model_path = ARTIFACT_DIR / "fraud_model.joblib"
    metadata_path = ARTIFACT_DIR / "model_metadata.json"
    if model_path.exists() and metadata_path.exists():
        model = joblib.load(model_path)
        threshold = float(json.loads(metadata_path.read_text())["threshold"])

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    if model is None or threshold is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not available. Run training first.")
    try:
        row = pd.DataFrame([transaction.model_dump()]).reindex(columns=FEATURES)
        probability = float(model.predict_proba(row)[0, 1])
        predicted = int(probability >= threshold)
        return PredictionResponse(
            fraud_probability=probability,
            predicted_class=predicted,
            decision_threshold=threshold
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction failed; no automated approval decision was made.") from exc
