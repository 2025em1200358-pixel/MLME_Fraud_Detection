import argparse
import json
import time
import joblib
import pandas as pd
from src.config import ARTIFACT_DIR, FEATURES
from serving.schemas import Transaction

def main():
    parser = argparse.ArgumentParser(description="Score unseen transaction rows from CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model = joblib.load(ARTIFACT_DIR / "fraud_model.joblib")
    metadata = json.loads((ARTIFACT_DIR / "model_metadata.json").read_text())
    threshold = float(metadata["threshold"])
    df = pd.read_csv(args.input)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    started = time.perf_counter()
    X = df[FEATURES]
    # Validate each row using the same request schema used by the API.
    for row in X.to_dict(orient="records"):
        Transaction(**row)
    probs = model.predict_proba(X)[:, 1]
    output = pd.DataFrame({
        "record_id": df["record_id"] if "record_id" in df.columns else range(len(df)),
        "fraud_probability": probs,
        "predicted_class": (probs >= threshold).astype(int)
    })
    output.to_csv(args.output, index=False)
    elapsed = time.perf_counter() - started
    print(f"Scored {len(df)} records in {elapsed:.6f}s ({len(df)/max(elapsed, 1e-12):.2f} records/sec)")
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
