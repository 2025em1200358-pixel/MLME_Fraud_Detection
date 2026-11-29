import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from src.config import ARTIFACT_DIR, DATA_PATH, FEATURES
from src.data import load_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()
    model = joblib.load(ARTIFACT_DIR / "fraud_model.joblib")
    df = load_dataset()
    sample = df[FEATURES].sample(n=1, random_state=7)
    latencies_ms = []
    for _ in range(args.requests):
        start = time.perf_counter()
        model.predict_proba(sample)
        latencies_ms.append((time.perf_counter() - start) * 1000)
    values = np.array(latencies_ms)
    result = {
        "requests": args.requests,
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": float(values.mean()),
        "throughput_requests_per_second": float(1000 / values.mean())
    }
    print(json.dumps(result, indent=2))
    print("Note: in-process single-row model latency; excludes HTTP/network/load-generator overhead.")

if __name__ == "__main__":
    main()
