import argparse
import json
import numpy as np
import pandas as pd
from src.config import ARTIFACT_DIR, FEATURES
from src.data import load_dataset

def psi(expected, actual, eps=1e-6):
    expected = np.clip(np.asarray(expected, dtype=float), eps, None)
    actual = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def parse_edges(raw):
    return np.array([-np.inf if x == "-inf" else np.inf if x == "inf" else float(x) for x in raw])

def main():
    parser = argparse.ArgumentParser(description="Compare incoming feature distributions with training reference using PSI.")
    parser.add_argument("--input", required=True, help="CSV containing model input columns")
    args = parser.parse_args()
    ref = json.loads((ARTIFACT_DIR / "drift_reference.json").read_text())
    incoming = pd.read_csv(args.input)
    missing = [c for c in FEATURES if c not in incoming.columns]
    if missing:
        raise ValueError(f"Input missing columns: {missing}")
    results = {}
    for col in FEATURES:
        edges = parse_edges(ref[col]["bin_edges"])
        counts, _ = np.histogram(incoming[col].dropna().astype(float), bins=edges)
        actual = counts / max(counts.sum(), 1)
        score = psi(ref[col]["proportions"], actual)
        level = "alert_review" if score >= 0.25 else "warning_review" if score >= 0.20 else "no_signal"
        results[col] = {"psi": score, "status": level}
    print(json.dumps(results, indent=2))
    print("\nHeuristic only: investigate drift and labels; do not retrain solely because PSI crossed a threshold.")

if __name__ == "__main__":
    main()
