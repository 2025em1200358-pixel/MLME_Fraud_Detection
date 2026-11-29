import json
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from src.config import ARTIFACT_DIR, REPORT_DIR, DATA_PATH, FEATURES, TARGET
from src.data import load_dataset, chronological_split

def main():
    meta = json.loads((ARTIFACT_DIR / "model_metadata.json").read_text())
    model = joblib.load(ARTIFACT_DIR / "fraud_model.joblib")
    _, _, test = chronological_split(load_dataset())
    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    predictions = (probabilities >= meta["threshold"]).astype(int)
    report = classification_report(test[TARGET], predictions, digits=4, zero_division=0)
    cm = confusion_matrix(test[TARGET], predictions).tolist()
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "test_classification_report.txt").write_text(report)
    (REPORT_DIR / "test_confusion_matrix.json").write_text(json.dumps(cm, indent=2))
    print(report)
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(cm)

if __name__ == "__main__":
    main()
