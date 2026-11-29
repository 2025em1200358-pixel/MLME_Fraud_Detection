import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import ARTIFACT_DIR, REPORT_DIR, FEATURES, TARGET, RANDOM_STATE
from src.data import load_dataset, chronological_split, duplicate_diagnostics

def make_preprocessor():
    # Fit only within each training pipeline; no validation/test fitting.
    scaled = ["Time", "Amount"]
    passthrough = [c for c in FEATURES if c not in scaled]
    return ColumnTransformer([
        ("scaled_numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), scaled),
        ("pca_features", SimpleImputer(strategy="median"), passthrough),
    ], remainder="drop")

def choose_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = (2 * precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])

def metrics_at_threshold(y_true, probabilities, threshold):
    pred = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "predicted_fraud_count": int(pred.sum()),
        "actual_fraud_count": int(np.sum(y_true)),
    }

def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train, val, test = chronological_split(df)

    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    candidates = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="lbfgs"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=RANDOM_STATE
        ),
    }

    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        threshold = 0.5 if name == "dummy_most_frequent" else choose_threshold(y_val, val_prob)
        results[name] = metrics_at_threshold(y_val, val_prob, threshold)
        fitted[name] = (pipe, threshold)
        print(name, results[name])

    # Select using validation PR-AUC; never use test results for model selection.
    eligible = [n for n in candidates if n != "dummy_most_frequent"]
    selected_name = max(eligible, key=lambda n: results[n]["average_precision_pr_auc"])
    selected_pipe, selected_threshold = fitted[selected_name]

    # Final test evaluation is performed once after selection.
    test_prob = selected_pipe.predict_proba(X_test)[:, 1]
    test_metrics = metrics_at_threshold(y_test, test_prob, selected_threshold)

    model_path = ARTIFACT_DIR / "fraud_model.joblib"
    joblib.dump(selected_pipe, model_path)

    metadata = {
        "selected_model": selected_name,
        "threshold": selected_threshold,
        "features": FEATURES,
        "target": TARGET,
        "split_proportions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "split_rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "split_fraud_counts": {
            "train": int(y_train.sum()), "validation": int(y_val.sum()), "test": int(y_test.sum())
        },
        "duplicate_policy": "Exact duplicates retained pending provenance review.",
        "duplicate_diagnostics": duplicate_diagnostics(df),
        "validation_results": results,
        "test_results": test_metrics,
        "note": "Test metrics are final holdout estimates; threshold/model selection used validation only."
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))

    # Store training reference distribution for PSI monitoring.
    reference = {}
    for col in FEATURES:
        values = train[col].dropna().astype(float)
        quantiles = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
        if len(quantiles) < 3:
            lo, hi = float(values.min()), float(values.max())
            quantiles = np.array([lo - 1e-9, hi + 1e-9])
        else:
            quantiles[0] = -np.inf
            quantiles[-1] = np.inf
        counts, edges = np.histogram(values, bins=quantiles)
        proportions = (counts / max(counts.sum(), 1)).astype(float)
        reference[col] = {"bin_edges": [float(x) if np.isfinite(x) else ("-inf" if x < 0 else "inf") for x in edges],
                          "proportions": proportions.tolist()}
    (ARTIFACT_DIR / "drift_reference.json").write_text(json.dumps(reference, indent=2))

    print("\nSelected:", selected_name)
    print("Final test metrics:", test_metrics)
    print(f"Artifacts saved in {ARTIFACT_DIR}")

if __name__ == "__main__":
    main()
