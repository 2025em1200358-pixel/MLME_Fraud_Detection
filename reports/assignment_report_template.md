# Financial Transaction Fraud Detection

## 1. Problem formulation
Describe the business objective, binary target (`Class`), input features, and online inference use case.

## 2. Dataset and data quality
Insert verified dataset dimensions, class counts, missing values, duplicate diagnostics, and feature observations from `eda_summary.json`. Explain why exact duplicates were retained or justify any later treatment.

## 3. Data partitioning and leakage safeguards
Report chronological cutoffs and class counts from `model_metadata.json`. Explain that preprocessing is fitted on training data only and validation is used for model/threshold selection.

## 4. Baseline and model engineering
Compare DummyClassifier, Logistic Regression, and Random Forest using generated validation metrics. Explain class weighting and threshold selection.

## 5. Evaluation
Insert final untouched test PR-AUC, precision, recall, F1, confusion matrix, and interpretation. Discuss false positives and false negatives.

## 6. Production architecture and inference
Describe serialized pipeline, FastAPI `/health` and `/predict`, schema validation, and batch CLI. Add a system architecture diagram. Include public repository URL.

## 7. Profiling, robustness and monitoring
Insert measured p50/p95/p99 latency and throughput. Describe edge-case tests, PSI feature monitoring, service metrics, alert thresholds, and fail-closed error behavior.

## 8. Limitations and conclusion
Discuss anonymized PCA features, historical dataset, lack of customer/merchant context, and why this prototype is not a live banking authorization system.

> Replace every instruction with results generated from your own run. Do not invent scores or performance numbers.
