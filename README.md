# Financial Transaction Fraud Detection — Mini Production ML System

BITS Pilani WILP — ML Model Engineering, Graded Assignment 1

## 1. Project objective

Build an end-to-end binary classification system that estimates whether a credit-card transaction is fraudulent (`Class=1`) or legitimate (`Class=0`). The project demonstrates data ingestion, chronological partitioning, leakage-safe preprocessing, baseline/model comparison, threshold selection, artifact serialization, batch and REST inference, empirical profiling, robustness checks, and a feature-drift monitoring blueprint.

**Dataset:** European Credit Card Fraud Detection (Worldline / ULB), commonly distributed as `creditcard.csv`. The data has 284,807 transactions, 30 input features (`Time`, `V1`–`V28`, `Amount`) and target `Class`. The 28 PCA components are anonymized. The dataset does not provide original customer/card/merchant identifiers.

## 2. Important methodological decisions

- The dataset is sorted by `Time` before splitting. Default chronological proportions are 70% train, 15% validation, 15% test.
- The test partition is held out. Validation selects the model and classification threshold; test is used only for final evaluation.
- Preprocessing is inside a scikit-learn `Pipeline` and is fitted only on training rows.
- Exact duplicate rows are reported, not automatically deleted. Identical feature rows may represent repeated events; removing them without provenance could remove legitimate observations. The script reports duplicate groups and conflicting labels.
- Class imbalance is handled with class weighting (no naive oversampling).
- `DummyClassifier` is the baseline. Logistic Regression and Random Forest are candidate models.
- Threshold is selected on validation data by maximum F1. This is a demonstration policy, not a universal bank decision rule. A real deployment should choose a threshold using fraud-loss and false-decline costs and operational capacity.
- The dataset is historical and anonymized. This is an academic prototype, not a production banking control or authorization system.

## 3. Setup

Place the downloaded `creditcard.csv` at `data/creditcard.csv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Run the lifecycle

From the project root:

```bash
python -m src.eda
python -m src.train
python -m src.evaluate
```

Training creates:
- `artifacts/fraud_model.joblib` — fitted preprocessing + estimator pipeline
- `artifacts/model_metadata.json` — selected threshold, feature schema and split metadata
- `artifacts/drift_reference.json` — training feature distributions for PSI monitoring
- `reports/eda_summary.json`, `reports/metrics.json`, `reports/test_classification_report.txt`

## 5. Inference

### REST API

```bash
uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Prediction request requires all 30 model features:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 10000, "Amount": 149.62, "V1": -1.2, "V2": 0.4, "V3": 1.1, "V4": -0.2, "V5": 0.3, "V6": -0.1, "V7": 0.2, "V8": 0.1, "V9": -0.3, "V10": 0.2, "V11": 0.1, "V12": -0.2, "V13": 0.1, "V14": -0.1, "V15": 0.2, "V16": 0.1, "V17": -0.2, "V18": 0.1, "V19": 0.2, "V20": -0.1, "V21": 0.1, "V22": 0.2, "V23": -0.1, "V24": 0.1, "V25": 0.2, "V26": -0.1, "V27": 0.1, "V28": 0.2}'
```

The numerical values above are illustrative only and are not a known legitimate transaction. A prediction is not a transaction authorization decision.

### Batch scoring

Create a CSV with columns `Time`, `Amount`, `V1` ... `V28` and an optional `record_id` column:

```bash
python -m serving.predict_batch --input data/unseen_transactions.csv --output reports/predictions.csv
```

The output contains `record_id`, `fraud_probability`, and `predicted_class`.

## 6. Profiling and monitoring

```bash
python -m serving.benchmark --requests 1000
python -m src.monitor --input data/unseen_transactions.csv
```

- Benchmark reports local in-process p50/p95/p99 model inference latency and throughput. It is not a substitute for load-testing the deployed HTTP service.
- PSI compares incoming feature distributions with training reference bins. The report labels PSI >= 0.2 as a review signal and >= 0.25 as a stronger alert heuristic. These are configurable operational heuristics, not universal statistical laws.
- Also monitor API request count, p50/p95/p99 latency, error rate, schema-validation failures, fraud alert rate, and delayed-label precision/recall. Retraining should require investigation and validated labels, not drift alone.

## 7. Tests

```bash
pytest -q
```

## 8. Suggested repository structure

```text
MLME_Fraud_Detection/
├── data/                  # Put creditcard.csv here; do not commit private data
├── artifacts/             # Generated model artifacts
├── reports/               # Generated metrics and reports
├── src/
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   └── monitor.py
├── serving/
│   ├── app.py
│   ├── schemas.py
│   ├── predict_batch.py
│   └── benchmark.py
├── tests/
├── requirements.txt
└── README.md
```

## 9. Assignment report checklist

1. Problem formulation, target, features and online serving rationale.
2. Dataset description, class distribution, data-quality findings and duplicate policy.
3. Chronological split rationale and leakage safeguards.
4. Baseline and model comparison; class-weight handling.
5. Validation threshold selection and justified metrics (PR-AUC, precision, recall, F1, confusion matrix).
6. Serialization and API/batch inference architecture.
7. Empirical latency/throughput results from your own machine.
8. Edge-case tests, PSI monitoring plan, alert thresholds and fallback behavior.
9. Public Git repository link and reproducible setup/run instructions.

**Do not invent benchmark results or model scores in the report.** Run the scripts and use the generated outputs from your machine.

## 10. Assignment reports

The complete assignment report is available in both formats:

- [Download PDF Report](reports/Financial_Transaction_Fraud_Detection_Assignment_Report.pdf)

## 11. Dataset download

Download the European Credit Card Fraud Detection dataset from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, extract `creditcard.csv` and place it inside the project's `data/` directory.

Expected location:

`data/creditcard.csv`

The dataset is excluded from this Git repository because of its large file size.

## 12. Final model performance

Selected model: Random Forest

| Metric | Test result |
|---|---:|
| PR-AUC | 0.7742 |
| Precision | 0.8864 |
| Recall | 0.7500 |
| F1-score | 0.8125 |
| Decision threshold | 0.3197 |

The model was evaluated on an untouched chronological test partition.

