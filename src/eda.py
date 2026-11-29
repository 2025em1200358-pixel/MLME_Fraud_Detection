import json
from src.config import DATA_PATH, REPORT_DIR
from src.data import load_dataset, duplicate_diagnostics

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    summary = {
        "shape": list(df.shape),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_diagnostics": duplicate_diagnostics(df),
        "class_counts": {str(k): int(v) for k, v in df["Class"].value_counts().items()},
        "class_percentages": {str(k): float(v * 100) for k, v in df["Class"].value_counts(normalize=True).items()},
        "time_sorted_in_input": bool(df["Time"].is_monotonic_increasing),
        "time_min": float(df["Time"].min()),
        "time_max": float(df["Time"].max()),
        "amount_by_class": df.groupby("Class")["Amount"].describe().round(4).to_dict(),
        "fraud_by_time_decile": (
            df.assign(time_decile=__import__("pandas").qcut(df["Time"], q=10, duplicates="drop"))
              .groupby("time_decile", observed=True)["Class"].agg(["count", "sum"]).reset_index()
              .astype({"count": int, "sum": int}).to_dict(orient="records")
        ),
    }
    out = REPORT_DIR / "eda_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved: {out}")

if __name__ == "__main__":
    main()
