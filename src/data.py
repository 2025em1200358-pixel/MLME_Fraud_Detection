import pandas as pd
from src.config import DATA_PATH, FEATURES, TARGET

def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")
    labels = set(df[TARGET].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary Class values 0/1, found {labels}")
    return df




def chronological_split(df, train_frac=0.70, val_frac=0.15):

    if not (0 < train_frac < 1 and
            0 < val_frac < 1 and
            train_frac + val_frac < 1):
        raise ValueError("Invalid split proportions.")

    ordered = (
        df.sort_values("Time", kind="mergesort")
        .reset_index(drop=True)
    )

    n = len(ordered)

    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    # Determine timestamp boundaries
    train_cut_time = ordered.iloc[train_end]["Time"]
    val_cut_time = ordered.iloc[val_end]["Time"]

    # Keep identical timestamps together
    train = ordered[
        ordered["Time"] < train_cut_time
    ].copy()

    val = ordered[
        (ordered["Time"] >= train_cut_time) &
        (ordered["Time"] < val_cut_time)
    ].copy()

    test = ordered[
        ordered["Time"] >= val_cut_time
    ].copy()

    return train, val, test



def duplicate_diagnostics(df):
    duplicated = df.duplicated(keep=False)
    rows = df.loc[duplicated]
    # Compare feature-identical groups for conflicting labels.
    if rows.empty:
        conflicting = 0
        groups = 0
    else:
        label_counts = rows.groupby(FEATURES, dropna=False)[TARGET].nunique()
        conflicting = int((label_counts > 1).sum())
        groups = int(len(label_counts))
    return {
        "duplicate_rows_after_first_occurrence": int(df.duplicated().sum()),
        "rows_in_duplicate_groups_including_first": int(duplicated.sum()),
        "duplicate_feature_groups": groups,
        "feature_groups_with_conflicting_labels": conflicting,
    }
