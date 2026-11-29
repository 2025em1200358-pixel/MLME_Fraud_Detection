
import pandas as pd

from src.data import load_dataset, chronological_split
from src.config import FEATURES, TARGET

# Load data
df = load_dataset()

# Chronological split
train, val, test = chronological_split(
    df,
    train_frac=0.70,
    val_frac=0.15
)

# Inspect each partition
for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(f"\n{name}")
    print("-" * 40)

    print("Records:", len(part))
    print("Fraud cases:", part[TARGET].sum())
    print("Legitimate:", (part[TARGET] == 0).sum())

    print(
        "Fraud percentage:",
        round(part[TARGET].mean() * 100, 4)
    )

    print(
        "Time range:",
        part["Time"].min(),
        "to",
        part["Time"].max()
    )

# Verify chronological ordering
print("\nChronological verification")

print(
    train["Time"].max() < val["Time"].min()
)

print(
    val["Time"].max() < test["Time"].min()
)

# Check duplicate records across partitions
combined = []

for name, part in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    temp = part[FEATURES + [TARGET]].copy()
    temp["split"] = name
    combined.append(temp)

combined = pd.concat(combined, ignore_index=True)

combined["fingerprint"] = pd.util.hash_pandas_object(
    combined[FEATURES + [TARGET]],
    index=False
)

split_overlap = (
    combined.groupby("fingerprint")["split"]
    .nunique()
)

print(
    "\nDuplicate feature groups crossing partitions:",
    (split_overlap > 1).sum()
)

