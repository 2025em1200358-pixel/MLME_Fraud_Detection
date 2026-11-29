import pandas as pd
from src.data import chronological_split

def test_chronological_split_is_ordered():
    df = pd.DataFrame({
        "Time": [4, 1, 3, 2, 5, 6, 7, 8, 9, 10],
        "Class": [0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    })
    train, val, test = chronological_split(df, 0.6, 0.2)
    assert train["Time"].is_monotonic_increasing
    assert val["Time"].is_monotonic_increasing
    assert test["Time"].is_monotonic_increasing
    assert train["Time"].max() < val["Time"].min()
    assert val["Time"].max() < test["Time"].min()
