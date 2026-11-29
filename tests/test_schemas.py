import pytest
from serving.schemas import Transaction

def valid_payload():
    return {"Time": 10.0, "Amount": 20.0, **{f"V{i}": 0.0 for i in range(1, 29)}}

def test_valid_transaction_schema():
    item = Transaction(**valid_payload())
    assert item.Amount == 20.0

def test_missing_feature_rejected():
    payload = valid_payload()
    payload.pop("V1")
    with pytest.raises(Exception):
        Transaction(**payload)

def test_extra_field_rejected():
    payload = valid_payload()
    payload["unexpected"] = 1
    with pytest.raises(Exception):
        Transaction(**payload)
