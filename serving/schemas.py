
from pydantic import BaseModel, ConfigDict, Field
from typing import Annotated

Number = Annotated[float, Field(allow_inf_nan=False)]

class Transaction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    Time: Annotated[float, Field(ge=0, allow_inf_nan=False)]

    # Reject amounts outside the observed dataset range.
    Amount: Annotated[
        float,
        Field(ge=0, le=25691.16, allow_inf_nan=False)
    ]

    V1: Number
    V2: Number
    V3: Number
    V4: Number
    V5: Number
    V6: Number
    V7: Number
    V8: Number
    V9: Number
    V10: Number
    V11: Number
    V12: Number
    V13: Number
    V14: Number
    V15: Number
    V16: Number
    V17: Number
    V18: Number
    V19: Number
    V20: Number
    V21: Number
    V22: Number
    V23: Number
    V24: Number
    V25: Number
    V26: Number
    V27: Number
    V28: Number


class PredictionResponse(BaseModel):
    fraud_probability: float
    predicted_class: int
    decision_threshold: float

