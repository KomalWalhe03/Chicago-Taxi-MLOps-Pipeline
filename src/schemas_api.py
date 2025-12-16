# schemas_api.py


from pydantic import BaseModel, Field
from typing import List, Union
from datetime import datetime


class TaxiInput(BaseModel):
    trip_seconds: int = Field(..., example=0)
    trip_miles: float = Field(..., example=0)
    pickup_community_area: int = Field(..., example=0)
    dropoff_community_area: int = Field(..., example=0)
    payment_type: int = Field(..., example=0)
    company: str = Field(..., example="abc")
    hour_of_day: int = Field(..., example=0)
    day_of_week: int = Field(..., example=0)
    is_weekend: int = Field(..., example=0)


BatchTaxiInput = Union[TaxiInput, List[TaxiInput]]


class PredictionResponse(BaseModel):
    model: str
    model_version: str
    prediction: float
    timestamp: datetime