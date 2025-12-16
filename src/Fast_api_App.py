# App.py
from fastapi import FastAPI, HTTPException
import pandas as pd
from datetime import datetime
from typing import Union, List
import mlflow

from schemas_api import TaxiInput, BatchTaxiInput, PredictionResponse

app = FastAPI(
    title="Chicago Taxi Trip Total Prediction API",
    version="1.0"
)

MODEL_URIS = {
    "gbm": "models:/ChicagoTaxi_Champion_GBM/1",
    "drf": "models:/ChicagoTaxi_DRF/1",
    "xrt": "models:/ChicagoTaxi_XRT/1"
}


@app.get("/")
def root():
    return {"status": "API running"}


@app.post("/predict/{model_name}", response_model=PredictionResponse)
def predict(model_name: str, payload: Union[TaxiInput, List[TaxiInput]]):

    if model_name not in MODEL_URIS:
        raise HTTPException(status_code=404, detail="Invalid model name")

    try:
        model = mlflow.pyfunc.load_model(MODEL_URIS[model_name])

        if isinstance(payload, list):
            df = pd.DataFrame([p.model_dump() for p in payload])
        else:
            df = pd.DataFrame([payload.model_dump()])

        preds = model.predict(df)
        prediction = float(preds.iloc[0]) if hasattr(preds, "iloc") else float(preds[0])

        return PredictionResponse(
            model=model_name,
            model_version=MODEL_URIS[model_name].split("/")[-1],
            prediction=prediction,
            timestamp=datetime.utcnow()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))





# models/load_models.py

import mlflow

MODEL_URIS = {
    "gbm": "models:/ChicagoTaxi_Champion_GBM/1",
    "drf": "models:/ChicagoTaxi_DRF/1",
    "xrt": "models:/ChicagoTaxi_XRT/1"
}

def load_model(model_name: str):
    if model_name not in MODEL_URIS:
        raise ValueError(f"Invalid model name: {model_name}")

    uri = MODEL_URIS[model_name]
    model = mlflow.pyfunc.load_model(uri)

    # extract version safely
    version = uri.split("/")[-1]

    return model, version
