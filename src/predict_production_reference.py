# we are calculating the predictions which can be used for performing drift analysis later.

import pandas as pd
import mlflow

mlflow.set_tracking_uri("http://<Ec2_Public_IP>:5000")  # <-- IMPORTANT

MODEL_URI = "models:/ChicagoTaxi_Champion_GBM/1"
INPUT_PATH = "data/production_cleaned_data.csv"
OUTPUT_PATH = "data/production_with_predictions.csv"

TARGET = "trip_total"

df = pd.read_csv(INPUT_PATH, parse_dates=["trip_start_timestamp"])

X = df.drop(columns=[TARGET])
y_true = df[TARGET]

model = mlflow.pyfunc.load_model(MODEL_URI)

df["y_pred"] = model.predict(X)
df["y_true"] = y_true

df.to_csv(OUTPUT_PATH, index=False)

print("✅ Production predictions generated")
