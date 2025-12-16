import pandas as pd
import mlflow

mlflow.set_tracking_uri("http://<Ec2_Public_IP>:5000")

MODEL_URI = "models:/ChicagoTaxi_Champion_GBM/1"
TRAIN_PATH = "data/train.csv"
OUTPUT_PATH = "data/train_with_predictions.csv"

TARGET = "trip_total"

# Load train data
df = pd.read_csv(TRAIN_PATH, parse_dates=["trip_start_timestamp"])

X = df.drop(columns=[TARGET])
y_true = df[TARGET]

# Load model
model = mlflow.pyfunc.load_model(MODEL_URI)

# Predict
df["y_pred"] = model.predict(X)
df["y_true"] = y_true

# Save
df.to_csv(OUTPUT_PATH, index=False)

print("✅ Reference (train) predictions generated")
print(f"📁 Saved to {OUTPUT_PATH}")
