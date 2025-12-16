# train_drf.py for remote Mlflow server
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import os
import mlflow
import mlflow.h2o
import h2o
import pandas as pd
import matplotlib.pyplot as plt
from h2o.estimators import H2ORandomForestEstimator

# ------------------- MLflow Setup -------------------

MLFLOW_TRACKING_URI = "http://<Ec2_Public_IP>:5000" # Remote MLflow Server
EXPERIMENT_NAME = "Chicago_Taxi_Trip_Total"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)


def train_drf():
    """Train DRF, evaluate on validation & test, log everything to MLflow."""

    # ------------------- Initialize H2O -------------------
    h2o.init(max_mem_size="4G")
    h2o.remove_all()

    # ------------------- Load Data -------------------
    train = h2o.import_file("data/train.csv")
    valid = h2o.import_file("data/validate.csv")
    test  = h2o.import_file("data/test.csv")

    # ------------------- Define Columns -------------------
    target = "trip_total"
    drop_cols = [
        target, "trip_id", "taxi_id",
        "trip_start_timestamp", "trip_end_timestamp",
        "pickup_centroid_latitude", "pickup_centroid_longitude",
        "dropoff_centroid_latitude", "dropoff_centroid_longitude"]

    features = [c for c in train.columns if c not in drop_cols]

    # ------------------- Train DRF -------------------
    with mlflow.start_run(run_name="DRF_Model"):

        drf = H2ORandomForestEstimator(
            ntrees=100,
            max_depth=20,
            sample_rate=0.8,
            nfolds=5,
            seed=42
        )

        drf.train(
            x=features,
            y=target,
            training_frame=train,
            validation_frame=valid
        )

        # ------------------- Evaluate -------------------
        perf_valid = drf.model_performance(valid)
        perf_test  = drf.model_performance(test)

        val_rmse = perf_valid.rmse()
        val_mae  = perf_valid.mae()
        val_r2   = perf_valid.r2()

        test_rmse = perf_test.rmse()
        test_mae  = perf_test.mae()
        test_r2   = perf_test.r2()

        # ------------------- Log Parameters -------------------
        mlflow.log_param("algorithm", "DRF")
        mlflow.log_param("target", "trip_total")
        mlflow.log_param("ntrees", 100)
        mlflow.log_param("max_depth", 20)
        mlflow.log_param("sample_rate", 0.8)
        mlflow.log_param("nfolds", 5)

        # ------------------- Log Metrics -------------------
        mlflow.log_metric("val_rmse", val_rmse)
        mlflow.log_metric("val_mae", val_mae)
        mlflow.log_metric("val_r2", val_r2)

        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_mae", test_mae)
        mlflow.log_metric("test_r2", test_r2)

        # ------------------- Save Metrics as Artifact -------------------
        metrics_df = pd.DataFrame({
            "dataset": ["validation", "test"],
            "rmse": [val_rmse, test_rmse],
            "mae": [val_mae, test_mae],
            "r2": [val_r2, test_r2]
        })

        metrics_path = "Remote_ML_metrics/chicagotaxi_drf_metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        mlflow.log_artifact(metrics_path)

        # ------------------- Feature Importance Plot -------------------
        varimp = drf.varimp(use_pandas=True)

        plt.figure(figsize=(8, 6))
        plt.barh(varimp["variable"], varimp["relative_importance"])
        plt.xlabel("Relative Importance")
        plt.title("DRF Feature Importance")
        plt.tight_layout()

        fi_path = "Remote_ML_metrics/chicagotaxi_drf_feature_importance.png" # this file is for the remote server mlflow
        plt.savefig(fi_path)
        plt.close()

        mlflow.log_artifact(fi_path)

        # ------------------- Log Model -------------------
        mlflow.h2o.log_model(
            h2o_model=drf,
            artifact_path="model",
            registered_model_name="ChicagoTaxi_DRF")

        # ------------------- Console Output -------------------
        print("\n====================== DRF RESULTS ======================")
        print(f"Validation RMSE: {val_rmse:.4f}")
        print(f"Validation MAE : {val_mae:.4f}")
        print(f"Validation R²  : {val_r2:.4f}")
        print("-" * 55)
        print(f"Test RMSE      : {test_rmse:.4f}")
        print(f"Test MAE       : {test_mae:.4f}")
        print(f"Test R²        : {test_r2:.4f}")
        print("=========================================================\n")

    # ------------------- Shutdown -------------------
    h2o.cluster().shutdown(prompt=False)


if __name__ == "__main__":
    train_drf()