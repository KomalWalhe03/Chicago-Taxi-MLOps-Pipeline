# run_automl.py

import h2o
from h2o.automl import H2OAutoML
import os
import pandas as pd

def run_automl_regression():
    print("=" * 80)
    print("STARTING H2O AutoML FOR TRIP_TOTAL REGRESSION (LEAKAGE SAFE)")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Start H2O Cluster
    # ------------------------------------------------------------------
    h2o.init(max_mem_size="4G", port=54321)
    h2o.remove_all()

    # ------------------------------------------------------------------
    # 2. Configuration
    # ------------------------------------------------------------------
    Y_TARGET = "trip_total"
    TRAIN_PATH = "data/train.csv"

    if not os.path.exists(TRAIN_PATH):
        print(f"ERROR: {TRAIN_PATH} not found. Run data cleaning first.")
        h2o.cluster().shutdown(prompt=False)
        return

    # ------------------------------------------------------------------
    # 3. Load Training Data
    # ------------------------------------------------------------------
    print(f"Loading training data from {TRAIN_PATH}")
    hf_train = h2o.import_file(TRAIN_PATH)

    if Y_TARGET not in hf_train.columns:
        print(f"ERROR: Target '{Y_TARGET}' not found in dataset.")
        h2o.cluster().shutdown(prompt=False)
        return

    hf_train[Y_TARGET] = hf_train[Y_TARGET].asnumeric()

   

    # ------------------------------------------------------------------
    # 4. Define Excluded Columns
    # ------------------------------------------------------------------
    columns_to_exclude = [
        Y_TARGET,
        "trip_start_timestamp",
        "trip_end_timestamp",
        "pickup_centroid_latitude",
        "pickup_centroid_longitude",
        "dropoff_centroid_latitude",
        "dropoff_centroid_longitude"
    ]

    x = [col for col in hf_train.columns if col not in columns_to_exclude]

    print(f"Target (y): {Y_TARGET}")
    print(f"Number of predictors (X): {len(x)}")

    # ------------------------------------------------------------------
    # 5. Run H2O AutoML
    # ------------------------------------------------------------------
    print("\nStarting H2O AutoML (Regression, sorted by RMSE)...")

    aml = H2OAutoML(
        max_models=10,
        max_runtime_secs=600,
        nfolds=5,
        seed=42,
        sort_metric="RMSE",
        exclude_algos=["DeepLearning", "StackedEnsemble"]
    )

    aml.train(
        x=x,
        y=Y_TARGET,
        training_frame=hf_train
    )

    # ------------------------------------------------------------------
    # 6. Leaderboard + Metrics
    # ------------------------------------------------------------------
    lb = aml.leaderboard.as_data_frame()

    r2_list = []
    mae_list = []

    print("\nCalculating cross-validated R² and MAE...")
    for model_id in lb["model_id"]:
        model = h2o.get_model(model_id)
        r2_list.append(model.r2(xval=True))
        mae_list.append(model.mae(xval=True))

    lb["r2"] = r2_list
    lb["mae"] = mae_list

    print("\n" + "=" * 80)
    print("FULL AUTOML LEADERBOARD (CROSS-VALIDATED METRICS)")
    print("=" * 80)
    print(
        lb[
            ["model_id", "rmse", "r2", "mae", "mse", "rmsle"]
        ].to_string(index=False)
    )
    print("=" * 80)

    # Save leaderboard
    os.makedirs("data", exist_ok=True)
    lb.to_csv("data/aml_leaderboard.csv", index=False)
    print("Leaderboard saved to data/aml_leaderboard.csv")

    # ------------------------------------------------------------------
    # 7. Select Top 3 DISTINCT Algorithms
    # ------------------------------------------------------------------
    lb["algorithm"] = lb["model_id"].apply(lambda x: x.split("_")[0])

    top_models = []
    for algo in ["GBM", "DRF", "XRT"]:
        algo_models = lb[lb["algorithm"] == algo]
        if not algo_models.empty:
            top_models.append(algo_models.nsmallest(1, "rmse"))

    top_models_df = pd.concat(top_models).reset_index(drop=True)
    top_models_df["Reason"] = top_models_df["algorithm"].apply(
        lambda x: f"Best {x} model based on RMSE"
    )

    top_models_df.to_csv("data/top_models.csv", index=False)

    print("\nTOP 3 DISTINCT MODELS:")
    print(
        top_models_df[
            ["model_id", "algorithm", "rmse", "r2", "mae", "Reason"]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 8. Keep H2O UI Alive for Inspection
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("H2O UI running at: http://127.0.0.1:54321")
    print("Press ENTER here to shut down H2O.")
    print("=" * 80)
    input()

    # ------------------------------------------------------------------
    # 9. Shutdown H2O
    # ------------------------------------------------------------------
    h2o.cluster().shutdown(prompt=False)
    print("H2O cluster shut down cleanly.")

if __name__ == "__main__":
    run_automl_regression()