# 🚕 Chicago Taxi Fare Prediction — End-to-End MLOps Project

## 📌 Project Overview

This project implements a **full end-to-end MLOps workflow** using a public Chicago Taxi Trips dataset.
The pipeline demonstrates data ingestion, cleaning, automated model selection (AutoML), manual training, remote tracking, deployment, and drift monitoring.

The system covers:

* Time-based data preparation
* Model training and comparison
* Remote MLflow tracking and registry
* FastAPI model deployment
* Data drift and performance drift monitoring

---

### **1. 📂 Dataset**

* **Source:** Chicago Taxi Trips (public dataset)
* **Rows:** ~70K
* **Time Range:** Jan 2023 – Dec 2023
* **Target Variable:** `trip_total`

The dataset is **public, legally usable**, and contains sufficient temporal information to simulate real production drift.

---

### **2. 🧹 Data Cleaning & Feature Engineering**

Implemented a robust cleaning pipeline (`clean.py`) that:
1. **Handled Missing Values:** Dropped rows with critical missing data.
2. **Leakage Prevention:** Removed `fare`, `tips`, `tolls`, and `extras` columns *before* training to prevent data leakage.
3. **Feature Engineering:** Extracted `hour`, `day_of_week`, and `is_weekend` from timestamps.
4. **Text Normalization & Encoding:** Normalized payment_type, Applied label encoding to payment_type, mapping each category to a unique integer value.
5. **Schema Validation:** Validated the final dataset using Pandera, automatically removing any rows that violated the defined schema.

---

### **3. ⏱️ Time-Based Data Splitting**

The dataset was sorted chronologically and split as follows:

* **Training:** First 35%
* **Validation:** Next 35%
* **Test:** Final 30%

---
### **4. Model Selection & Development**

**4.1 🤖 AutoML & Model Selection Analysis**

* **Tool:** H2O AutoML
* **Purpose:** To identify the best performing algorithms. 
* AutoML was run **only on the training data**
* Based on RMSE(Root Mean Squared Error) and MAE(Mean Absolute Error), the **top three model types** were identified

**Figure 4.1:** Identifying the top three models based on RMSE, MAE, and R² in H2O Automl.

![Top 3 Model](images/Top_3_Models.png)
---

 **4.2 🛠 Manual Model Training**

Three standalone training scripts were written:

* Each script trains one selected algorithm
* Models were evaluated on validation and test sets
* Metrics logged:

  * RMSE
  * MAE
  * R²

All training scripts were executed on a local host environment and all runs were logged to the **same MLflow experiment** for direct comparison.

---

### **5. ☁️ Remote MLflow Tracking Setup**

To simulate a production-style workflow, a remote MLflow setup was used:

* The **MLflow tracking server** runs on an **AWS EC2** instance.
* **PostgreSQL (Neon)** is used as the **backend store** for experiment metadata.
* **AWS S3** is used to store **model artifacts**.
* All training scripts are configured to log runs to the **remote MLflow tracking URI**.

This setup allows experiments and models to be tracked in one place, making comparison, versioning, and model management much easier.

---

### **6. 🏆 Model Registry & Champion Selection**

* All three trained models were registered in **MLflow Model Registry** for version control and stage management.

* Models were compared using validation and test metrics
* The **GBM model** was selected as the **Champion Model** due to:

  * Lowest RMSE
  * Stable performance across time splits

**Comparison Table (Test Set Metrics):**

| Model Type | RMSE | MAE | R² | Status |
| :--- | :--- | :--- | :--- | :--- |
| **GBM (Gradient Boosting)** | **25.7** | **2.318** | **0.356** | **Champion** |
| DRF (Distributed Random Forest) | 25.7 | 2.348 | 0.356 | Challenger |
| XRT (Extremely Randomized Trees) | 25.71 | 2.399 | 0.356 | Challenger |

### Champion Model Selection
The **GBM model** was selected as the **Champion** because:
1.  It achieved the lowest **MAE (2.318)** on the test set, indicating slightly better precision than DRF and XRT.
2.  It achieved the lowest **Validation RMSE (4.383)** during training compared to XRT (4.486) and DRF (4.441).
3.  It demonstrated consistent generalization across validation and test splits.

**Figure 6.1:** Comparison of the top three models based on RMSE, MAE, and R².

![Top 3 models comparison](images/Comparison_table.png)

**Figure 6.2:** MLflow Model Registry showing registered models and their versions.

![Registered models in MLflow](images/Registered_models.png)

---

### **7. 🚀 FastAPI Deployment**

A FastAPI application was built to serve models from MLflow and to dynamically load artifacts from the S3 bucket.

**Endpoints:**
* `POST /predict/{model_name}`: Dynamic endpoint for selecting a model by name.
* `POST /predict_gbm`: Prediction using Gradient Boosting Machine.
* `POST /predict_drf`: Prediction using Distributed Random Forest.
* `POST /predict_xrt`: Prediction using Extremely Randomized Trees.

* Supports:

  * Single record prediction
  * Batch input
* Returns:

  * model
  * model_version 
  * Prediction
  * Timestamp

**Figure 7.1:** FastAPI Swagger UI showing available prediction endpoints.

![FastAPI Swagger UI](images/Swagger_UI.png)

**Figure 7.2:** GBM model input example.

![GBM example](images/GBM_example.png)

**Figure 7.3:** GBM model prediction output.

![GBM prediction](images/GBM_Prediction.png)

**Figure 7.4:** DRF model input example.

![DRF example](images/DRF_example.png)

**Figure 7.5:** DRF model prediction output.

![DRF prediction](images/DRF_Prediction.png)

**Figure 7.6:** XRT model input example.

![XRT example](images/XRT_example.png)

**Figure 7.7:** XRT model prediction output.

![XRT prediction](images/XRT_Prediction.png)

---

### **8. 📊 Model Drift Analysis**

A newer timeframe of data (2024) was used to simulate production traffic and compared against the training baseline (2023).


### **8.1 Data Drift**

* **Tool**: NannyML
* **Method**: Univariate drift detection
* **Metric**: Jensen–Shannon distance to measure feature distribution changes
* Minor drift detected in trip_seconds and company, likely due to evolving traffic patterns and new market participants but remained within statistical thresholds and was not significant.
* Monitored feature distribution changes over time.

### **8.2 Performance Drift**

* The deployed champion model (Gradient Boosting Machine) was evaluated on this dataset. 
* Compared `y_true` vs `y_pred`
* Metrics monitored: RMSE, MAE
* No statistically significant performance drift detected likely because the fundamental relationship between trip duration/distance and total fare remained stable between 2023 and 2024.
* Although MAE increased slightly during the production period, it remained within NannyML’s statistical control limits.

**Conclusion:** The deployed model demonstrates stable behavior in production with no significant data or performance drift detected during the monitored timeframe.


### Summary

The absence of drift indicates:

* Proper time-based splitting
* Robust feature engineering
* Stable model generalization

---

### 📦 Project Structure

```
├── MLPROJECT (VS Code Workspace) 
# VS Code workspace file
├── codespace/                   # Main project workspace
│   ├── .venv/                   # UV-based virtual environment
│   ├── data/                    # Raw, cleaned, and split datasets
│   ├── FastApi_predictions/     # Saved FastAPI prediction outputs
│   ├── images/                  # README images (plots, tables, UI screenshots)
│   ├── ML_metrics/              # Local model evaluation metrics
│   ├── mlruns/                  # Local MLflow runs (if any)
│   ├── Remote_ML_metrics/       # Metrics logged from remote MLflow
│   ├── reports/                 # Drift reports and analysis outputs
│   ├── Screenshots/             # Additional project screenshots
│   ├── src/                     # Source code
│   │   ├── automl.py            # H2O AutoML execution
│   │   ├── clean.py             # Data cleaning & feature engineering
│   │   ├── drift_data_analysis.py # Data drift detection
│   │   ├── performance_driftanalysis.py # Performance drift analysis
│   │   ├── ingest.py            # Data ingestion logic
│   │   ├── production_clean.py  # Production data preprocessing
│   │   ├── production_ingest.py # Production data ingestion
│   │   ├── predict_train_reference.py # Reference predictions
│   │   ├── predict_production_reference.py # Production predictions
│   │   ├── train_gbm.py         # GBM training script
│   │   ├── train_drf.py         # DRF training script
│   │   ├── train_xrt.py         # XRT training script
│   │   ├── chicago_taxi_gbm.py  # GBM model logic
│   │   ├── chicago_taxi_drf.py  # DRF model logic
│   │   ├── chicago_taxi_xrt.py  # XRT model logic
│   │   ├── fast_api_App.py      # FastAPI application
│   │   ├── schemas.py           # Pandera schema definitions
│   │   └── schemas_api.py       # FastAPI request schemas
│   ├── mlflow-key.pem           # EC2 access key (not committed publicly)
│   ├── pyproject.toml           # UV project configuration
│   ├── uv.lock                  # Dependency lock file
│   ├── .python-version          # Python version
│   ├── MLproject                # MLflow project configuration
│   └── README.md                # Project documentation

```

---

### **⚙️ Environment & Dependency Management**

* This project was developed entirely using a **UV-based Python environment**, as required.
* All scripts were executed using a UV-managed environment via the VS Code integrated terminal.
* Dependencies are managed using:
  * `pyproject.toml`
  * `uv.lock`
* A local virtual environment is stored in `.venv/`

This ensures full reproducibility and compliance with the course MLOps workflow requirements.

---

### **▶️ How to Run the Project (Command Line)**

* Create and Sync the UV Environment

```bash

uv venv             # Create virtual environment
uv sync		       # Install dependencies
uv add mlflow      # Add dependency
uv run python src/clean.py  # Run scripts
```
---

### **☁️ Connecting to AWS EC2 & Starting the Remote MLflow Server**

* From the project root directory, run:

```bash

# Restricts permissions on the EC2 private key (required by SSH)
chmod 400 mlflow-key.pem

# Connects to the EC2 instance using SSH
ssh -i mlflow-key.pem ubuntu@<EC2_PUBLIC_IP>

# Activates the Python virtual environment on the EC2 instance
source .venv/bin/activate

# Starts the MLflow Tracking Server with:
# - PostgreSQL (Neon) as backend store
# - AWS S3 as artifact store
# - Public access on port 5000
mlflow server \
  --backend-store-uri postgresql://<USER>:<PASSWORD>@<NEON_HOST>:5432/<DB_NAME> \
  --default-artifact-root s3://<S3_BUCKET_NAME> \
  --host 0.0.0.0 \
  --port 5000

# Opens remote Mlfloe server UI
http://<EC2_PUBLIC_IP>:5000

# Verifies that the MLflow server process is running
ps aux | grep mlflow

# Stops the MLflow server if needed 
kill <PROCESS_ID>

# Starts the FastAPI server for model inference
uvicorn src.fast_api_App:app --host 0.0.0.0 --port 8000

# Opens the Swagger UI to test prediction endpoints
http://<EC2_PUBLIC_IP>:8000/docs
```
---

### **✅ Key Takeaways**

* Built a **realistic MLOps pipeline**
* Used **industry-standard tools**
* Focused on **reproducibility, monitoring, and governance**

---

###  **Note:**

* Screenshots and comparison tables are included for documentation.
* Note: Subfolders such as metrics files, drift reports, and screenshots contain generated artifacts and visual evidence and are intentionally summarized here for clarity.


---

### **Team Members:** 
* Sai Sindhu Simhadri
* Komal Walhe, 
* Keerthana Bellam

**Course:** ADV TPS DS: ML OPS AND AI-1

---

### **🧠 Reflection**

This project helped us understand how to build a complete **end-to-end MLOps pipeline** going beyond just model training. We gained hands-on experience with time-based data splitting, model tracking, versioning, and deployment using MLflow and FastAPI. Setting up remote infrastructure on AWS EC2 with S3 and PostgreSQL taught us how real-world ML systems are managed at scale. The drift analysis highlighted the importance of continuously monitoring data and model performance in production. Overall, this project successfully bridged machine learning theory with **practical, production-ready MLOps workflows**.
