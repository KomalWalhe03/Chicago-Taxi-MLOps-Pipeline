# Chicago Taxi Fare Prediction — End-to-End MLOps Pipeline

## 👤 My Contributions (Resume Alignment)
**Role:** MLOps Architect & Cloud Engineer
* **AWS Architecture:** Architected the full-cycle MLOps pipeline on **AWS EC2**, configuring **S3** for artifact storage and **PostgreSQL** for metadata management.
* **Model Evaluation:** Engineered the **Champion-Challenger** evaluation system using **H2O AutoML**, selecting the Gradient Boosting (GBM) model as the production champion.
* **Deployment & Monitoring:** Deployed the real-time inference API using **FastAPI** and implemented production monitoring with **NannyML** to detect data and performance drift.

---

## Project Overview
This repository contains a production-ready MLOps pipeline for predicting taxi fares. It moves beyond simple model training to handle the full lifecycle: data ingestion, automated model selection, remote tracking, deployment, and drift monitoring.

**Key Technical Features:**
* **AutoML & Manual Training:** Comparison of H2O AutoML vs. custom-tuned Gradient Boosting models.
* **Remote Tracking:** AWS EC2 hosting MLflow with a PostgreSQL backend and S3 artifact store.
* **Deployment:** FastAPI service for real-time inference.
* **Drift Monitoring:** Statistical analysis of data and model performance over time (2023 vs. 2024 data).

## Data Source & Preparation
**Dataset:** [Chicago Taxi Trips](https://data.cityofchicago.org/Transportation/Taxi-Trips/wrvz-psew) (Public)
* **Volume:** ~70,000 rows (Jan 2023 – Dec 2023)
* **Target:** `trip_total`

**Cleaning Pipeline (`src/clean.py`):**
To prevent data leakage and ensure quality, the pipeline performs:
* **Leakage Removal:** Drops `fare`, `tips`, `tolls`, and `extras` before training.
* **Feature Engineering:** Extracts temporal features (`hour`, `day_of_week`, `is_weekend`).
* **Schema Validation:** Uses Pandera to strictly enforce data types and drop invalid rows.

## Model Development

### 1. AutoML Baseline
We initially ran H2O AutoML on the training set to identify candidate algorithms. The analysis highlighted Gradient Boosting Machines (GBM) and Distributed Random Forests (DRF) as the top performers based on RMSE and MAE.

![Top 3 Models](images/Top_3_Models.png)

### 2. Manual Training & Experimentation
Based on the AutoML results, we developed standalone training scripts for three models. All runs were logged to a remote MLflow server for direct comparison.

| Model Type | RMSE | MAE | R² | Status |
| :--- | :--- | :--- | :--- | :--- |
| **GBM (Gradient Boosting)** | **25.7** | **2.318** | **0.356** | **Champion** |
| DRF (Random Forest) | 25.7 | 2.348 | 0.356 | Challenger |
| XRT (Extremely Randomized) | 25.71 | 2.399 | 0.356 | Challenger |

**Champion Selection:**
The GBM model was selected for deployment because it achieved the lowest validation RMSE (4.383) and demonstrated the most stable generalization on the test set.

![Model Comparison](images/Comparison_table.png)

## MLOps Infrastructure
We simulated a production environment using AWS. Instead of local file logging, all experiments report to a centralized server.

* **Tracking Server:** AWS EC2 (Ubuntu) running MLflow.
* **Metadata Store:** PostgreSQL (Neon).
* **Artifact Store:** AWS S3 Bucket.

![Registered models in MLflow](images/Registered_models.png)

## Deployment (FastAPI)
The Champion model is served via a FastAPI application that dynamically loads artifacts from S3.

**Endpoints:**
* `POST /predict_gbm`: Primary inference endpoint.
* `POST /predict/{model_name}`: Dynamic routing for A/B testing challengers.

![FastAPI Swagger UI](images/Swagger_UI.png)

## Drift Analysis
We evaluated the model on newer data (2024) to check for degradation.

* **Data Drift:** Detected minor shifts in `trip_seconds` and `company` (calculated via Jensen–Shannon distance using NannyML), likely due to seasonal traffic patterns.
* **Concept Drift:** The relationship between trip duration and fare remained stable. The model's error metrics (RMSE/MAE) on 2024 data stayed within statistical control limits, requiring no immediate retraining.

## Project Structure

```text
├── data/                  # Raw and processed datasets
├── src/                   # Source code
│   ├── clean.py           # Preprocessing & Pandera validation
│   ├── ingest.py          # Data ingestion
│   ├── train_gbm.py       # Training script (GBM)
│   ├── fast_api_App.py    # Inference server
│   ├── drift_analysis.py  # NannyML monitoring scripts
│   └── schemas.py         # Data validation schemas
├── reports/               # Generated drift reports
├── MLproject              # MLflow entry points
├── pyproject.toml         # UV dependency management
└── README.md              # Project documentation
```

## Usage

**1. Environment Setup (using uv)**
```bash
uv venv
uv sync
```

**2. Run Remote Tracking (AWS)**

```Bash

# Connect to EC2
ssh -i mlflow-key.pem ubuntu@<EC2_PUBLIC_IP>

# Start MLflow Server
mlflow server \
  --backend-store-uri postgresql://<USER>:<PASS>@<HOST>/<DB> \
  --default-artifact-root s3://<BUCKET_NAME> \
  --host 0.0.0.0 --port 5000
```

**3. Start Inference API**

```Bash

uvicorn src.fast_api_App:app --host 0.0.0.0 --port 8000
```

Team Members:

* Sai Sindhu Simhadri

**Komal Walhe**

* Keerthana Bellam