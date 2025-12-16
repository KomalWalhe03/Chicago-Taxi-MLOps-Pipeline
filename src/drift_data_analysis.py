import pandas as pd
import nannyml as nml
import os

# =========================
# CONFIG
# =========================
REFERENCE_PATH = "data/train.csv"                 # training (reference) data
ANALYSIS_PATH = "data/production_cleaned_data.csv"  # production data
REPORT_DIR = "reports"

os.makedirs(REPORT_DIR, exist_ok=True)

TARGET = "trip_total"   # must be removed for data drift

# =========================
# LOAD DATA
# =========================
reference_df = pd.read_csv(REFERENCE_PATH)
analysis_df = pd.read_csv(ANALYSIS_PATH)

print("✅ Data loaded")

# =========================
# DROP TARGET COLUMN
# =========================
if TARGET in reference_df.columns:
    reference_df = reference_df.drop(columns=[TARGET])
    analysis_df = analysis_df.drop(columns=[TARGET])
    print(f"🧹 Dropped target column: {TARGET}")

# =========================
# SELECT FEATURES
# =========================
features = reference_df.columns.tolist()

print(f"📊 Number of features monitored: {len(features)}")

# =========================
# DATA DRIFT CALCULATOR
# =========================
calculator = nml.UnivariateDriftCalculator(
    column_names=features,
    chunk_size=2000   # matches your production chunking
)

# Fit on reference (training) data
calculator.fit(reference_df)

# Calculate drift on production data
drift_results = calculator.calculate(analysis_df)

# =========================
# RESULTS
# =========================
summary_df = drift_results.to_df()

print("\n📉 Data Drift Results (first 10 rows):")
print(summary_df.head(10))

# Save results
output_path = os.path.join(REPORT_DIR, "nannyml_data_drift_results.csv")
summary_df.to_csv(output_path, index=False)

print("\n✅ Data drift analysis completed")
print(f"📁 Results saved to: {output_path}")
