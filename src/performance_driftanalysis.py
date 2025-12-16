import pandas as pd
import nannyml as nml
import os

# -----------------------------
# PATHS
# -----------------------------
REFERENCE_PATH = "data/train_with_predictions.csv"
PRODUCTION_PATH = "data/production_with_predictions.csv"
REPORT_DIR = "reports"

TARGET = "y_true"
PREDICTION = "y_pred"

os.makedirs(REPORT_DIR, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
reference_df = pd.read_csv(REFERENCE_PATH)
production_df = pd.read_csv(PRODUCTION_PATH)

print("✅ Data loaded")

# -----------------------------
# PERFORMANCE DRIFT CALCULATOR
# -----------------------------
calculator = nml.PerformanceCalculator(
    problem_type="regression",   # 🔑 REQUIRED
    y_true=TARGET,
    y_pred=PREDICTION,
    metrics=["rmse", "mae"]
)

# Fit on reference data
calculator.fit(reference_df)

# Calculate on production data
performance_results = calculator.calculate(production_df)

# -----------------------------
# RESULTS
# -----------------------------
summary_df = performance_results.to_df()

print("\n📉 Performance Drift Results (first 10 rows):")
print(summary_df.head(10))

# Save results
output_path = os.path.join(REPORT_DIR, "nannyml_performance_drift_results.csv")
summary_df.to_csv(output_path, index=False)

print("\n✅ Performance drift analysis completed")
print(f"📁 Results saved to: {output_path}")
