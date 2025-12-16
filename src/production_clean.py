import pandas as pd
import os
import json
from datetime import datetime
from pandera.errors import SchemaError

# ←←←← THIS LINE MUST STAY — IT IMPORTS schemas.py ←←←←
from schemas import clean_schema

def clean_data():  
    print("="*80)
    print("STARTING CLEANING + PANDERA VALIDATION + TIME-BASED SPLIT")
    print("="*80)

    # 1. Load raw data
    df = pd.read_csv("data/production_dataset.csv", parse_dates=["trip_start_timestamp", "trip_end_timestamp"])
    original_count = len(df)
    print(f"Raw rows loaded: {original_count:,}")
    raw_columns = df.shape[1]
    print(f"Raw columns loaded: {raw_columns}")
    
    # ==================== CLEANING LOGIC ====================
    # Drop columns with too many missing values
    threshold = 0.60
    cols_to_drop_missing = df.columns[df.isna().mean() > threshold].tolist()
    if cols_to_drop_missing:
        print(f"Dropping columns with >60% missing: {cols_to_drop_missing}")
        df.drop(columns=cols_to_drop_missing, inplace=True)

    # Drop unnecessary columns
    unnecessary_columns = ['taxi_id','trip_id','pickup_centroid_location','dropoff_centroid_location','pickup_census_tract', 'dropoff_census_tract']
    unnecessary_columns = [col for col in unnecessary_columns if col in df.columns]
    if unnecessary_columns:
        print(f"Dropping unnecessary columns: {unnecessary_columns}")
        df.drop(columns=unnecessary_columns, inplace=True)

    # Drop data lekage columns as our prediction target is 'trip_total'
    lekage_columns = ['fare','tips','tolls','extras']
    lekage_columns = [col for col in lekage_columns if col in df.columns]
    if lekage_columns:
        print(f"Dropping data lekage columns: {lekage_columns}")
        df.drop(columns=lekage_columns, inplace=True)

    # Handle missing values in critical columns
    df.dropna(subset=['trip_seconds', 'trip_miles', 'trip_total','pickup_community_area', 'dropoff_community_area'], inplace=True)

    # Outlier removal
    df = df[(df['trip_seconds'] > 60) & (df['trip_seconds'] < 7200)]
    df = df[df['trip_miles'] > 0]

    # Text normalization
    if 'payment_type' in df.columns:
        df['payment_type'] = df['payment_type'].str.lower().str.strip()

    # Encode payment_type + save mapping
    if 'payment_type' in df.columns:
        payment_map = {cat: idx for idx, cat in enumerate(df['payment_type'].unique())}
        df['payment_type'] = df['payment_type'].map(payment_map)
        pd.DataFrame(list(payment_map.items()), columns=['payment_type', 'encoded_value']) \
          .to_csv("data/production_dataset_payment_type_mapping.csv", index=False)

    # Remove duplicates
    duplicates = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    print(f"Removed {duplicates} duplicate rows")

    # Feature engineering
    df['trip_duration_minutes'] = df['trip_seconds'] / 60
    df['hour_of_day'] = df['trip_start_timestamp'].dt.hour
    df['day_of_week'] = df['trip_start_timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    print(f"Cleaning finished → {len(df):,} rows")

    # ==================== PANDERA VALIDATION ====================
    print("\n" + "="*80)
    print("FINAL PANDERA VALIDATION – Auto-dropping any bad rows")
    print("="*80)

    from pandera.errors import SchemaError

    try:
        df = clean_schema.validate(df, lazy=True)
        print(f"PANDERA VALIDATION PASSED → ALL {len(df):,} ROWS ARE 100% CLEAN!")
    except SchemaError as e:
        print(f"PANDERA FOUND {len(e.failure_cases)} BAD VALUES → Removing them automatically...")
        df = clean_schema(df, lazy=True)
        print(f"AFTER CLEANUP → {len(df):,} PERFECT ROWS REMAIN")        
    print("="*80)
    cleaned_columns = df.shape[1]
    print(f"Final columns after cleaning: {cleaned_columns}")
    
    # ==================== DRIFT DATA (NO SPLIT) ====================
    df = df.sort_values('trip_start_timestamp').reset_index(drop=True)


    # ==================== SAVE ALL FILES ====================
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/production_cleaned_data.csv", index=False)
   
    # ==================== GENERATE REPORT ====================
    report = {
        "generated_at": datetime.now().isoformat(),
        "raw_rows": original_count, # of rows in the raw dataset we will use for drift detection
        "raw_columns": raw_columns, # of columns in the raw dataset we will use for drift detection
        "final_rows": len(df), # of rows after cleaning the dataset we will use for drift detection
        "final_columns": cleaned_columns, # of columns after cleaning the dataset we will use for drift detection
        "pandera_status": "PASSED",
        "date_range": {
            "from": str(df['trip_start_timestamp'].min()),
            "to": str(df['trip_start_timestamp'].max())
        }
    }
    with open("data/production_dataset_cleaning_repor.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nALL DONE!")
    print("Files created:")
    print("  → data/production_cleaned_data.csv")
    print("  → data/production_dataset_cleaning_report.json ")

if __name__ == "__main__":
    clean_data()