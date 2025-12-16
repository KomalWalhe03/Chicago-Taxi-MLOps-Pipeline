import pandas as pd
import requests
import os
import time
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =========================
# CONFIG (DRIFT / PRODUCTION DATA)
# =========================
URL = "https://data.cityofchicago.org/resource/ajtu-isnz.json"


# AVAILABLE DATES
START_DATE = pd.Timestamp("2024-01-02")
END_DATE   = pd.Timestamp("2024-04-02")

CHUNK_DAYS = 7
ROW_LIMIT = 2000
TARGET_ROWS = 20000   # proportional to training downsampling

OUTPUT_PATH = "data/production_dataset.csv"

# =========================
# SESSION WITH RETRIES
# =========================
def create_session():
    retry = Retry(
        total=5,
        read=5,
        connect=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=1,
        pool_maxsize=1
    )

    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session

# =========================
# INGESTION
# =========================
def fetch_data():
    print(" Starting ingestion for PRODUCTION (drift) data")

    session = create_session()
    all_data = []
    current_start = START_DATE

    while current_start < END_DATE:
        current_end = min(current_start + pd.Timedelta(days=CHUNK_DAYS), END_DATE)

        print(f"📥 Fetching {current_start.date()} → {current_end.date()}")

        where_clause = (
            f"trip_start_timestamp >= '{current_start.isoformat()}' AND "
            f"trip_start_timestamp < '{current_end.isoformat()}' AND "
            f"trip_seconds > 0"
        )

        offset = 0
        while True:
            params = {
                "$where": where_clause,
                "$order": "trip_start_timestamp ASC",
                "$limit": ROW_LIMIT,
                "$offset": offset
            }

            try:
                resp = session.get(URL, params=params, timeout=30)
                resp.raise_for_status()
                batch = resp.json()
            except Exception:
                print("⚠️ Connection issue — resetting session")
                session.close()
                session = create_session()
                time.sleep(5)
                continue

            if not batch:
                break

            all_data.extend(batch)
            offset += ROW_LIMIT
            time.sleep(1.5)

        current_start = current_end

    print("=" * 60)
    print(f" Total raw records fetched: {len(all_data)}")
    print("=" * 60)

    # =========================
    # DATAFRAME SAFETY CHECKS
    # =========================
    if not all_data:
        print(" No data returned for the selected date range.")
        print(" Dataset may not be available for these dates.")
        return

    df = pd.DataFrame(all_data)

    if "trip_start_timestamp" not in df.columns:
        print(" trip_start_timestamp column missing.")
        print("Available columns:", df.columns.tolist())
        return

    df["trip_start_timestamp"] = pd.to_datetime(df["trip_start_timestamp"])
    df = df.sort_values("trip_start_timestamp")

    print(
        f" Date range: {df['trip_start_timestamp'].min()} → "
        f"{df['trip_start_timestamp'].max()}"
    )

    # =========================
    # TIME-PRESERVING DOWNSAMPLE
    # =========================
    step = max(1, len(df) // TARGET_ROWS)
    df = df.iloc[::step]

    print(f" Rows after downsampling: {len(df)}")
    print("=" * 60)

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f" SUCCESS: Drift data saved to {OUTPUT_PATH}")

# =========================
if __name__ == "__main__":
    fetch_data()
