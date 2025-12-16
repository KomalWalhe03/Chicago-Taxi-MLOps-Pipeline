# schemas.py  
import pandera.pandas as pa
from pandera import Column, DataFrameSchema, Check

clean_schema = DataFrameSchema(
    {
        # ==================== TIMESTAMPS ====================
        "trip_start_timestamp": Column(pa.DateTime, nullable=False),
        "trip_end_timestamp":   Column(pa.DateTime, nullable=True),

        # ==================== CORE TRIP FEATURES ====================
        "trip_seconds": Column(
            pa.Float64,
            checks=[
                Check.gt(60),
                Check.lt(7200)
            ],
            nullable=False,
        ),

        "trip_miles": Column(
            pa.Float64,
            Check.gt(0),
            nullable=False,
        ),

        "pickup_community_area":  Column(pa.Float64, nullable=False),
        "dropoff_community_area": Column(pa.Float64, nullable=False),

        # ==================== TARGET ====================
        # Predicting trip_total WITHOUT fare components (no leakage)
        "trip_total": Column(
            pa.Float64,
            Check.ge(0),
            nullable=False,
        ),

        # ==================== CATEGORICAL / METADATA ====================
        "payment_type": Column(pa.Int64, nullable=True),
        "company":      Column(pa.String, nullable=True),

        # ==================== GEO FEATURES ====================
        "pickup_centroid_latitude": Column(
            pa.Float64,
            Check.between(41.6, 42.2),
            nullable=True,
        ),
        "pickup_centroid_longitude": Column(
            pa.Float64,
            Check.between(-88.0, -87.5),
            nullable=True,
        ),
        "dropoff_centroid_latitude": Column(
            pa.Float64,
            Check.between(41.6, 42.2),
            nullable=True,
        ),
        "dropoff_centroid_longitude": Column(
            pa.Float64,
            Check.between(-88.0, -87.5),
            nullable=True,
        ),

        # ==================== ENGINEERED FEATURES ====================
        "trip_duration_minutes": Column(
            pa.Float64,
            Check.gt(1),
            nullable=False,
        ),

        "hour_of_day": Column(
            pa.Int64,
            Check.between(0, 23),
            nullable=False,
        ),

        "day_of_week": Column(
            pa.Int64,
            Check.between(0, 6),
            nullable=False,
        ),

        "is_weekend": Column(
            pa.Int64,
            Check.isin([0, 1]),
            nullable=False,
        ),
    },
    coerce=True,
    strict=True,
)
