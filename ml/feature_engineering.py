import json
import numpy as np
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

with open(
    BASE_DIR / "models" / "model_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

FEATURE_COLUMNS = metadata["feature_columns"]
CITIES = metadata["cities"]


def aggregate_daily(hourly_df):

    df = hourly_df.copy()

    df["date"] = pd.to_datetime(
        df["time"]
    ).dt.normalize()

    # Convert wind direction into circular features
    radians = np.deg2rad(df["wind_direction_10m"])

    df["wind_sin"] = np.sin(radians)
    df["wind_cos"] = np.cos(radians)

    # Convert hourly weather into daily statistics
    daily = df.groupby(
        ["city", "date"], as_index=False
    ).agg(
        temperature_mean=("temperature_2m", "mean"),
        temperature_min=("temperature_2m", "min"),
        temperature_max=("temperature_2m", "max"),
        humidity_mean=("relative_humidity_2m", "mean"),
        dew_point_mean=("dew_point_2m", "mean"),
        pressure_mean=("surface_pressure", "mean"),
        cloud_cover_mean=("cloud_cover", "mean"),
        wind_speed_mean=("wind_speed_10m", "mean"),
        wind_speed_max=("wind_speed_10m", "max"),
        rainfall_total=("precipitation", "sum"),
        wind_sin=("wind_sin", "mean"),
        wind_cos=("wind_cos", "mean")
    )

    return daily.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)


def build_features(hourly_df):

    daily = aggregate_daily(hourly_df)

    # Rain classification threshold
    daily["rain_today"] = (
        daily["rainfall_total"] >= 1.0
    ).astype(int)

    # Lag features
    lag_variables = [
        "rainfall_total",
        "humidity_mean",
        "pressure_mean",
        "temperature_mean",
        "cloud_cover_mean"
    ]

    for variable in lag_variables:

        for lag in [1, 2, 3]:

            daily[f"{variable}_lag_{lag}"] = (
                daily.groupby("city")[variable]
                .shift(lag)
            )

    # Rolling average features
    rolling_variables = [
        "rainfall_total",
        "humidity_mean",
        "pressure_mean",
        "temperature_mean"
    ]

    for variable in rolling_variables:

        for window in [3, 7]:

            daily[f"{variable}_rolling_{window}"] = (
                daily.groupby("city")[variable]
                .transform(
                    lambda x: x.rolling(window).mean()
                )
            )

    # Cyclical month features
    month = daily["date"].dt.month

    daily["month_sin"] = np.sin(
        2 * np.pi * (month - 1) / 12
    )

    daily["month_cos"] = np.cos(
        2 * np.pi * (month - 1) / 12
    )

    # Leap-year-aware day features
    day_of_year = daily["date"].dt.dayofyear

    days_in_year = np.where(
        daily["date"].dt.is_leap_year,
        366,
        365
    )

    daily["day_sin"] = np.sin(
        2 * np.pi * (day_of_year - 1) / days_in_year
    )

    daily["day_cos"] = np.cos(
        2 * np.pi * (day_of_year - 1) / days_in_year
    )

    # City one-hot encoding
    for city in CITIES:

        daily[f"city_{city}"] = (
            daily["city"] == city
        ).astype(int)

    # Select latest completed day for each city
    latest = daily.groupby("city").tail(1).copy()

    latest["target_date"] = (
        latest["date"] + pd.Timedelta(days=1)
    )

    # Validate feature availability
    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in latest.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    X = latest[FEATURE_COLUMNS].copy()

    if X.isna().any().any():
        raise ValueError("Missing feature values")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Invalid feature values")

    if X.shape[1] != 45:
        raise ValueError("Incorrect feature count")

    return latest, X