import requests
import pandas as pd

from api.weather_api import CITIES, BASE_URL


FORECAST_MODELS = {
    "ECMWF": "ecmwf_ifs025",
    "GFS": "gfs_seamless"
}

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m"
]


def get_external_forecast(city, model_name, days=7):

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    if model_name not in FORECAST_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")

    latitude, longitude = CITIES[city]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": HOURLY_VARIABLES,
        "models": FORECAST_MODELS[model_name],
        "forecast_days": days,
        "timezone": "auto",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm"
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data["hourly"])

    df["time"] = pd.to_datetime(df["time"])

    df["date"] = df["time"].dt.normalize()

    # Validate hourly data
    if df[HOURLY_VARIABLES].isna().any().any():
        raise ValueError("Missing forecast values")

    if df["time"].duplicated().any():
        raise ValueError("Duplicate forecast timestamps")

    daily_counts = df.groupby("date").size()

    if len(daily_counts) != days or not daily_counts.eq(24).all():
        raise ValueError("Incomplete forecast days")

    # Match our ML model's daily aggregations
    daily = df.groupby("date", as_index=False).agg(
        rainfall_tomorrow=("precipitation", "sum"),
        temp_min_tomorrow=("temperature_2m", "min"),
        temp_max_tomorrow=("temperature_2m", "max"),
        humidity_tomorrow=("relative_humidity_2m", "mean"),
        wind_speed_tomorrow=("wind_speed_10m", "mean")
    )

    # Same rain threshold as our ML models
    daily["rain_prediction"] = (
        daily["rainfall_tomorrow"] >= 1.0
    ).astype(int)

    daily["city"] = city
    daily["model"] = model_name

    return daily


if __name__ == "__main__":

    print("WEATHERINTEL AI - EXTERNAL FORECAST TEST")
    print("=" * 60)

    for city in CITIES:

        for model_name in FORECAST_MODELS:

            try:

                forecast = get_external_forecast(
                    city,
                    model_name
                )

                print(f"\nCity: {city}")
                print(f"Model: {model_name}")
                print("Forecast days:", len(forecast))

                print(
                    forecast.head(1)
                    .round(3)
                    .to_string(index=False)
                )

                print("Status: SUCCESS")

            except Exception as e:

                print(f"\nCity: {city}")
                print(f"Model: {model_name}")
                print(f"Status: FAILED - {e}")