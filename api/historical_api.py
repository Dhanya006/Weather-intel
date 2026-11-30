import requests
import pandas as pd

from api.weather_api import CITIES, BASE_URL


HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation"
]


def get_recent_weather(city, days=7):

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    latitude, longitude = CITIES[city]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": HOURLY_VARIABLES,
        "past_days": days,
        "forecast_days": 1,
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

    # Determine today's date in the city's timezone
    today = pd.Timestamp.now(
        tz=data["timezone"]
    ).date()

    # Exclude today's incomplete weather data
    df = df[df["time"].dt.date < today].copy()

    df["city"] = city
    df["latitude"] = latitude
    df["longitude"] = longitude
    df["date"] = df["time"].dt.normalize()

    df = df.sort_values("time").reset_index(drop=True)

    # Validate retrieved data
    if len(df) != days * 24:
        raise ValueError("Unexpected hourly record count")

    if df[HOURLY_VARIABLES].isna().any().any():
        raise ValueError("Missing weather values")

    if df["time"].duplicated().any():
        raise ValueError("Duplicate timestamps")

    daily_counts = df.groupby("date").size()

    if len(daily_counts) != days or not daily_counts.eq(24).all():
        raise ValueError("Incomplete daily weather records")

    if not df["time"].diff().dropna().eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError("Irregular hourly intervals")

    return df


if __name__ == "__main__":

    print("WEATHERINTEL AI - RECENT WEATHER TEST")
    print("=" * 50)

    for city in CITIES:

        try:

            df = get_recent_weather(city)

            print(f"\nCity: {city}")
            print("Dataset shape:", df.shape)
            print("Start:", df["time"].min())
            print("End:", df["time"].max())
            print("Missing values:", df.isna().sum().sum())
            print("Unique days:", df["date"].nunique())
            print("Duplicate timestamps:",
                  df["time"].duplicated().sum())

            print("Status: SUCCESS")

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"Status: FAILED - {e}")