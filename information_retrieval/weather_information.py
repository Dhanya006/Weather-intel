import requests
import pandas as pd

from api.weather_api import CITIES, BASE_URL


def get_weather_information(city, days=7):

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    if not 1 <= days <= 7:
        raise ValueError("Days must be between 1 and 7")

    latitude, longitude = CITIES[city]

    params = {
        "latitude": latitude,
        "longitude": longitude,

        "hourly": [
            "temperature_2m",
            "apparent_temperature",
            "relative_humidity_2m",
            "precipitation_probability",
            "precipitation",
            "weather_code",
            "wind_speed_10m",
            "wind_gusts_10m",
            "uv_index"
        ],

        "daily": [
            "sunrise",
            "sunset",
            "uv_index_max",
            "precipitation_probability_max",
            "wind_gusts_10m_max",
            "weather_code"
        ],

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

    hourly = pd.DataFrame(data["hourly"])
    daily = pd.DataFrame(data["daily"])

    hourly["time"] = pd.to_datetime(hourly["time"])
    daily["time"] = pd.to_datetime(daily["time"])

    hourly["city"] = city
    daily["city"] = city

    return {
        "city": city,
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "timezone": data["timezone"],
        "hourly_units": data["hourly_units"],
        "daily_units": data["daily_units"],
        "hourly": hourly,
        "daily": daily
    }


if __name__ == "__main__":

    print("WEATHERINTEL AI - INFORMATION RETRIEVAL")
    print("=" * 60)

    for city in CITIES:

        try:

            result = get_weather_information(city)

            print(f"\nCity: {city}")
            print(f"Source: {result['source']}")
            print(f"Timezone: {result['timezone']}")
            print(f"Hourly records: {len(result['hourly'])}")
            print(f"Daily records: {len(result['daily'])}")

            print("\nDaily forecast:")
            print(result["daily"].to_string(index=False))

            print("\nStatus: SUCCESS")

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"Status: FAILED")
            print(f"Reason: {e}")