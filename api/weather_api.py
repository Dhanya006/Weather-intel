import requests

BASE_URL = "https://api.open-meteo.com/v1/forecast"

CITIES = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Hanoi": (21.0285, 105.8542),
    "Da Nang": (16.0544, 108.2022),
    "Ho Chi Minh City": (10.8231, 106.6297)
}


def get_current_weather(city):

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    latitude, longitude = CITIES[city]

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "surface_pressure",
            "cloud_cover",
            "wind_speed_10m",
            "wind_direction_10m"
        ],
        "timezone": "auto"
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


if __name__ == "__main__":

    print("WEATHERINTEL AI - LIVE API TEST")
    print("=" * 50)

    for city in CITIES:

        try:

            data = get_current_weather(city)
            weather = data["current"]
            units = data["current_units"]

            print(f"\nCity: {city}")
            print(f"Timezone: {data['timezone']}")

            for parameter, value in weather.items():

                unit = units.get(parameter, "")

                print(f"{parameter}: {value} {unit}")

            print("Status: SUCCESS")

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"Status: FAILED - {e}")