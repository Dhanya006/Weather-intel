from information_retrieval.weather_information import get_weather_information
from api.weather_api import CITIES

for city in CITIES:

    result = get_weather_information(city)

    hourly = result["hourly"]
    daily = result["daily"]

    print(f"\nCity: {city}")
    print("Hourly missing:", hourly.isna().sum().sum())
    print("Daily missing:", daily.isna().sum().sum())
    print("Duplicate hours:", hourly["time"].duplicated().sum())
    print("Duplicate days:", daily["time"].duplicated().sum())
    print("Hourly records:", len(hourly))
    print("Daily records:", len(daily))