import pandas as pd
import numpy as np

from ml.predictor import predict_weather
from api.forecast_api import get_external_forecast
from api.weather_api import CITIES


COMPARISON_COLUMNS = [
    "rain_prediction",
    "rain_probability",
    "rainfall_tomorrow",
    "temp_min_tomorrow",
    "temp_max_tomorrow",
    "humidity_tomorrow",
    "wind_speed_tomorrow"
]


def compare_forecasts(city):

    if city not in CITIES:
        raise ValueError(f"Unsupported city: {city}")

    # 1. Retrieve our ML predictions
    ml_result = predict_weather(city)

    forecast_date = pd.Timestamp(
        ml_result["forecast_date"]
    ).normalize()

    comparison = ml_result["predictions"].copy()

    source_status = {
        "Persistence": "SUCCESS",
        "Random Forest": "SUCCESS",
        "XGBoost": "SUCCESS"
    }

    external_forecasts = {}

    # 2. Retrieve external weather forecasts
    for model_name in ["ECMWF", "GFS"]:

        try:

            external = get_external_forecast(
                city,
                model_name,
                days=7
            )

            external_forecasts[model_name] = external

            # 3. Match the exact forecast date
            matched = external[
                pd.to_datetime(
                    external["date"]
                ).dt.normalize() == forecast_date
            ]

            if len(matched) != 1:
                raise ValueError(
                    "Matching forecast date unavailable"
                )

            row = matched.iloc[0]

            # 4. Add external predictions
            comparison.loc[model_name] = {
                "rain_prediction": int(
                    row["rain_prediction"]
                ),

                "rain_probability": np.nan,

                "rainfall_tomorrow": float(
                    row["rainfall_tomorrow"]
                ),

                "temp_min_tomorrow": float(
                    row["temp_min_tomorrow"]
                ),

                "temp_max_tomorrow": float(
                    row["temp_max_tomorrow"]
                ),

                "humidity_tomorrow": float(
                    row["humidity_tomorrow"]
                ),

                "wind_speed_tomorrow": float(
                    row["wind_speed_tomorrow"]
                )
            }

            source_status[model_name] = "SUCCESS"

        except Exception as e:

            source_status[model_name] = f"FAILED: {e}"

    comparison = comparison[COMPARISON_COLUMNS]

    comparison.index.name = "Model"

    # 5. Return structured results
    return {
        "city": city,
        "input_date": ml_result["input_date"],
        "forecast_date": forecast_date,
        "comparison": comparison,
        "source_status": source_status,
        "external_forecasts": external_forecasts,
        "available_models": len(comparison),
        "expected_models": 5
    }


if __name__ == "__main__":

    print("WEATHERINTEL AI - FORECAST COMPARISON")
    print("=" * 70)

    for city in CITIES:

        try:

            result = compare_forecasts(city)

            print(f"\nCity: {city}")

            print(
                "Input date:",
                result["input_date"]
            )

            print(
                "Forecast date:",
                result["forecast_date"]
            )

            print("\nModel comparison:")

            print(
                result["comparison"]
                .round(3)
                .to_string()
            )

            print("\nSource status:")

            for model, status in result["source_status"].items():
                print(f"{model}: {status}")

            print(
                "\nAvailable models:",
                f"{result['available_models']}/5"
            )

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"FAILED: {e}")