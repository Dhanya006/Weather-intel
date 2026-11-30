import pandas as pd

from ml.forecast_comparison import compare_forecasts
from analytics.forecast_analysis import analyse_forecasts
from information_retrieval.weather_information import (
    get_weather_information
)
from api.weather_api import CITIES


def assess_risk(value, moderate, high):

    if pd.isna(value):
        return "Unknown"

    if value >= high:
        return "High"

    if value >= moderate:
        return "Moderate"

    return "Low"


def analyse_weather_risk(comparison, analysis, information):

    df = comparison["comparison"]

    forecast_date = pd.Timestamp(
        comparison["forecast_date"]
    ).normalize()

    if information["city"] != comparison["city"]:
        raise ValueError("City mismatch")

    daily = information["daily"].copy()

    matched = daily[
        pd.to_datetime(daily["time"]).dt.normalize()
        == forecast_date
    ]

    if len(matched) != 1:
        raise ValueError("Matching weather information unavailable")

    daily_row = matched.iloc[0]

    # 1. Extract relevant weather values

    rainfall = float(df["rainfall_tomorrow"].median())

    maximum_rainfall = float(
        df["rainfall_tomorrow"].max()
    )

    temperature_max = float(
        df["temp_max_tomorrow"].median()
    )

    temperature_min = float(
        df["temp_min_tomorrow"].median()
    )

    humidity = float(
        df["humidity_tomorrow"].median()
    )

    wind_gust = float(
        daily_row["wind_gusts_10m_max"]
    )

    uv_index = float(
        daily_row["uv_index_max"]
    )

    rainfall_spread = float(
        df["rainfall_tomorrow"].max()
        - df["rainfall_tomorrow"].min()
    )

    # 2. Calculate individual risk indicators

    risks = {
        "Rainfall": assess_risk(
            rainfall, 10, 30
        ),

        "High Temperature": assess_risk(
            temperature_max, 32, 38
        ),

        "Cold Temperature": assess_risk(
            -temperature_min, -15, -5
        ),

        "Wind Gusts": assess_risk(
            wind_gust, 30, 50
        ),

        "Humidity": assess_risk(
            humidity, 75, 90
        ),

        "UV Exposure": assess_risk(
            uv_index, 3, 6
        )
    }

    # 3. Detect forecast disagreement

    if analysis["available_models"] < 2:

        disagreement = "Unknown"

    elif (
        analysis["agreement_percentage"] < 80
        or rainfall_spread >= 20
    ):

        disagreement = "High"

    elif (
        analysis["agreement_percentage"] < 100
        or rainfall_spread >= 5
        or analysis["inconsistencies"]
    ):

        disagreement = "Moderate"

    else:

        disagreement = "Low"

    # 4. Calculate overall screening level

    if "High" in risks.values():

        overall_risk = "High"

    elif "Unknown" in risks.values():

        overall_risk = "Unknown"

    elif "Moderate" in risks.values():

        overall_risk = "Moderate"

    else:

        overall_risk = "Low"

    # 5. Generate explanatory observations

    observations = []

    if maximum_rainfall >= 30:

        observations.append(
            "At least one forecasting method "
            "predicts 30 mm or more rainfall."
        )

    if rainfall_spread >= 20:

        observations.append(
            "Forecasting methods disagree substantially "
            "about rainfall amount."
        )

    if analysis["inconsistencies"]:

        observations.append(
            "Some rainfall classifiers and regressors "
            "produce inconsistent predictions."
        )

    if analysis["coverage_percentage"] < 100:

        observations.append(
            "Some forecasting methods are unavailable."
        )

    if uv_index >= 6:

        observations.append(
            "High UV exposure is forecast."
        )

    if wind_gust >= 50:

        observations.append(
            "Elevated wind gusts are forecast."
        )

    if not observations:

        observations.append(
            "No additional conditions flagged "
            "by the configured screening rules."
        )

    # 6. Return structured results

    return {
        "city": comparison["city"],
        "forecast_date": forecast_date,

        "overall_risk": overall_risk,
        "individual_risks": risks,
        "forecast_disagreement": disagreement,

        "weather_values": {
            "median_rainfall_mm": rainfall,
            "maximum_predicted_rainfall_mm": maximum_rainfall,
            "maximum_temperature_c": temperature_max,
            "minimum_temperature_c": temperature_min,
            "humidity_percent": humidity,
            "maximum_wind_gust_kmh": wind_gust,
            "maximum_uv_index": uv_index,
            "rainfall_spread_mm": rainfall_spread
        },

        "observations": observations,

        "coverage_percentage": analysis[
            "coverage_percentage"
        ],

        "disclaimer": (
            "Project-defined weather screening indicators. "
            "Not official meteorological warnings or "
            "validated hazard probabilities."
        )
    }


if __name__ == "__main__":

    print("WEATHERINTEL AI - WEATHER RISK ANALYSIS")
    print("=" * 70)

    for city in CITIES:

        try:

            comparison = compare_forecasts(city)

            analysis = analyse_forecasts(comparison)

            information = get_weather_information(city)

            result = analyse_weather_risk(
                comparison,
                analysis,
                information
            )

            print(f"\nCity: {city}")
            print("Forecast date:", result["forecast_date"])
            print("Overall risk:", result["overall_risk"])

            print(
                "Forecast disagreement:",
                result["forecast_disagreement"]
            )

            print("\nIndividual risks:")

            for name, level in result["individual_risks"].items():
                print(f"{name}: {level}")

            print("\nWeather values:")

            for name, value in result["weather_values"].items():
                print(f"{name}: {value:.2f}")

            print("\nObservations:")

            for observation in result["observations"]:
                print("-", observation)

            print("\nStatus: SUCCESS")

        except Exception as e:

            print(f"\nCity: {city}")
            print("Status: FAILED")
            print("Reason:", e)