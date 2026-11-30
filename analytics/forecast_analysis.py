import pandas as pd
import numpy as np

from ml.forecast_comparison import compare_forecasts
from api.weather_api import CITIES


TARGETS = {
    "rainfall_tomorrow": "Rainfall (mm)",
    "temp_min_tomorrow": "Minimum Temperature (°C)",
    "temp_max_tomorrow": "Maximum Temperature (°C)",
    "humidity_tomorrow": "Humidity (%)",
    "wind_speed_tomorrow": "Wind Speed (km/h)"
}


def analyse_forecasts(result):

    df = result["comparison"].copy()

    total_models = len(df)

    if total_models == 0:
        raise ValueError("No forecasts available")

    # 1. Rain agreement analysis

    rain_votes = int(df["rain_prediction"].eq(1).sum())
    no_rain_votes = int(df["rain_prediction"].eq(0).sum())

    agreement = (
        max(rain_votes, no_rain_votes)
        / total_models
    ) * 100

    if rain_votes > no_rain_votes:
        consensus = "Rain"

    elif no_rain_votes > rain_votes:
        consensus = "No Rain"

    else:
        consensus = "Mixed"

    if total_models < 2:
        agreement_level = "Insufficient models"

    elif agreement == 100:
        agreement_level = "Unanimous"

    elif agreement >= 80:
        agreement_level = "High"

    elif agreement >= 60:
        agreement_level = "Moderate"

    else:
        agreement_level = "Low"

    # 2. Numerical forecast statistics

    statistics = []

    for target, label in TARGETS.items():

        values = df[target].dropna()

        statistics.append({
            "Parameter": label,
            "Mean": float(values.mean()),
            "Median": float(values.median()),
            "Minimum": float(values.min()),
            "Maximum": float(values.max()),
            "Spread": float(values.max() - values.min()),
            "Standard Deviation": float(
                values.std(ddof=0)
            )
        })

    statistics_df = pd.DataFrame(statistics)

    # 3. Classification-regression consistency

    inconsistencies = []

    for model, row in df.iterrows():

        rain_class = int(row["rain_prediction"])

        rainfall_class = int(
            row["rainfall_tomorrow"] >= 1.0
        )

        if rain_class != rainfall_class:

            inconsistencies.append({
                "model": model,
                "rain_prediction": rain_class,
                "predicted_rainfall": float(
                    row["rainfall_tomorrow"]
                ),
                "message": (
                    "Rain classification and rainfall "
                    "amount disagree"
                )
            })

    # 4. Physical validity checks

    validity_issues = []

    for model, row in df.iterrows():

        if row["rainfall_tomorrow"] < 0:
            validity_issues.append(
                f"{model}: Negative rainfall"
            )

        if not 0 <= row["humidity_tomorrow"] <= 100:
            validity_issues.append(
                f"{model}: Invalid humidity"
            )

        if row["wind_speed_tomorrow"] < 0:
            validity_issues.append(
                f"{model}: Negative wind speed"
            )

        if row["temp_min_tomorrow"] > row["temp_max_tomorrow"]:
            validity_issues.append(
                f"{model}: Minimum temperature exceeds maximum"
            )

    # 5. Forecast availability

    coverage = (
        total_models / result["expected_models"]
    ) * 100

    return {
        "city": result["city"],
        "forecast_date": result["forecast_date"],
        "available_models": total_models,
        "coverage_percentage": coverage,
        "rain_votes": rain_votes,
        "no_rain_votes": no_rain_votes,
        "rain_consensus": consensus,
        "agreement_percentage": agreement,
        "agreement_level": agreement_level,
        "statistics": statistics_df,
        "inconsistencies": inconsistencies,
        "validity_issues": validity_issues
    }


if __name__ == "__main__":

    print("WEATHERINTEL AI - FORECAST ANALYSIS")
    print("=" * 70)

    for city in CITIES:

        try:

            comparison = compare_forecasts(city)

            analysis = analyse_forecasts(comparison)

            print(f"\nCity: {city}")
            print("Forecast date:", analysis["forecast_date"])
            print("Coverage:", analysis["coverage_percentage"], "%")
            print("Rain votes:", analysis["rain_votes"])
            print("No rain votes:", analysis["no_rain_votes"])
            print("Consensus:", analysis["rain_consensus"])
            print("Agreement:", analysis["agreement_percentage"], "%")
            print("Agreement level:", analysis["agreement_level"])

            print("\nForecast statistics:")

            print(
                analysis["statistics"]
                .round(3)
                .to_string(index=False)
            )

            print("\nInconsistencies:")

            if analysis["inconsistencies"]:

                for issue in analysis["inconsistencies"]:
                    print(issue)

            else:
                print("None")

            print("\nPhysical validity issues:")

            if analysis["validity_issues"]:

                for issue in analysis["validity_issues"]:
                    print(issue)

            else:
                print("None")

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"FAILED: {e}")
            