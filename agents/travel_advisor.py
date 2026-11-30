import pandas as pd
import numpy as np


# 1. Identify favourable outdoor windows

def find_outdoor_windows(information, forecast_date):

    hourly = information["hourly"].copy()
    daily = information["daily"].copy()

    hourly["time"] = pd.to_datetime(hourly["time"])
    daily["time"] = pd.to_datetime(daily["time"])

    forecast_date = pd.Timestamp(forecast_date).normalize()

    timezone = information["timezone"]

    now = pd.Timestamp.now(
        tz=timezone
    ).tz_localize(None)

    hourly = hourly[
        hourly["time"].dt.normalize() == forecast_date
    ].copy()

    daily = daily[
        daily["time"].dt.normalize() == forecast_date
    ]

    if hourly.empty or len(daily) != 1:
        return []

    # Actual daylight timings

    sunrise = pd.Timestamp(
        daily.iloc[0]["sunrise"]
    )

    sunset = pd.Timestamp(
        daily.iloc[0]["sunset"]
    )

    if pd.isna(sunrise) or pd.isna(sunset):
        return []

    required_columns = [
        "precipitation_probability",
        "precipitation",
        "temperature_2m",
        "wind_gusts_10m",
        "uv_index"
    ]

    hourly = hourly.replace(
        [np.inf, -np.inf], np.nan
    )

    hourly = hourly.dropna(
        subset=required_columns
    )

    # Exclude elapsed hours

    hourly = hourly[
        hourly["time"] >= now
    ]

    # Restrict recommendations to daylight

    hourly = hourly[
        (hourly["time"] >= sunrise) &
        (
            hourly["time"] + pd.Timedelta(hours=1)
            <= sunset
        )
    ]

    # Project-defined suitability criteria

    suitable = hourly[
        (hourly["precipitation_probability"] <= 30) &
        (hourly["precipitation"] <= 0.1) &
        (hourly["temperature_2m"] >= 15) &
        (hourly["temperature_2m"] <= 32) &
        (hourly["wind_gusts_10m"] < 30) &
        (hourly["uv_index"] < 6)
    ].copy()

    if suitable.empty:
        return []

    suitable = suitable.sort_values("time")

    suitable["group"] = (
        suitable["time"].diff()
        != pd.Timedelta(hours=1)
    ).cumsum()

    windows = []

    for _, group in suitable.groupby("group"):

        start = group["time"].iloc[0]

        end = (
            group["time"].iloc[-1]
            + pd.Timedelta(hours=1)
        )

        windows.append({

            "start": start.strftime("%H:%M"),

            "end": end.strftime("%H:%M"),

            "duration_hours": int(len(group)),

            "average_temperature_c": round(
                float(group["temperature_2m"].mean()),
                1
            ),

            "maximum_rain_probability_percent": round(
                float(
                    group["precipitation_probability"].max()
                ),
                1
            ),

            "maximum_uv_index": round(
                float(group["uv_index"].max()),
                1
            )
        })

    return sorted(
        windows,
        key=lambda x: x["duration_hours"],
        reverse=True
    )


# 2. Generate travel advisory

def generate_travel_advisory(
    comparison,
    analysis,
    risk,
    information
):

    city = comparison["city"]

    forecast_date = pd.Timestamp(
        comparison["forecast_date"]
    ).normalize()

    # Validate city consistency

    for source in [analysis, risk, information]:

        if source["city"] != city:
            raise ValueError("City mismatch")

    # Validate date consistency

    for source in [analysis, risk]:

        if pd.Timestamp(
            source["forecast_date"]
        ).normalize() != forecast_date:

            raise ValueError("Forecast date mismatch")

    values = risk["weather_values"]

    rainfall = values["median_rainfall_mm"]

    maximum_rainfall = (
        values["maximum_predicted_rainfall_mm"]
    )

    maximum_temp = values["maximum_temperature_c"]

    minimum_temp = values["minimum_temperature_c"]

    humidity = values["humidity_percent"]

    gusts = values["maximum_wind_gust_kmh"]

    uv = values["maximum_uv_index"]

    packing = []
    activities = []
    precautions = []

    # 3. Rain recommendations

    if analysis["rain_votes"] > 0 or maximum_rainfall >= 1:

        packing.extend([
            "Compact umbrella",
            "Water-resistant footwear",
            "Waterproof bag cover"
        ])

        precautions.append(
            "Keep flexible plans in case of rainfall."
        )

    if rainfall >= 10:

        packing.append("Lightweight raincoat")

        activities.append(
            "Prioritize museums, cafes and indoor attractions."
        )

    if maximum_rainfall >= 30:

        precautions.append(
            "At least one forecasting method predicts "
            "30 mm or more of daily rainfall. "
            "Check official local weather and travel alerts."
        )

        activities.append(
            "Keep an indoor alternative for outdoor excursions."
        )

    # 4. Temperature recommendations

    if maximum_temp >= 30:

        packing.extend([
            "Lightweight breathable clothing",
            "Reusable water bottle"
        ])

        precautions.append(
            "Stay hydrated and take breaks during hot periods."
        )

    if minimum_temp < 20:

        packing.append("Light jacket or sweater")

    if minimum_temp < 10:

        packing.append("Warm layered clothing")

    # 5. Humidity recommendations

    if humidity >= 75:

        packing.append("Quick-drying clothing")

    # 6. UV recommendations

    if uv >= 3:

        packing.extend([
            "Broad-spectrum SPF 30+ sunscreen",
            "Sunglasses",
            "Hat or cap"
        ])

    if uv >= 6:

        precautions.append(
            "Limit prolonged direct sun exposure "
            "during high-UV periods."
        )

    # 7. Wind recommendations

    if gusts >= 30:

        precautions.append(
            "Be cautious with umbrellas and exposed outdoor areas."
        )

    if gusts >= 50:

        precautions.append(
            "Check operator guidance before exposed "
            "outdoor or water-based activities."
        )

    # 8. Forecast disagreement

    if risk["forecast_disagreement"] in [
        "Moderate", "High"
    ]:

        precautions.append(
            "Forecasting methods disagree. "
            "Recheck conditions before departure."
        )

    if analysis["coverage_percentage"] < 100:

        precautions.append(
            "Some eligible forecasting methods are unavailable. "
            "Interpret recommendations with limited coverage in mind."
        )

    # 9. Outdoor windows

    windows = find_outdoor_windows(
        information,
        forecast_date
    )

    if windows:

        activities.append(
            "Consider sightseeing during the identified "
            "favourable outdoor time windows."
        )

    else:

        activities.append(
            "No remaining daylight window met all "
            "outdoor suitability criteria. "
            "Keep flexible indoor alternatives."
        )

    # 10. General essentials

    packing.extend([
        "Comfortable walking shoes",
        "Regular travel essentials"
    ])

    packing = list(dict.fromkeys(packing))

    activities = list(dict.fromkeys(activities))

    precautions = list(dict.fromkeys(precautions))

    # 11. Final advisory

    return {

        "city": city,

        "forecast_date": str(forecast_date.date()),

        "overall_weather_risk": risk["overall_risk"],

        "forecast_disagreement": (
            risk["forecast_disagreement"]
        ),

        "forecast_coverage_percent": float(
            analysis["coverage_percentage"]
        ),

        "packing_list": packing,

        "activity_recommendations": activities,

        "precautions": precautions,

        "outdoor_windows": windows,

        "weather_summary": values,

        "disclaimer": (
            "Recommendations use forecast data and "
            "project-defined thresholds. "
            "Outdoor windows are indicative, not safety "
            "guarantees. Check official local warnings "
            "and activity operator guidance."
        )
    }


# 12. Test outdoor windows

if __name__ == "__main__":

    import json

    from information_retrieval.weather_information import (
        get_weather_information
    )

    print("WEATHERINTEL AI - OUTDOOR WINDOW TEST")
    print("=" * 60)

    for city in ["Bengaluru", "Da Nang"]:

        information = get_weather_information(city)

        timezone = information["timezone"]

        now = pd.Timestamp.now(
            tz=timezone
        ).tz_localize(None)

        today = now.normalize()

        tomorrow = today + pd.Timedelta(days=1)

        print("\nCITY:", city)

        print("Local time:", now)

        for date in [today, tomorrow]:

            windows = find_outdoor_windows(
                information,
                date
            )

            print("\nForecast date:", date.date())

            print(
                json.dumps(windows, indent=2)
            )

            for window in windows:

                start = pd.Timestamp(
                    f"{date.date()} {window['start']}"
                )

                assert start >= now, (
                    "Elapsed window detected"
                )

            print("Time validation: PASSED")

            print("JSON serialization: PASSED")

        print("-" * 60)

    print("\nOUTDOOR WINDOW TEST COMPLETED")