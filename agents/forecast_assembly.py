import pandas as pd
import numpy as np

from ml.forecast_comparison import COMPARISON_COLUMNS
from api.weather_api import CITIES


# 1. Supported forecasting methods

INTERNAL_MODELS = [
    "Persistence",
    "Random Forest",
    "XGBoost"
]

EXTERNAL_MODELS = [
    "ECMWF",
    "GFS"
]

EXPECTED_MODELS = INTERNAL_MODELS + EXTERNAL_MODELS


# 2. Get city-specific local date

def get_local_today(city):

    if city not in CITIES:
        raise ValueError("Unsupported city")

    timezone = (
        "Asia/Kolkata"
        if city in ["Bengaluru", "Mumbai"]
        else "Asia/Ho_Chi_Minh"
    )

    return pd.Timestamp.now(
        tz=timezone
    ).tz_localize(None).normalize()


# 3. Determine eligible forecasting methods

def get_eligible_models(city, forecast_date):

    today = get_local_today(city)

    forecast_date = pd.Timestamp(
        forecast_date
    ).normalize()

    days_ahead = (forecast_date - today).days

    if not 0 <= days_ahead <= 6:

        raise ValueError(
            "Forecast date must be within the next 7 days, "
            "including today"
        )

    if days_ahead == 0:

        return EXPECTED_MODELS.copy()

    return EXTERNAL_MODELS.copy()


# 4. Assemble available forecasts

def assemble_forecasts(
    city,
    forecast_date,
    ml_result=None,
    ecmwf_result=None,
    gfs_result=None
):

    forecast_date = pd.Timestamp(
        forecast_date
    ).normalize()

    eligible_models = get_eligible_models(
        city,
        forecast_date
    )

    rows = {}

    external_forecasts = {}

    input_date = None

    source_status = {

        model: (
            "UNAVAILABLE"
            if model in eligible_models
            else "NOT_APPLICABLE"
        )

        for model in EXPECTED_MODELS
    }

    # 5. Internal ML predictions

    if (
        ml_result is not None
        and "Persistence" in eligible_models
    ):

        ml_date = pd.Timestamp(
            ml_result["forecast_date"]
        ).normalize()

        if ml_result["city"] != city:

            for model in INTERNAL_MODELS:

                source_status[model] = "CITY_MISMATCH"

        elif ml_date != forecast_date:

            for model in INTERNAL_MODELS:

                source_status[model] = "DATE_MISMATCH"

        else:

            predictions = ml_result["predictions"]

            input_date = ml_result["input_date"]

            for model in INTERNAL_MODELS:

                if model in predictions.index:

                    rows[model] = (
                        predictions.loc[model].to_dict()
                    )

                    source_status[model] = "SUCCESS"

    # 6. External forecasting methods

    external_results = {

        "ECMWF": ecmwf_result,

        "GFS": gfs_result
    }

    for model_name, external in external_results.items():

        if external is None:
            continue

        external_forecasts[model_name] = external

        matched = external[
            pd.to_datetime(
                external["date"]
            ).dt.normalize() == forecast_date
        ]

        if len(matched) != 1:

            source_status[model_name] = "DATE_MISMATCH"

            continue

        row = matched.iloc[0]

        if row["city"] != city:

            source_status[model_name] = "CITY_MISMATCH"

            continue

        if row["model"] != model_name:

            source_status[model_name] = "MODEL_MISMATCH"

            continue

        rows[model_name] = {

            "rain_prediction": int(
                row["rain_prediction"]
            ),

            "rain_probability": np.nan,

            **{
                key: float(row[key])
                for key in COMPARISON_COLUMNS[2:]
            }
        }

        source_status[model_name] = "SUCCESS"

    # 7. Ensure at least one forecast is available

    if not rows:

        raise ValueError(
            "No eligible forecasting methods returned data"
        )

    comparison = pd.DataFrame.from_dict(
        rows,
        orient="index"
    )

    comparison = comparison[
        COMPARISON_COLUMNS
    ]

    comparison.index.name = "Model"

    # 8. Calculate eligible forecast coverage

    available_models = len(comparison)

    expected_models = len(eligible_models)

    coverage_percentage = (
        available_models / expected_models
    ) * 100

    unavailable_models = [

        model
        for model in eligible_models
        if source_status[model] != "SUCCESS"
    ]

    not_applicable_models = [

        model
        for model in EXPECTED_MODELS
        if model not in eligible_models
    ]

    # 9. Return assembled results

    return {

        "city": city,

        "input_date": input_date,

        "forecast_date": forecast_date,

        "comparison": comparison,

        "source_status": source_status,

        "external_forecasts": external_forecasts,

        "available_models": available_models,

        "expected_models": expected_models,

        "total_supported_models": len(EXPECTED_MODELS),

        "eligible_models": eligible_models,

        "unavailable_models": unavailable_models,

        "not_applicable_models": not_applicable_models,

        "coverage_percentage": coverage_percentage
    }


# 10. Test forecast assembly

if __name__ == "__main__":

    from ml.predictor import predict_weather
    from api.forecast_api import get_external_forecast
    from analytics.forecast_analysis import analyse_forecasts

    print("WEATHERINTEL AI - DATE-AWARE FORECAST ASSEMBLY")
    print("=" * 60)

    city = "Bengaluru"

    today = get_local_today(city)

    tomorrow = today + pd.Timedelta(days=1)

    # Retrieve each source only once

    print("\nRetrieving forecasts...")

    ml_result = predict_weather(city)

    ecmwf = get_external_forecast(
        city,
        "ECMWF",
        days=7
    )

    gfs = get_external_forecast(
        city,
        "GFS",
        days=7
    )

    # Test different availability scenarios

    scenarios = [

        {
            "name": "Today - all methods available",
            "date": today,
            "ml": ml_result,
            "ecmwf": ecmwf,
            "gfs": gfs,
            "expected_available": 5,
            "expected_eligible": 5
        },

        {
            "name": "Tomorrow - external methods only",
            "date": tomorrow,
            "ml": None,
            "ecmwf": ecmwf,
            "gfs": gfs,
            "expected_available": 2,
            "expected_eligible": 2
        },

        {
            "name": "Tomorrow - simulated GFS failure",
            "date": tomorrow,
            "ml": None,
            "ecmwf": ecmwf,
            "gfs": None,
            "expected_available": 1,
            "expected_eligible": 2
        },

        {
            "name": "Today - simulated ML failure",
            "date": today,
            "ml": None,
            "ecmwf": ecmwf,
            "gfs": gfs,
            "expected_available": 2,
            "expected_eligible": 5
        }
    ]

    for scenario in scenarios:

        result = assemble_forecasts(

            city=city,

            forecast_date=scenario["date"],

            ml_result=scenario["ml"],

            ecmwf_result=scenario["ecmwf"],

            gfs_result=scenario["gfs"]
        )

        analysis = analyse_forecasts(result)

        print("\nSCENARIO:", scenario["name"])

        print("Date:", result["forecast_date"].date())

        print("Available:", result["available_models"])

        print("Eligible:", result["expected_models"])

        print("Coverage:", result["coverage_percentage"], "%")

        print("Source status:", result["source_status"])

        print("Not applicable:", result["not_applicable_models"])

        print("Unavailable:", result["unavailable_models"])

        assert (
            result["available_models"]
            == scenario["expected_available"]
        )

        assert (
            result["expected_models"]
            == scenario["expected_eligible"]
        )

        assert np.isclose(
            analysis["coverage_percentage"],
            result["coverage_percentage"]
        )

        print("Validation: PASSED")

        print("-" * 60)

    # Test unsupported forecast horizon

    print("\nTEST: Unsupported forecast date")

    try:

        get_eligible_models(
            city,
            today + pd.Timedelta(days=7)
        )

    except ValueError:

        print("Date validation: PASSED")

    else:

        raise AssertionError(
            "Unsupported date was incorrectly accepted"
        )

    print("\nFORECAST ASSEMBLY TEST COMPLETED")