import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache
from xgboost import XGBClassifier, XGBRegressor

from api.historical_api import get_recent_weather
from ml.feature_engineering import build_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

with open(
    MODELS_DIR / "model_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)


@lru_cache(maxsize=1)
def load_models():

    models = {}

    for key, filename in metadata["model_files"].items():

        if key.startswith("xgb_"):

            if key.endswith("classifier"):
                model = XGBClassifier()
            else:
                model = XGBRegressor()

            model.load_model(
                str(MODELS_DIR / f"{key}.json")
            )

        else:
            model = joblib.load(
                MODELS_DIR / filename
            )

        models[key] = model

    return models


def constrain_prediction(target, value):

    if target in [
        "rainfall_tomorrow",
        "wind_speed_tomorrow"
    ]:
        return max(0.0, value)

    if target == "humidity_tomorrow":
        return float(np.clip(value, 0, 100))

    return value


def predict_from_features(X):

    if len(X) != 1:
        raise ValueError("Expected one feature row")

    models = load_models()

    results = {}

    # Persistence baseline
    baseline = {
        "rain_prediction": int(
            X["rain_today"].iloc[0]
        ),
        "rain_probability": float(
            X["rain_today"].iloc[0]
        )
    }

    for target, feature in metadata[
        "baseline_mapping"
    ].items():

        baseline[target] = float(
            X[feature].iloc[0]
        )

    results["Persistence"] = baseline

    # Random Forest and XGBoost
    for prefix, name in [
        ("rf", "Random Forest"),
        ("xgb", "XGBoost")
    ]:

        classifier = models[
            f"{prefix}_rain_classifier"
        ]

        probability = float(
            classifier.predict_proba(X)[0, 1]
        )

        predictions = {
            "rain_probability": probability,
            "rain_prediction": int(
                classifier.predict(X)[0]
            )
        }

        for target in metadata[
            "regression_targets"
        ]:

            model = models[f"{prefix}_{target}"]

            value = float(model.predict(X)[0])

            predictions[target] = constrain_prediction(
                target, value
            )

        results[name] = predictions

    return pd.DataFrame(results).T


def predict_weather(city):

    hourly = get_recent_weather(city)

    latest, X = build_features(hourly)

    predictions = predict_from_features(X)

    return {
        "city": city,
        "input_date": latest["date"].iloc[0],
        "forecast_date": latest["target_date"].iloc[0],
        "predictions": predictions
    }


if __name__ == "__main__":

    print("WEATHERINTEL AI - LIVE ML PREDICTIONS")
    print("=" * 60)

    for city in metadata["cities"]:

        try:

            result = predict_weather(city)

            print(f"\nCity: {city}")
            print("Input date:", result["input_date"])
            print("Forecast date:", result["forecast_date"])

            print(
                result["predictions"]
                .round(3)
                .to_string()
            )

            print("Status: SUCCESS")

        except Exception as e:

            print(f"\nCity: {city}")
            print(f"Status: FAILED - {e}")