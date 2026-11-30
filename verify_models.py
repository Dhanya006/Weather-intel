import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from xgboost import XGBClassifier, XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Load metadata
with open(
    MODELS_DIR / "model_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

feature_columns = metadata["feature_columns"]

# Load historical test features
df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "ml_features.csv"
)

df["target_date"] = pd.to_datetime(df["target_date"])

sample = df[
    df["target_date"] >= "2024-01-01"
].head(10).copy()

X = sample[feature_columns]

print("WEATHERINTEL AI - LOCAL MODEL TEST")
print("=" * 50)

print("Input shape:", X.shape)
print("Expected features:", len(feature_columns))

passed = 0

# Load and test all 12 models
for key, filename in metadata["model_files"].items():

    try:

        # Load XGBoost using native JSON
        if key.startswith("xgb_"):

            if key.endswith("classifier"):
                model = XGBClassifier()
            else:
                model = XGBRegressor()

            model.load_model(
                str(MODELS_DIR / f"{key}.json")
            )

        # Load Random Forest using Joblib
        else:

            model = joblib.load(
                MODELS_DIR / filename
            )

        # Generate predictions
        predictions = model.predict(X)

        assert len(predictions) == len(X)
        assert np.isfinite(predictions).all()
        assert model.n_features_in_ == len(feature_columns)

        # Verify classification probabilities
        if key.endswith("classifier"):

            probabilities = model.predict_proba(X)

            assert np.isfinite(probabilities).all()

            assert np.allclose(
                probabilities.sum(axis=1), 1
            )

        print(f"[PASS] {key}")

        passed += 1

        del model

    except Exception as e:

        print(f"[FAIL] {key}: {e}")

print("=" * 50)

print(f"Models passed: {passed}/12")

if passed == 12:

    print("All models are working locally!")
    print("Ready for application development!")

else:

    print("Some models require troubleshooting.")