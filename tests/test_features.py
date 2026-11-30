import sys
import numpy as np
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from ml.feature_engineering import (
    build_features,
    FEATURE_COLUMNS
)

hourly = pd.read_csv(
    BASE_DIR / "data" / "processed" /
    "cleaned_weather.csv",
    parse_dates=["time"]
)

original = pd.read_csv(
    BASE_DIR / "data" / "processed" /
    "ml_features.csv",
    parse_dates=["date"]
)

print("WEATHERINTEL AI - FEATURE CONSISTENCY TEST")
print("=" * 50)

passed = 0

for city in original["city"].unique():

    try:

        # Select seven completed historical days
        sample = hourly[
            (hourly["city"] == city) &
            (hourly["time"] >= "2024-07-01") &
            (hourly["time"] < "2024-07-08")
        ].copy()

        assert len(sample) == 168

        latest, X = build_features(sample)

        expected = original[
            (original["city"] == city) &
            (original["date"] == "2024-07-07")
        ][FEATURE_COLUMNS]

        assert expected.shape == (1, 45)

        matches = np.isclose(
            X.to_numpy(),
            expected.to_numpy(),
            rtol=1e-5,
            atol=1e-5
        ).flatten()

        print(f"\nCity: {city}")
        print("Input shape:", X.shape)
        print("Matching features:", matches.sum(), "/ 45")

        if matches.all():

            print("Status: SUCCESS")
            passed += 1

        else:

            for i, match in enumerate(matches):

                if not match:

                    print(
                        FEATURE_COLUMNS[i],
                        "Local:", X.iloc[0, i],
                        "Colab:", expected.iloc[0, i]
                    )

            print("Status: FAILED")

    except Exception as e:

        print(f"\nCity: {city}")
        print(f"Status: FAILED - {e}")

print("\n" + "=" * 50)
print(f"Cities passed: {passed}/5")