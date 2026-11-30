import time

from api.weather_api import get_current_weather
from ml.predictor import predict_weather
from api.forecast_api import get_external_forecast

from information_retrieval.weather_information import (
    get_weather_information
)

from ml.forecast_comparison import compare_forecasts
from analytics.forecast_analysis import analyse_forecasts
from analytics.weather_risk import analyse_weather_risk


# 1. Current Weather Tool

def current_weather_tool(city):

    return get_current_weather(city)


# 2. ML Prediction Tool

def ml_prediction_tool(city):

    return predict_weather(city)


# 3. ECMWF Forecast Tool

def ecmwf_forecast_tool(city):

    return get_external_forecast(
        city,
        model_name="ECMWF",
        days=7
    )


# 4. GFS Forecast Tool

def gfs_forecast_tool(city):

    return get_external_forecast(
        city,
        model_name="GFS",
        days=7
    )


# 5. Supplementary Information Tool

def weather_information_tool(city):

    return get_weather_information(
        city,
        days=7
    )


# 6. Forecast Comparison Tool

def comparison_tool(city):

    return compare_forecasts(city)


# 7. Forecast Analysis and Verification Tool

def analysis_tool(comparison):

    return analyse_forecasts(comparison)


# 8. Weather Risk Tool

def risk_tool(comparison, analysis, information):

    return analyse_weather_risk(
        comparison,
        analysis,
        information
    )


# 9. Tool Registry

TOOLS = {
    "current_weather": current_weather_tool,
    "ml_prediction": ml_prediction_tool,
    "ecmwf_forecast": ecmwf_forecast_tool,
    "gfs_forecast": gfs_forecast_tool,
    "weather_information": weather_information_tool,
    "forecast_comparison": comparison_tool,
    "forecast_analysis": analysis_tool,
    "weather_risk": risk_tool
}


# 10. Safe Tool Execution

def execute_tool(tool_name, **kwargs):

    start_time = time.perf_counter()

    try:

        if tool_name not in TOOLS:
            raise ValueError("Unknown tool")

        result = TOOLS[tool_name](**kwargs)

        return {
            "tool": tool_name,
            "status": "SUCCESS",
            "data": result,
            "error": None,
            "execution_time_seconds": round(
                time.perf_counter() - start_time, 3
            )
        }

    except Exception as e:

        return {
            "tool": tool_name,
            "status": "FAILED",
            "data": None,
            "error": type(e).__name__,
            "execution_time_seconds": round(
                time.perf_counter() - start_time, 3
            )
        }


# 11. Test Tool Registry

if __name__ == "__main__":

    print("WEATHERINTEL AI - TOOL REGISTRY")
    print("=" * 60)

    for number, tool_name in enumerate(TOOLS, 1):

        print(f"{number}. {tool_name}")

    print("\nTotal tools:", len(TOOLS))

    print("\nTesting current weather tool...")

    result = execute_tool(
        "current_weather",
        city="Bengaluru"
    )

    print("Tool:", result["tool"])
    print("Status:", result["status"])
    print("Execution time:", result["execution_time_seconds"])
    print("Error:", result["error"])

    print("\nTesting failure handling...")

    result = execute_tool(
        "current_weather",
        city="InvalidCity"
    )

    print("Tool:", result["tool"])
    print("Status:", result["status"])
    print("Error:", result["error"])