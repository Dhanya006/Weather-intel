import sys
import pandas as pd

from pathlib import Path
from unittest.mock import patch


# Add project root to Python path

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))


from agents.workflow import run_weather_workflow
from agents.forecast_assembly import get_local_today
from agents.executor import run_action


CITY = "Bengaluru"

TODAY = get_local_today(CITY)

TOMORROW = TODAY + pd.Timedelta(days=1)

RESULTS = []


# 1. Common workflow function

def run_test_workflow(
    query="Give me a complete weather analysis",
    date=TODAY,
    use_ai=False
):

    return run_weather_workflow(

        query=query,

        city=CITY,

        forecast_date=str(date.date()),

        use_ai=use_ai
    )


# 2. Simulated failure response

def failure_response(tool_name):

    return {

        "tool": tool_name,

        "status": "FAILED",

        "data": None,

        "error": "ConnectionError",

        "execution_time_seconds": 0.001
    }


# 3. Normal workflow test

def test_normal_workflow():

    result = run_test_workflow()

    assert result["workflow_status"] == "SUCCESS"

    assert len(result["completed_tools"]) == 9

    assert len(result["failed_tools"]) == 0

    assert (
        result["forecast_comparison"]["available_models"]
        == 5
    )

    assert result["token_usage"]["total_tokens"] == 0

    assert result["final_response"].strip()

    print("Workflow status:", result["workflow_status"])

    print("Completed tools:", len(result["completed_tools"]))

    print("Tokens:", result["token_usage"]["total_tokens"])


# 4. Temporary API failure and automatic retry

def test_temporary_failure():

    attempts = {"GFS": 0}

    def simulated_action(state, tool_name):

        if tool_name == "gfs_forecast":

            attempts["GFS"] += 1

            if attempts["GFS"] == 1:

                return failure_response(tool_name)

        return run_action(state, tool_name)

    with patch(

        "agents.executor.run_action",

        side_effect=simulated_action

    ):

        result = run_test_workflow()

    assert attempts["GFS"] == 2

    assert result["retry_counts"]["gfs_forecast"] == 1

    assert "gfs_forecast" in result["completed_tools"]

    assert "gfs_forecast" not in result["failed_tools"]

    assert result["workflow_status"] == "SUCCESS"

    assert (
        result["forecast_comparison"]["coverage_percentage"]
        == 100
    )

    print("Simulated failure: First GFS attempt")

    print("GFS attempts:", attempts["GFS"])

    print("Recovery: SUCCESS")

    print("Coverage: 100%")


# 5. Persistent external API failure

def test_persistent_failure():

    attempts = {"GFS": 0}

    def simulated_action(state, tool_name):

        if tool_name == "gfs_forecast":

            attempts["GFS"] += 1

            return failure_response(tool_name)

        return run_action(state, tool_name)

    with patch(

        "agents.executor.run_action",

        side_effect=simulated_action

    ):

        result = run_test_workflow()

    assert attempts["GFS"] == 2

    assert "gfs_forecast" in result["failed_tools"]

    assert result["workflow_status"] == "PARTIAL_SUCCESS"

    comparison = result["forecast_comparison"]

    assert comparison["available_models"] == 4

    assert comparison["coverage_percentage"] == 80

    assert result["final_response"].strip()

    print("Simulated failure: Persistent GFS outage")

    print("GFS attempts:", attempts["GFS"])

    print("Workflow status:", result["workflow_status"])

    print("Coverage:", comparison["coverage_percentage"], "%")

    print("Response generated: YES")


# 6. Internal ML failure

def test_ml_failure():

    def simulated_action(state, tool_name):

        if tool_name == "ml_prediction":

            return failure_response(tool_name)

        return run_action(state, tool_name)

    with patch(

        "agents.executor.run_action",

        side_effect=simulated_action

    ):

        result = run_test_workflow()

    assert "ml_prediction" in result["failed_tools"]

    assert result["workflow_status"] == "PARTIAL_SUCCESS"

    comparison = result["forecast_comparison"]

    assert comparison["available_models"] == 2

    assert comparison["coverage_percentage"] == 40

    assert result["final_response"].strip()

    print("Simulated failure: Internal ML agent")

    print("Remaining methods:", comparison["available_models"])

    print("Coverage:", comparison["coverage_percentage"], "%")

    print("Workflow status:", result["workflow_status"])


# 7. Future-date execution

def test_future_date():

    result = run_test_workflow(date=TOMORROW)

    comparison = result["forecast_comparison"]

    assert result["workflow_status"] == "SUCCESS"

    assert comparison["available_models"] == 2

    assert comparison["expected_models"] == 2

    assert comparison["coverage_percentage"] == 100

    assert "ml_prediction" not in result["completed_tools"]

    assert "ml_prediction" not in result["failed_tools"]

    assert "current_weather" not in result["execution_plan"]

    assert result["token_usage"]["total_tokens"] == 0

    print("Forecast date:", result["forecast_date"])

    print("Eligible methods:", comparison["expected_models"])

    print("Coverage:", comparison["coverage_percentage"], "%")

    print("Internal ML: NOT_APPLICABLE")


# 8. Unsupported date validation

def test_invalid_date():

    invalid_date = TODAY + pd.Timedelta(days=10)

    try:

        run_test_workflow(date=invalid_date)

    except ValueError:

        print("Unsupported date correctly rejected")

    else:

        raise AssertionError(
            "Invalid forecast date was accepted"
        )


# 9. AI explanation failure and fallback

def test_ai_fallback():

    with patch(

        "agents.explanation_agent.generate_response",

        side_effect=RuntimeError(
            "Simulated Groq failure"
        )

    ):

        result = run_test_workflow(

            query="What is the current weather?",

            use_ai=True
        )

    assert result["final_response"].strip()

    fallback_logs = [

        log

        for log in result["agent_logs"]

        if log.get("method") == "RULE_BASED_FALLBACK"
    ]

    assert len(fallback_logs) >= 1

    assert result["token_usage"]["total_tokens"] == 0

    print("Simulated failure: Groq unavailable")

    print("Rule-based fallback: SUCCESS")

    print("Response generated: YES")

    print("Actual Groq API calls: 0")


# 10. Execute all tests

if __name__ == "__main__":

    import time

    print("WEATHERINTEL AI - END-TO-END TESTING")

    print("=" * 65)

    tests = [

        ("Normal workflow", test_normal_workflow),

        ("Automatic retry", test_temporary_failure),

        ("Persistent API failure", test_persistent_failure),

        ("Internal ML failure", test_ml_failure),

        ("Future-date execution", test_future_date),

        ("Invalid date validation", test_invalid_date),

        ("AI explanation fallback", test_ai_fallback)
    ]

    overall_start = time.perf_counter()

    for number, (name, test) in enumerate(tests, 1):

        print(f"\nTEST {number}: {name}")

        print("-" * 65)

        start = time.perf_counter()

        try:

            test()

            status = "PASSED"

            error = ""

        except Exception as e:

            status = "FAILED"

            error = f"{type(e).__name__}: {e}"

            print("Error:", error)

        elapsed = round(
            time.perf_counter() - start,
            3
        )

        RESULTS.append({

            "Test": name,

            "Status": status,

            "Execution Time (s)": elapsed,

            "Error": error
        })

        print("Result:", status)

        print("Execution time:", elapsed, "seconds")

    # 11. Final test summary

    results_df = pd.DataFrame(RESULTS)

    passed = int(
        (results_df["Status"] == "PASSED").sum()
    )

    failed = int(
        (results_df["Status"] == "FAILED").sum()
    )

    print("\n" + "=" * 65)

    print("FINAL TEST SUMMARY")

    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nTotal tests:", len(tests))

    print("Passed:", passed)

    print("Failed:", failed)

    print(
        "Success rate:",
        round(passed / len(tests) * 100, 2),
        "%"
    )

    print(
        "Total execution time:",
        round(time.perf_counter() - overall_start, 3),
        "seconds"
    )

    # 12. Save results for research dashboard

    output_path = (

        BASE_DIR

        / "research"

        / "workflow_test_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved to:", output_path)

    if failed == 0:

        print("\nALL BACKEND WORKFLOW TESTS PASSED")

    else:

        print("\nSOME TESTS REQUIRE CORRECTION")

        sys.exit(1)