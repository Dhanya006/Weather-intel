import time
import pandas as pd

from agents.weather_tools import execute_tool

from agents.forecast_assembly import (
    assemble_forecasts,
    get_local_today,
    get_eligible_models
)

from agents.travel_advisor import generate_travel_advisory

from api.weather_api import CITIES


# 1. Map tools to state fields

STATE_KEYS = {

    "current_weather": "current_weather",

    "ml_prediction": "ml_predictions",

    "ecmwf_forecast": "ecmwf_forecast",

    "gfs_forecast": "gfs_forecast",

    "weather_information": "weather_information",

    "forecast_comparison": "forecast_comparison",

    "forecast_analysis": "forecast_analysis",

    "weather_risk": "risk_assessment",

    "travel_advisory": "travel_advisory"
}


# 2. Tools eligible for retry

RETRYABLE_TOOLS = {

    "current_weather",

    "ml_prediction",

    "ecmwf_forecast",

    "gfs_forecast",

    "weather_information"
}


# 3. Prepare execution plan

def prepare_execution(state):

    state = state.copy()

    city = state["city"]

    if city not in CITIES:

        raise ValueError("Unsupported city")

    forecast_date = pd.Timestamp(
        state["forecast_date"]
    ).normalize()

    # Validate supported forecast horizon

    get_eligible_models(
        city,
        forecast_date
    )

    today = get_local_today(city)

    plan = list(state["execution_plan"])

    state["agent_logs"] = list(
        state["agent_logs"]
    )

    # Current weather cannot describe a future date.
    # Use date-specific forecast information instead.

    if forecast_date > today:

        if "current_weather" in plan:

            plan = [

                "weather_information"
                if tool == "current_weather"
                else tool

                for tool in plan
            ]

            state["agent_logs"].append({

                "agent": "executor",

                "action": "adapt_plan",

                "status": "SUCCESS",

                "reason": (
                    "Future date selected. Replaced "
                    "current weather with forecast information."
                )
            })

    state["execution_plan"] = list(
        dict.fromkeys(plan)
    )

    state["workflow_status"] = "RUNNING"

    return state


# 4. Execute individual action

def run_action(state, tool_name):

    city = state["city"]

    start = time.perf_counter()

    try:

        if tool_name == "forecast_comparison":

            data = assemble_forecasts(

                city=city,

                forecast_date=state["forecast_date"],

                ml_result=(
                    state.get("ml_predictions") or None
                ),

                ecmwf_result=state.get(
                    "ecmwf_forecast"
                ),

                gfs_result=state.get(
                    "gfs_forecast"
                )
            )

        elif tool_name == "forecast_analysis":

            return execute_tool(

                tool_name,

                comparison=state["forecast_comparison"]
            )

        elif tool_name == "weather_risk":

            return execute_tool(

                tool_name,

                comparison=state["forecast_comparison"],

                analysis=state["forecast_analysis"],

                information=state["weather_information"]
            )

        elif tool_name == "travel_advisory":

            data = generate_travel_advisory(

                comparison=state["forecast_comparison"],

                analysis=state["forecast_analysis"],

                risk=state["risk_assessment"],

                information=state["weather_information"]
            )

        else:

            return execute_tool(
                tool_name,
                city=city
            )

        return {

            "tool": tool_name,

            "status": "SUCCESS",

            "data": data,

            "error": None,

            "execution_time_seconds": round(
                time.perf_counter() - start,
                3
            )
        }

    except Exception as e:

        return {

            "tool": tool_name,

            "status": "FAILED",

            "data": None,

            "error": type(e).__name__,

            "execution_time_seconds": round(
                time.perf_counter() - start,
                3
            )
        }


# 5. Validate tool dependencies

def check_dependencies(state, tool_name):

    requirements = {

        "forecast_analysis": [
            "forecast_comparison"
        ],

        "weather_risk": [
            "forecast_comparison",
            "forecast_analysis",
            "weather_information"
        ],

        "travel_advisory": [
            "forecast_comparison",
            "forecast_analysis",
            "risk_assessment",
            "weather_information"
        ]
    }

    return all(

        bool(state.get(key))

        for key in requirements.get(
            tool_name,
            []
        )
    )


# 6. Execute action with retries

def execute_action(state, tool_name):

    state = state.copy()

    for key in [

        "agent_logs",
        "errors",
        "completed_tools",
        "failed_tools"

    ]:

        state[key] = list(state[key])

    state["retry_counts"] = dict(
        state["retry_counts"]
    )

    # Prevent duplicate execution

    if tool_name in state["completed_tools"]:

        return state

    # Enforce execution budget

    if state["step_count"] >= state["max_steps"]:

        state["workflow_status"] = (
            "STEP_LIMIT_REACHED"
        )

        return state

    # Validate tool name

    if tool_name not in STATE_KEYS:

        state["step_count"] += 1

        state["failed_tools"].append(tool_name)

        state["agent_logs"].append({

            "agent": tool_name,

            "status": "FAILED",

            "reason": "Unsupported tool"
        })

        return state

    # Skip internal ML outside its supported horizon

    if tool_name == "ml_prediction":

        eligible_models = get_eligible_models(

            state["city"],

            state["forecast_date"]
        )

        if "Persistence" not in eligible_models:

            state["step_count"] += 1

            state["agent_logs"].append({

                "agent": tool_name,

                "status": "NOT_APPLICABLE",

                "reason": (
                    "Selected date is outside the "
                    "internal ML forecast horizon"
                )
            })

            return state

    # Check dependencies

    if not check_dependencies(state, tool_name):

        state["step_count"] += 1

        if tool_name not in state["failed_tools"]:

            state["failed_tools"].append(tool_name)

        state["agent_logs"].append({

            "agent": tool_name,

            "status": "SKIPPED",

            "reason": "Required inputs unavailable"
        })

        return state

    # Determine retry budget

    max_attempts = (

        state["max_retries"] + 1

        if tool_name in RETRYABLE_TOOLS

        else 1
    )

    for attempt in range(1, max_attempts + 1):

        if state["step_count"] >= state["max_steps"]:

            state["workflow_status"] = (
                "STEP_LIMIT_REACHED"
            )

            break

        state["step_count"] += 1

        result = run_action(
            state,
            tool_name
        )

        state["agent_logs"].append({

            "agent": tool_name,

            "attempt": attempt,

            "status": result["status"],

            "execution_time_seconds": (
                result["execution_time_seconds"]
            ),

            "error": result["error"]
        })

        # Successful execution

        if result["status"] == "SUCCESS":

            state[STATE_KEYS[tool_name]] = (
                result["data"]
            )

            state["completed_tools"].append(
                tool_name
            )

            if tool_name in state["failed_tools"]:

                state["failed_tools"].remove(
                    tool_name
                )

            return state

        # Record failure

        state["errors"].append({

            "agent": tool_name,

            "attempt": attempt,

            "error": result["error"]
        })

        # Do not retry input or programming errors

        if result["error"] in [

            "ValueError",
            "TypeError",
            "KeyError"

        ]:

            break

        # Retry temporary failures

        if (

            attempt < max_attempts

            and state["step_count"] < state["max_steps"]

        ):

            state["retry_counts"][tool_name] = (

                state["retry_counts"].get(
                    tool_name,
                    0
                ) + 1
            )

            time.sleep(1)

    if tool_name not in state["failed_tools"]:

        state["failed_tools"].append(tool_name)

    return state


# 7. Finalize workflow status

def finalize_execution(state):

    state = state.copy()

    if state["workflow_status"] == "STEP_LIMIT_REACHED":

        return state

    # Intentional skips are not failures

    not_applicable = {

        log["agent"]

        for log in state["agent_logs"]

        if log.get("status") == "NOT_APPLICABLE"
    }

    expected_tools = (

        set(state["execution_plan"])

        - not_applicable
    )

    completed_tools = set(
        state["completed_tools"]
    )

    unfinished = (

        expected_tools

        - completed_tools
    )

    comparison = state.get(
        "forecast_comparison"
    )

    incomplete_coverage = False

    if comparison:

        incomplete_coverage = (

            comparison["available_models"]

            < comparison["expected_models"]
        )

    if not completed_tools:

        state["workflow_status"] = "FAILED"

    elif (

        unfinished

        or incomplete_coverage

        or state["failed_tools"]

    ):

        state["workflow_status"] = "PARTIAL_SUCCESS"

    else:

        state["workflow_status"] = "SUCCESS"

    return state


# 8. Execute complete plan

def execute_plan(state):

    start = time.perf_counter()

    state = prepare_execution(state)

    for tool_name in state["execution_plan"]:

        state = execute_action(
            state,
            tool_name
        )

        if state["workflow_status"] == "STEP_LIMIT_REACHED":

            break

    state = finalize_execution(state)

    state["execution_time_seconds"] = round(

        time.perf_counter() - start,

        3
    )

    return state


# 9. Test date-aware execution

if __name__ == "__main__":

    from agents.agent_state import initialize_state

    from agents.supervisor import create_plan

    print("WEATHERINTEL AI - DATE-AWARE EXECUTOR")
    print("=" * 60)

    city = "Bengaluru"

    today = get_local_today(city)

    tomorrow = today + pd.Timedelta(days=1)

    scenarios = [

        {
            "name": "Today's complete analysis",
            "date": today,
            "query": "Give me a complete weather analysis",
            "expected_models": 5
        },

        {
            "name": "Tomorrow's complete analysis",
            "date": tomorrow,
            "query": "Give me a complete weather analysis",
            "expected_models": 2
        }
    ]

    for scenario in scenarios:

        print("\nSCENARIO:", scenario["name"])

        state = initialize_state(

            query=scenario["query"],

            city=city,

            forecast_date=str(
                scenario["date"].date()
            ),

            selected_model="qwen/qwen3.8-27b"
        )

        state = create_plan(state)

        state = execute_plan(state)

        print("Date:", state["forecast_date"])

        print("Intent:", state["intent"])

        print("Execution plan:", state["execution_plan"])

        print("Workflow status:", state["workflow_status"])

        print("Completed tools:", state["completed_tools"])

        print("Failed tools:", state["failed_tools"])

        print("Retries:", state["retry_counts"])

        print("Steps:", state["step_count"])

        print(
            "Execution time:",
            state["execution_time_seconds"],
            "seconds"
        )

        comparison = state["forecast_comparison"]

        print(
            "Available methods:",
            comparison["available_models"]
        )

        print(
            "Eligible methods:",
            comparison["expected_models"]
        )

        print(
            "Coverage:",
            comparison["coverage_percentage"],
            "%"
        )

        print(
            "Token usage:",
            state["token_usage"]
        )

        print("\nAGENT ACTIVITY")

        for log in state["agent_logs"]:

            print(log)

        assert (

            comparison["expected_models"]

            == scenario["expected_models"]
        )

        assert state["token_usage"]["total_tokens"] == 0

        if scenario["date"] == tomorrow:

            assert (

                "ml_prediction"

                not in state["completed_tools"]
            )

            assert (

                "ml_prediction"

                not in state["failed_tools"]
            )

            assert (

                "current_weather"

                not in state["execution_plan"]
            )

        if comparison["coverage_percentage"] == 100:

            assert state["workflow_status"] == "SUCCESS"

        print("\nValidation: PASSED")

        print("-" * 60)

    print("\nDATE-AWARE EXECUTOR TEST COMPLETED")