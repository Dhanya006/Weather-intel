from typing import TypedDict, Any


class AgentState(TypedDict, total=False):

    # 1. User inputs

    query: str
    city: str
    forecast_date: str
    selected_model: str

    # 2. Supervisor planning

    intent: str
    execution_plan: list[str]
    next_action: str
    completed_tools: list[str]
    failed_tools: list[str]
    retry_counts: dict[str, int]
    max_retries: int
    step_count: int
    max_steps: int

    # 3. Retrieved weather data

    current_weather: dict
    ml_predictions: dict
    ecmwf_forecast: Any
    gfs_forecast: Any
    weather_information: dict

    # 4. Analysis results

    forecast_comparison: dict
    forecast_analysis: dict
    verification_results: dict
    risk_assessment: dict

    # 5. Recommendations

    travel_advisory: dict
    final_response: str

    # 6. Monitoring and research

    agent_logs: list[dict]
    errors: list[dict]
    token_usage: dict
    execution_time_seconds: float
    workflow_status: str


def initialize_state(
    query,
    city,
    forecast_date,
    selected_model
):

    return AgentState(

        query=query,
        city=city,
        forecast_date=forecast_date,
        selected_model=selected_model,

        intent="",
        execution_plan=[],
        next_action="",
        completed_tools=[],
        failed_tools=[],
        retry_counts={},

        max_retries=1,
        step_count=0,
        max_steps=20,

        current_weather={},
        ml_predictions={},
        ecmwf_forecast=None,
        gfs_forecast=None,
        weather_information={},

        forecast_comparison={},
        forecast_analysis={},
        verification_results={},
        risk_assessment={},

        travel_advisory={},
        final_response="",

        agent_logs=[],
        errors=[],

        token_usage={
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "llm_calls": 0
        },

        execution_time_seconds=0.0,
        workflow_status="INITIALIZED"
    )


if __name__ == "__main__":

    state = initialize_state(
        query="Will it rain today?",
        city="Bengaluru",
        forecast_date="2026-11-26",
        selected_model="qwen/qwen3.8-27b"
    )

    print("WEATHERINTEL AI - AGENT STATE")
    print("=" * 60)

    for key, value in state.items():
        print(f"{key}: {value}")

    print("\nTotal state fields:", len(state))
    print("Status: SUCCESS")