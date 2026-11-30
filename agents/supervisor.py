import re


# 1. Tool dependencies

TOOL_DEPENDENCIES = {

    "current_weather": [],

    "ml_prediction": [],

    "ecmwf_forecast": [],

    "gfs_forecast": [],

    "weather_information": [],

    "forecast_comparison": [
        "ml_prediction",
        "ecmwf_forecast",
        "gfs_forecast"
    ],

    "forecast_analysis": [
        "forecast_comparison"
    ],

    "weather_risk": [
        "forecast_analysis",
        "weather_information"
    ],

    "travel_advisory": [
        "weather_risk"
    ]
}


# 2. Automatically resolve dependencies

def resolve_dependencies(selected_tools):

    ordered_tools = []
    visited = set()

    def visit(tool):

        if tool not in TOOL_DEPENDENCIES:

            raise ValueError(
                f"Unsupported tool: {tool}"
            )

        if tool in visited:
            return

        for dependency in TOOL_DEPENDENCIES[tool]:

            visit(dependency)

        visited.add(tool)

        ordered_tools.append(tool)

    for tool in selected_tools:

        visit(tool)

    return ordered_tools


# 3. Intent detection rules

INTENT_RULES = {

    "complete_analysis": [
        "complete analysis",
        "full analysis",
        "everything",
        "weather report",
        "complete weather"
    ],

    "travel": [
        "travel",
        "trip",
        "pack",
        "packing",
        "vacation",
        "holiday",
        "clothes",
        "sightseeing",
        "outdoor",
        "activities",
        "visit",
        "tour"
    ],

    "risk": [
        "risk",
        "danger",
        "dangerous",
        "safe",
        "safety",
        "warning",
        "precautions",
        "storm",
        "flood",
        "extreme"
    ],

    "comparison": [
        "compare",
        "comparison",
        "disagree",
        "disagreement",
        "uncertainty",
        "difference",
        "reliable",
        "agreement",
        "consensus",
        "models"
    ],

    "supplementary": [
        "uv",
        "sunrise",
        "sunset",
        "gust",
        "gusts",
        "hourly",
        "feels like",
        "apparent temperature"
    ],

    "forecast": [
        "rain",
        "rainfall",
        "forecast",
        "predict",
        "prediction",
        "tomorrow",
        "precipitation",
        "will it",
        "expected"
    ],

    "current": [
        "current",
        "now",
        "right now",
        "temperature",
        "humidity",
        "wind",
        "weather"
    ]
}


# 4. Map intents to tools

INTENT_TOOLS = {

    "complete_analysis": [
        "current_weather",
        "travel_advisory"
    ],

    "travel": [
        "travel_advisory"
    ],

    "risk": [
        "weather_risk"
    ],

    "comparison": [
        "forecast_analysis"
    ],

    "supplementary": [
        "weather_information"
    ],

    "forecast": [
        "forecast_comparison"
    ],

    "current": [
        "current_weather"
    ]
}


# 5. Match complete words and phrases

def contains_keyword(query, keyword):

    pattern = (
        r"\b" +
        re.escape(keyword) +
        r"\b"
    )

    return bool(
        re.search(pattern, query)
    )


# 6. Detect user intent

def detect_intents(query):

    query = query.lower().strip()

    detected = []

    for intent, keywords in INTENT_RULES.items():

        if any(
            contains_keyword(query, keyword)
            for keyword in keywords
        ):

            detected.append(intent)

    if "complete_analysis" in detected:

        return ["complete_analysis"]

    # Avoid unnecessary current-weather calls
    # for questions about forecasts or travel.

    if len(detected) > 1 and "current" in detected:

        explicit_current = any(
            contains_keyword(query, keyword)
            for keyword in [
                "current",
                "now",
                "right now"
            ]
        )

        if not explicit_current:

            detected.remove("current")

    if not detected:

        detected = ["comparison"]

    return detected


# 7. Generate execution plan without an LLM

def fallback_plan(query):

    intents = detect_intents(query)

    selected_tools = []

    for intent in intents:

        selected_tools.extend(
            INTENT_TOOLS[intent]
        )

    execution_plan = resolve_dependencies(
        selected_tools
    )

    return {
        "intent": ", ".join(intents),
        "tools": execution_plan
    }


# 8. Token tracking for optional explanation agent

def update_token_usage(state, result):

    usage = dict(
        state.get("token_usage", {})
    )

    for key in [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens"
    ]:

        usage[key] = (
            usage.get(key, 0)
            + (result.get(key) or 0)
        )

    usage["llm_calls"] = (
        usage.get("llm_calls", 0) + 1
    )

    state["token_usage"] = usage

    return state


# 9. Logic-based supervisor

def create_plan(state):

    state = state.copy()

    state["agent_logs"] = list(
        state["agent_logs"]
    )

    plan = fallback_plan(
        state["query"]
    )

    state["intent"] = plan["intent"]

    state["execution_plan"] = plan["tools"]

    state["workflow_status"] = "PLANNED"

    state["agent_logs"].append({

        "agent": "supervisor",

        "action": "create_plan",

        "method": "RULE_BASED",

        "status": "SUCCESS",

        "intent": state["intent"],

        "selected_tools": state["execution_plan"],

        "tokens": 0
    })

    return state


# 10. Test supervisor

if __name__ == "__main__":

    import pandas as pd

    from agents.agent_state import initialize_state

    print("WEATHERINTEL AI - LOGIC SUPERVISOR")
    print("=" * 60)

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).strftime("%Y-%m-%d")

    queries = [

        "What is the current temperature?",

        "Will it rain today?",

        "Why do the models disagree?",

        "What should I pack for my trip?",

        "What is the UV index?",

        "Will it rain and what precautions should I take?",

        "Give me a complete weather analysis"
    ]

    for query in queries:

        state = initialize_state(
            query=query,
            city="Bengaluru",
            forecast_date=today,
            selected_model="qwen/qwen3.8-27b"
        )

        state = create_plan(state)

        print("\nQUERY:", query)

        print("Intent:", state["intent"])

        print("Execution plan:")

        for index, tool in enumerate(
            state["execution_plan"], start=1
        ):

            print(f"  {index}. {tool}")

        print(
            "Tokens consumed:",
            state["token_usage"]["total_tokens"]
        )

        print("-" * 60)

    print("\nLOGIC SUPERVISOR TEST COMPLETED")