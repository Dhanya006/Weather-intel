import streamlit as st
import pandas as pd

from agents.workflow import run_weather_workflow
from agents.forecast_assembly import get_local_today
from agents.llm_client import AVAILABLE_MODELS
from api.weather_api import CITIES

from dashboard.styles import apply_styles

from dashboard.weather_pages import (
    show_live_weather,
    show_model_comparison,
    show_travel,
    show_ai_assistant
)

from dashboard.analytics_pages import (
    show_historical,
    show_research,
    show_agent_activity
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="WeatherIntel AI",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()


# ==================================================
# 2. SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "workflow_result": None,
    "workflow_context": None,
    "weather_cache": {},
    "total_prompt_tokens": 0,
    "total_completion_tokens": 0,
    "total_tokens": 0,
    "total_llm_calls": 0,
    "workflow_history": [],
    "assistant_messages": []
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


# ==================================================
# 3. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("☁️ WeatherIntel AI")

    st.caption(
        "Agentic Weather Intelligence"
    )

    st.divider()

    page = st.radio(

        "Navigation",

        [
            "Overview",
            "Live Weather & Forecast",
            "Model Comparison",
            "Historical Analytics",
            "Travel Intelligence",
            "AI Weather Assistant",
            "Agent Activity",
            "Research Lab"
        ],

        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("Location & Date")

    city = st.selectbox(

        "Select city",

        list(CITIES.keys())
    )

    today = get_local_today(city)

    forecast_date = st.date_input(

        "Forecast date",

        value=today.date(),

        min_value=today.date(),

        max_value=(
            today + pd.Timedelta(days=6)
        ).date(),

        key=f"forecast_date_{city}"
    )

    st.divider()

    st.subheader("Intelligence Mode")

    mode = st.radio(

        "Execution mode",

        [
            "Standard Mode",
            "AI-Enhanced Mode"
        ]
    )

    use_ai = mode == "AI-Enhanced Mode"

    selected_model_name = st.selectbox(

        "Language model",

        list(AVAILABLE_MODELS.keys()),

        disabled=not use_ai
    )

    selected_model = AVAILABLE_MODELS[
        selected_model_name
    ]

    if use_ai:

        st.info(
            "AI assistant explanations use "
            "your Groq quota."
        )

    else:

        st.success(
            "Standard mode · Zero LLM tokens"
        )

    st.caption(
        "Dashboard weather calculations "
        "always use zero-token execution."
    )

    st.divider()

    st.subheader("Session Usage")

    st.metric(

        "Total tokens",

        f"{st.session_state.total_tokens:,}"
    )

    st.caption(
        f"LLM calls: "
        f"{st.session_state.total_llm_calls}"
    )

    st.caption(
        f"Prompt tokens: "
        f"{st.session_state.total_prompt_tokens:,}"
    )

    st.caption(
        f"Completion tokens: "
        f"{st.session_state.total_completion_tokens:,}"
    )

    st.caption(
        "Session usage, not remaining account quota."
    )

    st.divider()

    if st.button(

        "Clear weather cache",

        use_container_width=True
    ):

        st.session_state.weather_cache = {}

        st.session_state.workflow_context = None

        st.rerun()

    st.divider()

    st.caption(
        "Weather data: Open-Meteo"
    )

    st.caption(
        "Historical data: 2016–2025"
    )

    st.caption(
        "Research prototype · Not official "
        "meteorological warnings"
    )


# ==================================================
# 4. WORKFLOW CACHE
# ==================================================

WEATHER_RESULT_KEYS = [

    "current_weather",

    "ml_predictions",

    "ecmwf_forecast",

    "gfs_forecast",

    "weather_information",

    "forecast_comparison",

    "forecast_analysis",

    "verification_results",

    "risk_assessment",

    "travel_advisory"
]


def has_data(value):

    if value is None:

        return False

    if isinstance(value, pd.DataFrame):

        return not value.empty

    if isinstance(value, (dict, list, tuple)):

        return len(value) > 0

    return True


def get_context():

    return (
        city,
        str(forecast_date)
    )


def cache_weather_result(result):

    context = get_context()

    cache = st.session_state.weather_cache

    existing = cache.get(context)

    new_result = result.copy()

    # Preserve an existing complete analysis
    # when a smaller assistant query is executed.

    if existing is not None:

        existing_tools = set(
            existing.get("completed_tools", [])
        )

        new_tools = set(
            result.get("completed_tools", [])
        )

        existing_plan = set(
            existing.get("execution_plan", [])
        )

        new_plan = set(
            result.get("execution_plan", [])
        )

        # A smaller query should not replace
        # a more comprehensive cached analysis.

        if (
            new_plan.issubset(existing_plan)
            and new_plan != existing_plan
            and new_tools.issubset(existing_tools)
        ):

            return

        # Avoid replacing a successful analysis
        # with a failed refresh of the same plan.

        if (
            existing.get("workflow_status") == "SUCCESS"
            and result.get("workflow_status") != "SUCCESS"
            and new_plan.issubset(existing_plan)
        ):

            return

        # Preserve the broader result if the
        # new query does not provide all its tools.

        if (
            existing_tools
            and not existing_tools.issubset(new_tools)
            and existing.get("travel_advisory")
        ):

            return

    cache[context] = new_result

    st.session_state.weather_cache = cache


def get_saved_result():

    return st.session_state.weather_cache.get(
        get_context()
    )


# ==================================================
# 5. WORKFLOW EXECUTION
# ==================================================

def execute_workflow(query, ai_enabled=None):

    if ai_enabled is None:

        ai_enabled = use_ai

    with st.spinner(

        "WeatherIntel agents are analysing "
        "the weather..."
    ):

        try:

            result = run_weather_workflow(

                query=query,

                city=city,

                forecast_date=str(forecast_date),

                selected_model=selected_model,

                use_ai=ai_enabled
            )

        except Exception as error:

            st.error(
                f"Workflow failed: {error}"
            )

            return None

    usage = result.get(
        "token_usage",
        {}
    )

    st.session_state.total_prompt_tokens += (
        usage.get("prompt_tokens", 0)
    )

    st.session_state.total_completion_tokens += (
        usage.get("completion_tokens", 0)
    )

    st.session_state.total_tokens += (
        usage.get("total_tokens", 0)
    )

    st.session_state.total_llm_calls += (
        usage.get("llm_calls", 0)
    )

    # Latest execution is retained separately
    # for the Agent Activity page.

    st.session_state.workflow_result = result

    st.session_state.workflow_context = (
        get_context()
    )

    # Weather cache is separate from
    # the latest assistant execution.

    cache_weather_result(result)

    st.session_state.workflow_history.append({

        "Query": query,

        "City": city,

        "Date": str(forecast_date),

        "Status": result.get(
            "workflow_status"
        ),

        "Tools completed": len(
            result.get("completed_tools", [])
        ),

        "Tools failed": len(
            result.get("failed_tools", [])
        ),

        "Tokens": usage.get(
            "total_tokens", 0
        ),

        "Execution time (s)": result.get(
            "execution_time_seconds", 0
        )
    })

    return result


# ==================================================
# 6. FORMATTING HELPERS
# ==================================================

def format_value(value, unit=""):

    if value is None or pd.isna(value):

        return "Unavailable"

    return f"{float(value):.1f}{unit}"


# ==================================================
# 7. OVERVIEW PAGE
# ==================================================

def show_overview():

    st.title("WeatherIntel AI")

    st.markdown(
        "*A little closer to the sky.*"
    )

    st.caption(
        "Multi-model weather forecasting, "
        "research and intelligent travel planning."
    )

    st.divider()

    left, right = st.columns([3, 1])

    with left:

        st.subheader(
            f"📍 {city}"
        )

        st.write(

            forecast_date.strftime(
                "%A, %d %B %Y"
            )
        )

    with right:

        if st.button(

            "Refresh weather",

            type="primary",

            use_container_width=True,

            key="refresh_overview"
        ):

            result = execute_workflow(

                "Give me a complete weather analysis",

                ai_enabled=False
            )

            if result is not None:

                st.rerun()

    result = get_saved_result()

    # Initial overview

    if result is None:

        st.info(
            "Select your city and date, then "
            "click Refresh weather to begin."
        )

        st.subheader(
            "Explore WeatherIntel"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Trained ML models",
            12
        )

        c2.metric(
            "Supported cities",
            5
        )

        c3.metric(
            "Historical data",
            "10 years"
        )

        st.subheader(
            "Your Weather Intelligence Platform"
        )

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                st.markdown(
                    "### Live Forecasts"
                )

                st.write(
                    "Explore current weather and "
                    "seven-day hourly forecasts."
                )

            with st.container(border=True):

                st.markdown(
                    "### Model Comparison"
                )

                st.write(
                    "Compare machine learning "
                    "predictions and external "
                    "forecast models."
                )

        with right:

            with st.container(border=True):

                st.markdown(
                    "### Travel Intelligence"
                )

                st.write(
                    "Discover packing recommendations "
                    "and suitable outdoor windows."
                )

            with st.container(border=True):

                st.markdown(
                    "### Research Lab"
                )

                st.write(
                    "Explore model performance, "
                    "historical data and experiments."
                )

        return

    # Workflow status

    status = result.get(
        "workflow_status"
    )

    if status == "SUCCESS":

        st.success(
            "Weather analysis completed."
        )

    elif status == "PARTIAL_SUCCESS":

        st.warning(
            "Analysis completed with limited data."
        )

    else:

        st.warning(
            f"Workflow status: {status}"
        )

    st.caption(
        "Showing cached weather information. "
        "Refresh to retrieve updated forecasts."
    )

    # Current weather

    current_data = result.get(
        "current_weather",
        {}
    )

    current = current_data.get(
        "current",
        {}
    )

    if current:

        st.subheader(
            "Current Conditions"
        )

        st.caption(

            f"Source timestamp: "

            f"{current.get('time', 'Unavailable')}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Temperature",

            format_value(
                current.get("temperature_2m"),
                "°C"
            )
        )

        c2.metric(

            "Humidity",

            format_value(
                current.get("relative_humidity_2m"),
                "%"
            )
        )

        c3.metric(

            "Wind speed",

            format_value(
                current.get("wind_speed_10m"),
                " km/h"
            )
        )

        c4.metric(

            "Cloud cover",

            format_value(
                current.get("cloud_cover"),
                "%"
            )
        )

    # Forecast overview

    comparison = result.get(
        "forecast_comparison",
        {}
    )

    analysis = result.get(
        "forecast_analysis",
        {}
    )

    if comparison:

        df = comparison["comparison"]

        st.subheader(
            "Forecast Overview"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Median rainfall",

            format_value(
                df["rainfall_tomorrow"].median(),
                " mm"
            )
        )

        c2.metric(

            "Minimum temperature",

            format_value(
                df["temp_min_tomorrow"].median(),
                "°C"
            )
        )

        c3.metric(

            "Maximum temperature",

            format_value(
                df["temp_max_tomorrow"].median(),
                "°C"
            )
        )

        c4.metric(

            "Model coverage",

            format_value(
                comparison.get(
                    "coverage_percentage"
                ),
                "%"
            )
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Median humidity",

            format_value(
                df["humidity_tomorrow"].median(),
                "%"
            )
        )

        c2.metric(

            "Median wind speed",

            format_value(
                df["wind_speed_tomorrow"].median(),
                " km/h"
            )
        )

        c3.metric(

            "Available methods",

            f"{comparison['available_models']}/"
            f"{comparison['expected_models']}"
        )

        st.caption(
            "Forecast values are medians of "
            "available prediction methods."
        )

    # Forecast agreement

    if analysis:

        st.subheader(
            "Forecast Agreement"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Rain consensus",

            analysis.get(
                "rain_consensus",
                "Unavailable"
            )
        )

        c2.metric(

            "Model agreement",

            format_value(
                analysis.get(
                    "agreement_percentage"
                ),
                "%"
            )
        )

        c3.metric(

            "Agreement level",

            analysis.get(
                "agreement_level",
                "Unavailable"
            )
        )

        st.caption(
            "Model agreement is not a measure "
            "of forecast accuracy."
        )

    # Weather risk

    risk = result.get(
        "risk_assessment",
        {}
    )

    if risk:

        st.subheader(
            "Weather Highlights"
        )

        with st.container(border=True):

            st.markdown(

                "**Overall screening risk:** "

                f"{risk.get('overall_risk', 'Unavailable')}"
            )

            for observation in risk.get(

                "observations",
                []

            ):

                st.write(
                    f"• {observation}"
                )

        st.caption(
            "Project-defined screening indicators, "
            "not official meteorological warnings."
        )

    # Travel intelligence

    travel = result.get(
        "travel_advisory",
        {}
    )

    if travel:

        st.subheader(
            "Travel Intelligence"
        )

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                st.markdown(
                    "**Packing essentials**"
                )

                for item in travel.get(

                    "packing_list",
                    []

                ):

                    st.write(
                        f"• {item}"
                    )

        with right:

            with st.container(border=True):

                st.markdown(
                    "**Activity recommendations**"
                )

                for item in travel.get(

                    "activity_recommendations",
                    []

                ):

                    st.write(
                        f"• {item}"
                    )

        windows = travel.get(
            "outdoor_windows",
            []
        )

        if windows:

            best = windows[0]

            st.info(

                "Longest identified outdoor window "
                "at analysis time: "

                f"{best['start']} – {best['end']} "
                f"({best['duration_hours']} hours)"
            )

            st.caption(
                "Refresh before relying on these "
                "timings. Conditions may change."
            )

    if not comparison:

        st.info(
            "Refresh weather to generate "
            "a complete multi-model analysis."
        )

    st.divider()

    st.caption(

        f"Analysis execution time: "

        f"{result.get('execution_time_seconds', 0)}s"

        " | Source: Open-Meteo"
    )


# ==================================================
# 8. COMPLETE PAGE ROUTING
# ==================================================

if page == "Overview":

    show_overview()


elif page == "Live Weather & Forecast":

    show_live_weather(

        city=city,

        forecast_date=forecast_date,

        execute_workflow=execute_workflow,

        get_saved_result=get_saved_result
    )


elif page == "Model Comparison":

    show_model_comparison(

        city=city,

        forecast_date=forecast_date,

        execute_workflow=execute_workflow,

        get_saved_result=get_saved_result
    )


elif page == "Historical Analytics":

    show_historical()


elif page == "Travel Intelligence":

    show_travel(

        city=city,

        forecast_date=forecast_date,

        execute_workflow=execute_workflow,

        get_saved_result=get_saved_result
    )


elif page == "AI Weather Assistant":

    show_ai_assistant(

        city=city,

        forecast_date=forecast_date,

        execute_workflow=execute_workflow,

        use_ai=use_ai,

        selected_model_name=selected_model_name
    )


elif page == "Agent Activity":

    show_agent_activity()


elif page == "Research Lab":

    show_research()