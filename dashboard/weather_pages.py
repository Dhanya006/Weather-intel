import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.styles import style_chart, COLORS


# ==================================================
# 1. SHARED SETTINGS
# ==================================================

MODEL_COLORS = {
    "Persistence": "#A79ACB",
    "Random Forest": "#8BAF86",
    "XGBoost": "#D98FA7",
    "ECMWF": "#79AFCB",
    "GFS": "#D4B44C"
}

PARAMETERS = {
    "rainfall_tomorrow": "Rainfall (mm)",
    "temp_min_tomorrow": "Minimum temperature (°C)",
    "temp_max_tomorrow": "Maximum temperature (°C)",
    "humidity_tomorrow": "Humidity (%)",
    "wind_speed_tomorrow": "Wind speed (km/h)"
}


# ==================================================
# 2. SHARED HELPERS
# ==================================================

def format_value(value, unit=""):

    if value is None or pd.isna(value):
        return "Unavailable"

    return f"{float(value):.1f}{unit}"


def show_chart(fig, height=400):

    st.plotly_chart(
        style_chart(fig, height),
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "displayModeBar": False
        }
    )


def show_status(result):

    status = result.get("workflow_status")

    if status == "SUCCESS":
        st.success("Analysis completed successfully.")

    elif status == "PARTIAL_SUCCESS":
        st.warning(
            "Some sources were unavailable. "
            "Showing available results."
        )

    else:
        st.warning(f"Workflow status: {status}")


def get_page_result(
    execute_workflow,
    get_saved_result,
    required_key,
    query,
    button_label,
    button_key
):

    if st.button(
        button_label,
        type="primary",
        key=button_key
    ):

        result = execute_workflow(
            query,
            ai_enabled=False
        )

        if result is not None:
            st.rerun()

    result = get_saved_result()

    if result is None or not result.get(required_key):

        st.info(
            "Click the button above to load "
            "the required weather information."
        )

        return None

    return result


def weather_description(code):

    if pd.isna(code):
        return "Unavailable"

    code = int(code)

    descriptions = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Heavy drizzle",
        56: "Light freezing drizzle",
        57: "Heavy freezing drizzle",
        61: "Light rain",
        63: "Moderate rain",
        65: "Heavy rain",
        66: "Light freezing rain",
        67: "Heavy freezing rain",
        71: "Light snowfall",
        73: "Moderate snowfall",
        75: "Heavy snowfall",
        77: "Snow grains",
        80: "Light rain showers",
        81: "Moderate rain showers",
        82: "Heavy rain showers",
        85: "Light snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Thunderstorm with heavy hail"
    }

    return descriptions.get(code, "Unknown")


# ==================================================
# 3. LIVE WEATHER AND FORECAST PAGE
# ==================================================

def show_live_weather(
    city,
    forecast_date,
    execute_workflow,
    get_saved_result
):

    st.title("Live Weather & Forecast")

    st.caption(
        f"Explore the skies above {city}."
    )

    result = get_page_result(
        execute_workflow,
        get_saved_result,
        "weather_information",
        "Give me a complete weather analysis",
        "Refresh live forecast",
        "refresh_live"
    )

    if result is None:
        return

    show_status(result)

    information = result["weather_information"]

    hourly = information["hourly"].copy()

    daily = information["daily"].copy()

    hourly["time"] = pd.to_datetime(hourly["time"])

    daily["time"] = pd.to_datetime(daily["time"])

    selected_date = pd.Timestamp(
        forecast_date
    ).normalize()

    selected_hourly = hourly[
        hourly["time"].dt.normalize() == selected_date
    ].copy()

    selected_daily = daily[
        daily["time"].dt.normalize() == selected_date
    ]

    current = result.get(
        "current_weather", {}
    ).get("current", {})

    # Current conditions

    if current:

        st.subheader("Current Conditions")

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

    # Seven-day forecast

    st.subheader("Seven-day Outlook")

    weekly = hourly.groupby(
        hourly["time"].dt.normalize()
    ).agg(

        min_temperature=(
            "temperature_2m", "min"
        ),

        max_temperature=(
            "temperature_2m", "max"
        ),

        rainfall=(
            "precipitation", "sum"
        )

    ).reset_index()

    weekly = weekly.rename(
        columns={"time": "date"}
    )

    weekly = weekly.merge(

        daily[["time", "weather_code"]],

        left_on="date",

        right_on="time",

        how="left"
    )

    for start in range(0, len(weekly), 4):

        batch = weekly.iloc[start:start + 4]

        columns = st.columns(len(batch))

        for col, (_, row) in zip(
            columns, batch.iterrows()
        ):

            with col:

                with st.container(border=True):

                    st.markdown(
                        f"**{row['date']:%a, %d %b}**"
                    )

                    st.subheader(
                        f"{row['max_temperature']:.0f}°C"
                    )

                    st.write(
                        weather_description(
                            row["weather_code"]
                        )
                    )

                    st.caption(
                        f"Low: "
                        f"{row['min_temperature']:.0f}°C"
                    )

                    st.caption(
                        f"Rain: "
                        f"{row['rainfall']:.1f} mm"
                    )

    st.caption(
        "Seven-day outlook from Open-Meteo, "
        "not from our one-day trained ML models."
    )

    # Weekly temperature chart

    fig = go.Figure()

    fig.add_trace(go.Scatter(

        x=weekly["date"],

        y=weekly["max_temperature"],

        name="Maximum temperature",

        mode="lines+markers",

        line=dict(
            color="#D98FA7",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(

        x=weekly["date"],

        y=weekly["min_temperature"],

        name="Minimum temperature",

        mode="lines+markers",

        line=dict(
            color="#79AFCB",
            width=3
        ),

        fill="tonexty",

        fillcolor="rgba(185,220,235,0.25)"
    ))

    fig.update_layout(
        title="Weekly Temperature Outlook",
        yaxis_title="Temperature (°C)"
    )

    show_chart(fig, 350)

    # Selected-day forecast

    st.subheader(
        f"Hourly Outlook · {selected_date:%d %B}"
    )

    if selected_hourly.empty:

        st.warning(
            "Hourly information is unavailable "
            "for this date."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Maximum temperature",
        format_value(
            selected_hourly["temperature_2m"].max(),
            "°C"
        )
    )

    c2.metric(
        "Total forecast rainfall",
        format_value(
            selected_hourly["precipitation"].sum(),
            " mm"
        )
    )

    c3.metric(
        "Maximum hourly rain probability",
        format_value(
            selected_hourly[
                "precipitation_probability"
            ].max(),
            "%"
        )
    )

    c4.metric(
        "Maximum UV index",
        format_value(
            selected_hourly["uv_index"].max()
        )
    )

    tab1, tab2, tab3, tab4 = st.tabs([

        "Temperature",

        "Rainfall",

        "Humidity & Wind",

        "UV & Daylight"
    ])

    with tab1:

        fig = go.Figure()

        for variable, label, color in [

            (
                "temperature_2m",
                "Temperature",
                "#D98FA7"
            ),

            (
                "apparent_temperature",
                "Feels like",
                "#D4B44C"
            )

        ]:

            fig.add_trace(go.Scatter(

                x=selected_hourly["time"],

                y=selected_hourly[variable],

                name=label,

                mode="lines+markers",

                line=dict(
                    color=color,
                    width=3
                )
            ))

        fig.update_layout(
            yaxis_title="Temperature (°C)"
        )

        show_chart(fig)

    with tab2:

        fig = px.bar(

            selected_hourly,

            x="time",

            y="precipitation",

            title="Hourly Precipitation",

            labels={
                "precipitation": "Rainfall (mm)",
                "time": "Local time"
            },

            color_discrete_sequence=["#79AFCB"]
        )

        show_chart(fig, 320)

        fig = px.line(

            selected_hourly,

            x="time",

            y="precipitation_probability",

            markers=True,

            title="Hourly Rain Probability",

            labels={
                "precipitation_probability":
                    "Probability (%)",
                "time": "Local time"
            },

            color_discrete_sequence=["#D98FA7"]
        )

        fig.update_yaxes(range=[0, 100])

        show_chart(fig, 320)

    with tab3:

        fig = px.line(

            selected_hourly,

            x="time",

            y="relative_humidity_2m",

            title="Hourly Humidity",

            labels={
                "relative_humidity_2m":
                    "Humidity (%)",
                "time": "Local time"
            },

            color_discrete_sequence=["#79AFCB"]
        )

        show_chart(fig, 320)

        fig = px.line(

            selected_hourly,

            x="time",

            y=[
                "wind_speed_10m",
                "wind_gusts_10m"
            ],

            title="Wind Speed and Gusts",

            labels={
                "value": "Wind (km/h)",
                "time": "Local time",
                "variable": "Measurement"
            }
        )

        show_chart(fig, 320)

    with tab4:

        if not selected_daily.empty:

            row = selected_daily.iloc[0]

            c1, c2 = st.columns(2)

            for col, variable, label in [

                (c1, "sunrise", "Sunrise"),

                (c2, "sunset", "Sunset")

            ]:

                value = pd.to_datetime(
                    row.get(variable),
                    errors="coerce"
                )

                col.metric(

                    label,

                    value.strftime("%I:%M %p")
                    if pd.notna(value)
                    else "Unavailable"
                )

        fig = px.line(

            selected_hourly,

            x="time",

            y="uv_index",

            title="Hourly UV Exposure",

            labels={
                "uv_index": "UV index",
                "time": "Local time"
            },

            color_discrete_sequence=["#D4B44C"]
        )

        show_chart(fig, 350)

    with st.expander("View hourly forecast data"):

        st.dataframe(
            selected_hourly,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        f"Source: Open-Meteo | "
        f"Timezone: {information.get('timezone', '')}"
    )


# ==================================================
# 4. MODEL COMPARISON PAGE
# ==================================================

def show_model_comparison(
    city,
    forecast_date,
    execute_workflow,
    get_saved_result
):

    st.title("Model Comparison")

    st.caption(
        "Different prediction methods. "
        "One transparent comparison."
    )

    result = get_page_result(

        execute_workflow,

        get_saved_result,

        "forecast_comparison",

        "Compare all weather forecast models",

        "Compare forecasts",

        "refresh_comparison"
    )

    if result is None:
        return

    show_status(result)

    comparison = result["forecast_comparison"]

    analysis = result.get(
        "forecast_analysis", {}
    )

    df = comparison["comparison"].copy()

    st.write(
        f"**{city} · "
        f"{pd.Timestamp(forecast_date):%d %B %Y}**"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Available methods",

        f"{comparison['available_models']}/"
        f"{comparison['expected_models']}"
    )

    c2.metric(

        "Eligible coverage",

        format_value(
            comparison.get("coverage_percentage"),
            "%"
        )
    )

    c3.metric(

        "Rain agreement",

        format_value(
            analysis.get("agreement_percentage"),
            "%"
        )
    )

    # Source availability

    st.subheader("Prediction Method Availability")

    statuses = pd.DataFrame([

        {
            "Method": model,
            "Status": status
        }

        for model, status in comparison[
            "source_status"
        ].items()
    ])

    st.dataframe(

        statuses,

        use_container_width=True,

        hide_index=True
    )

    st.caption(
        "Random Forest and XGBoost each contain "
        "six trained models. Together they produce "
        "12 individual model predictions when eligible."
    )

    # Complete prediction table

    st.subheader("All Forecast Predictions")

    display_df = df.copy()

    display_df["rain_prediction"] = (
        display_df["rain_prediction"]
        .map({0: "No rain", 1: "Rain"})
    )

    display_df["rain_probability"] = (
        display_df["rain_probability"] * 100
    )

    display_df = display_df.rename(columns={

        "rain_prediction": "Rain classification",

        "rain_probability": "Rain probability (%)",

        **PARAMETERS
    })

    st.dataframe(

        display_df.round(2),

        use_container_width=True
    )

    st.caption(
        "Missing probabilities are unavailable, "
        "not zero. Persistence uses a hard 0/100% "
        "baseline rather than a calibrated probability."
    )

    # Interactive comparison

    st.subheader("Explore Forecast Differences")

    selected_parameter = st.selectbox(

        "Weather parameter",

        list(PARAMETERS.keys()),

        format_func=lambda x: PARAMETERS[x],

        key="comparison_parameter"
    )

    chart_df = df.reset_index()

    chart_df = chart_df.rename(
        columns={chart_df.columns[0]: "Model"}
    )

    fig = px.bar(

        chart_df,

        x="Model",

        y=selected_parameter,

        color="Model",

        color_discrete_map=MODEL_COLORS,

        text_auto=".2f",

        labels={
            selected_parameter:
                PARAMETERS[selected_parameter]
        },

        title=PARAMETERS[selected_parameter]
    )

    fig.update_layout(showlegend=False)

    fig.add_hline(

        y=df[selected_parameter].median(),

        line_dash="dash",

        line_color="#61758A",

        annotation_text="Median"
    )

    show_chart(fig)

    # Rain classification and probability

    left, right = st.columns(2)

    with left:

        votes = pd.DataFrame({

            "Classification": [
                "Rain", "No rain"
            ],

            "Methods": [

                int(
                    (df["rain_prediction"] == 1).sum()
                ),

                int(
                    (df["rain_prediction"] == 0).sum()
                )
            ]
        })

        fig = px.pie(

            votes,

            names="Classification",

            values="Methods",

            hole=0.65,

            title="Rain Classification Votes",

            color_discrete_sequence=[
                "#79AFCB",
                "#DCEAC8"
            ]
        )

        show_chart(fig, 350)

    with right:

        probability_df = chart_df.dropna(
            subset=["rain_probability"]
        ).copy()

        if not probability_df.empty:

            probability_df["probability_percent"] = (
                probability_df["rain_probability"] * 100
            )

            fig = px.bar(

                probability_df,

                x="Model",

                y="probability_percent",

                color="Model",

                color_discrete_map=MODEL_COLORS,

                title="Available Rain Probabilities",

                labels={
                    "probability_percent":
                        "Probability (%)"
                }
            )

            fig.update_layout(showlegend=False)

            fig.update_yaxes(range=[0, 100])

            show_chart(fig, 350)

        else:

            st.info(
                "Rain probabilities are not supplied "
                "by the eligible comparison methods."
            )

    # Uncertainty analysis

    if analysis:

        st.subheader(
            "Agreement & Forecast Spread"
        )

        c1, c2 = st.columns(2)

        c1.metric(

            "Rain consensus",

            analysis.get(
                "rain_consensus", "Unavailable"
            )
        )

        c2.metric(

            "Agreement level",

            analysis.get(
                "agreement_level", "Unavailable"
            )
        )

        statistics = analysis.get("statistics")

        if isinstance(statistics, pd.DataFrame):

            st.dataframe(

                statistics.round(2),

                use_container_width=True,

                hide_index=True
            )

        inconsistencies = analysis.get(
            "inconsistencies", []
        )

        if inconsistencies:

            st.warning(
                "Some rain classifications disagree "
                "with their rainfall estimates."
            )

            st.dataframe(

                pd.DataFrame(inconsistencies),

                use_container_width=True,

                hide_index=True
            )

        issues = analysis.get(
            "validity_issues", []
        )

        for issue in issues:
            st.warning(str(issue))

    st.info(
        "Model agreement and forecast spread describe "
        "differences between prediction methods. "
        "They are not validated confidence intervals "
        "or measures of forecast accuracy."
    )

    st.caption(
        "ECMWF and GFS forecasts are accessed through "
        "Open-Meteo. The methods may share information "
        "and should not be treated as independent sources."
    )


# ==================================================
# 5. TRAVEL INTELLIGENCE PAGE
# ==================================================

def show_travel(
    city,
    forecast_date,
    execute_workflow,
    get_saved_result
):

    st.title("Travel Intelligence")

    st.markdown(
        "*Plan your day around the skies.*"
    )

    result = get_page_result(

        execute_workflow,

        get_saved_result,

        "travel_advisory",

        "Give me travel packing recommendations "
        "and outdoor activity advice",

        "Generate travel advice",

        "refresh_travel"
    )

    if result is None:
        return

    show_status(result)

    travel = result["travel_advisory"]

    risk = result.get(
        "risk_assessment", {}
    )

    st.subheader(
        f"{city} · "
        f"{pd.Timestamp(forecast_date):%d %B %Y}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Weather screening risk",

        travel.get(
            "overall_weather_risk",
            "Unavailable"
        )
    )

    c2.metric(

        "Forecast disagreement",

        travel.get(
            "forecast_disagreement",
            "Unavailable"
        )
    )

    c3.metric(

        "Forecast coverage",

        format_value(
            travel.get(
                "forecast_coverage_percent"
            ),
            "%"
        )
    )

    # Packing checklist

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Packing Essentials")

            for i, item in enumerate(

                travel.get("packing_list", [])

            ):

                st.checkbox(

                    item,

                    key=(
                        f"packing_{city}_"
                        f"{forecast_date}_{i}_{item}"
                    )
                )

    with right:

        with st.container(border=True):

            st.subheader("Activity Recommendations")

            for item in travel.get(

                "activity_recommendations", []

            ):

                st.write(f"• {item}")

    # Outdoor time windows

    st.subheader("Suitable Outdoor Windows")

    windows = travel.get(
        "outdoor_windows", []
    )

    if windows:

        for window in windows:

            with st.container(border=True):

                st.markdown(

                    f"### {window['start']} – "
                    f"{window['end']}"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(

                    "Duration",

                    f"{window['duration_hours']} h"
                )

                c2.metric(

                    "Average temperature",

                    format_value(
                        window.get(
                            "average_temperature_c"
                        ),
                        "°C"
                    )
                )

                c3.metric(

                    "Maximum rain probability",

                    format_value(
                        window.get(
                            "maximum_rain_probability_percent"
                        ),
                        "%"
                    )
                )

                c4.metric(

                    "Maximum UV",

                    format_value(
                        window.get(
                            "maximum_uv_index"
                        )
                    )
                )

    else:

        st.info(
            "No remaining daylight windows meet "
            "our outdoor suitability criteria."
        )

    st.caption(
        "Outdoor windows use project-defined "
        "temperature, precipitation, wind, UV "
        "and daylight thresholds. They do not "
        "guarantee safe or rain-free conditions."
    )

    # Precautions

    st.subheader("Weather Precautions")

    precautions = travel.get(
        "precautions", []
    )

    if precautions:

        for item in precautions:
            st.warning(item)

    else:

        st.write(
            "No additional precautions were generated."
        )

    # Individual weather risks

    if risk:

        st.subheader("Individual Weather Indicators")

        individual = risk.get(
            "individual_risks", {}
        )

        risk_df = pd.DataFrame([

            {
                "Weather indicator": name,
                "Screening level": level
            }

            for name, level in individual.items()
        ])

        st.dataframe(

            risk_df,

            use_container_width=True,

            hide_index=True
        )

    st.caption(
        "Research prototype. Check official local "
        "weather alerts before travel decisions."
    )


# ==================================================
# 6. AI WEATHER ASSISTANT
# ==================================================

def show_ai_assistant(
    city,
    forecast_date,
    execute_workflow,
    use_ai,
    selected_model_name
):

    st.title("AI Weather Assistant")

    st.markdown(
        "*Ask the sky anything.*"
    )

    st.caption(
        f"Location: {city} | "
        f"Date: {forecast_date}"
    )

    if use_ai:

        st.info(
            f"AI-enhanced mode · {selected_model_name}"
        )

    else:

        st.success(
            "Standard mode · Zero LLM tokens"
        )

    st.caption(
        "The rule-based supervisor selects tools "
        "according to your question. AI mode adds "
        "an optional language-model explanation."
    )

    if "assistant_messages" not in st.session_state:

        st.session_state.assistant_messages = []

    # Example questions

    examples = [

        "Will it rain?",

        "What should I pack for my trip?",

        "Compare the forecast models",

        "Give me a complete weather analysis"
    ]

    selected_example = None

    st.markdown("**Try asking**")

    columns = st.columns(2)

    for i, example in enumerate(examples):

        with columns[i % 2]:

            if st.button(

                example,

                key=f"example_question_{i}",

                use_container_width=True
            ):

                selected_example = example

    if st.button(
        "Clear conversation",
        key="clear_assistant"
    ):

        st.session_state.assistant_messages = []

        st.rerun()

    # Previous messages

    for message in st.session_state.assistant_messages:

        with st.chat_message(message["role"]):

            if message["role"] == "user":

                st.caption(
                    message.get("context", "")
                )

            st.markdown(message["content"])

            if message["role"] == "assistant":

                st.caption(
                    message.get("details", "")
                )

    # New question

    typed_query = st.chat_input(
        "Ask about weather, forecasts or travel..."
    )

    query = selected_example or typed_query

    if not query:
        return

    st.session_state.assistant_messages.append({

        "role": "user",

        "content": query,

        "context": f"{city} · {forecast_date}"
    })

    result = execute_workflow(
        query,
        ai_enabled=use_ai
    )

    if result is None:

        answer = (
            "The weather workflow could not complete. "
            "Please try again."
        )

        details = "Workflow unavailable"

    else:

        answer = result.get(

            "final_response",

            "No explanation was generated."
        )

        usage = result.get("token_usage", {})

        details = (

            f"Status: "
            f"{result.get('workflow_status')} | "

            f"Tools completed: "
            f"{len(result.get('completed_tools', []))} | "

            f"Tokens: "
            f"{usage.get('total_tokens', 0)} | "

            f"Time: "
            f"{result.get('execution_time_seconds', 0)}s"
        )

    st.session_state.assistant_messages.append({

        "role": "assistant",

        "content": answer,

        "details": details
    })

    st.rerun()