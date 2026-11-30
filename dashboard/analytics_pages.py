import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from dashboard.styles import style_chart


# ==================================================
# 1. FILE PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RESEARCH_DIR = BASE_DIR / "research"

DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"

PALETTE = [
    "#D98FA7",
    "#D4B44C",
    "#79AFCB",
    "#8BAF86",
    "#A79ACB"
]

MODEL_COLORS = {
    "Persistence": "#A79ACB",
    "Random Forest": "#8BAF86",
    "XGBoost": "#D98FA7"
}

MONTHS = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]


# ==================================================
# 2. SHARED HELPERS
# ==================================================

@st.cache_data(show_spinner=False)
def load_csv(path):

    return pd.read_csv(path)


def read_data(path):

    if not path.exists():

        st.warning(
            f"File unavailable: {path.name}"
        )

        return pd.DataFrame()

    try:

        return load_csv(str(path))

    except Exception as error:

        st.error(
            f"Unable to load {path.name}: {error}"
        )

        return pd.DataFrame()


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


def show_table(df):

    st.dataframe(
        df.round(4),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 3. HISTORICAL ANALYTICS
# ==================================================

def show_historical():

    st.title("Historical Analytics")

    st.markdown(
        "*A decade of stories written in the sky.*"
    )

    df = read_data(
        DATA_DIR / "daily_weather.csv"
    )

    if df.empty:
        return

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    df["year"] = df["date"].dt.year

    df["month"] = df["date"].dt.month

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Historical coverage",
        "2016–2025"
    )

    c2.metric(
        "Daily records",
        f"{len(df):,}"
    )

    c3.metric(
        "Cities",
        df["city"].nunique()
    )

    # Filters

    st.subheader("Explore Historical Weather")

    selected_cities = st.multiselect(

        "Select cities",

        sorted(df["city"].unique()),

        default=sorted(df["city"].unique()),

        key="historical_cities"
    )

    selected_years = st.slider(

        "Year range",

        min_value=int(df["year"].min()),

        max_value=int(df["year"].max()),

        value=(
            int(df["year"].min()),
            int(df["year"].max())
        ),

        key="historical_years"
    )

    filtered = df[

        df["city"].isin(selected_cities)

        & df["year"].between(
            selected_years[0],
            selected_years[1]
        )

    ].copy()

    if filtered.empty:

        st.info("Select at least one city.")

        return

    tab1, tab2, tab3, tab4 = st.tabs([

        "Rainfall",

        "Temperature",

        "Weather Relationships",

        "Historical Data"
    ])

    # Rainfall analysis

    with tab1:

        annual = filtered.groupby(

            ["city", "year"],

            as_index=False

        )["rainfall_total"].sum()

        average = annual.groupby(

            "city",

            as_index=False

        )["rainfall_total"].mean()

        fig = px.bar(

            average.sort_values(
                "rainfall_total",
                ascending=False
            ),

            x="city",

            y="rainfall_total",

            color="city",

            title="Average Annual Rainfall",

            text_auto=".0f",

            labels={
                "rainfall_total": "Rainfall (mm)",
                "city": "City"
            },

            color_discrete_sequence=PALETTE
        )

        fig.update_layout(showlegend=False)

        show_chart(fig)

        fig = px.line(

            annual,

            x="year",

            y="rainfall_total",

            color="city",

            markers=True,

            title="Annual Rainfall Trends",

            labels={
                "rainfall_total": "Rainfall (mm)",
                "year": "Year"
            },

            color_discrete_sequence=PALETTE
        )

        show_chart(fig)

        monthly = filtered.groupby(

            ["city", "year", "month"],

            as_index=False

        )["rainfall_total"].sum()

        monthly_average = monthly.groupby(

            ["city", "month"],

            as_index=False

        )["rainfall_total"].mean()

        monthly_average["Month"] = (
            monthly_average["month"]
            .map(dict(enumerate(MONTHS, 1)))
        )

        fig = px.line(

            monthly_average,

            x="Month",

            y="rainfall_total",

            color="city",

            markers=True,

            title="Average Monthly Rainfall",

            category_orders={
                "Month": MONTHS
            },

            labels={
                "rainfall_total": "Rainfall (mm)"
            },

            color_discrete_sequence=PALETTE
        )

        show_chart(fig)

        heatmap = monthly_average.pivot(

            index="city",

            columns="Month",

            values="rainfall_total"

        ).reindex(columns=MONTHS)

        fig = px.imshow(

            heatmap,

            aspect="auto",

            text_auto=".0f",

            title="Seasonal Rainfall Heatmap",

            color_continuous_scale=[
                "#FFF5F8",
                "#B9DCEB",
                "#527FA5"
            ],

            labels={
                "color": "Rainfall (mm)"
            }
        )

        show_chart(fig, 350)

    # Temperature analysis

    with tab2:

        monthly_temperature = filtered.groupby(

            ["city", "month"],

            as_index=False

        )["temperature_mean"].mean()

        monthly_temperature["Month"] = (
            monthly_temperature["month"]
            .map(dict(enumerate(MONTHS, 1)))
        )

        fig = px.line(

            monthly_temperature,

            x="Month",

            y="temperature_mean",

            color="city",

            markers=True,

            title="Seasonal Temperature Patterns",

            category_orders={
                "Month": MONTHS
            },

            labels={
                "temperature_mean":
                    "Temperature (°C)"
            },

            color_discrete_sequence=PALETTE
        )

        show_chart(fig)

        annual_temperature = filtered.groupby(

            ["city", "year"],

            as_index=False

        )["temperature_mean"].mean()

        fig = px.line(

            annual_temperature,

            x="year",

            y="temperature_mean",

            color="city",

            markers=True,

            title="Annual Average Temperature",

            labels={
                "temperature_mean":
                    "Temperature (°C)",
                "year": "Year"
            },

            color_discrete_sequence=PALETTE
        )

        show_chart(fig)

        fig = px.box(

            filtered,

            x="city",

            y="temperature_mean",

            color="city",

            title="Daily Temperature Distribution",

            labels={
                "temperature_mean":
                    "Temperature (°C)"
            },

            color_discrete_sequence=PALETTE
        )

        fig.update_layout(showlegend=False)

        show_chart(fig)

    # Correlation and relationships

    with tab3:

        variables = [

            "temperature_mean",

            "humidity_mean",

            "dew_point_mean",

            "pressure_mean",

            "cloud_cover_mean",

            "wind_speed_mean",

            "rainfall_total"
        ]

        correlation = filtered[
            variables
        ].corr()

        fig = px.imshow(

            correlation,

            text_auto=".2f",

            aspect="auto",

            zmin=-1,

            zmax=1,

            color_continuous_scale=[
                "#D98FA7",
                "#FFFFFF",
                "#79AFCB"
            ],

            title="Weather Correlation Matrix"
        )

        show_chart(fig, 500)

        st.caption(
            "These are same-day correlations. "
            "Correlation does not establish causation "
            "or predictive performance."
        )

        sample = filtered.sample(

            n=min(3000, len(filtered)),

            random_state=42
        )

        fig = px.scatter(

            sample,

            x="humidity_mean",

            y="rainfall_total",

            color="city",

            opacity=0.5,

            title="Humidity vs Rainfall",

            labels={
                "humidity_mean": "Humidity (%)",
                "rainfall_total": "Rainfall (mm)"
            },

            color_discrete_sequence=PALETTE
        )

        show_chart(fig)

        st.caption(
            "Scatter plot uses up to 3,000 "
            "sampled daily records."
        )

    # Historical records

    with tab4:

        st.subheader("Filtered Historical Dataset")

        show_table(filtered)

        st.caption(
            f"Showing {len(filtered):,} daily records."
        )

    st.caption(
        "Historical source: Open-Meteo archive. "
        "Historical reanalysis is not equivalent "
        "to direct weather station observations."
    )


# ==================================================
# 4. RESEARCH LAB
# ==================================================

def show_research():

    st.title("Research Lab")

    st.markdown(
        "*Behind every forecast is an experiment.*"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Trained models", 12)

    c2.metric("Input features", 45)

    c3.metric("Test samples", "3,655")

    c4.metric("Tuning experiments", 27)

    st.caption(
        "Training: 2016–2022 | "
        "Validation: 2023 | "
        "Testing: 2024–2025"
    )

    tabs = st.tabs([

        "Classification",

        "Regression",

        "Tuning",

        "City Performance",

        "Feature Importance",

        "Actual vs Predicted",

        "Workflow Tests"
    ])

    # Classification results

    with tabs[0]:

        st.subheader("Rain Classification")

        df = read_data(

            RESEARCH_DIR /
            "test_classification_results.csv"
        )

        if not df.empty:

            show_table(df)

            metrics = [

                "Accuracy",

                "Precision",

                "Recall",

                "F1 Score",

                "ROC AUC",

                "Brier Score"
            ]

            selected_metric = st.selectbox(

                "Classification metric",

                metrics,

                key="classification_metric"
            )

            fig = px.bar(

                df,

                x="Model",

                y=selected_metric,

                color="Model",

                text_auto=".4f",

                title=f"Test {selected_metric}",

                color_discrete_map=MODEL_COLORS
            )

            fig.update_layout(showlegend=False)

            show_chart(fig)

            if selected_metric == "Brier Score":

                st.caption(
                    "Lower Brier Score is better."
                )

            else:

                st.caption(
                    "Higher values indicate better "
                    "performance for this metric."
                )

            st.info(
                "Rain is defined as daily rainfall "
                "of at least 1 mm."
            )

    # Regression results

    with tabs[1]:

        st.subheader("Weather Parameter Prediction")

        df = read_data(

            RESEARCH_DIR /
            "test_regression_results.csv"
        )

        if not df.empty:

            target = st.selectbox(

                "Prediction target",

                df["Target"].unique(),

                key="regression_target"
            )

            metric = st.selectbox(

                "Regression metric",

                ["MAE", "RMSE", "R2 Score"],

                key="regression_metric"
            )

            selected = df[
                df["Target"] == target
            ]

            show_table(selected)

            fig = px.bar(

                selected,

                x="Model",

                y=metric,

                color="Model",

                text_auto=".4f",

                title=f"{target} · {metric}",

                color_discrete_map=MODEL_COLORS
            )

            fig.update_layout(showlegend=False)

            show_chart(fig)

            if metric in ["MAE", "RMSE"]:

                st.caption(
                    "Lower prediction error is better."
                )

            else:

                st.caption(
                    "Higher R² indicates better fit "
                    "on the evaluated dataset."
                )

            st.subheader(
                "Improvement Over Persistence"
            )

            improvement = read_data(

                RESEARCH_DIR /
                "mae_improvement.csv"
            )

            if not improvement.empty:

                show_table(improvement)

            with st.expander(
                "All regression test results"
            ):

                show_table(df)

    # Hyperparameter tuning

    with tabs[2]:

        st.subheader("Hyperparameter Experiments")

        tuning = read_data(

            RESEARCH_DIR /
            "hyperparameter_tuning_results.csv"
        )

        if not tuning.empty:

            show_table(tuning)

        st.subheader("Before vs After Tuning")

        comparison = read_data(

            RESEARCH_DIR /
            "tuning_comparison.csv"
        )

        if not comparison.empty:

            show_table(comparison)

        st.caption(
            "Hyperparameters were selected using "
            "2023 validation results. "
            "The final test period was 2024–2025."
        )

        with st.expander(
            "Original classification validation"
        ):

            df = read_data(

                RESEARCH_DIR /
                "original_classification_validation.csv"
            )

            if not df.empty:
                show_table(df)

        with st.expander(
            "Final classification validation"
        ):

            df = read_data(

                RESEARCH_DIR /
                "final_classification_validation.csv"
            )

            if not df.empty:
                show_table(df)

        with st.expander(
            "Original regression validation"
        ):

            df = read_data(

                RESEARCH_DIR /
                "original_regression_validation.csv"
            )

            if not df.empty:
                show_table(df)

        with st.expander(
            "Final regression validation"
        ):

            df = read_data(

                RESEARCH_DIR /
                "final_regression_validation.csv"
            )

            if not df.empty:
                show_table(df)

    # City-wise performance

    with tabs[3]:

        st.subheader("Geographical Model Performance")

        classification = read_data(

            RESEARCH_DIR /
            "city_classification_results.csv"
        )

        if not classification.empty:

            show_table(classification)

            required = {
                "City", "Model", "Accuracy"
            }

            if required.issubset(
                classification.columns
            ):

                matrix = classification.pivot_table(

                    index="City",

                    columns="Model",

                    values="Accuracy"
                )

                fig = px.imshow(

                    matrix,

                    text_auto=".3f",

                    aspect="auto",

                    title="Classification Accuracy by City",

                    color_continuous_scale=[
                        "#FFF5F8",
                        "#B9DCEB",
                        "#527FA5"
                    ]
                )

                show_chart(fig, 350)

        regression = read_data(

            RESEARCH_DIR /
            "city_regression_results.csv"
        )

        if not regression.empty:

            target = st.selectbox(

                "City-wise regression target",

                regression["Target"].unique(),

                key="city_regression_target"
            )

            selected = regression[
                regression["Target"] == target
            ]

            show_table(selected)

            required = {
                "City", "Model", "MAE"
            }

            if required.issubset(
                selected.columns
            ):

                matrix = selected.pivot_table(

                    index="City",

                    columns="Model",

                    values="MAE"
                )

                fig = px.imshow(

                    matrix,

                    text_auto=".3f",

                    aspect="auto",

                    title=f"City-wise MAE · {target}",

                    color_continuous_scale=[
                        "#DCEAC8",
                        "#FFF0A3",
                        "#D98FA7"
                    ]
                )

                show_chart(fig, 350)

    # Feature importance

    with tabs[4]:

        st.subheader("Understanding Model Decisions")

        df = read_data(

            RESEARCH_DIR /
            "feature_importance.csv"
        )

        if not df.empty:

            model = st.selectbox(

                "Model",

                df["Model"].unique(),

                key="importance_model"
            )

            model_df = df[
                df["Model"] == model
            ]

            target = st.selectbox(

                "Target",

                model_df["Target"].unique(),

                key="importance_target"
            )

            selected = model_df[

                model_df["Target"] == target

            ].nlargest(
                15, "Importance"
            )

            fig = px.bar(

                selected.sort_values("Importance"),

                x="Importance",

                y="Feature",

                orientation="h",

                title="Top 15 Important Features",

                color_discrete_sequence=["#D98FA7"]
            )

            show_chart(fig, 500)

            show_table(selected)

            st.caption(
                "Model-specific feature importance "
                "does not establish causal influence."
            )

    # Actual vs predicted

    with tabs[5]:

        st.subheader("Historical Test Predictions")

        df = read_data(

            OUTPUT_DIR /
            "test_predictions.csv"
        )

        if not df.empty:

            df = df.copy()

            df["target_date"] = pd.to_datetime(
                df["target_date"]
            )

            city = st.selectbox(

                "Test city",

                sorted(df["city"].unique()),

                key="prediction_city"
            )

            targets = {

                "rainfall_tomorrow":
                    "Rainfall (mm)",

                "temp_min_tomorrow":
                    "Minimum temperature (°C)",

                "temp_max_tomorrow":
                    "Maximum temperature (°C)",

                "humidity_tomorrow":
                    "Humidity (%)",

                "wind_speed_tomorrow":
                    "Wind speed (km/h)"
            }

            target = st.selectbox(

                "Prediction parameter",

                list(targets),

                format_func=lambda x: targets[x],

                key="prediction_target"
            )

            selected = df[
                df["city"] == city
            ].sort_values("target_date")

            start_date = st.date_input(

                "Starting date",

                value=selected[
                    "target_date"
                ].min().date(),

                min_value=selected[
                    "target_date"
                ].min().date(),

                max_value=selected[
                    "target_date"
                ].max().date(),

                key="prediction_start_date"
            )

            days = st.slider(

                "Number of days",

                7,

                90,

                30,

                key="prediction_days"
            )

            start = pd.Timestamp(start_date)

            end = start + pd.Timedelta(days=days)

            selected = selected[

                (selected["target_date"] >= start)

                & (selected["target_date"] < end)
            ]

            columns = {

                f"actual_{target}": "Actual reference",

                f"persistence_{target}": "Persistence",

                f"rf_{target}": "Random Forest",

                f"xgb_{target}": "XGBoost"
            }

            available = [

                col for col in columns

                if col in selected.columns
            ]

            if available and not selected.empty:

                plot_df = selected[

                    ["target_date"] + available

                ].rename(columns=columns)

                fig = px.line(

                    plot_df,

                    x="target_date",

                    y=[
                        columns[col]
                        for col in available
                    ],

                    title="Actual Reference vs Predictions",

                    labels={
                        "value": targets[target],
                        "target_date": "Date",
                        "variable": "Method"
                    },

                    color_discrete_map={

                        **MODEL_COLORS,

                        "Actual reference": "#34465C"
                    }
                )

                show_chart(fig, 450)

                show_table(plot_df)

            else:

                st.info(
                    "No matching predictions available."
                )

            st.caption(
                "Actual reference values are derived "
                "from the historical weather dataset."
            )

    # Backend workflow tests

    with tabs[6]:

        st.subheader("Agentic Workflow Validation")

        df = read_data(

            RESEARCH_DIR /
            "workflow_test_results.csv"
        )

        if not df.empty:

            passed = int(
                (df["Status"] == "PASSED").sum()
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Tests passed",
                f"{passed}/{len(df)}"
            )

            c2.metric(

                "Test success rate",

                f"{passed / len(df) * 100:.0f}%"
            )

            c3.metric(

                "Failed tests",

                len(df) - passed
            )

            show_table(df)

            fig = px.bar(

                df,

                x="Execution Time (s)",

                y="Test",

                orientation="h",

                color="Status",

                title="Workflow Test Execution Times",

                color_discrete_map={

                    "PASSED": "#8BAF86",

                    "FAILED": "#D98FA7"
                }
            )

            show_chart(fig, 420)

        st.subheader("Prediction Validity Checks")

        validity = read_data(

            RESEARCH_DIR /
            "physical_validity_checks.csv"
        )

        if not validity.empty:

            show_table(validity)

        st.caption(
            "Workflow tests include simulated API "
            "failures, retries and LLM fallback. "
            "They demonstrate functional reliability "
            "under tested scenarios, not forecast accuracy."
        )

    st.info(
        "Research limitation: the historical ML "
        "evaluation compares Random Forest and XGBoost "
        "against persistence. A matched historical "
        "ECMWF/GFS accuracy comparison has not yet "
        "been established."
    )


# ==================================================
# 5. AGENT ACTIVITY
# ==================================================

def show_agent_activity():

    st.title("Agent Activity")

    st.markdown(
        "*See the intelligence behind the interface.*"
    )

    history = st.session_state.get(
        "workflow_history", []
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Session workflows",
        len(history)
    )

    c2.metric(

        "Total tokens",

        f"{st.session_state.get('total_tokens', 0):,}"
    )

    c3.metric(

        "LLM calls",

        st.session_state.get(
            "total_llm_calls", 0
        )
    )

    c4.metric(

        "Successful workflows",

        sum(
            row.get("Status") == "SUCCESS"
            for row in history
        )
    )

    result = st.session_state.get(
        "workflow_result"
    )

    if result is None:

        st.info(
            "Run a weather analysis or ask the "
            "AI assistant to view agent activity."
        )

        return

    st.subheader("Latest Workflow")

    st.caption(

        f"City: {result.get('city')} | "

        f"Date: {result.get('forecast_date')}"
    )

    st.write(

        "**Query:**",

        result.get("query", "")
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(

        "Status",

        result.get("workflow_status", "")
    )

    c2.metric(

        "Tools completed",

        len(result.get("completed_tools", []))
    )

    c3.metric(

        "Retries",

        sum(
            result.get(
                "retry_counts", {}
            ).values()
        )
    )

    c4.metric(

        "Execution time",

        f"{result.get('execution_time_seconds', 0)}s"
    )

    st.subheader("Supervisor Execution Plan")

    st.caption(

        f"Detected intent: "

        f"{result.get('intent', 'Unavailable')}"
    )

    completed = set(
        result.get("completed_tools", [])
    )

    failed = set(
        result.get("failed_tools", [])
    )

    logs = result.get("agent_logs", [])

    not_applicable = {

        log.get("agent")

        for log in logs

        if log.get("status") == "NOT_APPLICABLE"
    }

    for index, tool in enumerate(

        result.get("execution_plan", []),

        start=1

    ):

        with st.container(border=True):

            if tool in completed:

                status = "Completed"

                icon = "✅"

            elif tool in failed:

                status = "Failed"

                icon = "❌"

            elif tool in not_applicable:

                status = "Not applicable"

                icon = "➖"

            else:

                status = "Not completed"

                icon = "⏳"

            st.write(

                f"{icon} **{index}. "
                f"{tool.replace('_', ' ').title()}**"

                f" — {status}"
            )

    # Detailed logs

    st.subheader("Agent Execution Logs")

    if logs:

        log_df = pd.DataFrame(logs)

        show_table(log_df)

        if {

            "agent",

            "execution_time_seconds"

        }.issubset(log_df.columns):

            timing = log_df.copy()

            timing["execution_time_seconds"] = (
                pd.to_numeric(

                    timing["execution_time_seconds"],

                    errors="coerce"
                )
            )

            timing = timing.dropna(

                subset=["execution_time_seconds"]
            )

            if not timing.empty:

                timing = timing.groupby(

                    "agent",

                    as_index=False

                )["execution_time_seconds"].sum()

                fig = px.bar(

                    timing,

                    x="execution_time_seconds",

                    y="agent",

                    orientation="h",

                    title="Logged Agent Execution Time",

                    color_discrete_sequence=[
                        "#79AFCB"
                    ]
                )

                show_chart(fig, 420)

    # Error and retry tracking

    errors = result.get("errors", [])

    if errors:

        st.subheader("Errors and Recovery")

        show_table(pd.DataFrame(errors))

    else:

        st.success(
            "No errors recorded in the latest workflow."
        )

    # Token usage

    st.subheader("Language Model Usage")

    usage = result.get("token_usage", {})

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Prompt tokens",

        usage.get("prompt_tokens", 0)
    )

    c2.metric(

        "Completion tokens",

        usage.get("completion_tokens", 0)
    )

    c3.metric(

        "Total tokens",

        usage.get("total_tokens", 0)
    )

    st.caption(
        "These counters reflect reported usage "
        "within this dashboard session, not your "
        "remaining Groq account quota."
    )

    # Session history

    st.subheader("Session Workflow History")

    if history:

        history_df = pd.DataFrame(history)

        show_table(history_df)

        history_df["Run"] = range(
            1, len(history_df) + 1
        )

        fig = px.line(

            history_df,

            x="Run",

            y="Execution time (s)",

            markers=True,

            title="Workflow Response Times",

            color_discrete_sequence=["#D98FA7"]
        )

        show_chart(fig, 320)