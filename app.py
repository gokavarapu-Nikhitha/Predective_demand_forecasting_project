
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Demand Intelligence | Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DAILY_FILE = BASE_DIR / "data" / "processed" / "cleaned_daily_demand.csv"
MODEL_FILE = BASE_DIR / "outputs" / "model_comparison.csv"
PREDICTION_FILE = BASE_DIR / "outputs" / "demand_predictions.csv"

# =====================================================
# 3. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1220;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background-color: #111C30;
    border-right: 1px solid #26364F;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] p {
    color: #E5E7EB;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #17263D, #1D3555);
    border: 1px solid #2B4568;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #0EA5A4;
    color: white;
    border: none;
    border-radius: 9px;
}

hr {
    border-color: #26364F;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    daily = pd.read_csv(DAILY_FILE)
    models = pd.read_csv(MODEL_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)

    daily["Date"] = pd.to_datetime(daily["Date"])
    predictions["Date"] = pd.to_datetime(predictions["Date"])

    return daily, models, predictions


st.sidebar.markdown("# 📈 DEMAND IQ")
st.sidebar.caption("Predictive Analytics Platform")
st.sidebar.divider()

missing_files = [
    file for file in [
        DAILY_FILE,
        MODEL_FILE,
        PREDICTION_FILE
    ]
    if not file.exists()
]

if missing_files:
    st.error("Some required project files are missing.")

    for file in missing_files:
        st.write(str(file))

    st.stop()

try:
    daily, models, predictions = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()

# Validate required columns
required_daily = {"Date", "Total_Quantity"}
required_models = {"Model", "MAE", "RMSE"}
required_predictions = {
    "Date", "Actual_Demand", "Predicted_Demand"
}

if not required_daily.issubset(daily.columns):
    st.error("Daily dataset is missing required columns.")
    st.stop()

if not required_models.issubset(models.columns):
    st.error("Model comparison file is missing required columns.")
    st.stop()

if not required_predictions.issubset(predictions.columns):
    st.error("Prediction file is missing required columns.")
    st.stop()

# =====================================================
# 5. MODEL SELECTION
# =====================================================

ml_models = [
    "Linear Regression",
    "Random Forest",
    "Gradient Boosting",
    "Extra Trees",
    "Hist Gradient Boosting"
]

best_overall = (
    models.sort_values("RMSE")
    .iloc[0]
)

ml_results = models[
    models["Model"].isin(ml_models)
]

if ml_results.empty:
    st.error("No recognized machine-learning models found.")
    st.stop()

best_ml = (
    ml_results.sort_values("RMSE")
    .iloc[0]
)

# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    "<h1>📈 Demand Intelligence Platform</h1>",
    unsafe_allow_html=True
)

st.caption(
    "PREDICTIVE DEMAND FORECASTING  |  "
    "DATA ANALYTICS  |  MACHINE LEARNING"
)

st.divider()

# =====================================================
# 7. NAVIGATION
# =====================================================

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Demand Intelligence",
        "Model Laboratory",
        "Champion Model",
        "Prediction Center"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Predictive Demand Forecasting")
st.sidebar.caption("Built with Python & Streamlit")

# =====================================================
# 8. EXECUTIVE OVERVIEW
# =====================================================

if page == "Executive Overview":

    st.subheader("Executive Overview")
    st.write(
        "A high-level view of historical demand "
        "and forecasting performance."
    )

    total_records = len(daily)
    total_demand = daily["Total_Quantity"].sum()
    average_demand = daily["Total_Quantity"].mean()
    highest_demand = daily["Total_Quantity"].max()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Daily Records",
        f"{total_records:,}"
    )

    c2.metric(
        "Total Demand",
        f"{total_demand:,.0f}"
    )

    c3.metric(
        "Average Daily Demand",
        f"{average_demand:.2f}"
    )

    c4.metric(
        "Highest Daily Demand",
        f"{highest_demand:,.0f}"
    )

    st.divider()

    st.subheader("Historical Demand Performance")

    fig = px.line(
        daily,
        x="Date",
        y="Total_Quantity",
        title="Daily Demand Trend",
        template="plotly_dark",
        color_discrete_sequence=["#38BDF8"]
    )

    fig.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=430,
        xaxis_title="Date",
        yaxis_title="Demand Quantity",
        hovermode="x unified"
    )

    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)

    with left:
        st.markdown("### 🏆 Best Overall Method")
        st.metric(
            "Forecasting Method",
            best_overall["Model"]
        )
        st.metric(
            "RMSE",
            f"{best_overall['RMSE']:.3f}"
        )

    with right:
        st.markdown("### 🤖 Best ML Model")
        st.metric(
            "Machine Learning Model",
            best_ml["Model"]
        )
        st.metric(
            "RMSE",
            f"{best_ml['RMSE']:.3f}"
        )

    st.divider()

    st.subheader("Recent Dataset Records")

    st.dataframe(
        daily.tail(10),
        width="stretch",
        hide_index=True
    )

# =====================================================
# 9. DEMAND INTELLIGENCE
# =====================================================

elif page == "Demand Intelligence":

    st.subheader("Demand Pattern Intelligence")

    st.write(
        "Explore historical demand patterns using "
        "interactive date filters."
    )

    min_date = daily["Date"].min().date()
    max_date = daily["Date"].max().date()

    selected_dates = st.date_input(
        "Select analysis date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if len(selected_dates) == 2:

        start_date, end_date = selected_dates

        filtered = daily[
            (daily["Date"].dt.date >= start_date)
            & (daily["Date"].dt.date <= end_date)
        ].copy()

    else:
        filtered = daily.copy()

    if filtered.empty:
        st.warning("No records available for this date range.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Days",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Total Demand",
        f"{filtered['Total_Quantity'].sum():,.0f}"
    )

    c3.metric(
        "Average Demand",
        f"{filtered['Total_Quantity'].mean():.2f}"
    )

    st.divider()

    # Daily demand trend
    st.markdown("### Daily Demand Trend")

    fig = px.area(
        filtered,
        x="Date",
        y="Total_Quantity",
        template="plotly_dark",
        color_discrete_sequence=["#14B8A6"]
    )

    fig.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=380
    )

    st.plotly_chart(fig, width="stretch")

    # Monthly demand
    st.markdown("### Monthly Demand")

    monthly_data = filtered.copy()
    monthly_data["Month"] = (
        monthly_data["Date"].dt.month_name()
    )

    monthly = (
        monthly_data.groupby("Month")["Total_Quantity"]
        .mean()
        .reindex([
            "January", "February", "March",
            "April", "May", "June",
            "July", "August", "September",
            "October", "November", "December"
        ])
        .dropna()
        .reset_index()
    )

    fig2 = px.bar(
        monthly,
        x="Month",
        y="Total_Quantity",
        template="plotly_dark",
        color="Total_Quantity",
        color_continuous_scale="Teal"
    )

    fig2.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=380,
        coloraxis_showscale=False
    )

    st.plotly_chart(fig2, width="stretch")

    # Weekday analysis
    st.markdown("### Weekday Demand Analysis")

    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    filtered["Weekday"] = (
        filtered["Date"].dt.day_name()
    )

    weekday = (
        filtered.groupby("Weekday")["Total_Quantity"]
        .mean()
        .reindex(weekday_order)
        .reset_index()
    )

    fig3 = px.bar(
        weekday,
        x="Weekday",
        y="Total_Quantity",
        template="plotly_dark",
        color_discrete_sequence=["#38BDF8"]
    )

    fig3.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=350
    )

    st.plotly_chart(fig3, width="stretch")

    # Distribution
    st.markdown("### Demand Distribution")

    fig4 = px.histogram(
        filtered,
        x="Total_Quantity",
        nbins=30,
        template="plotly_dark",
        color_discrete_sequence=["#A78BFA"]
    )

    fig4.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=350
    )

    st.plotly_chart(fig4, width="stretch")

    # Business insights
    highest_month = (
        monthly.sort_values(
            "Total_Quantity",
            ascending=False
        ).iloc[0]
    )

    highest_weekday = (
        weekday.sort_values(
            "Total_Quantity",
            ascending=False
        ).iloc[0]
    )

    st.divider()
    st.markdown("### Business Insights")

    st.info(
        f"Highest average demand month: "
        f"{highest_month['Month']}."
    )

    st.info(
        f"Highest average demand weekday: "
        f"{highest_weekday['Weekday']}."
    )

# =====================================================
# 10. MODEL LABORATORY
# =====================================================

elif page == "Model Laboratory":

    st.subheader("Machine Learning Model Laboratory")

    st.write(
        "Compare machine-learning algorithms and "
        "forecasting baselines."
    )

    sort_metric = st.selectbox(
        "Select performance metric",
        ["RMSE", "MAE"] +
        (["R2_Score"] if "R2_Score" in models.columns else [])
    )

    ascending = sort_metric != "R2_Score"

    sorted_models = models.sort_values(
        sort_metric,
        ascending=ascending
    )

    st.markdown("### Model Performance Ranking")

    st.dataframe(
        sorted_models,
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.markdown("### RMSE Comparison")

    fig = px.bar(
        models.sort_values("RMSE"),
        x="Model",
        y="RMSE",
        color="RMSE",
        template="plotly_dark",
        color_continuous_scale="Teal",
        text_auto=".3f"
    )

    fig.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=450,
        coloraxis_showscale=False,
        xaxis_tickangle=-30
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("### MAE Comparison")

    fig2 = px.bar(
        models.sort_values("MAE"),
        x="Model",
        y="MAE",
        color="MAE",
        template="plotly_dark",
        color_continuous_scale="Blues",
        text_auto=".3f"
    )

    fig2.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=450,
        coloraxis_showscale=False,
        xaxis_tickangle=-30
    )

    st.plotly_chart(fig2, width="stretch")

    if "R2_Score" in models.columns:

        st.markdown("### R² Score Comparison")

        fig3 = px.bar(
            models.sort_values("R2_Score", ascending=False),
            x="Model",
            y="R2_Score",
            template="plotly_dark",
            color_discrete_sequence=["#A78BFA"]
        )

        fig3.update_layout(
            paper_bgcolor="#0B1220",
            plot_bgcolor="#111C30",
            height=400,
            xaxis_tickangle=-30
        )

        st.plotly_chart(fig3, width="stretch")

        if (models["R2_Score"] < 0).any():
            st.warning(
                "One or more models have negative R² scores. "
                "Review their performance against a suitable "
                "validation baseline before deployment."
            )

# =====================================================
# 11. CHAMPION MODEL
# =====================================================

elif page == "Champion Model":

    st.subheader("🏆 Champion Model Selection")

    st.write(
        "The champion is selected using the lowest RMSE "
        "among the methods evaluated."
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### 🥇 Best Overall Method")

        st.markdown(
            f"## {best_overall['Model']}"
        )

        st.metric(
            "RMSE",
            f"{best_overall['RMSE']:.4f}"
        )

        st.metric(
            "MAE",
            f"{best_overall['MAE']:.4f}"
        )

        if "R2_Score" in models.columns:
            st.metric(
                "R² Score",
                f"{best_overall['R2_Score']:.4f}"
            )

    with right:

        st.markdown("### 🤖 Best ML Model")

        st.markdown(
            f"## {best_ml['Model']}"
        )

        st.metric(
            "RMSE",
            f"{best_ml['RMSE']:.4f}"
        )

        st.metric(
            "MAE",
            f"{best_ml['MAE']:.4f}"
        )

        if "R2_Score" in models.columns:
            st.metric(
                "R² Score",
                f"{best_ml['R2_Score']:.4f}"
            )

    st.divider()

    st.markdown("### Champion Model Leaderboard")

    leaderboard = models.sort_values("RMSE").copy()

    leaderboard.insert(
        0,
        "Rank",
        range(1, len(leaderboard) + 1)
    )

    st.dataframe(
        leaderboard,
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.markdown("### Model Performance Interpretation")

    st.info(
        f"Best overall result: {best_overall['Model']} "
        f"with RMSE {best_overall['RMSE']:.3f}."
    )

    st.info(
        f"Best machine-learning result: {best_ml['Model']} "
        f"with RMSE {best_ml['RMSE']:.3f}."
    )

    if "R2_Score" in models.columns:

        if best_overall["R2_Score"] < 0:
            st.warning(
                "The champion's R² score is negative. "
                "Although it ranks first among tested methods, "
                "its predictive performance still needs improvement."
            )

# =====================================================
# 12. PREDICTION CENTER
# =====================================================


# =====================================================
# 12. PREDICTION CENTER
# =====================================================

elif page == "Prediction Center":

    st.subheader("Prediction Performance Center")

    st.write(
        "Evaluate model predictions against actual demand "
        "using interactive performance metrics."
    )

    # Date filter
    min_date = predictions["Date"].min().date()
    max_date = predictions["Date"].max().date()

    selected_dates = st.date_input(
        "Filter prediction dates",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="prediction_dates"
    )

    if len(selected_dates) == 2:

        start_date, end_date = selected_dates

        result = predictions[
            (predictions["Date"].dt.date >= start_date)
            & (predictions["Date"].dt.date <= end_date)
        ].copy()

    else:
        result = predictions.copy()

    if result.empty:
        st.warning("No prediction records in this date range.")
        st.stop()

    # Sort dates
    result = result.sort_values("Date").copy()

    # Calculate prediction errors
    result["Absolute_Error"] = (
        result["Actual_Demand"] -
        result["Predicted_Demand"]
    ).abs()

    result["Prediction_Error"] = (
        result["Actual_Demand"] -
        result["Predicted_Demand"]
    )

    mae = result["Absolute_Error"].mean()

    rmse = (
        result["Prediction_Error"] ** 2
    ).mean() ** 0.5

    total_predicted = result["Predicted_Demand"].sum()
    average_predicted = result["Predicted_Demand"].mean()

    # =================================================
    # FORECAST PERFORMANCE KPI CARDS
    # =================================================

    st.markdown("### 📊 Forecast Performance KPIs")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Prediction Records",
        f"{len(result):,}"
    )

    c2.metric(
        "Total Predicted Demand",
        f"{total_predicted:,.0f}"
    )

    c3.metric(
        "Average Predicted Demand",
        f"{average_predicted:.2f}"
    )

    c4.metric(
        "Mean Absolute Error",
        f"{mae:.3f}"
    )

    c5.metric(
        "Root Mean Squared Error",
        f"{rmse:.3f}"
    )

    st.caption(
        "Metrics are calculated from the selected prediction records."
    )

    st.divider()

    # =================================================
    # ACTUAL VS PREDICTED DEMAND
    # =================================================

    st.markdown("### 📈 Actual vs Predicted Demand")

    fig = px.line(
        result,
        x="Date",
        y=["Actual_Demand", "Predicted_Demand"],
        template="plotly_dark",
        markers=True,
        color_discrete_sequence=[
            "#38BDF8",
            "#F59E0B"
        ],
        labels={
            "value": "Demand Quantity",
            "variable": "Demand Type",
            "Date": "Date"
        }
    )

    fig.update_layout(
        paper_bgcolor="#0B1220",
        plot_bgcolor="#111C30",
        height=480,
        hovermode="x unified",
        legend_title="Demand Comparison",
        xaxis_title="Date",
        yaxis_title="Demand Quantity"
    )

    st.plotly_chart(fig, width="stretch")

    st.info(
        "Blue represents actual demand. Orange represents "
        "model-predicted demand. Smaller differences indicate "
        "closer predictions."
    )

    st.divider()

    # =================================================
    # PREDICTION ERROR ANALYSIS
    # =================================================

    st.markdown("### 🎯 Prediction Error Analysis")

    left, right = st.columns(2)

    with left:

        fig2 = px.bar(
            result,
            x="Date",
            y="Absolute_Error",
            title="Absolute Prediction Error",
            template="plotly_dark",
            color="Absolute_Error",
            color_continuous_scale="Teal"
        )

        fig2.update_layout(
            paper_bgcolor="#0B1220",
            plot_bgcolor="#111C30",
            height=380,
            coloraxis_showscale=False
        )

        st.plotly_chart(fig2, width="stretch")

    with right:

        fig3 = px.histogram(
            result,
            x="Prediction_Error",
            nbins=25,
            title="Prediction Error Distribution",
            template="plotly_dark",
            color_discrete_sequence=["#A78BFA"]
        )

        fig3.update_layout(
            paper_bgcolor="#0B1220",
            plot_bgcolor="#111C30",
            height=380,
            xaxis_title="Actual Demand - Predicted Demand",
            yaxis_title="Number of Records"
        )

        st.plotly_chart(fig3, width="stretch")

    st.divider()

    # =================================================
    # PREDICTION RESULTS TABLE
    # =================================================

    st.markdown("### 📋 Prediction Results")

    st.dataframe(
        result,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "⬇ Download Prediction Report",
        data=result.to_csv(index=False),
        file_name="demand_prediction_report.csv",
        mime="text/csv"
    )

# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "DEMAND INTELLIGENCE PLATFORM | "
    "Python • Pandas • Plotly • Scikit-learn • Streamlit"
)
