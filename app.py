import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Predictive Maintenance Dashboard")

st.write(
    "This dashboard predicts whether industrial machines "
    "are at risk of failure within the next 24 hours."
)

@st.cache_resource
def load_model():
    return joblib.load("predictive_maintenance_model.pkl")

model = load_model()

@st.cache_data
def load_data():
    data = pd.read_csv("predictive_maintenance_dataset.csv")
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])
    data = data.sort_values(
        ["Machine_ID", "Timestamp"]
    ).reset_index(drop=True)
    return data

df = load_data()

df["Temperature_Lag1"] = (
    df.groupby("Machine_ID")["Temperature_C"]
    .shift(1)
)

df["Vibration_Lag1"] = (
    df.groupby("Machine_ID")["Vibration_mm_s"]
    .shift(1)
)

df["Pressure_Lag1"] = (
    df.groupby("Machine_ID")["Pressure_bar"]
    .shift(1)
)

df["Temperature_Rolling_Mean"] = (
    df.groupby("Machine_ID")["Temperature_C"]
    .transform(
        lambda x: x.shift(1).rolling(5).mean()
    )
)

df["Vibration_Rolling_Mean"] = (
    df.groupby("Machine_ID")["Vibration_mm_s"]
    .transform(
        lambda x: x.shift(1).rolling(5).mean()
    )
)

df["Pressure_Rolling_Mean"] = (
    df.groupby("Machine_ID")["Pressure_bar"]
    .transform(
        lambda x: x.shift(1).rolling(5).mean()
    )
)

df = df.dropna().reset_index(drop=True)

X = df.drop(
    columns=[
        "Failure_Next_24H",
        "Machine_ID",
        "Timestamp"
    ]
)

df["Risk_Score"] = model.predict_proba(X)[:, 1]

df["Risk_Percentage"] = (
    df["Risk_Score"] * 100
)

def get_risk_category(score):
    if score >= 0.70:
        return "🔴 High Risk"
    elif score >= 0.40:
        return "🟠 Medium Risk"
    else:
        return "🟢 Low Risk"

df["Risk_Category"] = (
    df["Risk_Score"]
    .apply(get_risk_category)
)

st.sidebar.header("Dashboard Controls")

machines = sorted(
    df["Machine_ID"].unique()
)

selected_machine = st.sidebar.selectbox(
    "Select Machine",
    ["All Machines"] + machines
)

st.subheader("📊 Machine Overview")

col1, col2, col3, col4 = st.columns(4)

total_machines = df["Machine_ID"].nunique()

high_risk_count = (
    df[df["Risk_Score"] >= 0.70]["Machine_ID"]
    .nunique()
)

medium_risk_count = (
    df[
        (df["Risk_Score"] >= 0.40) &
        (df["Risk_Score"] < 0.70)
    ]["Machine_ID"]
    .nunique()
)

low_risk_count = (
    df[df["Risk_Score"] < 0.40]["Machine_ID"]
    .nunique()
)

col1.metric(
    "Total Machines",
    total_machines
)

col2.metric(
    "High Risk",
    high_risk_count
)

col3.metric(
    "Medium Risk",
    medium_risk_count
)

col4.metric(
    "Low Risk",
    low_risk_count
)

latest = (
    df.sort_values("Timestamp")
    .groupby("Machine_ID")
    .tail(1)
    .copy()
)

if selected_machine != "All Machines":
    latest = latest[
        latest["Machine_ID"] == selected_machine
    ]

st.subheader("🚨 Machine Risk Status")

display_columns = [
    "Machine_ID",
    "Timestamp",
    "Temperature_C",
    "Vibration_mm_s",
    "Pressure_bar",
    "Operating_Hours",
    "Risk_Percentage",
    "Risk_Category"
]

display_data = latest[display_columns].copy()

display_data["Risk_Percentage"] = (
    display_data["Risk_Percentage"]
    .round(2)
)

display_data = display_data.sort_values(
    "Risk_Percentage",
    ascending=False
)

st.dataframe(
    display_data,
    use_container_width=True
)

st.subheader("📈 Machine Risk Scores")

chart_data = latest[
    ["Machine_ID", "Risk_Percentage"]
].sort_values(
    "Risk_Percentage",
    ascending=False
)

st.bar_chart(
    chart_data.set_index("Machine_ID")
)

if selected_machine != "All Machines":

    st.subheader(
        f"🔍 Details for {selected_machine}"
    )

    machine_data = df[
        df["Machine_ID"] == selected_machine
    ].sort_values("Timestamp")

    latest_row = machine_data.iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Temperature",
        f"{latest_row['Temperature_C']:.2f} °C"
    )

    col2.metric(
        "Vibration",
        f"{latest_row['Vibration_mm_s']:.2f}"
    )

    col3.metric(
        "Pressure",
        f"{latest_row['Pressure_bar']:.2f} bar"
    )

    st.write(
        "### Temperature Trend"
    )

    temperature_chart = (
        machine_data[
            ["Timestamp", "Temperature_C"]
        ]
        .set_index("Timestamp")
    )

    st.line_chart(
        temperature_chart
    )

    st.write(
        "### Vibration Trend"
    )

    vibration_chart = (
        machine_data[
            ["Timestamp", "Vibration_mm_s"]
        ]
        .set_index("Timestamp")
    )

    st.line_chart(
        vibration_chart
    )

    st.write(
        "### Pressure Trend"
    )

    pressure_chart = (
        machine_data[
            ["Timestamp", "Pressure_bar"]
        ]
        .set_index("Timestamp")
    )

    st.line_chart(
        pressure_chart
    )

st.divider()

st.caption(
    "Predictive Maintenance ML Project | "
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)