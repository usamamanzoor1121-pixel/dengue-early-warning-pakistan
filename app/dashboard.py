"""
Dengue Early Warning System - Pakistan
Interactive Streamlit dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

st.set_page_config(
    page_title="Pakistan Dengue Early Warning",
    page_icon="🦟",
    layout="wide",
)

@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/merged_features.csv")
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["outbreak"] = (df["dengue_total"] > 0).astype(int)
    return df

@st.cache_resource
def load_model():
    model = joblib.load("models/dengue_model.pkl")
    cols  = joblib.load("models/feature_columns.pkl")
    return model, cols

df = load_data()
model, feature_cols = load_model()

PROVINCES = sorted(df["province"].unique().tolist())

PROVINCE_COLORS = {
    "SINDH": "#e63946",
    "KHYBER PAKHTUNKHWA": "#2a9d8f",
    "BALOCHISTAN": "#e9c46a",
    "PUNJAB": "#457b9d",
    "ICT": "#f4a261",
    "AJK": "#a8dadc",
    "TDS-KP": "#6d6875",
}

st.title("🦟 Pakistan Dengue Early Warning System")
st.markdown(
    "Climate-driven dengue outbreak risk model for Pakistani provinces · "
    "**OpenDengue V1.3 · NASA POWER Climate · XGBoost**"
)
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Surveillance Overview",
    "🌡️ Climate Patterns",
    "🔮 Risk Predictor",
    "📈 Model Performance",
])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Cases (dataset)", f"{int(df['dengue_total'].sum()):,}")
    col2.metric("Provinces", len(PROVINCES))
    col3.metric("Weeks of Data", len(df))
    col4.metric("Outbreak Rate", f"{df['outbreak'].mean()*100:.1f}%")
    st.divider()
    fig = px.line(
        df.sort_values("week_start"),
        x="week_start", y="dengue_total",
        color="province",
        color_discrete_map=PROVINCE_COLORS,
        title="Weekly Dengue Cases by Province (2020-2022)",
        labels={"week_start":"Week","dengue_total":"Cases","province":"Province"},
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.divider()
    monthly = df.groupby(["province","month"])["dengue_total"].mean().reset_index()
    monthly_pivot = monthly.pivot(index="province", columns="month", values="dengue_total").fillna(0)
    monthly_pivot.columns = [pd.Timestamp(2020,m,1).strftime("%b") for m in monthly_pivot.columns]
    fig_heat = px.imshow(
        monthly_pivot,
        color_continuous_scale="YlOrRd",
        title="Average Weekly Cases by Province and Month",
        labels={"color":"Avg Cases"},
        aspect="auto",
    )
    fig_heat.update_layout(height=350)
    st.plotly_chart(fig_heat, use_container_width=True)

with tab2:
    st.subheader("Climate Variables vs Dengue Cases")
    selected_province = st.selectbox("Select Province", PROVINCES, key="climate_prov")
    prov_df = df[df["province"]==selected_province].sort_values("week_start")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=prov_df["week_start"], y=prov_df["dengue_total"],
        name="Dengue Cases", yaxis="y1", line=dict(color="red")
    ))
    fig.add_trace(go.Scatter(
        x=prov_df["week_start"], y=prov_df["temp_lag1_2"],
        name="Temp 1-2wk lag (C)", yaxis="y2",
        line=dict(color="orange", dash="dot")
    ))
    fig.add_trace(go.Scatter(
        x=prov_df["week_start"], y=prov_df["humidity_lag1_2"],
        name="Humidity 1-2wk lag (%)", yaxis="y2",
        line=dict(color="blue", dash="dot")
    ))
    fig.update_layout(
        title=f"Climate vs Dengue Cases - {selected_province}",
        yaxis=dict(title="Dengue Cases"),
        yaxis2=dict(title="Climate Variable", overlaying="y", side="right"),
        height=420,
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.divider()
    corr_cols = ["dengue_total","temp_lag1_2","humidity_lag1_2","precip_lag1_2",
                 "temp_lag2_4","humidity_lag2_4","precip_lag2_4"]
    corr = prov_df[corr_cols].corr()["dengue_total"].drop("dengue_total").round(3)
    corr_df = corr.reset_index()
    corr_df.columns = ["Feature","Pearson r"]
    fig_corr = px.bar(corr_df, x="Feature", y="Pearson r",
                       color="Pearson r", color_continuous_scale="RdBu",
                       color_continuous_midpoint=0,
                       title=f"Feature Correlations - {selected_province}")
    st.plotly_chart(fig_corr, use_container_width=True)

with tab3:
    st.subheader("Predict Outbreak Risk for a Province")
    st.markdown("Enter current climate conditions to get outbreak probability for the coming week.")
    col_l, col_r = st.columns(2)
    with col_l:
        pred_province = st.selectbox("Province", PROVINCES, key="pred_prov")
        pred_month = st.slider("Month", 1, 12, 9, key="pred_month")
        temp_1_2 = st.number_input("Avg Temperature 1-2 weeks ago (C)", 10.0, 45.0, 28.0)
        humidity_1_2 = st.number_input("Avg Humidity 1-2 weeks ago (%)", 10.0, 100.0, 75.0)
        precip_1_2 = st.number_input("Total Precipitation 1-2 weeks ago (mm)", 0.0, 500.0, 20.0)
    with col_r:
        st.markdown("&nbsp;")
        temp_2_4 = st.number_input("Avg Temperature 2-4 weeks ago (C)", 10.0, 45.0, 30.0)
        humidity_2_4 = st.number_input("Avg Humidity 2-4 weeks ago (%)", 10.0, 100.0, 70.0)
        precip_2_4 = st.number_input("Total Precipitation 2-4 weeks ago (mm)", 0.0, 500.0, 30.0)

    month_sin = np.sin(2*np.pi*pred_month/12)
    month_cos = np.cos(2*np.pi*pred_month/12)
    input_data = {col: 0 for col in feature_cols}
    prov_col = f"prov_{pred_province}"
    if prov_col in input_data:
        input_data[prov_col] = 1
    input_data.update({
        "month_sin": month_sin,
        "month_cos": month_cos,
        "temp_lag1_2": temp_1_2,
        "humidity_lag1_2": humidity_1_2,
        "precip_lag1_2": precip_1_2,
        "temp_lag2_4": temp_2_4,
        "humidity_lag2_4": humidity_2_4,
        "precip_lag2_4": precip_2_4,
    })
    X_pred = pd.DataFrame([input_data])[feature_cols]
    prob = model.predict_proba(X_pred)[0][1]
    risk_level = "HIGH" if prob >= 0.7 else "MODERATE" if prob >= 0.4 else "LOW"
    risk_color = "red" if prob >= 0.7 else "orange" if prob >= 0.4 else "green"
    st.divider()
    st.markdown(f"### Outbreak Probability: {prob*100:.1f}%")
    st.markdown(f"### Risk Level: {risk_level}")
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob*100,
        title={"text": f"Dengue Outbreak Risk - {pred_province}"},
        gauge={
            "axis": {"range":[0,100]},
            "bar": {"color": risk_color},
            "steps": [
                {"range":[0,40], "color":"lightgreen"},
                {"range":[40,70], "color":"lightyellow"},
                {"range":[70,100], "color":"lightsalmon"},
            ],
        },
        number={"suffix":"%"},
    ))
    fig_gauge.update_layout(height=350)
    st.plotly_chart(fig_gauge, use_container_width=True)

with tab4:
    st.subheader("Model Evaluation")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy (Province+Climate)", "86.3%", "+8.3% vs baseline")
    col2.metric("F1 Score", "0.842", "+0.021 vs province-only")
    col3.metric("ROC-AUC", "0.896", "+0.007 vs province-only")
    st.divider()
    st.markdown("""
**Key Finding:** Province is the dominant predictor of dengue outbreak risk, with climate
variables (temperature, humidity, precipitation with 1-4 week lags) adding modest but
consistent improvement (+0.7% AUC, +2.1% F1).

**Interpretation:** Sindh and Balochistan show outbreak rates of 91% and 94% respectively
across all weeks. A longer time series spanning more years would reveal stronger climate
signal through inter-annual variation.

**Data:** OpenDengue V1.3 (Clarke et al., Sci Data 2024) - NASA POWER daily climate
**Model:** XGBoost - 5-fold stratified CV - 248 province-week observations
    """)
    feat_imp_data = {
        "prov_SINDH": 0.240, "prov_BALOCHISTAN": 0.208,
        "prov_KHYBER PAKHTUNKHWA": 0.112, "month_sin": 0.069,
        "prov_TDS-KP": 0.057, "prov_PUNJAB": 0.053,
        "prov_ICT": 0.052, "month_cos": 0.048,
        "temp_lag1_2": 0.041, "humidity_lag1_2": 0.032,
        "precip_lag1_2": 0.028, "precip_lag2_4": 0.022,
        "temp_lag2_4": 0.020, "humidity_lag2_4": 0.018,
    }
    feat_df = pd.DataFrame(list(feat_imp_data.items()), columns=["Feature","Importance"])
    fig_imp = px.bar(
        feat_df.sort_values("Importance"),
        x="Importance", y="Feature", orientation="h",
        title="Feature Importances - Province+Climate Model",
        color="Importance", color_continuous_scale="viridis"
    )
    fig_imp.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)
