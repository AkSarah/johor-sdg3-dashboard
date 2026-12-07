import io
import qrcode
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Johor SDG 3 Outbreak Early Warning", layout="wide")

# Replace with your exact live Streamlit Community Cloud URL after deploying
STREAMLIT_PUBLIC_URL = "https://johor-sdg3-dashboard.streamlit.app"

@st.cache_data
def generate_qr_png(url: str) -> bytes:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=10,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

@st.cache_data
def load_and_model_data():
    df = pd.read_csv("johor_master_weekly.csv")
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["year"] = df["week_start"].dt.year

    # 1.5x IQR Outlier Capping (matches Colab training pipeline ROC-AUC 0.868)
    for col in ["precip_sum", "temp_mean", "humidity_mean"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    # Feature Engineering & Threshold
    df["log_cases"] = np.log1p(df["cases_new"])
    df["log_cases_lag1"] = df["log_cases"].shift(1)
    df["log_cases_lag2"] = df["log_cases"].shift(2)
    df["growth_1w"] = df["log_cases"] - df["log_cases_lag1"]
    df["unvax_share"] = df["cases_unvax"] / (df["cases_new"] + 1)
    df["cluster_share"] = df["cases_cluster"] / (df["cases_new"] + 1)
    for lag in [1, 2]:
        df[f"precip_lag{lag}"] = df["precip_sum"].shift(lag)
        df[f"temp_lag{lag}"] = df["temp_mean"].shift(lag)
        df[f"humidity_lag{lag}"] = df["humidity_mean"].shift(lag)

    df["rolling_mean_8w"] = df["cases_new"].rolling(8, min_periods=4).mean()
    df["rolling_std_8w"] = df["cases_new"].rolling(8, min_periods=4).std().fillna(0)
    df["epidemic_threshold"] = df["rolling_mean_8w"] + 1.0 * df["rolling_std_8w"]
    df["target_surge"] = (
        (df["cases_new"].shift(-1) > df["epidemic_threshold"])
        & (df["cases_new"].shift(-1) >= 20)
    ).astype(int)

    features = [
        "log_cases", "log_cases_lag1", "log_cases_lag2", "growth_1w",
        "unvax_share", "cluster_share", "precip_lag1", "precip_lag2",
        "temp_lag1", "temp_lag2", "humidity_lag1", "humidity_lag2",
    ]
    df_clean = df.dropna(subset=features).reset_index(drop=True)

    # Train Random Forest
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df_clean[features].iloc[:-1], df_clean["target_surge"].iloc[:-1])
    df_clean["risk_prob"] = pipe.predict_proba(df_clean[features])[:, 1] * 100
    return df_clean

df_clean = load_and_model_data()
qr_bytes = generate_qr_png(STREAMLIT_PUBLIC_URL)

# --- HEADER & PROMINENT PUBLIC ACCESS BANNER ---
st.title("🏥 Johor Regional Disease Outbreak & Climate Surveillance (UN SDG 3)")

with st.container(border=True):
    banner_left, banner_right = st.columns([2.5, 1], vertical_alignment="center")
    with banner_left:
        st.subheader("Live Public Dashboard Access & Sharing")
        st.write(
            "Scan the QR code on mobile or use the direct public link below to access "
            "the live interactive Johor SDG 3 surveillance system from any device."
        )
        btn_col1, btn_col2 = st.columns([1.2, 1])
        with btn_col1:
            st.link_button(
                "🌐 Open Live Public Dashboard",
                url=STREAMLIT_PUBLIC_URL,
                type="primary",
                use_container_width=True,
            )
        with btn_col2:
            st.download_button(
                "⬇️ Download QR Code (PNG)",
                data=qr_bytes,
                file_name="johor_sdg3_live_qr.png",
                mime="image/png",
                use_container_width=True,
            )
        st.code(STREAMLIT_PUBLIC_URL, language=None)
    with banner_right:
        st.image(qr_bytes, caption="Scan for Live Dashboard", width=185)

# --- SIDEBAR FILTERS ---
st.sidebar.header("Surveillance Controls")
selected_years = st.sidebar.multiselect(
    "Select Year(s)",
    sorted(df_clean["year"].unique()),
    default=sorted(df_clean["year"].unique()),
)
if not selected_years:
    st.warning("Please select at least one year in the sidebar to display surveillance charts.")
    st.stop()

selected_week = st.sidebar.selectbox("Select Target Week for Risk Assessment", df_clean["year_week"].iloc[::-1])
alert_cutoff = st.sidebar.slider("Critical Alert Sensitivity Threshold (%)", 40, 85, 70)

st.sidebar.divider()
st.sidebar.subheader("Mobile Quick Access")
st.sidebar.image(qr_bytes, caption="Scan Live App", width=160)
st.sidebar.link_button("Open Public Link", url=STREAMLIT_PUBLIC_URL, use_container_width=True)

filtered_df = df_clean[df_clean["year"].isin(selected_years)]
row = df_clean[df_clean["year_week"] == selected_week].iloc[0]
risk_val = row["risk_prob"]

# --- 1. EXECUTIVE KPI CARDS ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monitored Region", "Johor (Statewide)")
c2.metric(f"Weekly Cases ({selected_week})", f"{int(row['cases_new']):,}")
c3.metric("Dynamic Warning Limit", f"{row['epidemic_threshold']:.0f} cases")
c4.metric("Next-Week Outbreak Risk", f"{risk_val:.1f}%")

# --- 2. LONGITUDINAL FEVER CHART & RISK GAUGE ---
col_left, col_right = st.columns([2, 1])

with col_left:
    fig_fever = go.Figure()
    fig_fever.add_trace(go.Scatter(
        x=filtered_df["week_start"],
        y=filtered_df["cases_new"],
        name="Observed Weekly Cases",
        line=dict(color="#1f77b4"),
    ))
    fig_fever.add_trace(go.Scatter(
        x=filtered_df["week_start"],
        y=filtered_df["epidemic_threshold"],
        name="Epidemic Threshold (8w Mean + 1 SD)",
        line=dict(color="#d62728", dash="dash"),
    ))
    fig_fever.update_layout(
        title="Longitudinal Epidemic Fever Chart (Johor)",
        xaxis_title="Week",
        yaxis_title="Weekly Cases",
    )
    st.plotly_chart(fig_fever, use_container_width=True)

with col_right:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_val,
        title={"text": f"Surge Risk Gauge ({selected_week})"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "black"},
            "steps": [
                {"range": [0, 30], "color": "#2ecc71"},
                {"range": [30, alert_cutoff], "color": "#f1c40f"},
                {"range": [alert_cutoff, 100], "color": "#e74c3c"},
            ],
        },
    ))
    st.plotly_chart(fig_gauge, use_container_width=True)

# --- 3. DIAGNOSTIC & PRESCRIPTIVE PANEL ---
col_diag, col_presc = st.columns([1.3, 1])
with col_diag:
    fig_scatter = px.scatter(
        filtered_df,
        x="temp_lag2",
        y="log_cases",
        trendline="ols",
        title="Diagnostic: 2-Week Lagged Temp (°C) vs Log(Cases)",
        labels={"temp_lag2": "2-Week Lagged Mean Temp (°C)", "log_cases": "Log(Weekly Cases + 1)"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_presc:
    st.subheader("Prescriptive Decision Protocol (JKNJ)")
    if risk_val >= alert_cutoff:
        st.error(
            f"🚨 CRITICAL ALERT ({risk_val:.1f}%): Activate Johor Hospital Surge Bed Protocol, "
            "deploy mobile testing units to high-cluster districts, and issue public health advisories."
        )
    elif risk_val >= 30:
        st.warning(
            f"⚠️ MODERATE WATCH ({risk_val:.1f}%): Place district clinics (Johor Bahru / Batu Pahat) "
            "on standby, audit PPE & antiviral inventory, and intensify booster outreach."
        )
    else:
        st.success(
            f"✅ NORMAL SURVEILLANCE ({risk_val:.1f}%): Maintain routine weekly epidemiological "
            "monitoring and standard clinic staffing."
        )

# --- 4. INTERACTIVE SURVEILLANCE METRIC EXPLORER ---
st.divider()
st.subheader("Interactive Epidemiological & Climate Metric Explorer")
metric_map = {
    "Observed Weekly Cases (cases_new)": "cases_new",
    "8-Week Rolling Mean Cases (rolling_mean_8w)": "rolling_mean_8w",
    "Predicted Surge Risk Probability (%)": "risk_prob",
    "Weekly Mean Temperature (°C, IQR-Capped)": "temp_mean",
    "Unvaccinated Cases (cases_unvax)": "cases_unvax",
}
chosen_label = st.selectbox("Select Surveillance Indicator to Plot:", list(metric_map.keys()))
chosen_col = metric_map[chosen_label]

fig_metric = px.line(
    filtered_df,
    x="week_start",
    y=chosen_col,
    title=f"{chosen_label} — Filtered Timeline",
    labels={"week_start": "Week", chosen_col: chosen_label},
)
st.plotly_chart(fig_metric, use_container_width=True)
